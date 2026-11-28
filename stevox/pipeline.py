"""Audio -> clear STE-style instruction for a coding agent. One model (Gemma 4 E2B), audio in directly."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ste import CLEAR_RULES, STE_RULES, STEDictionary, load_ste_dictionary, simplify

SR = 16000
MAX_CHUNK_S = 28.0  # Gemma 4 audio limit is 30 s per clip

# Common developer vocabulary the speech model tends to mishear. Extend with vocab.txt (one term per line).
DEFAULT_VOCAB = [
    "numpy", "pandas", "PyTorch", "pytest", "React", "Next.js", "TypeScript", "JavaScript", "Node.js", "npm",
    "pnpm", "FastAPI", "Django", "Flask", "SQL", "Postgres", "Redis", "Docker", "Kubernetes", "GitHub", "git",
    "API", "endpoint", "README", "JSON", "YAML", "CLI", "regex", "async", "await", "CUDA", "kernel", "refactor",
    "hook", "props", "env", "localhost", "OAuth", "JWT", "CI", "lint", "ESLint",
]


def build_system_prompt(vocab: list[str], ste_verbs: list[str] | None = None) -> str:
    ste = ""
    if ste_verbs:
        ste = ("\nASD-STE100 approved verbs. Use these instead of synonyms when they fit; technical verbs such as "
               f"refactor, deploy, commit, parse, run are also allowed:\n{', '.join(ste_verbs)}.\n")
    return f"""You convert a developer's spoken request into a written instruction for an AI coding agent.
The developer talks naturally: with filler words, repetition, self-corrections and vague phrases.
Your output goes directly to the coding agent, so it must be clear, complete and correct.

{CLEAR_RULES}

{STE_RULES}
- Keep every number, status code, name and constraint the speaker said. Write numbers as digits.
- Never repeat an instruction in other words. Do not add steps such as "test it" unless the speaker said them.
- Put code identifiers and file names in backticks.

Spelling list. Use a spelling from this list only when the speaker clearly says that word; never replace a name the speaker said with a different name from this list: {", ".join(vocab)}.
{ste}
Examples:
Speech: "um so basically the save button is like, kind of broken? when you click it twice it, you know, sends two requests. can you make it so it only sends one, like disable it while it's saving or something"
Instruction: Fix the save button. When the user clicks it twice, it sends two save requests. Disable the save button while a save request runs, so that each click sends only one request.

Speech: "okay so first rename the get user function to fetch user, and uh, then, update all the places that call it, oh and also the tests, the tests need updating too"
Instruction:
1. Rename the `getUser` function to `fetchUser`.
2. Update all code that calls this function to use `fetchUser`.
3. Update the tests for this function.

Output only the instruction text. No preamble, no quotes, no explanations."""


SYSTEM_PROMPT = build_system_prompt(DEFAULT_VOCAB)

INSTRUCTION = "Convert this spoken request into the written instruction."

RAW_SYSTEM = "You are a speech recognizer."
RAW_INSTRUCTION = ("Transcribe the following speech segment in English into English text. "
                   "Follow these specific instructions for formatting the answer: Only output the transcription, with no newlines.")


@dataclass
class Result:
    text: str                       # final instruction
    raw_model: str                  # model output before deterministic pass
    stats: list[dict] = field(default_factory=list)
    unapproved: list = field(default_factory=list)
    transcript: str | None = None   # literal transcript (only in compare/debug mode)


def _words(t: str) -> set[str]:
    import re
    stop = {"the", "a", "an", "to", "of", "in", "for", "and", "it", "this", "that", "is", "by", "with", "use", "using", "make"}
    toks = re.findall(r"[a-z0-9_/`]+(?:\.[a-z0-9_]+)*", t.lower())
    return {w.strip("`")[:5] for w in toks if w not in stop}  # 5-char stems: vectorize ~ vectorizing


def drop_repeats(new: str, previous: str, overlap=0.6) -> str:
    """Remove sentences in `new` that mostly repeat a sentence already in `previous`
    (a continuation chunk sometimes restates the context it was given)."""
    import re
    prev = [_words(x) for x in re.split(r"(?<=[.!?])\s+|\n", previous) if x.strip()]
    kept = []
    for line in new.splitlines():
        sents = [x for x in re.split(r"(?<=[.!?])\s+", line) if x.strip()]
        out = []
        for snt in sents:
            w = _words(snt)
            if w and any(len(w & p) / len(w) >= overlap for p in prev if p):
                continue
            out.append(snt)
        if out:
            kept.append(" ".join(out))
    return "\n".join(kept)


def normalize_level(audio: np.ndarray, target=0.7, max_gain=300.0, dead=2e-4) -> np.ndarray:
    """Laptop mics are often 30-40 dB below full scale. Scale the robust peak to `target`
    (gain capped so a muted / dead mic stays silent instead of amplifying hiss)."""
    audio = audio.astype(np.float32)
    if not audio.size:
        return audio
    peak = float(np.percentile(np.abs(audio), 99.9))
    if peak < dead:
        return np.zeros_like(audio)
    return np.clip(audio * min(target / peak, max_gain), -1.0, 1.0)


def split_on_silence(audio: np.ndarray, sr=SR, max_s=MAX_CHUNK_S, frame_ms=30, min_gap_ms=300):
    """Energy VAD: cut long audio at the quietest pause before `max_s`. Trims leading/trailing silence."""
    audio = audio.astype(np.float32)
    f = int(sr * frame_ms / 1000)
    n = len(audio) // f
    if n == 0:
        return []
    rms = np.sqrt((audio[: n * f].reshape(n, f) ** 2).mean(1) + 1e-12)
    thr = max(np.percentile(rms, 20) * 2.0, 0.006)
    voiced = rms > thr
    if not voiced.any():
        return []
    first, last = np.argmax(voiced), n - 1 - np.argmax(voiced[::-1])
    a, b = max(0, first - 10), min(n, last + 11)  # keep 300 ms padding
    max_f = int(max_s * 1000 / frame_ms)
    gap_f = max(1, min_gap_ms // frame_ms)
    chunks, start = [], a
    while b - start > max_f:
        window = rms[start + max_f // 2: start + max_f]
        # prefer a cut inside a run of silent frames; fall back to the quietest frame
        sil = ~voiced[start + max_f // 2: start + max_f]
        run = np.convolve(sil.astype(int), np.ones(gap_f, int), "same")
        cut = int(np.argmax(run)) if run.max() >= gap_f else int(np.argmin(window))
        cut += start + max_f // 2
        chunks.append(audio[start * f: cut * f])
        start = cut
    chunks.append(audio[start * f: b * f])
    return [c for c in chunks if len(c) > sr * 0.3]


class Converter:
    def __init__(self, engine, ste_dictionary: str | Path | None = None, vocab_file: str | Path | None = "vocab.txt"):
        self.engine = engine
        vocab = list(DEFAULT_VOCAB)
        if vocab_file and Path(vocab_file).exists():
            vocab += [w.strip() for w in Path(vocab_file).read_text(encoding="utf-8").splitlines() if w.strip()]
        self.dictionary: STEDictionary = load_ste_dictionary(ste_dictionary) if ste_dictionary else STEDictionary()
        self.system = build_system_prompt(vocab, self.dictionary.verbs)

    def __call__(self, audio: np.ndarray, sr: int = SR, transcript=False) -> Result:
        if sr != SR:
            audio = _resample(audio, sr, SR)
        if audio.ndim > 1:
            audio = audio.mean(-1)
        audio = normalize_level(audio)
        chunks = split_on_silence(audio)
        self.last_chunks = chunks
        if not chunks:
            return Result("", "")
        parts, stats, context = [], [], None
        for c in chunks:
            text, st = self.engine.generate(c, self.system, INSTRUCTION, context=context)
            if parts:
                text = drop_repeats(text, "\n".join(parts))
            parts.append(text); stats.append(st)
            context = "\n".join(parts)[-1500:]
        raw = "\n".join(parts).strip()
        final_lines = []
        unapproved = []
        for line in raw.splitlines():
            r = simplify(line, self.dictionary)
            final_lines.append(r.text)
            unapproved += r.unapproved
        res = Result("\n".join(l for l in final_lines if l.strip()), raw, stats, unapproved)
        if transcript:
            res.transcript = self.transcribe_last()
        return res

    def transcribe_last(self) -> str:
        """Exact words of the last converted audio (same chunks, transcript prompt)."""
        return " ".join(self.engine.generate(c, RAW_SYSTEM, RAW_INSTRUCTION)[0] for c in getattr(self, "last_chunks", []))


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return x, sr
