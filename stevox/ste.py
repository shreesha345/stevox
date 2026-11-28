"""ASD-STE100-style post-processing for spoken coding instructions.

Two layers:
  1. Built-in rules (written for this project, NOT taken from the ASD-STE100 standard):
     filler removal, wordy-phrase -> short-phrase rewrites, buzzword -> plain verb.
  2. An optional ASD-STE100 dictionary file that YOU supply. The standard is free to
     download from https://www.asd-ste100.org/ (via its request form) but is copyrighted
     and may not be redistributed, so it is not bundled. See `load_ste_dictionary`.

Safety rule: the filter never deletes an unknown word. It only removes known fillers and
replaces phrases that have a known mapping. Code tokens (identifiers, paths, flags,
backticked text, numbers, ALLCAPS, dotted names, URLs) are never touched.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- protection
_PROTECT_RE = re.compile(
    r"""
      `[^`]+`                              # `inline code`
    | https?://\S+                         # URLs
    | (?:[A-Za-z]:)?[\w.-]*[/\\][\w./\\-]+ # paths a/b, C:\x, ./y
    | --?[A-Za-z][\w-]*                    # CLI flags
    | \b\w+\.\w+(?:\.\w+)*(?:\(\))?        # dotted names, file.ext, obj.method()
    | \b[a-z]+(?:[A-Z][a-z0-9]*)+\b        # camelCase
    | \b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+\b  # PascalCase
    | \b\w*_\w+\b                          # snake_case
    | \b[A-Z0-9]{2,}\b                     # ALLCAPS / acronyms
    | \b\d[\w.]*\b                         # numbers, versions
    | \b\w+\(\)                            # func()
    """,
    re.VERBOSE,
)


def _protect(text: str):
    saved: list[str] = []

    def keep(m):
        saved.append(m.group(0))
        return f"\x00{len(saved) - 1}\x00"

    return _PROTECT_RE.sub(keep, text), saved


def _restore(text: str, saved: list[str]) -> str:
    return re.sub(r"\x00(\d+)\x00", lambda m: saved[int(m.group(1))], text)


# --------------------------------------------------------------------------- built-in rules
# Fillers / hedges: removed outright. Patterns are matched case-insensitively on word boundaries.
FILLERS = [
    r"u+m+", r"u+h+", r"e+r+m*", r"hmm+", r"mm+",
    r"you know", r"i mean", r"like i said", r"kind of", r"sort of", r"kinda", r"sorta",
    r"like,", r"basically", r"literally", r"actually", r"honestly", r"obviously", r"essentially",
    r"really", r"very", r"totally", r"pretty much", r"more or less",
    r"so yeah", r"yeah so", r"okay so", r"ok so", r"alright so", r"all right so", r"so basically",
    r"or something(?: like that)?", r"or whatever", r"and stuff(?: like that)?", r"and all that",
    r"if that makes sense", r"does that make sense\??", r"right\?", r"you see",
    r"i guess", r"i think maybe", r"i was thinking(?: that)?", r"i feel like",
    r"if possible", r"if you can", r"if you could", r"when you get a chance",
    r"please", r"thanks", r"thank you",
]

# Wordy request openers -> imperative (removed; the remaining verb becomes the command).
OPENERS = [
    r"(?:so |okay |ok |now |hey )?(?:can|could|would|will) you(?: please)?(?: go ahead and)?(?: like)?",
    r"(?:i want|i'd like|i would like|i need) (?:you )?to(?: go ahead and)?",
    r"(?:what )?i want (?:you )?to do is",
    r"(?:let's|lets|let us)(?: go ahead and)?",
    r"go ahead and(?: like)?", r"i'm going to need you to", r"make an attempt to",
    r"is it possible (?:for you )?to", r"do you think you (?:can|could)",
]

# Wordy phrase -> direct phrase (applied after fillers). Order matters: longer first.
PHRASES = {
    r"in order to": "to",
    r"so that": "so",
    r"at this point in time": "now",
    r"at the moment": "now",
    r"right now": "now",
    r"due to the fact that": "because",
    r"because of the fact that": "because",
    r"in the event that": "if",
    r"for the purpose of": "for",
    r"with regard(?:s)? to": "about",
    r"in terms of": "for",
    r"a lot of": "many",
    r"a bunch of": "many",
    r"each and every": "each",
    r"first and foremost": "first",
    r"make sure that": "make sure",
    r"take a look at": "examine",
    r"have a look at": "examine",
    r"look into": "examine",
    r"figure out": "find",
    r"come up with": "make",
    r"get rid of": "remove",
    r"set up": "set up",
    r"make use of": "use",
    r"is able to": "can",
    r"are able to": "can",
    r"be able to": "can",
    r"has the ability to": "can",
    r"it would be (?:nice|good|great) (?:to|if you)": "",
    r"the thing is(?: that)?": "",
}

# Buzzword -> plain word (single tokens, inflections handled).
BUZZWORDS = {
    "utilize": "use", "utilise": "use", "leverage": "use", "employ": "use",
    "facilitate": "help", "implement": "write", "initiate": "start", "commence": "start",
    "terminate": "stop", "endeavor": "try", "endeavour": "try", "ascertain": "find",
    "optimise": "optimize", "modify": "change", "eliminate": "remove", "obtain": "get",
    "require": "need", "demonstrate": "show", "indicate": "show", "subsequently": "then",
    "additionally": "also", "furthermore": "also", "moreover": "also", "approximately": "about",
    "numerous": "many", "sufficient": "enough", "prior": "before", "assist": "help",
    "robust": "reliable", "seamless": "smooth", "seamlessly": "smoothly", "holistic": "complete",
    "synergy": "", "ensure": "make sure", "paradigm": "model", "streamline": "simplify",
}
# "implement" is common and precise in coding; keep it out of the default map.
BUZZWORDS.pop("implement")

_SUFFIX = {"": "", "s": "s", "d": "d", "ed": "ed", "es": "es", "ing": "ing"}


def _compile_alt(words):
    return re.compile(r"(?<![\w\x00])(?:%s)(?![\w\x00])[,]?" % "|".join(words), re.IGNORECASE)


_FILLER_RE = _compile_alt(sorted(FILLERS, key=len, reverse=True))
_OPENER_RE = re.compile(r"(^|[.!?]\s+|,\s*)(?:%s)\s+" % "|".join(OPENERS), re.IGNORECASE)
_PHRASE_RES = [(re.compile(r"(?<![\w\x00])%s(?![\w\x00])" % k, re.IGNORECASE), v)
               for k, v in sorted(PHRASES.items(), key=lambda kv: -len(kv[0]))]


_DOUBLE = {"stop", "get", "set", "run"}
_IRREGULAR_PAST = {"gett": "got", "find": "found", "make": "made", "show": "showed", "runn": "ran", "sett": "set"}


def _inflect(base_src: str, base_dst: str, word: str) -> str:
    """Carry simple inflection from `word` (an inflected form of base_src) onto base_dst."""
    if " " in base_dst:  # inflect the head verb: ensures -> makes sure
        head, rest = base_dst.split(" ", 1)
        out = _inflect(base_src, head, word)
        return word if out == word else f"{out} {rest}"
    low = word.lower()
    for suf in ("", "ing", "ed", "es", "s", "d"):
        if not low.endswith(suf):
            continue
        stem = low[: len(low) - len(suf)] if suf else low
        if stem == base_src or stem + "e" == base_src:
            if not base_dst or not suf:
                return base_dst
            if base_dst in _DOUBLE and suf in ("ing", "ed", "d"):
                base_dst += base_dst[-1]
            if suf == "ing":
                return (base_dst[:-1] if base_dst.endswith("e") else base_dst) + "ing"
            if suf in ("ed", "d"):
                return _IRREGULAR_PAST.get(base_dst, base_dst + ("d" if base_dst.endswith("e") else "ed"))
            return base_dst + ("es" if base_dst.endswith(("s", "sh", "ch", "x")) else "s")
    return word


_BUZZ_RE = re.compile(r"(?<![\w\x00])(%s)(?:es|ed|e|s|d|ing)?(?![\w\x00])" %
                      "|".join(sorted((re.escape(k[:-1] if k.endswith("e") else k) for k in BUZZWORDS), key=len, reverse=True)),
                      re.IGNORECASE)


def _buzz_sub(m):
    word = m.group(0)
    for src, dst in BUZZWORDS.items():
        out = _inflect(src, dst, word)
        if out != word or word.lower() == src:
            return out[:1].upper() + out[1:] if word[:1].isupper() and out else out
    return word


# --------------------------------------------------------------------------- STE dictionary
@dataclass
class STEDictionary:
    """Approved words, and unapproved word -> approved alternatives."""
    approved: set[str] = field(default_factory=set)
    alternatives: dict[str, list[str]] = field(default_factory=dict)
    auto: set[str] = field(default_factory=set)  # words safe to replace automatically
    verbs: list[str] = field(default_factory=list)  # approved STE verbs (for the model prompt)

    def __bool__(self):
        return bool(self.approved or self.alternatives)


def load_ste_dictionary(path: str | Path) -> STEDictionary:
    """Load a dictionary you extracted from your own copy of ASD-STE100.

    Accepted format: CSV/TSV with header containing `word` and `status` columns
    (status: approved | not_approved), and optionally `alternatives` (`;`-separated).
        word,status,alternatives
        use,approved,
        utilize,not_approved,use
    Technical names and technical verbs (STE categories) belong in `approved`.
    """
    path = Path(path)
    d = STEDictionary()
    if not path.exists():
        return d
    delim = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=delim):
            w = (row.get("word") or "").strip().lower()
            if not w:
                continue
            status = (row.get("status") or "").strip().lower()
            alts = [a.strip() for a in (row.get("alternatives") or "").split(";") if a.strip()]
            if status.startswith("approved"):
                d.approved.add(w)
                if (row.get("type") or "").strip().lower() == "v" and w.isalpha():
                    d.verbs.append(w)
            else:
                d.alternatives[w] = alts
                # without an `auto` column (hand-written CSV), single-alternative rows are auto-replaced
                if (row.get("auto") or ("yes" if len(alts) == 1 else "no")).strip().lower() == "yes" and len(alts) == 1:
                    d.auto.add(w)
    return d


# --------------------------------------------------------------------------- public API
@dataclass
class STEReport:
    text: str
    removed: int
    unapproved: list[tuple[str, list[str]]]  # (word, alternatives) found in output


def simplify(text: str, dictionary: STEDictionary | None = None) -> STEReport:
    """Deterministic clean-up. Idempotent; safe to run on model output."""
    before = len(text.split())
    t, saved = _protect(text.strip())
    t = _FILLER_RE.sub("", t)
    t = re.sub(r"^[\s,;:]+", "", t)
    t = _OPENER_RE.sub(lambda m: m.group(1), t)
    for rx, rep in _PHRASE_RES:
        t = rx.sub(rep, t)
    t = _BUZZ_RE.sub(_buzz_sub, t)

    # dictionary: replace only unambiguous (single-alternative) unapproved words
    unapproved: list[tuple[str, list[str]]] = []
    if dictionary:
        def dict_sub(m):
            w = m.group(0)
            alts = dictionary.alternatives.get(w.lower())
            if alts is None:
                return w
            if w.lower() in dictionary.auto:
                return alts[0].upper() if w.isupper() else (alts[0].capitalize() if w[:1].isupper() else alts[0])
            if alts:
                unapproved.append((w, alts))
            return w
        t = re.sub(r"(?<![\w\x00])[A-Za-z]+(?![\w\x00])", dict_sub, t)

    # tidy whitespace / punctuation left behind
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", t)
    t = re.sub(r"(^|[.!?]\s+)[,;:]\s*", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t).strip(" ,;")
    t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    out = _restore(t, saved)
    return STEReport(out, max(0, before - len(out.split())), unapproved)


# Writing rules given to the model. Paraphrased from the publicly described STE principles.
CLEAR_RULES = """\
Write it as a clear prompt for an AI coding agent that never heard the speaker:
- Say what to do, where (file, function, component, endpoint, service) and the result the speaker wants.
- The first time you use a code name, say what kind of thing it is: "the Kubernetes `ConfigMap` named `app_settings`",
  "the `getUser` function", "the `/health` endpoint", "the `.env` file".
- If the speaker gave the problem or the reason (an error, a symptom, a goal), state it in one short sentence.
- Usually 2 to 5 short sentences. For separate tasks, use a numbered list with one full sentence per step.
- Do not write a fragment of a few words. Do not pad: no greetings, no "please", no repeated points.
- Make explicit only what the speaker said or clearly meant. Do not invent file names, numbers or requirements."""

STE_RULES = """\
Write in Simplified Technical English (ASD-STE100 style):
- Use the imperative. Start each instruction with a verb: "Add", "Remove", "Change", "Fix", "Make sure".
  A sentence that states the problem or the goal can come before the instructions.
- One instruction per sentence. Keep sentences under 20 words.
- Use active voice. Use simple present tense. Do not use "-ing" verb forms as nouns.
- Use one word for one meaning. Use common, specific words. Do not use slang, idioms or buzzwords.
- Remove filler, hedging, politeness and repetition. Keep every technical fact.
- Keep code names, file paths, commands, libraries, errors and numbers exactly as spoken.
- If the speaker lists steps, write them as a numbered list in the correct order.
- If the speaker corrects themselves, keep only the final version.
- Do not add requirements the speaker did not say. Do not answer the request."""
