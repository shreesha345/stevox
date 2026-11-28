"""Quick local check (no big GPU needed): data rows -> prompts -> loss mask -> batches, parser and scores.

    python -m training.smoke_local
"""
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor

from stevox.pipeline import RAW_INSTRUCTION
from training.dataset import Prompter, Row, TrainSet, collate, encode, load_rows
from training.evaluate import score
from training.make_dictation import parse


def main():
    proc = AutoProcessor.from_pretrained("models/gemma-4-E2B-it")
    pad = proc.tokenizer.pad_token_id
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "speech").mkdir(); (td / "dictation").mkdir()
        rng = np.random.default_rng(0)
        for i, sec in enumerate([2.0, 5.5]):
            sf.write(td / f"a{i}.flac", (rng.standard_normal(int(16000 * sec)) * 0.05).astype(np.float32), 16000)
        (td / "speech" / "train.jsonl").write_text(json.dumps({"audio": str(td / "a0.flac"), "text": "Hello there, world."}) + "\n")
        (td / "dictation" / "train.jsonl").write_text(json.dumps({"audio": str(td / "a1.flac"), "spoken": "um so fix the get user function",
                                                                 "written": "Fix the `getUser` function."}) + "\n")
        rows = load_rows(td / "speech", td / "dictation", "train")
        assert [r.task for r in rows] == ["transcript", "transcript", "instruction"], rows
        ds = TrainSet(rows, proc, Prompter(["make sure", "examine"]))
        items = [ds[i] for i in range(len(ds))]
        for it, r in zip(items, rows):
            ans = proc.tokenizer.decode(it["input_ids"][it["labels"] != -100])
            assert ans.startswith(r.target) and "<turn|>" in ans, (ans, r.target)
            print(f"{r.task:11s} prompt+audio tokens {int((it['labels'] == -100).sum()):4d}  graded answer {ans!r}")
        b = collate(items, pad)
        assert b["input_ids"].shape == b["labels"].shape and b["input_features"].shape[0] == 3
        assert (b["labels"][b["attention_mask"] == 0] == -100).all()
        bl = collate([encode(proc, r, np.zeros(16000, np.float32), "sys", RAW_INSTRUCTION, False) for r in rows], pad, left=True)
        assert (bl["attention_mask"][:, -1] == 1).all(), "left padding must end with real tokens"
        print("batch:", {k: tuple(v.shape) for k, v in b.items()})
    pairs = parse("SPOKEN: um so like can you uh rename the get user function to fetch user please\n"
                  "WRITTEN: Rename the `getUser` function to `fetchUser`. Update all code that calls it.\n===\n"
                  "SPOKEN: too short\nWRITTEN: x\n===")
    assert len(pairs) == 1 and pairs[0]["written"].startswith("Rename the `getUser` function"), pairs
    s = score([Row("x", "transcript", "Hello there world", "speech"), Row("x", "instruction", "Return `400` when id is 5.", "dictation")],
              ["hello their world", "Return `400` when id is 5."])
    assert s["speech_wer"] > 0 and s["instr_code_names"] == 100 and s["instr_numbers"] == 100, s
    print("scores:", s)
    print("ALL OK")


if __name__ == "__main__":
    main()
