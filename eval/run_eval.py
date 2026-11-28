"""Eval: intent preservation + token savings + latency on eval/cases.json.
    python eval/run_eval.py [--transcript]
Checks each output contains `must` keywords (intent kept) and none of `must_not` (self-corrections applied).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from stevox.runtime.engine import Engine
from stevox.pipeline import Converter, load_audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript", action="store_true")
    a = ap.parse_args()
    cases = json.load(open("eval/cases.json"))
    eng = Engine("models/gemma-4-E2B-it")
    conv = Converter(eng, "ste_dictionary.csv")
    x, sr = load_audio(f"eval/audio/{cases[0]['id']}.wav")
    conv(x, sr)  # warm-up
    tok = eng.tok
    passed, tot_in, tot_out, lat = 0, 0, 0, []
    for c in cases:
        x, sr = load_audio(f"eval/audio/{c['id']}.wav")
        t = time.perf_counter()
        r = conv(x, sr, transcript=a.transcript)
        dt = time.perf_counter() - t
        lat.append((len(x) / sr, dt))
        low = r.text.lower()
        ok = all(m.lower() in low for m in c["must"]) and not any(m.lower() in low for m in c.get("must_not", []))
        passed += ok
        n_in = len(tok(c["speech"])["input_ids"]); n_out = len(tok(r.text)["input_ids"])
        tot_in += n_in; tot_out += n_out
        print(f"\n[{'PASS' if ok else 'FAIL'}] {c['id']}  audio {len(x)/sr:.1f}s -> {dt:.2f}s  tokens {n_in} -> {n_out}")
        if r.transcript:
            print(f"  transcript: {r.transcript}")
        print(f"  model:  {r.raw_model!r}")
        print(f"  final:  {r.text!r}")
        for s in r.stats:
            print(f"  stats: prompt={s['prompt_tokens']} new={s['new_tokens']} ttft={s['ttft_s']*1000:.0f}ms "
                  f"decode={s['decode_tok_s']:.1f} tok/s pre={s['preprocess_s']*1000:.0f}ms")
    print(f"\nintent kept: {passed}/{len(cases)} | tokens vs spoken words: {tot_in} -> {tot_out} "
          f"({100*(1-tot_out/tot_in):.0f}% fewer) | mean latency {sum(d for _,d in lat)/len(lat):.2f}s "
          f"for {sum(a for a,_ in lat)/len(lat):.1f}s audio")


if __name__ == "__main__":
    main()
