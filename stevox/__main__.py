"""CLI: convert audio files.   python -m stevox file.wav [--transcript] [--ste-dict ste_dictionary.csv]"""
import argparse
import json

from .runtime.engine import Engine
from .pipeline import Converter, load_audio


def main():
    ap = argparse.ArgumentParser(prog="stevox")
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--model", default="models/gemma-4-E2B-it")
    ap.add_argument("--ste-dict", default="ste_dictionary.csv")
    ap.add_argument("--transcript", action="store_true", help="also print the literal transcript (for comparison)")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    conv = Converter(Engine(a.model), a.ste_dict)
    for p in a.audio:
        x, sr = load_audio(p)
        r = conv(x, sr, transcript=a.transcript)
        print(f"\n# {p}")
        if r.transcript:
            print(f"transcript ({len(r.transcript.split())} words): {r.transcript}")
        print(f"instruction ({len(r.text.split())} words):\n{r.text}")
        if a.stats:
            print(json.dumps(r.stats, indent=1))


if __name__ == "__main__":
    main()
