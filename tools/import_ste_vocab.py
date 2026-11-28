"""Build ste_dictionary.csv (local, git-ignored) from an ASD-STE100 Issue 9 vocabulary in JSONL form.

Source options (nothing is bundled with stevox, the vocabulary is ASD's copyright):
  1. The unofficial `biz-dfch-ste100vocab` package (AGPL-3.0, not affiliated with ASD). Install it yourself:
         .venv\\Scripts\\pip install biz-dfch-ste100vocab
         .venv\\Scripts\\python tools\\import_ste_vocab.py
  2. Any JSONL with the same record shape:  python tools/import_ste_vocab.py --jsonl path\\to\\base.jsonl

Safety: STE was written for aircraft maintenance. Many everyday software verbs ("run", "build", "call",
"return", "log", "fix") are "rejected" there. STE's own rules let you add technical verbs and names for a
domain, so those are kept. By default the dictionary only REPORTS unapproved words with
their STE alternatives (STE alternatives depend on context: "acrid" -> "dangerous"). With --auto, a replacement
is applied when: same part of speech, exactly one single-word alternative, the word is not approved in another
sense, and it is not a software term.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

# Technical verbs / names for the software domain (STE rule 1.5/1.12 allow domain technical words).
SOFTWARE_TERMS = set("""
fix run build test deploy commit push pull merge rebase debug refactor implement log parse render call return throw
catch import export install uninstall configure update check handle cache query fetch load save read write delete
create add remove rename move change use make find replace show print set get start stop open close wrap split join
filter sort map reduce validate verify investigate examine optimize improve vectorize mention support enable disable
allow block retry send receive store hash encode decode compile execute launch trigger listen subscribe mock stub
patch upgrade migrate rollback revert reset clean format lint review approve reject duplicate function endpoint issue
bug error failure flag request response hook logic loop branch release ship scale stream batch spawn kill bind route
serve index search match type cast assert raise yield await async thread process queue schedule select insert drop
init initialize declare define assign iterate inherit override extend instantiate allocate free lock unlock flush
""".split())


def records_from_package():
    from importlib.resources import files
    data = files("biz.dfch.asdste100vocab") / "data"
    for name in ("asdste100_issue9_base.jsonl", "asdste100_issue9_technical_words.jsonl"):
        p = data / name
        if p.is_file():
            yield from (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())


def records_from_file(path: Path):
    with path.open(encoding="utf-8") as f:
        yield from (json.loads(l) for l in f if l.strip())


def build(records, allow_auto=False):
    approved: set[str] = set()
    types: dict[str, str] = {}
    rejected: dict[str, list[tuple[str, list[tuple[str, str]]]]] = defaultdict(list)  # word -> [(pos, [(alt, alt_pos)])]
    for o in records:
        name = (o.get("name") or "").strip().lower()
        if not name or " " in name and o.get("status") == "approved" and o.get("type_") == "TN":
            continue
        if o.get("status") == "approved":
            approved.add(name)
            types.setdefault(name, o.get("type_") or "")
        else:
            alts = [((a.get("name") or "").strip().lower(), a.get("type_")) for a in o.get("alternatives") or []]
            rejected[name].append((o.get("type_"), [a for a in alts if a[0]]))
    rows = []
    for w in sorted(approved):
        rows.append((w, "approved", "", "no", types.get(w, "")))
    for w, entries in sorted(rejected.items()):
        all_alts = sorted({a for _, alts in entries for a, _ in alts})
        if w in SOFTWARE_TERMS or w in all_alts or w in approved:
            rows.append((w, "approved", "", "no", "tv" if w in SOFTWARE_TERMS else ""))   # domain technical word / approved in another sense
            continue
        auto = allow_auto and (
            len(entries) == 1
            and len(entries[0][1]) == 1
            and " " not in entries[0][1][0][0]
            and entries[0][1][0][1] == entries[0][0]       # same part of speech
            and w not in approved and w not in all_alts
            and w not in SOFTWARE_TERMS
            and "." not in entries[0][1][0][0]
        )
        rows.append((w, "not_approved", ";".join(all_alts), "yes" if auto else "no", entries[0][0] or ""))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, help="vocabulary JSONL (default: installed biz-dfch-ste100vocab package)")
    ap.add_argument("--auto", action="store_true",
                    help="also auto-replace same-part-of-speech single alternatives (STE alternatives are context-"
                         "dependent, e.g. acrid->dangerous, so the default is report-only)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "ste_dictionary.csv")
    a = ap.parse_args()
    try:
        recs = list(records_from_file(a.jsonl) if a.jsonl else records_from_package())
    except ModuleNotFoundError:
        raise SystemExit("Package not found. Install it yourself (AGPL-3.0, unofficial):  pip install biz-dfch-ste100vocab\n"
                         "or pass --jsonl <file>.")
    rows = build(recs, a.auto)
    with a.out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["word", "status", "alternatives", "auto", "type"])
        wr.writerows(rows)
    n_auto = sum(r[3] == "yes" for r in rows)
    n_rej = sum(r[1] == "not_approved" for r in rows)
    print(f"wrote {a.out}: {len(rows) - n_rej} approved, {n_rej} not approved ({n_auto} auto-replaced, rest reported)")


if __name__ == "__main__":
    main()
