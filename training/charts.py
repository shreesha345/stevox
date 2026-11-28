"""Before/after charts for the model card: transcript errors at every volume level, and instruction quality.

    python -m training.charts --base runs/stevox/eval_base.json --tuned runs/stevox/eval_tuned.json --out charts/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_C, TUNED_C, BG, FG, GRID = "#8c8c9e", "#3ddc97", "#0f0f14", "#ececf2", "#2a2a36"
NAMES = {"clean": "Normal", "quiet": "Quiet", "very_quiet": "Very quiet", "whisper": "Whisper",
         "noisy": "Noisy room", "loud_clipped": "Shouting"}


def _style(ax, title, ylabel):
    ax.set_facecolor(BG)
    ax.set_title(title, color=FG, fontsize=13, pad=12, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel, color=FG)
    ax.tick_params(colors=FG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)


def bars(base, tuned, key, title, ylabel, path, lower_better=True):
    conds = [c for c in base["conditions"] if key in base["conditions"][c] and key in tuned["conditions"].get(c, {})]
    if not conds:
        return None
    b = [base["conditions"][c][key] for c in conds]
    t = [tuned["conditions"][c][key] for c in conds]
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=BG)
    x = range(len(conds))
    w = 0.38
    rb = ax.bar([i - w / 2 for i in x], b, w, color=BASE_C, label="Gemma 4 E2B (original)")
    rt = ax.bar([i + w / 2 for i in x], t, w, color=TUNED_C, label="stevox fine-tuned")
    for rects in (rb, rt):
        for r in rects:
            ax.annotate(f"{r.get_height():.1f}", (r.get_x() + r.get_width() / 2, r.get_height()), ha="center",
                        va="bottom", color=FG, fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(list(x))
    ax.set_xticklabels([NAMES.get(c, c) for c in conds])
    _style(ax, title, ylabel + ("  (lower is better)" if lower_better else "  (higher is better)"))
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)
    return path


def make_all(base_path, tuned_path, out: Path) -> list[Path]:
    base = json.loads(Path(base_path).read_text(encoding="utf-8"))
    tuned = json.loads(Path(tuned_path).read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    made = [
        bars(base, tuned, "speech_wer", "Transcript errors on real English speech", "WER %", out / "wer_speech.png"),
        bars(base, tuned, "dictation_wer", "Transcript errors on coding dictation", "WER %", out / "wer_dictation.png"),
        bars(base, tuned, "instr_chrf", "Instruction quality vs. reference", "chrF", out / "instruction_chrf.png", False),
        bars(base, tuned, "instr_code_names", "Code names kept in the instruction", "%", out / "code_names.png", False),
    ]
    return [m for m in made if m]


def training_curve(train_log, path):
    """Loss over training steps, plus the hourly accuracy checks (WER at normal / very quiet / whisper)."""
    ev = [json.loads(l) for l in open(train_log, encoding="utf-8") if l.strip()]
    steps = [e for e in ev if e.get("event") == "step"]
    quick = [e for e in ev if e.get("event") == "quick_eval"]
    if not steps:
        return None
    fig, axes = plt.subplots(1, 2 if quick else 1, figsize=(12 if quick else 7, 4.2), facecolor=BG, squeeze=False)
    ax = axes[0][0]
    ax.plot([e["step"] for e in steps], [e["loss"] for e in steps], color=TUNED_C, lw=1, alpha=0.5, label="train loss")
    val = [e for e in ev if e.get("event") in ("val", "val_final")]
    if val:
        ax.plot([e["step"] for e in val], [e["val_loss"] for e in val], color="#ffb347", lw=2, marker="o", label="held-out loss")
    _style(ax, "Training loss", "loss  (lower is better)")
    ax.set_xlabel("step", color=FG)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG)
    if quick:
        ax = axes[0][1]
        for cond, col in (("clean", TUNED_C), ("very_quiet", "#6cb4ff"), ("whisper", "#ff7aa8")):
            k = f"{cond}_speech_wer"
            pts = [(e["step"], e[k]) for e in quick if k in e]
            if pts:
                ax.plot(*zip(*pts), color=col, lw=2, marker="o", label=NAMES[cond])
        _style(ax, "Transcript errors during training (hourly check)", "WER %  (lower is better)")
        ax.set_xlabel("step", color=FG)
        ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)
    return path


def sample_table(base_path, tuned_path, n=6) -> str:
    """Same clips, side by side: what was said, the original model, the fine-tuned model."""
    base = json.loads(Path(base_path).read_text(encoding="utf-8"))["samples"]
    tuned = json.loads(Path(tuned_path).read_text(encoding="utf-8"))["samples"]
    rows = ["| Audio | Task | Reference | Original model | Fine-tuned |", "|---|---|---|---|---|"]
    esc = lambda t: t.replace("|", "\\|").replace("\n", " ")
    picked = [(b, t) for b, t in zip(base, tuned) if b["reference"] == t["reference"] and b["output"] != t["output"]]
    for b, t in (picked or list(zip(base, tuned)))[:n]:
        rows.append(f"| {NAMES.get(b['condition'], b['condition'])} | {b['task']} | {esc(b['reference'])} | "
                    f"{esc(b['output'])} | **{esc(t['output'])}** |")
    return "\n".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--out", type=Path, default=Path("charts"))
    a = ap.parse_args()
    for p in make_all(a.base, a.tuned, a.out):
        print("wrote", p)
