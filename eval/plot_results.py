"""Draw the paired 4B results and training diagnostics directly from public data."""

import csv
import json
from html import escape
from pathlib import Path

ROOT = Path("runs/paired")
INK = "#162C45"
MUTED = "#486077"
TEAL = "#00796E"
ORANGE = "#BA5521"
BLUE = "#355CAC"


def canvas(title, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {height}" width="1160" height="{height}" role="img">',
        f'<title>{escape(title)}</title><rect width="1160" height="{height}" fill="#FFFFFF"/>',
    ]


def label(x, y, t, size=20, color=INK, bold=False, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{escape(str(t))}</text>'
    )


def rule(x, y, x2, y2, color="#DBE3E9", width=2):
    return f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'


def main():
    dest = Path("assets")
    dest.mkdir(exist_ok=True)
    r = json.loads((ROOT / "report.json").read_text())
    arms = r["arms"]
    s = canvas("Frozen-policy controls and remaining accuracy differences", 568)
    s += [
        label(40, 42, "EviStep-RL    /    Qwen3-4B-Instruct-2507", 18, TEAL, True),
        label(40, 86, "How much of the accuracy gain comes from the answer protocol?", 30, INK, True),
        label(40, 122, "2WikiMultiHopQA   ·   400 matched questions   ·   exact match (%)", 21, MUTED),
        '<g id="protocol">',
    ]
    for j, (code, title) in enumerate(
        [
            ("R1", "Original GRPO"),
            ("R1S", "Add final answer pass"),
            ("R1M", "Match memory + recovery"),
            ("R3", "Change trained weights"),
        ]
    ):
        y = 157 + j * 46
        pct = 100 * arms[code]["2wikimultihopqa"]["em"]
        color = BLUE if j == 3 else TEAL
        s += [
            label(42, y + 7, code, 20, color, True),
            label(117, y + 7, title),
            f'<rect x="412" y="{y - 12}" width="{pct * 23:.2f}" height="24" rx="3" fill="{color}"/>',
            label(round(430 + pct * 23), y + 7, f"{pct:.2f}%", 21, color, True),
        ]
    s += [
        "</g>",
        label(
            42,
            341,
            "First three rows use identical weights. The last two use identical inference settings.",
            19,
            MUTED,
        ),
        rule(40, 362, 1115, 362),
        '<g id="paired-differences">',
        label(40, 400, "R3 minus R1M   /   paired EM change in percentage points", 23, INK, True),
    ]
    for j, (key, title) in enumerate(
        zip(("hotpotqa", "2wikimultihopqa", "musique"), ("HotpotQA", "2WikiMultiHopQA", "MuSiQue"))
    ):
        d = next(t for t in r["comparisons"]["followup"] if t["a"] == "R1M" and t["split"] == key)
        lo, hi = d["ci95_pp"]
        x = 42 + j * 369
        s += [
            label(x, 440, title, 20, MUTED, True),
            label(x, 482, f"{d['delta_pp']:+.2f}", 30, BLUE, True),
            label(x + 114, 480, f"[{lo:+.2f}, {hi:+.2f}]", 21),
        ]
    s += [
        "</g>",
        label(
            40,
            535,
            "95% paired bootstrap intervals cover question sampling only. All three include zero.",
            19,
            MUTED,
        ),
        "</svg>",
    ]
    (dest / "protocol.svg").write_text("\n".join(s) + "\n", encoding="utf-8")

    s = canvas("Training token counts and held-out search calls", 495)
    s += [
        label(40, 46, "When does the policy stop searching?", 31, INK, True),
        label(40, 83, "Total tokens per global training step (thousands)", 20, MUTED),
        label(732, 83, "HotpotQA   /   400 questions", 20, MUTED),
        '<g id="token-curves">',
    ]
    for tick in (0, 300, 600, 900, 1200):
        y = 376 - tick * 0.217
        s += [rule(109, y, 665, y), label(92, y + 6, str(tick), 17, MUTED, False, "end")]
    for tick in (1, 10, 20, 30, 40, 45):
        s.append(label(round(109 + (tick - 1) * 12.5), 407, tick, 18, MUTED, False, "middle"))
    for j, (code, col) in enumerate([("R1", BLUE), ("R2", ORANGE), ("R3", TEAL)]):
        with (ROOT / f"train_{code}.csv").open() as f:
            points = " ".join(
                f"{109 + (int(r['step']) - 1) * 12.5:.1f},{376 - float(r['perf/total_num_tokens']) * 0.000217:.2f}"
                for r in csv.DictReader(f)
            )
        s.append(f'<polyline points="{points}" stroke="{col}" fill="none" stroke-width="3.4"/>')
        h = arms[code]["hotpotqa"]
        y = 146 + j * 96
        s += [
            rule(734, y - 7, 773, y - 7, col, 5),
            label(787, y, code, 22, col, True),
            label(850, y, f"{h['calls']:.2f} searches / item", 20, INK, True),
            label(735, y + 32, f"{h['synthesized']} forced final answers", 19, MUTED),
        ]
    s += [
        "</g>",
        label(
            42,
            451,
            "R1 has no recovery pass. R2 and R3 share inference settings. Search counts include the initial lookup.",
            19,
            MUTED,
        ),
        "</svg>",
    ]
    (dest / "training.svg").write_text("\n".join(s) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
