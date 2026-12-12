"""Draw docs/architecture.png (the PrivateRoute pipeline).

Run from the repo root:
    python docs/make_architecture.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "architecture.png"

AGENT = ("#e8f1f8", "#2a6f97")    # fill, edge
LOCAL = ("#e9f3e4", "#4f7f3a")
CLOUD = ("#fbe9e4", "#c8553d")
STORE = ("#f3f0e8", "#8a7a55")
IO = ("#ffffff", "#555555")

fig, ax = plt.subplots(figsize=(18, 10))
ax.set_xlim(0, 18)
ax.set_ylim(0, 10)
ax.axis("off")


def region(x0, y0, x1, y1, label, color):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=color + "14", ec=color, lw=1.6, ls=(0, (6, 4))))
    ax.text(x0 + 0.25, y1 - 0.3, label, fontsize=13, fontweight="bold", color=color, va="top")


def box(x, y, title, sub="", style=AGENT, w=2.05, h=1.0):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=style[0], ec=style[1], lw=1.8))
    ax.text(x, y + (0.16 if sub else 0), title, ha="center", va="center", fontsize=11.5, fontweight="bold",
            color="#1d1d1d")
    if sub:
        ax.text(x, y - 0.22, sub, ha="center", va="center", fontsize=8.6, color="#444", linespacing=1.15)
    return {"x": x, "y": y, "w": w, "h": h}


def side(b, where):
    x, y, w, h = b["x"], b["y"], b["w"], b["h"]
    return {"l": (x - w / 2, y), "r": (x + w / 2, y), "t": (x, y + h / 2), "b": (x, y - h / 2)}[where]


def arrow(p, q, label="", color="#333", ls="-", lw=1.6, label_pos=0.5, dy=0.17, rad=0.0, fs=8.8):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                                    shrinkA=2, shrinkB=2, mutation_scale=14,
                                                    connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = p[0] + (q[0] - p[0]) * label_pos, p[1] + (q[1] - p[1]) * label_pos
        ax.text(mx, my + dy, label, ha="center", va="bottom", fontsize=fs, color=color,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


# ===== regions =====
region(0.3, 0.35, 12.25, 9.55, "On device (private)", "#4f7f3a")
region(12.85, 3.35, 17.7, 7.75, "Cloud APIs (redacted text only)", "#c8553d")

# ===== top row: understanding the question =====
Y1 = 8.1
q = box(1.35, Y1, "Question", "user + chat history", IO, w=1.7)
mem = box(3.6, Y1, "Memory agent", "last 2 turns;\nexpands follow-ups")
plan = box(5.9, Y1, "Planner agent", "lookup / reasoning /\nsummary; raw-PII flag")
ret = box(8.2, Y1, "Retrieval agent", "top-k from Chroma;\n'not found' if weak")
pii = box(10.6, Y1, "PII agent", "Presidio + patterns\n+ known names")
store = box(8.2, 6.0, "Chroma store", "local MiniLM\nembeddings", STORE, w=1.6, h=0.95)

arrow(side(q, "r"), side(mem, "l"))
arrow(side(mem, "r"), side(plan, "l"))
arrow(side(plan, "r"), side(ret, "l"))
arrow(side(ret, "r"), side(pii, "l"))
ax.annotate("", xy=side(store, "t"), xytext=side(ret, "b"),
            arrowprops=dict(arrowstyle="<|-|>", color=STORE[1], lw=1.5, mutation_scale=12))

# ===== routing =====
router = box(10.6, 5.6, "Router", "4 rules, in order")
arrow(side(pii, "b"), side(router, "t"), "redacted docs, question, history", dy=-0.05, fs=8.3)

llama = box(10.6, 3.15, "Llama 3.2 3B", "Ollama, local, free", LOCAL)
gpt = box(15.3, 6.35, "GPT-4o", "multi-step reasoning", CLOUD, w=2.1)
gem = box(15.3, 4.55, "Gemini", "long-context summaries", CLOUD, w=2.1)

arrow(side(router, "b"), side(llama, "t"), "rule 1: raw personal value\nrule 4: simple lookup",
      label_pos=0.5, dy=-0.33, fs=8.3)
arrow((11.65, 5.75), side(gpt, "l"), "rule 3: reasoning", color=CLOUD[1], label_pos=0.3, dy=0.12)
arrow((11.65, 5.45), side(gem, "l"), "rule 2: summary\nor >4k tokens", color=CLOUD[1], label_pos=0.3, dy=-0.78)
arrow((14.25, 4.15), side(llama, "r"), "cloud error:\nanswer locally", color="#777", ls=(0, (4, 3)),
      label_pos=0.42, dy=0.12, fs=8.3)

# ===== answer =====
resp = box(10.6, 1.25, "Response agent", "restore values, cite\nsources, flag injection", w=2.25)
ans = box(6.4, 1.25, "Answer", "with sources", IO, w=1.7)
arrow(side(llama, "b"), side(resp, "t"))
arrow((15.3, 4.05), (11.75, 1.45), "", color=CLOUD[1],
      rad=-0.15)
arrow(side(resp, "l"), side(ans, "r"))

# private lookup table: PII agent -> Response agent, never leaves the device
pts = [(9.6, 7.75), (9.25, 7.4), (9.25, 1.55), (9.47, 1.4)]
for (x0, y0), (x1, y1) in zip(pts, pts[1:-1]):
    ax.plot([x0, x1], [y0, y1], color="#4f7f3a", lw=1.6, ls=(0, (2, 2.5)))
arrow(pts[-2], pts[-1], color="#4f7f3a", ls=(0, (2, 2.5)))
ax.text(14.55, 2.35, "cloud answer\n(with placeholders)", fontsize=8.8, color=CLOUD[1], va="center")
ax.text(9.05, 2.75, "placeholder map\n<PERSON_1> → real value\nnever leaves the device",
        ha="right", va="center", fontsize=8.6, color="#4f7f3a", fontweight="bold", linespacing=1.3)

# ===== legend / footnote =====
legend = [(AGENT, "agent"), (LOCAL, "local model"), (CLOUD, "cloud model"), (STORE, "local data store")]
lx = 0.75
for style, label in legend:
    ax.add_patch(FancyBboxPatch((lx, 3.15), 0.35, 0.25, boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc=style[0], ec=style[1], lw=1.4))
    ax.text(lx + 0.45, 3.27, label, va="center", fontsize=9.5)
    lx += 1.9 if label != "local data store" else 0
ax.text(0.75, 4.95, "Any step can end the run early (empty question, nothing relevant found, or an error).\n"
                   "Off-topic questions are answered without calling any model.",
        fontsize=9, color="#555", va="top", linespacing=1.4)
ax.text(0.75, 4.1, "Baselines for evaluation: always-cloud (GPT-4o, no redaction) and always-local (Llama).",
        fontsize=9, color="#555", va="top")

ax.text(9.0, 9.82, "PrivateRoute: privacy-aware multi-agent routing", ha="center", fontsize=17,
        fontweight="bold", color="#1d1d1d")

fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
print(f"Saved {OUT}")
