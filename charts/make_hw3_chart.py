"""README summary chart for HW3: decode-step latency per variant.

Values are copied verbatim from hw3_compile_cuda_graphs_carmit_shemesh_haas.ipynb
output cells (H100, fixed decode step). Re-run the notebook on GPU before
changing them here.
"""
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

variants = ["eager", "torch.compile (default)", "torch.compile (one graph)",
            "manual CUDA graph"]
us_per_step = [194.0, 220.8, 58.6, 54.4]
notes = ["1.00x", "0.88x — graph breaks", "", "3.56x"]

fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=150)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

y = range(len(variants))[::-1]
bars = ax.barh(list(y), us_per_step, height=0.62, color=SERIES, zorder=3)
for yi, v, note in zip(y, us_per_step, notes):
    label = f"{v:.1f} us" + (f"   ({note})" if note else "")
    ax.text(v + 4, yi, label, va="center", fontsize=9, color=INK2, zorder=4)

ax.set_yticks(list(y), variants, fontsize=10, color=INK)
ax.set_xlim(0, 300)
ax.set_xlabel("decode step latency (us/step, lower is better)", fontsize=9,
              color=MUTED)
ax.tick_params(colors=MUTED, length=0)
ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#c3c2b7")
ax.set_title("H100 decode step: the bottleneck is kernel launches, not math",
             fontsize=12, color=INK, loc="left", pad=12)

fig.tight_layout()
fig.savefig("charts/hw3_step_latency.png", facecolor=SURFACE,
            bbox_inches="tight")
print("wrote charts/hw3_step_latency.png")
