"""layout_math_indicators.py 가 만든 CSV 로 그림 2장을 그린다 (계산 없음, 몇 초).
  ../figures/math/stage4_math_se_vs_count.png   : c 의 표준오차 하한 대 센서 개수 (독립 무작위 배치 L0 ~ L9, 능형 두 값)
  ../figures/math/stage4_math_rank_vs_count.png : 관측 행렬 H_A, H_B 의 수치 랭크 대 센서 개수 (미지수 수와 비교)
색: Model A = 파랑 #257de0, Model B = 주황 #f47230 (dataviz 기본 팔레트 1, 2번. 주황은 대비가 낮아 직접 이름표를 단다)
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "results", "math", "stage4_layout_math.csv")
OUT = os.path.join(HERE, "..", "figures", "math")
COL = {"A": "#257de0", "B": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = {"A": "Model A (v0 = 0 known)", "B": "Model B (v0 unknown)"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.8})

rows = [r for r in csv.DictReader(open(CSV, encoding="utf-8")) if r["design"] == "independent"]
counts = sorted({int(r["sensor_count"]) for r in rows})
os.makedirs(OUT, exist_ok=True)


def style(ax):
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks(counts)
    ax.set_xlabel("number of sensors")


# ---------- 그림 1: 표준오차 하한 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, al, title in zip(axes, ("0.0001", "0.01"), ("weak prior: ridge alpha = 1e-4", "stronger prior: ridge alpha = 1e-2")):
    for mi, m in enumerate("AB"):
        med = []
        for n in counts:
            v = np.array([float(r[f"SE_{m}_{al}_pct"]) for r in rows if int(r["sensor_count"]) == n])
            dx = (-0.35 if m == "A" else 0.35)
            ax.scatter(np.full(v.size, n + dx), v, s=26, color=COL[m], edgecolor="white", linewidth=0.8, zorder=3,
                       label=NAME[m] if n == counts[0] else None)
            med.append(np.median(v))
        ax.plot(np.array(counts) + (-0.35 if m == "A" else 0.35), med, color=COL[m], lw=1.6, zorder=2)
        ax.annotate(f"{m}: {med[-1]:.2g}%", (counts[-1] + (0.35 if m == "B" else -0.35), med[-1]),
                    xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.axhline(1.0, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
    ax.annotate("SE = 1 %", (counts[-1] + 6.5, 1.0), xytext=(0, 3), textcoords="offset points", color=INK2,
                fontsize=9, ha="right")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=10, color=INK)
    style(ax)
    ax.set_xlim(counts[0] - 2, counts[-1] + 7)
axes[0].set_ylabel("SE(c) from the information  [% of c]")
axes[0].legend(loc="lower left", frameon=False, fontsize=9)
fig.suptitle("Information about c in the linear mode model (no PINN): 10 random layouts per count, line = median",
             fontsize=11, color=INK)
fig.text(0.5, 0.005, "Initial displacement unknown in both models (400 sine modes). Dots: layouts random{n}_L0-L9 "
         "of stage 4. Noise 1 %. Lower SE = more information.\nThese are values of the linear model under its prior, "
         "not bounds on PINN errors (the PINN has its own, unknown prior).", ha="center", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(os.path.join(OUT, "stage4_math_se_vs_count.png"), dpi=200)
plt.close(fig)

# ---------- 그림 2: 수치 랭크 ----------
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for m, nunk in (("A", 400), ("B", 800)):
    med = [np.median([int(r[f"rank_{m}"]) for r in rows if int(r["sensor_count"]) == n]) for n in counts]
    ax.plot(counts, med, color=COL[m], lw=1.8, marker="o", ms=6, mec="white", mew=1.0, label=NAME[m], zorder=3)
    ax.axhline(nunk, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
    ax.annotate(f"unknown IC coefficients of model {m}: {nunk}", (counts[0] if m == "B" else counts[-1], nunk),
                xytext=(0, 4), textcoords="offset points", color=INK2, fontsize=8.5, ha="left" if m == "B" else "right")
    ax.annotate(f"{m}", (counts[-1], med[-1]), xytext=(8, -4 if m == "A" else 4), textcoords="offset points",
                color=INK, fontsize=9)
ax.set_ylim(0, 900)
ax.set_ylabel("numerical rank of the observation matrix H(c)")
ax.set_title("Each sensor adds only about 30-45 independent directions (time-bandwidth), not 101",
             fontsize=10, color=INK)
style(ax)
ax.legend(loc="lower right", frameon=False, fontsize=9)
fig.text(0.5, 0.01, "Median of 10 random layouts per count (range at most 2). Observations = 101 x sensors "
         "(404 at 4 sensors).\nRank counted with numpy's default tolerance.", ha="center", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(OUT, "stage4_math_rank_vs_count.png"), dpi=200)
plt.close(fig)
print("저장:", os.listdir(OUT))
