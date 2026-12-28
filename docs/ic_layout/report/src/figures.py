"""연구보고서의 그림 6.1, 6.2, 6.3, 6.5, 6.6 을 저장된 기록에서 만든다. 학습은 하지 않는다.

그림 6.1: 2단계 노트북(git 커밋 3291be2)의 로그. 500걸음마다 출력된 파속 (소수 넷째 자리).
그림 6.2: 3단계 노트북이 그린 figures/stage3/stage3_c_history.png 에서 지수 매개변수화의 두 칸을 잘라, 축과 글자만 다시 쓴다.
         곡선은 원래 그림의 화소 그대로다. (걸음마다의 파속 기록은 저장소에 없다.) 축은 원래 그림의 눈금 위치로 맞춘다.
그림 6.3: 3단계 결과 CSV 의 지수 매개변수화 10회 (학습 seed 5개 x 두 모델).
그림 6.5: 4단계 결과 CSV 의 독립 배치 실험 600회 (센서 개수 6 x 배치 10 x 학습 seed 5 x 두 모델). 배치마다 seed 5개의 평균을 쓴다.
         오른쪽 칸의 가로축은 (센서 하나의 독립 방향 수 x 센서 수) / 미지수의 수이다. 방향 수 35, 44 는 checks/check_formulas.py 가 계산한다.
그림 6.6: 4단계 결과 CSV 의 포함 배치(nested) 실험 500회와, 36개의 값으로 쓰는 독립 배치 100회. 계열마다 seed 5개의 평균을 쓴다.
노트북이 만든 원래 그림은 docs/ic_layout/figures/ 에 그대로 있다. 여기서는 보고서의 기호와 크기에 맞추어 다시 그리기만 한다.

실행: python3 src/figures.py  (한글 글꼴이 필요하다. 다른 글꼴을 쓰려면 KFONT=글꼴파일.ttf)
"""
import json
import math
import os
import re
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
IC = os.path.dirname(REPORT)
OUT = os.path.join(REPORT, "figures")
A_COLOR, B_COLOR, INK, SUB, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e6ea"

if os.environ.get("KFONT"):
    font_manager.fontManager.addfont(os.environ["KFONT"])
    family = font_manager.FontProperties(fname=os.environ["KFONT"]).get_name()
else:
    have = {f.name for f in font_manager.fontManager.ttflist}
    family = next(n for n in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "AppleGothic", "WenQuanYi Zen Hei") if n in have)
plt.rcParams.update({"font.family": family, "font.size": 9, "axes.unicode_minus": False, "mathtext.fontset": "stix",
                     "axes.edgecolor": "#b8bcc4", "axes.labelcolor": INK, "text.color": INK, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "axes.axisbelow": True, "savefig.dpi": 300})


def stage2_logs():
    raw = subprocess.run(["git", "-C", IC, "show", "3291be2:notebooks/PINNS_inverse_ic_layout.ipynb"], capture_output=True, text=True, check=True).stdout
    text = "\n".join("".join(o.get("text", [])) for c in json.loads(raw)["cells"] if c["cell_type"] == "code"
                     for o in c.get("outputs", []) if o.get("output_type") == "stream")
    logs = {}
    for part in text.split("\n===== ")[1:]:
        m = re.match(r"(S2-\d\d) ", part)
        if m:
            logs[m[1]] = [(int(a), float(b)) for a, b in re.findall(r"Adam\s+(\d+)/\d+ \|.*?\| c ([+-][\d.]+) \|", part)]
    return logs


def fig_c_history():
    logs = stage2_logs()
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.75), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [1, 1.7]})
    for ax, runs, release, last, title in ((axes[0], ("S2-03", "S2-04"), 1000, 3000, "짧은 학습"), (axes[1], ("S2-08", "S2-09"), 2000, 15000, "전체 학습")):
        ax.axhline(0.8, color=INK, lw=1, ls=(0, (4, 3)))
        ax.axvline(release, color="#9aa0aa", lw=1)
        ax.text(release, 1.385, " 고정 해제", color=SUB, va="top", ha="left", fontsize=8)
        for run, color, name, mk in zip(runs, (A_COLOR, B_COLOR), ("Model A", "Model B"), ("o", "s")):
            x, y = zip(*logs[run])
            ax.plot(x, y, color=color, lw=1.6, marker=mk, ms=3.6, label=name, zorder=3)
        ax.set(title=title, xlabel="Adam 걸음 수", xlim=(-0.02 * last, 1.02 * last), ylim=(0.7, 1.4))
        ax.title.set_fontsize(10)
    ya, yb = logs["S2-03"][-1][1], logs["S2-04"][-1][1]
    axes[0].text(3000, 0.945, f"끝 값 A {ya:.4f}\n끝 값 B {yb:.4f}", ha="right", va="top", fontsize=8, linespacing=1.45,
                 bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ya, yb = logs["S2-08"][-1][1], logs["S2-09"][-1][1]
    axes[1].text(15000, 1.0, f"끝 값 A {ya:.4f}\n끝 값 B {yb:.4f}", ha="right", va="top", fontsize=8, linespacing=1.45,
                 bbox={"fc": "white", "ec": "none", "pad": 1.5})
    axes[0].text(60, 0.79, "참값 0.8", fontsize=8, va="top", color=INK)
    axes[0].set_ylabel("추정 중인 파속 $c$")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8.5)
    axes[0].set_xticks([0, 1000, 2000, 3000], ["0", "1,000", "2,000", "3,000"])
    axes[1].set_xticks([0, 2000, 5000, 10000, 15000], ["0", "2,000", "5,000", "10,000", "15,000"])
    fig.savefig(os.path.join(OUT, "fig6_1_c_history.png"))


def fig_c_history_stage3():
    im = plt.imread(os.path.join(IC, "figures", "stage3", "stage3_c_history.png"))[..., :3]
    assert im.shape[:2] == (789, 1790)
    # 칸마다: 테두리 화소 (왼쪽, 오른쪽, 위, 아래), x 눈금 두 개와 y 눈금 두 개의 (화소, 값)
    panels = (((62, 570, 62, 360), (85, 0, 516, 14000), (347, 0.8, 75, 1.3), "Adam 전체"),
              ((62, 570, 437, 736), (95, 8000, 570, 15000), (705, 0.800, 462, 0.835), "7,500걸음부터 확대"))
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.75), layout="constrained")
    for ax, ((l, r, t, b), (x0, u0, x1, u1), (y0, w0, y1, w1), title) in zip(axes, panels):
        X = lambda p: u0 + (p - x0) * (u1 - u0) / (x1 - x0)
        Y = lambda p: w0 + (p - y0) * (w1 - w0) / (y1 - y0)
        ax.imshow(im[t + 1:b, l + 1:r], extent=(X(l + 0.5), X(r - 0.5), Y(b - 0.5), Y(t + 0.5)), aspect="auto", interpolation="lanczos")
        ax.set(title=title, xlabel="Adam 걸음 수")
        ax.title.set_fontsize(10)
        ax.grid(False)
    axes[0].set_xticks([0, 2000, 5000, 10000, 15000], ["0", "2,000", "5,000", "10,000", "15,000"])
    axes[0].set_yticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
    axes[0].set_ylabel("추정 중인 파속 $c$")
    axes[0].text(2200, 1.25, "고정 해제", color=SUB, va="center", fontsize=8)
    axes[1].set_xticks([8000, 10000, 12000, 14000], ["8,000", "10,000", "12,000", "14,000"])
    axes[1].set_yticks([0.80, 0.81, 0.82, 0.83])
    axes[0].legend(handles=[Line2D([], [], color="#ff7f0e", lw=1.4, ls="--", label="Model B (seed 5개)"),
                            Line2D([], [], color="#1f77b4", lw=1.4, label="Model A (seed 5개)"),
                            Line2D([], [], color="black", lw=1, ls="--", label="참값 0.8")],
                   loc="center right", frameon=False, fontsize=8.5)
    fig.savefig(os.path.join(OUT, "fig6_2_c_history_stage3.png"))


def fig_pairs():
    d = pd.read_csv(os.path.join(IC, "results", "stage3_runs_8d941f680f.csv"))
    d = d[d.c_param == "exp"]
    a, b = (d[d.model == m].sort_values("training_seed") for m in "AB")
    tq = stats.t.ppf(0.975, 4) / math.sqrt(5)
    fig, axes = plt.subplots(1, 3, figsize=(6.1, 2.7), layout="constrained")
    for ax, col, title in zip(axes, ("E_c", "relative_L2_error", "initial_displacement_error"),
                              ("파속 오차 $E_{c}$ (%)", "파동장 오차 $E_{u}$", "초기 변위 오차 $E_{u_{0}}$")):
        ya, yb = a[col].to_numpy(), b[col].to_numpy()
        for p, q in zip(ya, yb):
            ax.plot([0, 1], [p, q], color="#b8bcc4", lw=1, zorder=2)
        for x, y, color, mk in ((0, ya, A_COLOR, "o"), (1, yb, B_COLOR, "s")):
            ax.plot([x] * 5, y, ls="none", marker=mk, ms=5.5, color=color, mec="white", mew=0.7, zorder=3)
            side = -0.22 if x == 0 else 1.22
            ax.errorbar(side, y.mean(), yerr=tq * y.std(ddof=1), color=INK, marker="D", ms=4, lw=1.2, capsize=3, zorder=3)
        ax.set(title=title, xlim=(-0.5, 1.5), ylim=(0, 4) if col == "E_c" else (0, 0.4))
        ax.set_yticks([0, 1, 2, 3, 4] if col == "E_c" else [0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xticks([0, 1], ["Model A", "Model B"])
        ax.tick_params(axis="x", colors=INK, length=0)
        ax.title.set_fontsize(10)
        ax.grid(axis="x", visible=False)
    fig.savefig(os.path.join(OUT, "fig6_3_pairs.png"))


def fig_sensor_count():
    d = pd.read_csv(os.path.join(IC, "results", "stage4", "stage4_runs_1daae0a005.csv"))
    d = d[(d.design == "independent") & (d.budget == "full_lr1e-4")]
    assert len(d) == 600
    lay = d.groupby(["model", "sensor_count", "layout_key"]).E_c.mean().reset_index()
    counts = sorted(lay.sensor_count.unique())
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 3.0), sharey=True, layout="constrained")
    where = {("A", 4): (7, 1, "left"), ("B", 4): (0, 6, "center"), ("B", 8): (7, 3, "left"), ("A", 8): (7, 3, "left"), ("B", 12): (-7, -3, "right"),
             ("A", 12): (-6, -8, "right")}
    for model, color, mk, side, per in (("A", A_COLOR, "o", 0.975, 35 / 400), ("B", B_COLOR, "s", 1.025, 44 / 800)):
        g = lay[lay.model == model]
        med = g.groupby("sensor_count").E_c.median()
        axes[0].plot(g.sensor_count * side, g.E_c, ls="none", marker=mk, ms=3.4, color=color, alpha=0.35, mec="none", zorder=2)
        axes[0].plot(counts, med, color=color, lw=1.6, marker=mk, ms=5.5, mec="white", mew=0.7, label=f"Model {model}", zorder=3)
        axes[1].plot([per * n for n in counts], med, color=color, lw=1.6, marker=mk, ms=5.5, mec="white", mew=0.7, zorder=3)
        for (m_, n), (dx, dy, ha) in where.items():
            if m_ == model:
                axes[1].annotate(f"{model} {n}개", (per * n, med[n]), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, ha=ha,
                                 va="bottom" if dy >= 0 else "center")
    axes[0].set(title="센서 수로 본 오차", xlabel="센서 수 (로그 눈금)", xscale="log", yscale="log", ylim=(0.07, 110), xlim=(3.5, 41))
    axes[1].set(title="미지수 하나에 돌아오는 자료로 본 오차", xlabel="자료의 방향 수 ÷ 미지수의 수 (로그 눈금)", xscale="log", xlim=(0.18, 3.6))
    axes[0].set_xticks(counts, [str(n) for n in counts])
    axes[1].set_xticks([0.2, 0.5, 1, 2, 3], ["0.2", "0.5", "1", "2", "3"])
    axes[0].set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    axes[0].set_ylabel("파속 오차 $E_{c}$ (%)")
    axes[0].legend(loc="upper right", frameon=False, fontsize=8.5)
    for ax in axes:
        ax.title.set_fontsize(10)
        ax.minorticks_off()
    fig.savefig(os.path.join(OUT, "fig6_5_sensor_count.png"))


def fig_nested():
    d = pd.read_csv(os.path.join(IC, "results", "stage4", "stage4_runs_1daae0a005.csv"))
    d = d[d.budget == "full_lr1e-4"]
    d = d[(d.design == "nested") | ((d.design == "independent") & (d.sensor_count == 36))]
    assert len(d) == 600
    d = d.assign(series=d.layout_key.str.extract(r"_[SL](\d+)$")[0].astype(int))
    g = d.groupby(["model", "series", "sensor_count"])[["E_c", "relative_L2_error"]].mean()
    counts = sorted(d.sensor_count.unique())
    fig, axes = plt.subplots(2, 2, figsize=(6.1, 4.5), sharex=True, sharey="row", layout="constrained")
    for j, (model, color, mk) in enumerate((("A", A_COLOR, "o"), ("B", B_COLOR, "s"))):
        for i, (col, name) in enumerate((("E_c", "파속 오차 $E_{c}$ (%)"), ("relative_L2_error", "파동장 오차 $E_{u}$"))):
            ax, w = axes[i, j], g.loc[model][col].unstack()
            for _, y in w.iterrows():
                ax.plot(counts, y[counts], color=color, lw=0.9, alpha=0.38, zorder=2)
            ax.plot(counts, w.median()[counts], color=color, lw=2.2, marker=mk, ms=5.5, mec="white", mew=0.7, zorder=3)
            ax.set(xscale="log", yscale="log", xlim=(3.5, 41))
            ax.set_xticks(counts, [str(n) for n in counts])
            ax.set_yticks(*(([0.1, 1, 10], ["0.1", "1", "10"]) if i == 0 else ([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])))
            ax.set_ylim(*((0.03, 90) if i == 0 else (0.09, 2.2)))
            ax.minorticks_off()
            if j == 0:
                ax.set_ylabel(name)
            if i == 0:
                ax.set_title(f"Model {model}", fontsize=10)
            else:
                ax.set_xlabel("센서 수 (로그 눈금)")
    fig.savefig(os.path.join(OUT, "fig6_6_nested.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_c_history()
    fig_c_history_stage3()
    fig_pairs()
    fig_sensor_count()
    fig_nested()
    print("글꼴:", family, "| 만든 그림:", ", ".join(sorted(os.listdir(OUT))))
