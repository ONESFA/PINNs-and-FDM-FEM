# 4단계 본 실험(독립 무작위 배치, S2) 묶음 검토. 보고서(4단계_본실험_묶음검토.md)에 쓴 수치를 저장소의 파일에서 다시 계산한다.
# 실행 (CPU, 몇 초. 학습은 하지 않는다. numpy 만 쓴다)
#   python stage4_main_review.py [로컬 결과 폴더]           > stage4_main_review_out.txt          (ind_s0)
#   python stage4_main_review.py [로컬 결과 폴더] --seed K  > stage4_main_review_ind_sK_out.txt   (ind_sK, [8] 에서 seed 0 ~ K 를 비교)
#   지금 K 는 1 ~ 4 이다. 새 묶음은 아래 INFO 에 항목을 더한다. 학습 seed 가 K 이하인 행만 읽으므로, 뒤의 묶음이 결과 CSV 에 더해져도 앞 묶음의 출력은 그대로다.
#   로컬 결과 폴더(기본 C:\PINNS\pinn_ic_layout)가 있으면 [0] 에서 저장소 파일이 원본과 같은지, [2] 에서 학습 기록 전체(npz)도 본다.
#   폴더가 없으면 그 부분만 건너뛴다.
# c 경로 CSV 만들기: python stage4_main_review.py [로컬 결과 폴더] [--seed K] --export-c-log
#   학습 기록(npz)에서 ind_sK 의 c (Adam 1걸음과 500걸음마다)를 꺼내 ../results/stage4/stage4_ind_sK_c_log500_1daae0a005.csv 로 쓴다.
#   노트북 Cell 14 가 conv_s0 에 대해 쓰는 파일과 같은 모양이고, training_seed 열만 더했다 (Cell 14 는 본 실험의 것을 쓰지 않는다).
# 그림 만들기: python stage4_main_review.py [--seed K] --fig  (matplotlib 필요)
#   ../figures/stage4/stage4_ind_sK_Ec_vs_count.png, K 가 1 이면 stage4_ind_s0_s1_c_error.png (seed 0 과 1 의 c 오차) 도,
#   K 가 2 이상이면 stage4_ind_s0_sK_c_by_layout.png (배치마다 seed 0 ~ K 의 c 오차) 도
# 입력 (저장소, 모두 로컬 PC 의 RTX 2080 실행)
#   ../results/stage4/stage4_runs_1daae0a005.csv : Cell 14 가 저장한 4단계 결과. 묶음이 끝날 때마다 행이 늘어난다
#   ../results/stage4/stage4_ind_sK_c_log500_1daae0a005.csv : 위에서 만든 c 경로
#   ../results/stage4/stage4_conv_s0_c_log500_1daae0a005.csv : conv_s0 (30,000회) 의 c 경로 (ind_s0 에서만)
#   ../results/stage4/stage4_first_c_log500_1daae0a005_rtx2080.csv : 첫 묶음 (seed 0, L0) 의 c 경로 ([8] 에서만)
#   ../results/stage3_runs_8d941f680f.csv : 3단계 결과 30회 (ind_s0 의 [3] 에서 c 가 0.8 의 어느 쪽인지 견준다)
#   ../results/stage4/local_logs/ : 프로세스마다의 로그와 --analysis-only 의 로그 (Cell 4 의 묶음, Cell 13 의 예산 민감 표시와 비교)
# 기술 통계만 낸다. 사전 등록한 예측 P1 ~ P6 (4단계_배치수학지표.md 8장)은 seed 5개와 nested 가 끝난 뒤에 확인하므로 여기서 판정하지 않는다.
# CSV 는 csv 모듈과 float() 로 읽는다 (README "CSV를 읽는 방식"). timestamp 는 이 PC 의 시각이고 실행이 끝난 때다.
import csv, datetime, math, os, re, sys
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S4 = os.path.join(HERE, "..", "results", "stage4")
ARGV, SEED = sys.argv[1:], 0
if "--seed" in ARGV:
    i = ARGV.index("--seed")
    SEED = int(ARGV[i + 1])
    del ARGV[i:i + 2]
ARGS = [a for a in ARGV if not a.startswith("--")]
LOCAL = ARGS[0] if ARGS else r"C:\PINNS\pinn_ic_layout"
HAVE_LOCAL = os.path.isdir(LOCAL)
HASH = "1daae0a005"
C_TRUE = 0.8
FLAG_TOL = 0.0029                       # 노트북 Cell 1 의 BUDGET_SENS_TOL (실행 전에 정함)
COUNTS = [4, 8, 12, 16, 24, 36]
LAYOUTS = [f"L{j}" for j in range(10)]
NEW = LAYOUTS[1:] if SEED == 0 else LAYOUTS     # 이 묶음에서 돈 배치. seed 0 의 L0 은 첫 묶음에서 돌았다
MODELS = ("A", "B")
S2, L30 = "full_lr1e-4", "long30k"
K10, K15 = 10000, 15000
STEPS = [1] + list(range(500, K15 + 1, 500))
CLOG = f"stage4_ind_s{SEED}_c_log500_{HASH}.csv"
ONE_PROC = {"A": 9.64, "B": 8.40}       # 프로세스 1개일 때의 S2 1회 [분] (4단계_conv_s0.md 표 1.2, 첫 묶음 12회)
T = datetime.datetime
# 묶음마다 다른 것: 프로세스 로그의 시작 시각 (멈췄다가 다시 시작할 때마다 하나. 두 프로세스가 다르면 (1/2 의 것, 2/2 의 것)),
# 그 차례를 나누는 때, 분석 로그, GPU 기록
INFO = {
    0: dict(stamps=["20261222_204059", "20261223_052207"], cuts=[T(2026, 12, 23)],
            analysis="run_20261223_151748.log", gpu=["gpu_ind_s0.csv", "gpu_ind_s0_resume.csv"]),
    1: dict(stamps=["20261223_153408", "20261223_164135", "20261224_033005"], cuts=[T(2026, 12, 23, 16, 20), T(2026, 12, 24, 3)],
            analysis="run_20261224_063338.log", gpu=["gpu_ind_s1.csv"]),
    2: dict(stamps=["20261224_135748", "20261224_212216", "20261225_030014"], cuts=[T(2026, 12, 24, 21), T(2026, 12, 25, 2)],
            analysis="run_20261225_050513.log", gpu=["gpu_ind_s2.csv"]),
    3: dict(stamps=[("20261225_050243", "20261225_050331"), ("20261225_140024", "20261225_140034")], cuts=[T(2026, 12, 25, 13)],
            analysis="run_20261225_190400.log", gpu=["gpu_ind_s3.csv"]),
    4: dict(stamps=[("20261225_185948", "20261225_185814")], cuts=[],
            analysis="run_20261226_072627.log", gpu=["gpu_ind_s4.csv"]),
}[SEED]
ANALYSIS_LOG = INFO["analysis"]


def worker_log(stamp, k):
    return f"run_{stamp if isinstance(stamp, str) else stamp[k - 1]}_w{k}of2.log"


WORKER_LOGS = [worker_log(s, k) for s in INFO["stamps"] for k in (1, 2)]


def load_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(x):
    return float(x) if x not in ("", None) else math.nan


def layout(r):
    return r["layout_key"].split("_")[1]


def ec(c):
    return abs(abs(c) - C_TRUE) / C_TRUE * 100


def npz(r):
    return np.load(os.path.join(LOCAL, "histories", f"{r['experiment_id']}__{HASH}.npz"))


def span(v, d=2):
    return f"{min(v):.{d}f} ~ {max(v):.{d}f}"


def worker_runs(name):
    """프로세스 로그에 있는 실행마다 [실행 id, {Adam 걸음: 그 줄의 손실과 c}, 끝까지 돌았는지]."""
    out = []
    with open(os.path.join(S4, "local_logs", name), encoding="utf-8") as fh:
        for line in fh:
            h = re.match(r"===== S4-\w+\s*\| (\S+) =====", line)
            a = re.match(r"\s+Adam\s+(\d+)/\d+ \| (.*?\| c [+-]\S+) \|", line)
            if h:
                out.append([h.group(1), {}, False])
            elif a:
                out[-1][1][int(a.group(1))] = a.group(2)
            elif line.startswith("  -> c_raw"):
                out[-1][2] = True
    return out


RUNS = [r for r in load_csv(os.path.join(S4, f"stage4_runs_{HASH}.csv")) if r["design"] != "nested" and int(r["training_seed"]) <= SEED]
ALL = {(int(r["training_seed"]), int(r["sensor_count"]), layout(r), r["model"]): r for r in RUNS
       if r["design"] == "independent" and r["budget"] == S2}
MAIN = {k[1:]: r for k, r in ALL.items() if k[0] == SEED}
BLOCK = {k: r for k, r in MAIN.items() if k[1] in NEW}
R30 = {(int(r["sensor_count"]), layout(r), r["model"]): r for r in RUNS if r["budget"] == L30}


def val(s, n, m, col):
    """seed s, 개수 n, 모델 m 의 한 열 (배치 L0 ~ L9 순서)."""
    return np.array([f(ALL[(s, n, l, m)][col]) for l in LAYOUTS])


if "--export-c-log" in ARGV:
    out = os.path.join(S4, CLOG)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sensor_count", "layout_key", "model", "training_seed", "budget", "adam_steps"] + [f"c{s}" for s in STEPS])
        for n in COUNTS:
            for l in NEW:
                for m in MODELS:
                    r = BLOCK[(n, l, m)]
                    h = npz(r)
                    w.writerow([n, r["layout_key"], m, r["training_seed"], r["budget"], int(h["adam_steps"])]
                               + [repr(float(h["c"][s - 1])) for s in STEPS])
    print(f"{len(BLOCK)}줄을 썼습니다: {os.path.normpath(out)}")
    sys.exit(0)

if "--fig" in ARGV:                     # 색은 layout_math_figures.py 와 같다 (Model A 파랑, Model B 주황)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL, INK, INK2, GRID = {"A": "#257de0", "B": "#f47230"}, "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.8})
    moving = lambda r: abs(f(r["c_change_last_third"])) > FLAG_TOL
    dot = lambda **k: plt.Line2D([], [], ls="", marker="o", ms=6, **k)
    fig = plt.figure(figsize=(11, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1, 2], hspace=0.36, wspace=0.17)
    top, left, right = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    jit = np.linspace(-0.14, 0.14, len(LAYOUTS))                          # 묶음 안에서 왼쪽부터 L0 ~ L9
    for m, dx in (("A", -0.2), ("B", 0.2)):
        med = []
        for i, n in enumerate(COUNTS):
            for j, l in enumerate(LAYOUTS):
                r = MAIN[(n, l, m)]
                top.scatter(i + dx + jit[j], f(r["E_c"]), s=34, zorder=3, linewidth=1.3 if moving(r) else 0.8,
                            facecolor="white" if moving(r) else COL[m], edgecolor=COL[m] if moving(r) else "white")
            med.append(np.median([f(MAIN[(n, l, m)]["E_c"]) for l in LAYOUTS]))
            top.plot([i + dx - 0.17, i + dx + 0.17], [med[-1]] * 2, color=INK, lw=2, zorder=4, solid_capstyle="butt")
        top.plot(np.arange(len(COUNTS)) + dx, med, color=COL[m], lw=1.2, alpha=0.7, zorder=2)
        top.annotate(f"Model {m}: {med[-1]:.2f}%", (len(COUNTS) - 1 + 0.2, med[-1]), xytext=(20, 0), textcoords="offset points",
                     va="center", color=INK, fontsize=9)
    top.set_yscale("log")
    top.set_ylim(0.008 if min(f(r["E_c"]) for r in MAIN.values()) > 0.01 else 0.005, 110)
    top.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    top.minorticks_off()
    top.set_xlim(-0.5, len(COUNTS) + 0.05)
    top.set_ylabel("error of c, E_c [%]  (log scale)")
    top.set_title("(a) Error of c by number of sensors", fontsize=10.5, loc="left", color=INK)
    top.legend(handles=[dot(mfc=COL["A"], mec="white", label="Model A (v0 = 0 known)"), dot(mfc=COL["B"], mec="white", label="Model B (v0 unknown)"),
                        dot(mfc="white", mec=INK2, mew=1.3, label="open: c still moving (last third of Adam > 0.0029)"),
                        plt.Line2D([], [], color=INK, lw=2, label="median of 10 layouts")], loc="upper right", frameon=False, fontsize=9)
    LOW = -9.0                                                            # (c) 의 아래 끝. 이보다 작은 값은 삼각형으로 끝에 놓고 글로 적는다
    for ax, ns, title in ((left, COUNTS[:2], "(b) A - B, 4 and 8 sensors"), (right, COUNTS[2:], "(c) A - B, 12 to 36 sensors (different y scale)")):
        for i, n in enumerate(ns):
            d = np.array([f(MAIN[(n, l, "A")]["E_c"]) - f(MAIN[(n, l, "B")]["E_c"]) for l in LAYOUTS])
            off = (d < LOW) & (ax is right)
            ax.scatter((i + 1.6 * jit)[~off], d[~off], s=34, color=INK2, edgecolor="white", linewidth=0.8, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color=INK, lw=2, zorder=4, solid_capstyle="butt")
            ax.annotate(f"{np.median(d):+.2f}", (i + 0.28, np.median(d)), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
            if off.any():
                ax.set_ylim(LOW, 2.6)
                ax.scatter((i + 1.6 * jit)[off], [LOW + 0.35] * off.sum(), s=40, marker="v", color=INK2, zorder=3)
                ax.annotate(f"{n} sensors, below the axis: " + ", ".join(f"{l} {x:+.1f} (B {f(MAIN[(n, l, 'B')]['E_c']):.1f}%)"
                                                                         for l, x, o in zip(LAYOUTS, d, off) if o),
                            (i + 1.6 * jit[off].max(), LOW + 0.35), xytext=(10, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        ax.set_xlim(-0.5, len(ns) - 0.35)
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
    left.set_ylabel("E_c(A) - E_c(B) [%p]")
    if SEED == 0:
        right.annotate("12 sensors, L9: B is 9.5% and still moving", (0 + 1.6 * jit[9], -7.89), xytext=(10, 0), textcoords="offset points",
                       va="center", fontsize=9, color=INK2)
    for ax, ns in ((top, COUNTS), (left, COUNTS[:2]), (right, COUNTS[2:])):
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    top.set_xlabel("number of sensors (equal spacing, not to scale)")
    left.set_xlabel("number of sensors")
    right.set_xlabel("number of sensors  (below 0: Model A has the smaller error)")
    fig.suptitle(f"Stage 4, training seed {SEED} only: 10 random layouts per count (descriptive, not a test)", fontsize=11.5, y=0.965, color=INK)
    fig.text(0.5, 0.025, "S2 budget (Adam 15,000 steps), noise 1 %, one noise field. In each group the dots are layouts L0 to L9 from left to right.",
             ha="center", fontsize=8.5, color=INK2)
    out = os.path.join(HERE, "..", "figures", "stage4", f"stage4_ind_s{SEED}_Ec_vs_count.png")
    fig.savefig(out, dpi=150)
    print("저장:", os.path.normpath(out))

    if SEED >= 2:                       # 개수마다 한 칸: 배치마다 seed 0 ~ K 의 c 오차. 축 밖의 점은 글로 적는다
        err = lambda s, n, l, m: (f(ALL[(s, n, l, m)]["c_raw"]) - C_TRUE) / C_TRUE * 100
        SHAPE = "osD^v"                 # seed 마다의 점 모양
        TOP12 = {2: 3.6, 3: 4.8}.get(SEED, 6.0)         # 12개 칸의 위 끝 [%]. 12개 B 의 L7, L9 가 그 위에 있다. 글이 점과 겹치지 않을 만큼 둔다
        ARROW = SEED >= 4               # 축 밖의 점: seed 2, 3 의 그림은 삼각형, seed 4 부터는 seed 3 의 점 모양과 헷갈리지 않게 화살표
        fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.4))
        fig.subplots_adjust(left=0.055, right=0.99, bottom=0.135 if SEED == 2 else 0.15, top=0.88, wspace=0.17, hspace=0.3)
        for ax, n in zip(axes.flat, COUNTS):
            notes = []
            for m, dx in (("A", -0.17), ("B", 0.17)):
                for j, l in enumerate(LAYOUTS):
                    y = [err(s, n, l, m) for s in range(SEED + 1)]
                    top_ = TOP12 if n == 12 else math.inf
                    if min(y) < top_:
                        ax.plot([j + dx] * 2, [min(y), min(max(y), top_)], color=COL[m], lw=1.6, alpha=0.45, zorder=2, solid_capstyle="round")
                    for s, v in enumerate(y):
                        if v <= top_:
                            o = moving(ALL[(s, n, l, m)])
                            ax.scatter(j + dx, v, s=30, marker=SHAPE[s], zorder=3, linewidth=1.2 if o else 0.7,
                                       facecolor="white" if o else COL[m], edgecolor=COL[m] if o else "white")
                    if max(y) > top_:
                        ax.scatter(j + dx, TOP12 - (0.25 if ARROW else 0.12), s=130 if ARROW else 42, marker=r"$\uparrow$" if ARROW else "^", color=COL[m], zorder=4)
                        notes.append(f"{l}, {m}: " + ", ".join(f"{v:+.1f}" for v in y))
            if notes:
                ax.set_ylim(top=TOP12)
                ax.annotate(("Arrows" if ARROW else "Triangles") + ": values above the axis\n(seeds " + ", ".join(str(s) for s in range(SEED + 1)) + ")\n" + "\n".join(notes), (0, 1),
                            xycoords="axes fraction", xytext=(8, -4), textcoords="offset points", ha="left", va="top", fontsize=8.5 if ARROW else 9, color=INK2,
                            bbox=dict(fc="white", ec="none", pad=1.5) if ARROW else None)
            ax.axhline(0, color=INK2, lw=0.8, zorder=1)
            ax.set_xticks(range(len(LAYOUTS)), LAYOUTS)
            ax.set_xlim(-0.6, len(LAYOUTS) - 0.4)
            ax.grid(True, axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{n} sensors", fontsize=10.5, loc="left", color=INK)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("error of c, (c - 0.8) / 0.8 [%]")
        key = lambda s: plt.Line2D([], [], ls="", marker=SHAPE[s], ms=6, mfc=INK2, mec="white", label=f"training seed {s}")
        fig.legend(handles=[dot(mfc=COL["A"], mec="white", label="Model A (v0 = 0 known)"), dot(mfc=COL["B"], mec="white", label="Model B (v0 unknown)")]
                   + [key(s) for s in range(SEED + 1)] + [dot(mfc="white", mec=INK2, mew=1.2, label="open: c still moving (last third of Adam > 0.0029)")],
                   loc="lower center", bbox_to_anchor=(0.52, 0.045), ncol=6 if SEED == 2 else 4, frameon=False, fontsize=9, columnspacing=1.5, handletextpad=0.4)
        fig.suptitle(f"Stage 4: signed error of c for each layout with training seeds 0 to {SEED} (descriptive; the y scales differ)", fontsize=11.5, y=0.95, color=INK)
        fig.text(0.52, 0.022, "A line joins the seeds of one layout and one model. The same layout number at different counts is a different layout. S2 budget, noise 1 %, one noise field.",
                 ha="center", fontsize=8.5, color=INK2)
        out = os.path.join(HERE, "..", "figures", "stage4", f"stage4_ind_s0_s{SEED}_c_by_layout.png")
        fig.savefig(out, dpi=150)
        print("저장:", os.path.normpath(out))

    if SEED == 1:                       # 같은 배치의 seed 0 과 seed 1. 축 밖의 점은 삼각형으로 끝에 놓고 글로 적는다
        err = lambda s, n, l, m: (f(ALL[(s, n, l, m)]["c_raw"]) - C_TRUE) / C_TRUE * 100
        fig, axes = plt.subplots(1, 2, figsize=(11, 6.1))
        fig.subplots_adjust(left=0.07, right=0.985, bottom=0.19, top=0.86, wspace=0.17)
        for ax, ns, lim, title in ((axes[0], COUNTS[:2], (-10, 60), "(a) 4 and 8 sensors"), (axes[1], COUNTS[2:], (-6, 4), "(b) 12 to 36 sensors (different scale)")):
            ax.plot(lim, lim, color=INK2, lw=1, zorder=1)
            ax.axhline(0, color=GRID, lw=1.6, zorder=0)
            ax.axvline(0, color=GRID, lw=1.6, zorder=0)
            notes = []
            for n in ns:
                for l in LAYOUTS:
                    for m in MODELS:
                        x, y = err(0, n, l, m), err(SEED, n, l, m)
                        o = moving(ALL[(0, n, l, m)]) or moving(ALL[(SEED, n, l, m)])
                        out_ = max(x, y) > lim[1]
                        ax.scatter(min(x, lim[1] - 0.15), min(y, lim[1] - 0.15), s=40 if out_ else 34, marker="^" if out_ else "o", zorder=3,
                                   linewidth=1.3 if o else 0.8, facecolor="white" if o else COL[m], edgecolor=COL[m] if o else "white")
                        if out_:
                            notes.append((x, f"{n} sensors {l}, {m}\nx {x:+.1f}, y {y:+.1f}"))
            for x, s in notes:
                ax.annotate(s, (min(x, lim[1] - 0.15), lim[1]), xytext=(-24 if x > lim[1] else -9, -1), textcoords="offset points",
                            ha="right", va="top", fontsize=8.5, color=INK2)
            ax.set_xlim(*lim)
            ax.set_ylim(*lim)
            ax.set_aspect("equal")
            ax.set_title(title, fontsize=10.5, loc="left", color=INK)
            ax.set_xlabel("error of c with training seed 0 [%]")
            ax.set_ylabel(f"error of c with training seed {SEED} [%]")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        fig.legend(handles=[dot(mfc=COL["A"], mec="white", label="Model A (v0 = 0 known)"), dot(mfc=COL["B"], mec="white", label="Model B (v0 unknown)"),
                            dot(mfc="white", mec=INK2, mew=1.3, label="open: c still moving in at least one of the two runs"),
                            plt.Line2D([], [], color=INK2, lw=1, label="same error with both seeds")],
                   loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=4, frameon=False, fontsize=9)
        fig.suptitle(f"Signed error of c, (c - 0.8) / 0.8, for the same layout with training seeds 0 and {SEED} (descriptive)", fontsize=11.5, y=0.955, color=INK)
        fig.text(0.5, 0.022, "One dot is one layout, one count and one model. S2 budget, noise 1 %, one noise field. Triangles lie outside the axes; their values are written next to them.",
                 ha="center", fontsize=8.5, color=INK2)
        out = os.path.join(HERE, "..", "figures", "stage4", f"stage4_ind_s0_s{SEED}_c_error.png")
        fig.savefig(out, dpi=150)
        print("저장:", os.path.normpath(out))
    sys.exit(0)

print("=" * 100)
print("[0] 저장소 파일과 로컬 원본")
if HAVE_LOCAL:
    for name, conv in [(f"stage4_runs_{HASH}.csv", False), (f"stage4_conv_s0_table_{HASH}.csv", False),
                       (f"stage4_summary_{HASH}.json", True)] + [(f"local_logs/{x}", False) for x in WORKER_LOGS + [ANALYSIS_LOG]]:
        a = open(os.path.join(LOCAL, name), "rb").read()
        b = open(os.path.join(S4, name), "rb").read()
        if conv:
            print(f"  {name}: 원본(cp949)을 풀어 쓴 글자와 저장소(UTF-8)의 글자가 같음 {a.decode('cp949') == b.decode('utf-8')}")
        else:
            print(f"  {name}: 바이트까지 같음 {a == b}")
else:
    print(f"  로컬 결과 폴더 {LOCAL} 가 없어 건너뜀")

print("=" * 100)
print("[1] 실행 사실")
g = list(BLOCK.values())
want = {(n, l, m) for n in COUNTS for l in NEW for m in MODELS}
print(f"  stage4_runs 행 {len(RUNS)} | 실행 id 서로 다름 {len({r['experiment_id'] for r in RUNS})}")
print(f"  ind_s{SEED} 의 행 {len(g)} | 빠진 실행 {sorted(want - set(BLOCK)) or '없음'} | 계획에 없는 실행 {sorted(set(BLOCK) - want) or '없음'}")
print("  설정 해시", dict(Counter(r["config_hash"] for r in g)), "| 학습 seed", dict(Counter(r["training_seed"] for r in g)),
      "| 데이터 seed", dict(Counter(r["data_seed"] for r in g)), "| 잡음", dict(Counter(r["noise"] for r in g)))
print("  학습 길이", dict(Counter((r["budget"], r["adam_steps"], r["lr_end"], r["c_warmup"], r["n_f"]) for r in g)))
print("  환경", dict(Counter((r["device"], r["gpu_name"], r["torch_version"]) for r in g)))
print("  상태", dict(Counter(r["convergence_status"] for r in g)), "| 오류 문장이 있는 행", sum(bool(r["error_message"].strip()) for r in g))
print(f"  c_raw > 0: {sum(f(r['c_raw']) > 0 for r in g)}/{len(g)} | 부호가 바뀐 횟수 {dict(Counter(r['sign_flips'] for r in g))}"
      f" | c_raw == c_adam_end {sum(f(r['c_raw']) == f(r['c_adam_end']) for r in g)}/{len(g)}"
      f" | E_c 식과 같음 {sum(abs(ec(f(r['c_raw'])) - f(r['E_c'])) <= 1e-12 for r in g)}/{len(g)}")
pairs = [(BLOCK[(n, l, "A")], BLOCK[(n, l, "B")]) for n in COUNTS for l in NEW]
print("  A/B 짝: 배치 해시, 학습 seed, 데이터 seed, 잡음이 모두 같은 짝",
      sum(all(a[c] == b[c] for c in ("layout_hash", "training_seed", "data_seed", "noise")) for a, b in pairs), "/", len(pairs))
print("  표시(flags):", dict(Counter(r["flags"] or "없음" for r in g)))
if SEED >= 1:
    k0 = [(n, l, m) for n in COUNTS for l in LAYOUTS for m in MODELS]
    print(f"  seed 0 과 배치 해시, 데이터 seed, 잡음이 같은 실행 "
          f"{sum(all(ALL[(0, *k)][c] == ALL[(SEED, *k)][c] for c in ('layout_hash', 'data_seed', 'noise')) for k in k0)}/{len(k0)}")

print("=" * 100)
clog = {(int(r["sensor_count"]), r["layout_key"].split("_")[1], r["model"]): r for r in load_csv(os.path.join(S4, CLOG))}
if SEED == 0:
    print("[2] 같은 계산인지: 프로세스 2개로 돌린 S2 (센서 4, 8개 L1 ~ L9) 와 프로세스 1개로 돌린 30,000회 실행(conv_s0)의 앞 15,000걸음")
else:
    print("[2] 같은 계산인지: 도중에 멈춘 실행과, 그 실행을 처음부터 다시 돌린 것 (로그에 500걸음마다 찍힌 손실과 c, 글자 그대로)")
print(f"  c 경로 CSV {len(clog)}줄 | c15000 == stage4_runs 의 c_raw {sum(f(clog[k][f'c{K15}']) == f(BLOCK[k]['c_raw']) for k in BLOCK)}/{len(BLOCK)}")
if SEED == 0:
    conv = {(int(r["sensor_count"]), r["layout_key"].split("_")[1], r["model"]): r
            for r in load_csv(os.path.join(S4, f"stage4_conv_s0_c_log500_{HASH}.csv"))}
    print(f"  500걸음 기록점 {len(STEPS)}개가 conv_s0 와 모두 같은 실행 (CSV 글자 그대로) "
          f"{sum(all(clog[k][f'c{s}'] == conv[k][f'c{s}'] for s in STEPS) for k in conv)}/{len(conv)}")
else:
    if len(INFO["stamps"]) == 1:
        print("  이 묶음은 도중에 멈춘 적이 없어 다시 돌린 실행이 없음")
    for k in (1, 2):
        for a, b in zip(INFO["stamps"], INFO["stamps"][1:]):
            name, old, done = worker_runs(worker_log(a, k))[-1]
            again = {x[0]: x for x in worker_runs(worker_log(b, k))}
            if done or name not in again:
                print(f"  프로세스 {k}, {worker_log(a, k)[4:19]}: 도중에 멈춘 실행이 없음")
                continue
            new = again[name][1]
            print(f"  프로세스 {k}, {name}: {max(old)}걸음까지 찍히고 멈춤. 다시 돌린 실행과 같은 점 {sum(new.get(s) == v for s, v in old.items())}/{len(old)}")
if HAVE_LOCAL:
    own = 0
    if SEED == 0:
        names, ok = ("c", "total", "pde", "data", "u0", "v0"), Counter()
        for k in conv:
            a, b = npz(BLOCK[k]), npz(R30[k])
            for x in names:
                ok[x] += np.array_equal(a[x][:K15], b[x][:K15], equal_nan=True)
        print(f"  학습 기록 전체(npz)의 앞 {K15}걸음이 비트 단위로 같은 실행:", ", ".join(f"{x} {ok[x]}/{len(conv)}" for x in names))
    for k in BLOCK:
        h = npz(BLOCK[k])
        own += all(repr(float(h["c"][s - 1])) == clog[k][f"c{s}"] for s in STEPS)
    print(f"  c 경로 CSV 가 학습 기록(npz)과 같은 실행 {own}/{len(BLOCK)}")

print("=" * 100)
print(f"[3] E_c [%] (개수 x 모델마다 배치 10개" + (f": L0 은 첫 묶음, L1 ~ L9 은 ind_s{SEED}" if SEED == 0 else f", 모두 ind_s{SEED}") + f". 학습 seed {SEED} 하나)")
print("  배치   " + "  ".join(f"{str(n) + m:>7s}" for n in COUNTS for m in MODELS))
for l in LAYOUTS:
    print(f"  {l:4s}   " + "  ".join(f"{f(MAIN[(n, l, m)]['E_c']):7.3f}" for n in COUNTS for m in MODELS))
print("  개수 모델 | 중앙값   사분위 (Q1 ~ Q3)     IQR  |  평균   표준편차 | 최소 ~ 최대       | c < 0.8 | Adam 마지막 3분의 1 에 c 가 커진 실행")
E, C, D3 = {}, {}, {}
for n in COUNTS:
    for m in MODELS:
        e = E[(n, m)] = val(SEED, n, m, "E_c")
        c = C[(n, m)] = val(SEED, n, m, "c_raw")
        d = D3[(n, m)] = val(SEED, n, m, "c_change_last_third")
        q1, q3 = np.percentile(e, [25, 75])
        print(f"  {n:4d}  {m}   | {np.median(e):6.2f}   {q1:6.2f} ~ {q3:6.2f}   {q3 - q1:6.2f} | {e.mean():6.2f}   {e.std(ddof=1):6.2f}  | "
              f"{e.min():6.3f} ~ {e.max():6.2f} |  {int((c < C_TRUE).sum()):2d}/10  | {int((d > 0).sum()):2d}/10")
hi = [(n, m) for n in COUNTS if n >= 12 for m in MODELS]
print(f"  12개 이상 80칸: c < 0.8 {sum(int((C[k] < C_TRUE).sum()) for k in hi)}/80 | c 가 0.8 위인 실행",
      [(f"{n}개 {l} {m}", round(f(MAIN[(n, l, m)]["c_raw"]), 4)) for n in COUNTS if n >= 12 for l in LAYOUTS for m in MODELS
       if f(MAIN[(n, l, m)]["c_raw"]) >= C_TRUE])
print("  12개 이상 부호 있는 오차 (c - 0.8)/0.8 [%] 중앙값:", ", ".join(f"{n}{m} {np.median((C[(n, m)] - C_TRUE) / C_TRUE * 100):+.2f}" for n, m in hi))
if SEED == 0:
    k30 = [(n, "L0", m) for n in COUNTS if n >= 12 for m in MODELS]
    print(f"  12개 이상 L0 의 30,000회 실행: c < 0.8 {sum(f(R30[k]['c_raw']) < C_TRUE for k in k30)}/{len(k30)}",
          "(" + ", ".join(f"{n}{m} {f(R30[(n, l, m)]['c_raw']):.4f}" for n, l, m in k30) + ")")
    ST3 = load_csv(os.path.join(HERE, "..", "results", "stage3_runs_8d941f680f.csv"))
    print(f"  참고: 3단계 (4 x 4 격자 16개, 학습률 끝값 1e-5, seed 5개) 는 c > 0.8 {sum(f(r['c_raw']) > C_TRUE for r in ST3)}/{len(ST3)}",
          "(" + ", ".join(f"{m} {span([f(r['c_raw']) for r in ST3 if r['model'] == m], 4)}" for m in MODELS) + ")")
else:
    big = [(n, l, m) for n in COUNTS if n >= 12 for l in LAYOUTS for m in MODELS if f(MAIN[(n, l, m)]["E_c"]) > 5]
    print(f"  12개 이상에서 E_c > 5% 인 실행 {len(big)}/80:", [(f"{n}개 {l} {m}", round(f(MAIN[(n, l, m)]["E_c"]), 2)) for n, l, m in big],
          f"| 나머지의 최대 {max(f(MAIN[(n, l, m)]['E_c']) for n in COUNTS if n >= 12 for l in LAYOUTS for m in MODELS if (n, l, m) not in big):.2f}%")
print("  12개 이상에서 |Adam 마지막 3분의 1 의 c 변화| 중앙값:", ", ".join(f"{n}{m} {np.median(np.abs(D3[(n, m)])):.4f}" for n, m in hi))

print("=" * 100)
print("[4] A - B (E_c, %p. 같은 배치, 같은 seed 의 짝)")
print("  배치   " + "  ".join(f"{n:>7d}" for n in COUNTS))
AB = {n: E[(n, "A")] - E[(n, "B")] for n in COUNTS}
for j, l in enumerate(LAYOUTS):
    print(f"  {l:4s}   " + "  ".join(f"{AB[n][j]:+7.2f}" for n in COUNTS))
print("  개수 | 중앙값   사분위 (Q1 ~ Q3)     | 최소 ~ 최대         | A 가 작은 배치")
for n in COUNTS:
    q1, q3 = np.percentile(AB[n], [25, 75])
    print(f"  {n:4d} | {np.median(AB[n]):+6.2f}   {q1:+7.2f} ~ {q3:+6.2f}   | {AB[n].min():+7.2f} ~ {AB[n].max():+6.2f}   | {int((AB[n] < 0).sum()):2d}/10")

print("=" * 100)
print(f"[5] 예산 민감 표시 (|c_change_last_third| > {FLAG_TOL}, 실행 전에 정함. 빼지 않는다) 와 c_not_settled")
mine = {k: int((np.abs(D3[k]) > FLAG_TOL).sum()) for k in D3}
print("  개수 모델 | 표시 | c_not_settled")
for n in COUNTS:
    for m in MODELS:
        print(f"  {n:4d}  {m}   | {mine[(n, m)]:2d}/10 | {sum('c_not_settled' in MAIN[(n, l, m)]['flags'] for l in LAYOUTS):2d}/10")
print(f"  모두: 표시 {sum(mine.values())}/120, c_not_settled {sum('c_not_settled' in r['flags'] for r in MAIN.values())}/120"
      f" | 4, 8개 {sum(mine[(n, m)] for n in (4, 8) for m in MODELS)}/40, 12, 16개 {sum(mine[(n, m)] for n in (12, 16) for m in MODELS)}/40, "
      f"24, 36개 {sum(mine[(n, m)] for n in (24, 36) for m in MODELS)}/40")
print("  12개 이상에서 표시가 있는 실행 (배치, c, E_c, 마지막 3분의 1 의 변화)")
for n in COUNTS[2:]:
    for l in LAYOUTS:
        for m in MODELS:
            r = MAIN[(n, l, m)]
            if abs(f(r["c_change_last_third"])) > FLAG_TOL:
                print(f"    {n}개 {l} {m}: c {f(r['c_raw']):.4f}, E_c {f(r['E_c']):.2f}%, 변화 {f(r['c_change_last_third']):+.5f} {r['flags']}")
LOGTXT = open(os.path.join(S4, "local_logs", ANALYSIS_LOG), encoding="utf-8", newline="").read().replace("\r\n", "\n")
cum = {(n, m): sum(int((np.abs(val(s, n, m, "c_change_last_third")) > FLAG_TOL).sum()) for s in range(SEED + 1)) for n, m in mine}
cell13 = {(int(a), b): int(c) for a, b, c in re.findall(rf"^independent\s+(\d+)\s+([AB])\s+{10 * (SEED + 1)}\s+(\d+)\s*$", LOGTXT, flags=re.M)}
print(f"  Cell 13 의 표와 같은 칸 {sum(cell13.get(k) == v for k, v in cum.items())}/12"
      + ("" if SEED == 0 else f" (Cell 13 은 seed 를 나누지 않으므로 seed 0 ~ {SEED} 을 더해 비교. 모두 {sum(cum.values())}/{120 * (SEED + 1)})"))
same = re.search(r"비트 단위로 같은 칸 (\d+)개, Adam 15000걸음 경로 전체가 같은 칸 (\d+)/(\d+)개", LOGTXT)
print(f"  Cell 13 의 [같은 계산 확인] (L0 포함): c 가 같은 칸 {same.group(1)}, 경로 전체가 같은 칸 {same.group(2)}/{same.group(3)}")

print("=" * 100)
print("[6] 그 밖의 지표 (배치 10개의 중앙값 (최소 ~ 최대))")
cols = [("relative_L2_error", "파동장 E_u"), ("initial_displacement_error", "초기 변위"), ("initial_velocity_error", "초기 속도 E_v"),
        ("data_misfit_ratio", "센서 손실/잡음 분산")]
print("  개수 모델 | " + " | ".join(f"{h:^22s}" for _, h in cols))
for n in COUNTS:
    for m in MODELS:
        v = [[f(MAIN[(n, l, m)][c]) for l in LAYOUTS] for c, _ in cols]
        print(f"  {n:4d}  {m}   | " + " | ".join(f"{np.median(x):6.3f} ({span(x, 3)})" for x in v))

print("=" * 100)
print("[7] 시간 (프로세스 2개)")
ends = sorted((datetime.datetime.fromisoformat(r["timestamp"]), f(r["wall_time"]), r["model"]) for r in g)
edges = [T.min] + INFO["cuts"] + [T.max]
total = 0.0
for i, (lo, up) in enumerate(zip(edges, edges[1:]), 1):
    part = [x for x in ends if lo <= x[0] < up]
    a = min(t - datetime.timedelta(seconds=w) for t, w, _ in part)
    b = max(t for t, _, _ in part)
    total += (b - a).total_seconds()
    print(f"  {i}차: 저장된 실행 {len(part)}회, {a.isoformat(timespec='seconds')} ~ {b.isoformat(timespec='seconds')} ({(b - a).total_seconds() / 3600:.2f}시간)")
two = {}
for m in MODELS:
    w = [x[1] / 60 for x in ends if x[2] == m]
    two[m] = float(np.mean(w))
    print(f"  Model {m}: 1회 {two[m]:.2f}분 ({span(w)}), {len(w)}회 | 프로세스 1개일 때 {ONE_PROC[m]:.2f}분의 {two[m] / ONE_PROC[m]:.2f}배")
pair = (two["A"] + two["B"]) / 2
print(f"  {'한 두 세 네 다섯'.split()[len(edges) - 2]} 차례 합 {total / 3600:.2f}시간 | 처리량 {len(g) / (total / 3600):.2f}회/시간 = "
      f"프로세스 1개 ({60 / ((ONE_PROC['A'] + ONE_PROC['B']) / 2):.2f}회/시간) 의 "
      f"{len(g) / (total / 3600) / (60 / ((ONE_PROC['A'] + ONE_PROC['B']) / 2)):.2f}배")
blocks = {a: int(b) for a, b in re.findall(r"^\s*(?:-> )?(\w+)\s+(\d+)회\s+T4 약", LOGTXT, flags=re.M)}
left = {k: v for k, v in blocks.items() if k not in ["first", "conv_s0"] + [f"ind_s{s}" for s in range(SEED + 1)]}
for k in (f"ind_s{SEED + 1}", "nested_s0"):
    if k in left:
        print(f"  {k} {left[k]}회: {left[k] / 2 * pair / 60:.1f}시간")
print(f"  남은 묶음 {len(left)}개 {sum(left.values())}회: {sum(left.values()) / 2 * pair / 60:.0f}시간 ({sum(left.values()) / 2 * pair / 60 / 24:.1f}일, 쉬지 않고 돌릴 때)")
if HAVE_LOCAL:
    for name in INFO["gpu"]:
        with open(os.path.join(LOCAL, "local_logs", name), encoding="utf-8-sig") as fh:
            q = [r for r in csv.DictReader(fh)]
        u, mem = [f(r["gpu_util_pct"]) for r in q], [f(r["mem_used_MiB"]) for r in q]
        print(f"  GPU 기록 {name} (저장소에 넣지 않음): {len(q)}번, 사용률 평균 {np.mean(u):.1f}%, 메모리 최대 {max(mem):.0f} MiB")

if SEED >= 1:
    SS = range(SEED + 1)
    cells = [(n, m) for n in COUNTS for m in MODELS]
    head = lambda w: " ".join(f"{'seed ' + str(s):>{w}s}" for s in SS)
    sgn = lambda s, n, m: (val(s, n, m, "c_raw") - C_TRUE) / C_TRUE * 100
    print("=" * 100)
    print(f"[8] seed 비교 (학습 seed 0 ~ {SEED}, 같은 배치끼리. 배치, 자료, 잡음은 같고 초기 가중치, Fourier 행렬, 콜로케이션 점이 다르다. 기술 통계)")
    print("  (a) E_c [%]. 폭 = 같은 배치에서 seed 에 따른 (최대 - 최소). IQR = 배치 사이의 사분위 폭 (seed 마다 구해 평균)")
    print(f"  개수 모델 | 중앙값 {head(7)} | IQR    | 폭의 중앙값   최대 (배치)  | E_c 가 seed 0 보다 큰 배치")
    for n, m in cells:
        e = np.array([val(s, n, m, "E_c") for s in SS])
        w = e.max(0) - e.min(0)
        iqr = np.mean([np.subtract(*np.percentile(x, [75, 25])) for x in e])
        print(f"  {n:4d}  {m}   |        " + " ".join(f"{np.median(x):7.2f}" for x in e) + f" | {iqr:6.2f} | {np.median(w):6.2f}      {w.max():6.2f} ({LAYOUTS[int(w.argmax())]})  | "
              + ", ".join(f"seed {s} {int((e[s] > e[0]).sum())}/10" for s in SS if s))
    print("  (b) c 가 0.8 의 어느 쪽인지. 부호 있는 오차 = (c - 0.8)/0.8 [%]")
    print(f"  개수 모델 | c < 0.8 {head(6)} | 두 쪽이 모든 seed 에서 같은 배치 | 부호 있는 오차의 중앙값 {head(7)} | seed 0 과 seed {SEED} 의 배치별 c: 상관 r, 순위 상관")
    rank = lambda x: np.argsort(np.argsort(x)).astype(float)
    for n, m in cells:
        c = np.array([sgn(s, n, m) for s in SS])
        agree = int((np.sign(c) == np.sign(c[0])).all(0).sum())
        print(f"  {n:4d}  {m}   |         " + " ".join(f"{int((x < 0).sum()):3d}/10" for x in c) + f" | {agree:2d}/10                            |                         "
              + " ".join(f"{np.median(x):+7.2f}" for x in c) + f" | {np.corrcoef(c[0], c[-1])[0, 1]:+.2f}, {np.corrcoef(rank(c[0]), rank(c[-1]))[0, 1]:+.2f}")
    corr = {k: np.corrcoef(sgn(0, *k), sgn(SEED, *k))[0, 1] for k in cells}
    k = min(corr, key=corr.get)
    a, b = sgn(0, *k), sgn(SEED, *k)
    j = int(np.abs(a - b).argmax())
    print(f"  상관이 가장 낮은 칸 {k[0]}{k[1]} {corr[k]:+.2f}: 가장 크게 달라진 배치 {LAYOUTS[j]} 를 빼면 {np.corrcoef(np.delete(a, j), np.delete(b, j))[0, 1]:+.2f}")
    lo = [np.concatenate([sgn(s, n, m) for n, m in hi]) for s in SS]
    print("  12개 이상 80칸에서 c < 0.8: " + ", ".join(f"seed {s} {int((x < 0).sum())}" for s, x in zip(SS, lo)) + f" | 모든 seed 에서 0.8 아래 {int((np.array(lo) < 0).all(0).sum())}/80")
    h16 = [np.concatenate([sgn(s, n, m) for n, m in hi if n >= 16]) for s in SS]
    print("  16개 이상 60칸에서 c < 0.8: " + ", ".join(f"seed {s} {int((x < 0).sum())}" for s, x in zip(SS, h16)) + f" | 모든 seed 에서 0.8 아래 {int((np.array(h16) < 0).all(0).sum())}/60")
    up = [int(sum((val(s, n, m, "c_change_last_third") > 0).sum() for n, m in hi if n >= 16)) for s in SS]
    print("  16개 이상 60칸에서 Adam 마지막 3분의 1 에 c 가 커진 실행: " + ", ".join(f"seed {s} {x}" for s, x in zip(SS, up)))
    print("  (c) A - B (E_c, %p)")
    print(f"  개수 | 중앙값 {head(7)} | A 가 작은 배치 {head(6)} | 모든 seed 에서 A 가 작은 배치 | 부호가 모든 seed 에서 같은 배치 | 같은 배치의 폭의 중앙값")
    for n in COUNTS:
        d = np.array([val(s, n, "A", "E_c") - val(s, n, "B", "E_c") for s in SS])
        print(f"  {n:4d} |        " + " ".join(f"{np.median(x):+7.2f}" for x in d) + " |                " + " ".join(f"{int((x < 0).sum()):3d}/10" for x in d)
              + f" | {int((d < 0).all(0).sum()):2d}/10                        | {int((np.sign(d) == np.sign(d[0])).all(0).sum()):2d}/10                          | {np.median(d.max(0) - d.min(0)):6.2f}")
    print("  (d) 예산 민감 표시")
    print(f"  개수 모델 | {head(6)} | 모든 seed 에서 표시")
    fl = {(s, *k): np.abs(val(s, *k, "c_change_last_third")) > FLAG_TOL for s in SS for k in cells}
    for k in cells:
        print(f"  {k[0]:4d}  {k[1]}   | " + " ".join(f"{int(fl[(s, *k)].sum()):3d}/10" for s in SS) + f" | {int(np.all([fl[(s, *k)] for s in SS], axis=0).sum()):2d}/10")
    print("  모두: " + ", ".join(f"seed {s} {int(sum(fl[(s, *k)].sum() for k in cells))}/120" for s in SS)
          + f" | 모든 seed 에서 표시 {int(sum(np.all([fl[(s, *k)] for s in SS], axis=0).sum() for k in cells))}/120")
    print("  c_not_settled: " + ", ".join(f"seed {s} {sum('c_not_settled' in r['flags'] for k, r in ALL.items() if k[0] == s)}/120" for s in SS))
    print("  12개 이상에서 어느 seed 에서든 표시가 있는 배치: c(15000), 마지막 3분의 1 의 변화, * 는 표시")
    for n, m in hi:
        for j, l in enumerate(LAYOUTS):
            if any(fl[(s, n, m)][j] for s in SS):
                print(f"    {n}개 {l} {m}: " + " | ".join(f"seed {s} c {f(ALL[(s, n, l, m)]['c_raw']):.4f}, {f(ALL[(s, n, l, m)]['c_change_last_third']):+.5f}{'*' if fl[(s, n, m)][j] else ' '}" for s in SS))
    print("  (e) 같은 배치의 E_c 가 seed 에 따라 크게 다른 배치 (4, 8개는 5%p, 12개 이상은 1%p 넘게): c, E_c, 전체 손실, 센서 손실/잡음 분산, * 는 예산 민감 표시")
    wide = {k: np.ptp([val(s, *k, "E_c") for s in SS], axis=0) for k in cells}
    for n, m in cells:
        for j in np.flatnonzero(wide[(n, m)] > (5 if n < 12 else 1)):
            q = [(s, ALL[(s, n, LAYOUTS[j], m)]) for s in SS]
            print(f"    {n}개 {LAYOUTS[j]} {m}: " + " | ".join(
                f"seed {s} {f(r['c_raw']):.4f} {f(r['E_c']):5.2f}%{'*' if fl[(s, n, m)][j] else ' '} {f(r['total_loss']):.2e} {f(r['data_misfit_ratio']):.3f}" for s, r in q))
    print("  5%p 넘게 다른 배치: " + ", ".join(f"{n}{m} {int((wide[(n, m)] > 5).sum())}" for n, m in cells) + f" | 모두 {int(sum((w > 5).sum() for w in wide.values()))}/120")
    still = [f"{n}개 {LAYOUTS[j]} {m}" for n, m in cells for j in np.flatnonzero(wide[(n, m)] > 5) if not any(fl[(s, n, m)][j] for s in SS)]
    print("  그 가운데 모든 seed 에서 표시가 없는 (c 가 멈춘) 배치: " + (", ".join(still) or "없음"))
    print("  (f) 12개 이상에서 c 의 경로 (500걸음마다의 기록, c 고정이 풀린 뒤인 2,500걸음부터). 오차 = (c - 0.8)/0.8 [%], 배치 10개의 중앙값")
    path = {}
    for r in load_csv(os.path.join(S4, f"stage4_first_c_log500_{HASH}_rtx2080.csv")):          # seed 0 의 L0 은 첫 묶음 (한 줄에 한 걸음)
        path.setdefault((r["budget"], 0, int(r["sensor_count"]), "L0", r["model"]), {})[int(r["step"])] = f(r["c"])
    for s in SS:
        for r in load_csv(os.path.join(S4, f"stage4_ind_s{s}_c_log500_{HASH}.csv")):
            path[(S2, s, int(r["sensor_count"]), layout(r), r["model"])] = {t: f(r[f"c{t}"]) for t in STEPS}
    print(f"  경로의 끝이 stage4_runs 의 c_raw 와 같은 실행 {sum(path[(S2, *k)][K15] == f(r['c_raw']) for k, r in ALL.items())}/{len(ALL)}")
    steps = np.array([t for t in STEPS if t >= 2500])
    early, above = Counter(), Counter()
    print("  개수 모델 seed | 가장 낮은 c: 걸음, 오차 | 10,000걸음의 오차, 끝(15,000)의 오차 | 10,000걸음 전에 가장 낮은 실행, 끝이 그보다 위인 실행")
    for n, m in hi:
        for s in SS:
            c = np.array([[path[(S2, s, n, l, m)][t] for t in steps] for l in LAYOUTS])
            at, pc = steps[c.argmin(1)], (c - C_TRUE) / C_TRUE * 100
            a, b = int((at < K10).sum()), int((c[:, -1] > c.min(1)).sum())
            if n >= 16:
                early[s] += a
                above[s] += b
            print(f"  {n:4d}  {m}    {s}   |   {np.median(at):6.0f}   {np.median(pc.min(1)):+6.2f}     |   {np.median(pc[:, steps == K10]):+6.2f}   {np.median(pc[:, -1]):+6.2f}                  | {a:2d}/10, {b:2d}/10")
    print("  16개 이상 60칸: 10,000걸음 전에 가장 낮은 실행 " + ", ".join(f"seed {s} {early[s]}" for s in SS)
          + " | 끝이 그보다 위인 실행 " + ", ".join(f"seed {s} {above[s]}" for s in SS))
    q = [(n, m, *[(path[(L30, 0, n, "L0", m)][t] - C_TRUE) / C_TRUE * 100 for t in (K15, 30000)]) for n, m in hi]
    print("  seed 0 L0 의 30,000회 실행, 15,000걸음 -> 30,000걸음의 오차: " + ", ".join(f"{n}{m} {a:+.2f} -> {b:+.2f}" for n, m, a, b in q))

if SEED >= 2:
    pairs = [(a, b) for a in SS for b in SS if a < b]
    ph = " ".join(f"{f'{a}->{b}':>6s}" for a, b in pairs)
    print("  (g) seed 짝마다 (a->b): 뒤의 seed b 에서 값이 더 큰 배치의 수, 부호 있는 오차 (c - 0.8)/0.8 의 변화의 중앙값 [%p], 배치별 c 의 상관")
    print(f"  개수 모델 | c 가 더 큰 배치 {ph} | E_c 가 더 큰 배치 {ph} | 변화의 중앙값 {ph} | 상관 {ph}")
    more = {}
    for k in cells:
        c, e = [sgn(s, *k) for s in SS], [val(s, *k, "E_c") for s in SS]
        more[k] = [[int((x[b] > x[a]).sum()) for a, b in pairs] for x in (c, e)]
        print(f"  {k[0]:4d}  {k[1]}   |                 " + " ".join(f"{x:3d}/10" for x in more[k][0]) + " |                   " + " ".join(f"{x:3d}/10" for x in more[k][1])
              + " |               " + " ".join(f"{np.median(c[b] - c[a]):+6.2f}" for a, b in pairs) + " |      " + " ".join(f"{np.corrcoef(c[a], c[b])[0, 1]:+6.2f}" for a, b in pairs))
    for ns in ((4, 8), (12, 16), (24, 36)):
        ks = [k for k in cells if k[0] in ns]
        print(f"  {ns[0]}, {ns[1]}개 {10 * len(ks)}쌍: " + " | ".join(f"{name} " + ", ".join(f"{a}->{b} {sum(more[k][i][j] for k in ks)}" for j, (a, b) in enumerate(pairs))
                                                                    for i, name in enumerate(("c 가 더 큰 배치", "E_c 가 더 큰 배치"))))
    print("  (h) c 가 멈춘 (표시가 없는) seed 끼리만 견줘도 E_c 가 5%p 넘게 다른 배치: c, E_c, 전체 손실, 센서 손실/잡음 분산, 마지막 3분의 1 의 변화")
    for n, m in cells:
        for j, l in enumerate(LAYOUTS):
            q = [val(s, n, m, "E_c")[j] for s in SS if not fl[(s, n, m)][j]]
            if len(q) > 1 and np.ptp(q) > 5:
                r = [ALL[(s, n, l, m)] for s in SS]
                print(f"    {n}개 {l} {m}: " + " | ".join(f"seed {s} {f(x['c_raw']):.4f} {f(x['E_c']):5.2f}%{'*' if fl[(s, n, m)][j] else ' '} {f(x['total_loss']):.2e} "
                                                         f"{f(x['data_misfit_ratio']):.3f} {f(x['c_change_last_third']):+.4f}" for s, x in zip(SS, r)))
    print("  (i) 칸마다 부호 있는 오차의 흩어짐 (배치 10개 x seed, 평균과의 차이의 제곱합) 을 나눈 몫 [%]: 배치 평균끼리의 차이, 모든 배치에 함께 걸린 seed 의 차이, 나머지")
    for k in cells:
        x = np.array([sgn(s, *k) for s in SS])
        t = ((x - x.mean()) ** 2).sum()
        a, b = len(SS) * ((x.mean(0) - x.mean()) ** 2).sum() / t * 100, len(LAYOUTS) * ((x.mean(1) - x.mean()) ** 2).sum() / t * 100
        print(f"  {k[0]:4d}  {k[1]}   | 배치 {a:5.1f}  seed {b:5.1f}  나머지 {100 - a - b:5.1f}")

if SEED >= 3:
    groups = ((4, 8), (12, 16), (24, 36))
    print(f"  (j) seed 0 ~ {SEED} 가운데 c 가 가장 큰 seed 와 가장 작은 seed (모델 A, B x 개수 2 x 배치 10 = 40가지에서 센 수). c 는 2,000걸음까지 1.3 에 고정된다")
    print(f"  개수     걸음 | 가장 큰 {head(6)} | 가장 작은 {head(6)} | c 의 중앙값 {head(7)}")
    total = Counter()
    for ns in groups:
        for t in (2500, 5000, K10, K15):
            c = np.array([[path[(S2, s, n, l, m)][t] for s in SS] for n in ns for m in MODELS for l in LAYOUTS])
            big, small = np.bincount(c.argmax(1), minlength=len(SS)), np.bincount(c.argmin(1), minlength=len(SS))
            for s in SS:
                total[(t, "큰", s)] += int(big[s])
                total[(t, "작은", s)] += int(small[s])
            print(f"  {ns[0]:2d}, {ns[1]:2d} {t:6d} |         " + " ".join(f"{x:6d}" for x in big) + " |           " + " ".join(f"{x:6d}" for x in small)
                  + " |            " + " ".join(f"{x:7.4f}" for x in np.median(c, 0)))
    for t in (2500, 5000, K10, K15):
        print(f"  {t}걸음, 120가지 모두: " + " | ".join(f"가장 {w} " + ", ".join(f"seed {s} {total[(t, w, s)]}" for s in SS) for w in ("큰", "작은")))
    print("  (k) 같은 배치의 seed 끼리 전체 손실과 E_c. 손실은 학습이 끝난 뒤 seed 와 무관한 고정 평가점에서 잰 값이다 (노트북 Cell 10)")
    print(f"      짝 = 두 seed 씩 견줘 손실이 작은 쪽이 오차도 작은 수 (손실과 오차가 상관없으면 반쯤). 최소 = 손실이 가장 작은 seed 가 오차도 가장 작은 배치 (상관없으면 {10 / len(SS):.1f} 쯤)")
    print("  개수 모델 | 짝      최소    | 손실의 최대/최소 (배치 10개의 중앙값) | E_c 의 중앙값: 손실이 가장 작은 seed 를 고를 때, seed 평균")
    for k in cells:
        e, q = (np.array([val(s, *k, x) for s in SS]) for x in ("E_c", "total_loss"))
        agree = sum(int(((q[a] < q[b]) == (e[a] < e[b])).sum()) for a, b in pairs)
        print(f"  {k[0]:4d}  {k[1]}   | {agree:2d}/{10 * len(pairs)}   {int((q.argmin(0) == e.argmin(0)).sum()):2d}/10  | {np.median(q.max(0) / q.min(0)):5.2f}"
              f"                                 | {np.median(e[q.argmin(0), np.arange(10)]):6.2f}, {np.median(e.mean(0)):6.2f}")

if SEED >= 4:
    print(f"  (l) 새로 더해진 seed {SEED} 의 c 가 앞의 seed 0 ~ {SEED - 1} 사이에 드는지 (모델 A, B x 개수 2 x 배치 10 = 40가지)")
    tot = Counter()
    for ns in groups:
        c = np.array([[sgn(s, n, m) for n in ns for m in MODELS] for s in SS]).reshape(len(SS), -1)
        where = Counter(np.where(c[-1] > c[:-1].max(0), "위", np.where(c[-1] < c[:-1].min(0), "아래", "사이")).tolist())
        tot += where
        print(f"  {ns[0]:2d}, {ns[1]:2d}개: 사이 {where['사이']}, 모두보다 위 {where['위']}, 모두보다 아래 {where['아래']}")
    print(f"  120가지 모두: 사이 {tot['사이']}, 모두보다 위 {tot['위']}, 모두보다 아래 {tot['아래']}")
    print("  (m) E_c 의 중앙값(배치 10개)이 작은 seed 부터 늘어놓은 차례, 그리고 4개의 중앙값이 36개의 몇 배인지")
    med = {(s, *k): float(np.median(val(s, *k, "E_c"))) for s in SS for k in cells}
    for m in MODELS:
        print(f"  Model {m}: " + " | ".join(f"{n}개 " + " ".join(str(s) for s in sorted(SS, key=lambda s: med[(s, n, m)])) for n in COUNTS)
              + " || " + ", ".join(f"seed {s} {med[(s, 4, m)] / med[(s, 36, m)]:.0f}배" for s in SS))
    print(f"  (n) (k) 의 짝 가운데 새 seed {SEED} 가 든 것만 (배치 10개 x 앞의 seed {SEED} 개 = {10 * SEED}짝). 이것을 보기로 한 것은 ind_s{SEED} 의 결과가 나오기 전이다")
    for m in MODELS:
        out = []
        for n in COUNTS:
            e, q = (np.array([val(s, n, m, x) for s in SS]) for x in ("E_c", "total_loss"))
            out.append(f"{n}개 {sum(int(((q[a] < q[-1]) == (e[a] < e[-1])).sum()) for a in range(SEED))}")
        print(f"  Model {m}: " + ", ".join(out))
    print(f"  (o) (k) 의 짝을 seed 하나씩 빼고 다시 센 수 (남은 seed {SEED} 개의 {5 * SEED * (SEED - 1)}짝에서), 그리고 배치 10개에서 손실이, 오차가 가장 작은 seed. ind_s{SEED} 의 결과를 본 뒤에 더했다")
    print(f"  개수 모델 | 뺀 {head(6)} | 손실이 가장 작은 {head(6)} | 오차가 가장 작은 {head(6)}")
    for k in cells:
        e, q = (np.array([val(s, *k, x) for s in SS]) for x in ("E_c", "total_loss"))
        same = {(a, b): int(((q[a] < q[b]) == (e[a] < e[b])).sum()) for a, b in pairs}
        print(f"  {k[0]:4d}  {k[1]}   |    " + " ".join(f"{sum(x for p, x in same.items() if s not in p):3d}/{5 * SEED * (SEED - 1)}" for s in SS)
              + " |                  " + " ".join(f"{x:6d}" for x in np.bincount(q.argmin(0), minlength=len(SS))) + " |                  "
              + " ".join(f"{x:6d}" for x in np.bincount(e.argmin(0), minlength=len(SS))))
