# 4단계 본 실험의 nested 묶음 (같은 배치에 센서를 더해 간 계열 S0 ~ S9, S2) 검토.
# 보고서(4단계_본실험_묶음검토.md 10장부터)에 쓴 수치를 저장소의 파일에서 다시 계산한다. 독립 무작위 배치의 묶음은 stage4_main_review.py 가 본다.
# 실행 (CPU, 몇 초. 학습은 하지 않는다. numpy 만 쓴다)
#   python stage4_nested_review.py [로컬 결과 폴더] [--seed K]  > stage4_nested_review_sK_out.txt   (nested_sK. 적지 않으면 K = 0)
#   지금 K 는 0, 1, 2, 3, 4 이고, 4 가 마지막 묶음이다. 새 묶음은 아래 INFO 에 항목을 더한다. K 가 1 이상이면 seed 0 ~ K 를 견주는 [11] 도 나온다. nested 는 학습 seed 가 K 이하인 행만 읽으므로, 뒤의 묶음이 결과 CSV 에 더해져도 앞 묶음의 출력은 그대로다.
#   로컬 결과 폴더(기본 C:\PINNS\pinn_ic_layout)가 있으면 [0] 에서 저장소 파일이 원본과 같은지, [1] 에서 배치(layouts.json)의 구조, [2] 에서 학습 기록(npz)도 본다.
#   폴더가 없으면 그 부분만 건너뛴다.
# c 경로 CSV 만들기: python stage4_nested_review.py [로컬 결과 폴더] [--seed K] --export-c-log
#   학습 기록(npz)에서 nested_sK 의 c (Adam 1걸음과 500걸음마다)를 꺼내 ../results/stage4/stage4_nested_sK_c_log500_1daae0a005.csv 로 쓴다 (독립 배치의 것과 같은 모양).
# 그림 만들기: python stage4_nested_review.py [--seed K] --fig  (matplotlib 필요)
#   ../figures/stage4/stage4_nested_sK_Ec_vs_count.png, K 가 1 이상이면 계열마다 seed 를 잇는 stage4_nested_s0_sK_c_by_series.png 도
# 입력 (저장소, 모두 로컬 PC 의 RTX 2080 실행)
#   ../results/stage4/stage4_runs_1daae0a005.csv : Cell 14 가 저장한 4단계 결과
#   ../results/stage4/stage4_nested_sK_c_log500_1daae0a005.csv : 위에서 만든 c 경로
#   ../results/stage4/stage4_ind_sK_c_log500_1daae0a005.csv, stage4_first_c_log500_1daae0a005_rtx2080.csv : 36개의 c 경로 (독립 배치. seed 0 의 L0 은 첫 묶음)
#   ../results/stage4/local_logs/ : 프로세스마다의 로그와 --analysis-only 의 로그 (Cell 4 의 묶음, Cell 13 의 예산 민감 표시와 비교)
# 36개는 따로 돌리지 않았다. 계열 Sj 의 36개 배치는 독립 배치 random36_Lj 와 같은 배치라 그 실행(같은 학습 seed)을 함께 쓴다 (노트북 Cell 3).
# 기술 통계만 낸다. 사전 등록한 예측 P1 ~ P6 (4단계_배치수학지표.md 8장)은 nested 의 seed 5개가 모두 끝난 뒤에 확인하므로 여기서 판정하지 않는다.
# CSV 는 csv 모듈과 float() 로 읽는다 (README "CSV를 읽는 방식"). timestamp 는 이 PC 의 시각이고 실행이 끝난 때다.
import csv, datetime, json, math, os, re, sys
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
OWN = COUNTS[:-1]                       # 이 묶음에서 돈 개수
IDS = range(10)                         # 계열 S0 ~ S9 = 독립 배치 L0 ~ L9 의 번호
MODELS = ("A", "B")
S2 = "full_lr1e-4"
K10, K15 = 10000, 15000
STEPS = [1] + list(range(500, K15 + 1, 500))
CLOG = f"stage4_nested_s{SEED}_c_log500_{HASH}.csv"
ONE_PROC = {"A": 9.64, "B": 8.40}       # 프로세스 1개일 때의 S2 1회 [분] (4단계_conv_s0.md 표 1.2, 첫 묶음 12회)
T = datetime.datetime
# 묶음마다 다른 것: 프로세스 로그의 시작 시각 (멈췄다가 다시 시작할 때마다 하나. (1/2 의 것, 2/2 의 것)), 그 차례를 나누는 때, 분석 로그, GPU 기록
INFO = {
    0: dict(stamps=[("20261226_072521", "20261226_072417")], cuts=[], analysis="run_20261226_174745.log", gpu=["gpu_nested_s0.csv"]),
    1: dict(stamps=[("20261226_174628", "20261226_174718")], cuts=[], analysis="run_20261227_040803.log", gpu=["gpu_nested_s1.csv"]),
    2: dict(stamps=[("20261227_040727", "20261227_040720")], cuts=[], analysis="run_20261227_142823.log", gpu=["gpu_nested_s2.csv"]),
    3: dict(stamps=[("20261227_142745", "20261227_142706"), ("20261228_023217", "20261228_023207")], cuts=[T(2026, 12, 28)],
            analysis="run_20261228_065550.log", gpu=["gpu_nested_s3.csv"]),
    4: dict(stamps=[("20261228_065519", "20261228_065315")], cuts=[], analysis="run_20261228_172128.log", gpu=["gpu_nested_s4.csv"]),
}[SEED]
ANALYSIS_LOG = INFO["analysis"]


def worker_log(stamp, k):
    return f"run_{stamp[k - 1]}_w{k}of2.log"


WORKER_LOGS = [worker_log(s, k) for s in INFO["stamps"] for k in (1, 2)]


def load_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(x):
    return float(x) if x not in ("", None) else math.nan


def ec(c):
    return abs(abs(c) - C_TRUE) / C_TRUE * 100


def moving(r):
    return abs(f(r["c_change_last_third"])) > FLAG_TOL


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


ROWS = load_csv(os.path.join(S4, f"stage4_runs_{HASH}.csv"))
key = lambda r: (int(r["training_seed"]), int(r["sensor_count"]), int(r["layout_id"]), r["model"])
NEST = {key(r): r for r in ROWS if r["design"] == "nested" and int(r["training_seed"]) <= SEED}
IND = {key(r): r for r in ROWS if r["design"] == "independent" and r["budget"] == S2}          # 독립 배치 600회 (seed 0 ~ 4 가 모두 끝남)
BLOCK = {k[1:]: r for k, r in NEST.items() if k[0] == SEED}


def run(s, n, j, m):
    """계열 j 의 n개 실행. 36개는 독립 배치의 실행을 함께 쓴다."""
    return NEST[(s, n, j, m)] if n < COUNTS[-1] else IND[(s, n, j, m)]


def val(n, m, col, s=SEED):
    """계열 S0 ~ S9 순서."""
    return np.array([f(run(s, n, j, m)[col]) for j in IDS])


def ind(n, m, col, s=SEED):
    """같은 개수, 같은 학습 seed 의 독립 배치 L0 ~ L9."""
    return np.array([f(IND[(s, n, j, m)][col]) for j in IDS])


signed = lambda c: (c - C_TRUE) / C_TRUE * 100

if "--export-c-log" in ARGV:
    out = os.path.join(S4, CLOG)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sensor_count", "layout_key", "model", "training_seed", "budget", "adam_steps"] + [f"c{s}" for s in STEPS])
        for n in OWN:
            for j in IDS:
                for m in MODELS:
                    r = BLOCK[(n, j, m)]
                    h = npz(r)
                    w.writerow([n, r["layout_key"], m, r["training_seed"], r["budget"], int(h["adam_steps"])]
                               + [repr(float(h["c"][s - 1])) for s in STEPS])
    print(f"{len(BLOCK)}줄을 썼습니다: {os.path.normpath(out)}")
    sys.exit(0)

if "--fig" in ARGV:                     # 색은 앞의 그림들과 같다 (Model A 파랑, Model B 주황)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL, INK, INK2, GRID, GRAY = {"A": "#257de0", "B": "#f47230"}, "#191919", "#666666", "#e6e6e6", "#a8a8a8"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.4), height_ratios=[1.15, 1])
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.135, top=0.905, wspace=0.13, hspace=0.27)
    x = np.arange(len(COUNTS))
    LOW, TOP = -4.6, 4.6                                                  # 아래 두 칸의 축 [%]. 12개 이상의 값은 모두 축 안에 둔다
    TOP = max(TOP, np.ceil(max(signed(val(n, m, "c_raw")).max() for n in COUNTS[2:] for m in MODELS) * 2 + 0.6) / 2)
    for col, m in enumerate(MODELS):
        e = np.array([val(n, m, "E_c") for n in COUNTS])
        q = np.array([ind(n, m, "E_c") for n in COUNTS])
        o = np.array([[moving(run(SEED, n, j, m)) for j in IDS] for n in COUNTS])
        g = signed(np.array([val(n, m, "c_raw") for n in COUNTS]))
        up, down = axes[0, col], axes[1, col]
        for ax, y, a in ((up, e, 0), (down, g, 1)):                       # 아래 칸은 8개부터
            for j in IDS:
                ax.plot(x[a:], y[a:, j], color=COL[m], lw=1.1, alpha=0.38, zorder=2)
            px, py, po = np.repeat(x[a:], 10), y[a:].ravel(), o[a:].ravel()
            ax.scatter(px[~po], py[~po], s=26, color=COL[m], edgecolor="white", linewidth=0.7, zorder=5)
            ax.scatter(px[po], py[po], s=28, facecolor="white", edgecolor=COL[m], linewidth=1.2, zorder=5)
            ax.plot(x[a:], np.median(y, 1)[a:], color=INK, lw=2.2, zorder=4)
        for i in x[:-1]:                                                  # 36개는 같은 실행이라 따로 그리지 않는다
            up.scatter([i + 0.2] * 10, q[i], s=17, color=GRAY, edgecolor="white", linewidth=0.5, zorder=3)
            up.plot([i + 0.1, i + 0.3], [np.median(q[i])] * 2, color=INK2, lw=2, zorder=5, solid_capstyle="butt")
        low3 = sorted(IDS, key=lambda j: e[0, j])[:3]                     # 4개에서 오차가 가장 작은 세 계열의 이름. 가까우면 한데 적는다
        names = [[low3[0]]]
        for j in low3[1:]:
            names.append([j]) if e[0, j] > 1.3 * e[0, names[-1][-1]] else names[-1].append(j)
        for js in names:
            up.annotate(", ".join(f"S{j}" for j in js), (0, np.mean([e[0, j] for j in js])), xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=9, color=INK2)
        up.annotate(f"{np.median(e[-1]):.2f}%", (x[-1], np.median(e[-1])), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9)
        up.set_yscale("log")
        low = min(e.min(), q.min())
        up.set_ylim(0.008 if low > 0.01 else 0.005 if low > 0.006 else 0.7 * low, 110)
        up.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        up.minorticks_off()
        up.set_title(f"({'ab'[col]}) Model {m} ({'v0 = 0 known' if m == 'A' else 'v0 unknown'}): error of c, log scale", fontsize=10.5, loc="left", color=INK)
        down.axhline(0, color=INK2, lw=0.9, zorder=1)
        down.set_ylim(LOW, TOP)
        down.set_title(f"({'cd'[col]}) Model {m}: signed error, from 8 sensors (linear scale)", fontsize=10.5, loc="left", color=INK)
        high = np.sort(g[1][g[1] > TOP])
        if high.size:
            down.annotate(f"8 sensors: {high.size} of 10 lie above the axis\n({high[0]:+.1f} to {high[-1]:+.1f} %)", (0.47, 0.965), xycoords="axes fraction",
                          va="top", fontsize=9, color=INK2, bbox=dict(fc="white", ec="none", pad=1.5))
        down.annotate("below 0: c is smaller than the true value", (0.015, 0.03), xycoords="axes fraction", fontsize=9, color=INK2)
        for ax, a, lo, hi_ in ((up, 0, -0.62 if SEED == 0 else -0.76, 5.75), (down, 1, 0.75, 5.35)):
            ax.set_xticks(x[a:], [str(n) for n in COUNTS[a:]])
            ax.set_xlim(lo, hi_)
            ax.grid(True, axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        down.set_xlabel("number of sensors (equal spacing, not to scale)")
    axes[0, 0].set_ylabel("E_c [%]")
    axes[1, 0].set_ylabel("(c - 0.8) / 0.8 [%]")
    dot = lambda **k: plt.Line2D([], [], ls="", marker="o", ms=6, **k)
    fig.legend(handles=[plt.Line2D([], [], color=INK2, lw=1.1, alpha=0.6, marker="o", ms=5, mfc=INK2, mec="white", label="one series: sensors are added to the same layout"),
                        dot(mfc="white", mec=INK2, mew=1.2, label="open: c still moving (last third of Adam > 0.0029)"),
                        plt.Line2D([], [], color=INK, lw=2.2, label="median of the 10 series"),
                        dot(mfc=GRAY, mec="white", label="gray: 10 independent layouts, same count, same seed (bar: median)")],
               loc="lower center", bbox_to_anchor=(0.52, 0.035), ncol=2, frameon=False, fontsize=9, columnspacing=2.5)
    fig.suptitle(f"Stage 4, nested layouts S0 to S9, training seed {SEED} only (descriptive, not a test)", fontsize=11.5, y=0.965, color=INK)
    fig.text(0.52, 0.014, "S2 budget (Adam 15,000 steps), noise 1 %, one noise field. The 36-sensor runs are shared with the independent layouts L0 to L9.",
             ha="center", fontsize=8.5, color=INK2)
    out = os.path.join(HERE, "..", "figures", "stage4", f"stage4_nested_s{SEED}_Ec_vs_count.png")
    fig.savefig(out, dpi=150)
    print("저장:", os.path.normpath(out))

    if SEED >= 1:                       # 개수마다 한 칸: 계열마다 seed 0 ~ K 의 c 오차 (독립 배치의 stage4_ind_s0_sK_c_by_layout.png 와 같은 모양)
        SHAPE = "osD^v"                 # seed 마다의 점 모양
        fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.4))
        fig.subplots_adjust(left=0.055, right=0.99, bottom=0.15, top=0.88, wspace=0.17, hspace=0.3)
        for ax, n in zip(axes.flat, COUNTS):
            for m, dx in (("A", -0.17), ("B", 0.17)):
                for j in IDS:
                    y = [signed(f(run(s, n, j, m)["c_raw"])) for s in range(SEED + 1)]
                    ax.plot([j + dx] * 2, [min(y), max(y)], color=COL[m], lw=1.6, alpha=0.45, zorder=2, solid_capstyle="round")
                    for s, v in enumerate(y):
                        o = moving(run(s, n, j, m))
                        ax.scatter(j + dx, v, s=30, marker=SHAPE[s], zorder=3, linewidth=1.2 if o else 0.7,
                                   facecolor="white" if o else COL[m], edgecolor=COL[m] if o else "white")
            ax.axhline(0, color=INK2, lw=0.8, zorder=1)
            ax.set_xticks(range(len(IDS)), [f"S{j}" for j in IDS])
            ax.set_xlim(-0.6, len(IDS) - 0.4)
            ax.grid(True, axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{n} sensors" + (" (same runs as layouts L0 to L9)" if n == COUNTS[-1] else ""), fontsize=10.5, loc="left", color=INK)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("error of c, (c - 0.8) / 0.8 [%]")
        fig.legend(handles=[dot(mfc=COL["A"], mec="white", label="Model A (v0 = 0 known)"), dot(mfc=COL["B"], mec="white", label="Model B (v0 unknown)")]
                   + [plt.Line2D([], [], ls="", marker=SHAPE[s], ms=6, mfc=INK2, mec="white", label=f"training seed {s}") for s in range(SEED + 1)]
                   + [dot(mfc="white", mec=INK2, mew=1.2, label="open: c still moving (last third of Adam > 0.0029)")],
                   loc="lower center", bbox_to_anchor=(0.52, 0.045), ncol=5 if SEED == 1 else 4, frameon=False, fontsize=9, columnspacing=1.5, handletextpad=0.4)
        fig.suptitle(f"Stage 4, nested layouts: signed error of c for each series with training seeds 0 to {SEED} (descriptive; the y scales differ)", fontsize=11.5, y=0.95, color=INK)
        fig.text(0.52, 0.022, "A line joins the seeds of one series and one model. From panel to panel the same series keeps its sensors and gets more. S2 budget, noise 1 %, one noise field.",
                 ha="center", fontsize=8.5, color=INK2)
        out = os.path.join(HERE, "..", "figures", "stage4", f"stage4_nested_s0_s{SEED}_c_by_series.png")
        fig.savefig(out, dpi=150)
        print("저장:", os.path.normpath(out))
    sys.exit(0)

print("=" * 100)
print("[0] 저장소 파일과 로컬 원본")
if HAVE_LOCAL:
    for name, conv in [(f"stage4_runs_{HASH}.csv", False), (f"stage4_summary_{HASH}.json", True)] + [(f"local_logs/{x}", False) for x in WORKER_LOGS + [ANALYSIS_LOG]]:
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
want = {(n, j, m) for n in OWN for j in IDS for m in MODELS}
print(f"  nested_s{SEED} 의 행 {len(g)} | 실행 id 서로 다름 {len({r['experiment_id'] for r in g})} | 빠진 실행 {sorted(want - set(BLOCK)) or '없음'}"
      f" | 계획에 없는 실행 {sorted(set(BLOCK) - want) or '없음'}")
print("  설정 해시", dict(Counter(r["config_hash"] for r in g)), "| 학습 seed", dict(Counter(r["training_seed"] for r in g)),
      "| 데이터 seed", dict(Counter(r["data_seed"] for r in g)), "| 잡음", dict(Counter(r["noise"] for r in g)))
print("  학습 길이", dict(Counter((r["budget"], r["adam_steps"], r["lr_end"], r["c_warmup"], r["n_f"]) for r in g)))
print("  환경", dict(Counter((r["device"], r["gpu_name"], r["torch_version"]) for r in g)))
print("  상태", dict(Counter(r["convergence_status"] for r in g)), "| 오류 문장이 있는 행", sum(bool(r["error_message"].strip()) for r in g))
print(f"  c_raw > 0: {sum(f(r['c_raw']) > 0 for r in g)}/{len(g)} | 부호가 바뀐 횟수 {dict(Counter(r['sign_flips'] for r in g))}"
      f" | c_raw == c_adam_end {sum(f(r['c_raw']) == f(r['c_adam_end']) for r in g)}/{len(g)}"
      f" | E_c 식과 같음 {sum(abs(ec(f(r['c_raw'])) - f(r['E_c'])) <= 1e-12 for r in g)}/{len(g)}")
pairs = [(BLOCK[(n, j, "A")], BLOCK[(n, j, "B")]) for n in OWN for j in IDS]
print("  A/B 짝: 배치 해시, 학습 seed, 데이터 seed, 잡음이 모두 같은 짝",
      sum(all(a[c] == b[c] for c in ("layout_hash", "training_seed", "data_seed", "noise")) for a, b in pairs), "/", len(pairs))
print("  표시(flags):", dict(Counter(r["flags"] or "없음" for r in g)))
same = ("config_hash", "budget", "adam_steps", "lr_end", "c_warmup", "n_f", "data_seed", "noise", "training_seed", "gpu_name", "torch_version")
print(f"  36개(독립 배치의 실행)와 설정, 자료, seed, 환경이 같은 실행 {sum(all(BLOCK[(n, j, m)][c] == run(SEED, 36, j, m)[c] for c in same) for n, j, m in BLOCK)}/{len(BLOCK)}")
hashes = {r["layout_hash"] for r in g}
print(f"  서로 다른 nested 배치 {len(hashes)}개, 그 가운데 독립 배치 60개와 같은 배치 {len(hashes & {r['layout_hash'] for r in IND.values()})}개")
if HAVE_LOCAL:
    with open(os.path.join(LOCAL, "layouts.json"), encoding="utf-8") as fh:
        J = json.load(fh)
    pts = lambda k: list(zip(J[k]["ix"], J[k]["iy"]))
    inside = sum(set(pts(f"nested{n}_S{j}")) <= set(pts(f"random36_L{j}")) for n in OWN for j in IDS)
    chain = sum(pts(f"nested{b}_S{j}")[:a] == pts(f"nested{a}_S{j}") for a, b in zip(OWN, OWN[1:]) for j in IDS)
    used = sum(r["layout_hash"] == J[r["layout_key"]]["layout_hash"] for r in g + [run(SEED, 36, j, m) for j in IDS for m in MODELS])
    print(f"  배치(layouts.json): 같은 번호의 36개 독립 배치 안에 있는 nested 배치 {inside}/50 | 앞 개수의 센서를 그대로 품은 이웃 {chain}/40 | 실행의 배치 해시가 여기와 같음 {used}/{len(g) + 20}")

print("=" * 100)
clog = {(int(r["sensor_count"]), int(r["layout_key"].split("_S")[1]), r["model"]): r for r in load_csv(os.path.join(S4, CLOG))}
print("[2] 같은 계산인지: 도중에 멈춘 실행과, 그 실행을 처음부터 다시 돌린 것 (로그에 500걸음마다 찍힌 손실과 c, 글자 그대로)")
print(f"  c 경로 CSV {len(clog)}줄 | c15000 == stage4_runs 의 c_raw {sum(f(clog[k][f'c{K15}']) == f(BLOCK[k]['c_raw']) for k in BLOCK)}/{len(BLOCK)}")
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
logged = [x for name in WORKER_LOGS for x in worker_runs(name)]
print(f"  프로세스 로그의 실행 {len(logged)}개, 끝까지 돈 것 {sum(x[2] for x in logged)}개, 결과 표에 있는 것 {len({x[0] for x in logged} & {r['experiment_id'] for r in g})}개")
if HAVE_LOCAL:
    own = 0
    for k in BLOCK:
        h = npz(BLOCK[k])
        own += all(repr(float(h["c"][s - 1])) == clog[k][f"c{s}"] for s in STEPS)
    print(f"  c 경로 CSV 가 학습 기록(npz)과 같은 실행 {own}/{len(BLOCK)}")

print("=" * 100)
print(f"[3] E_c [%] (계열 10개, 학습 seed {SEED} 하나. 36개는 독립 배치의 실행. * 는 예산 민감 표시)")
E = {(n, m): val(n, m, "E_c") for n in COUNTS for m in MODELS}
C = {(n, m): val(n, m, "c_raw") for n in COUNTS for m in MODELS}
D3 = {(n, m): val(n, m, "c_change_last_third") for n in COUNTS for m in MODELS}
star = lambda n, m, j: "*" if abs(D3[(n, m)][j]) > FLAG_TOL else " "
for m in MODELS:
    print(f"  Model {m}  " + "  ".join(f"{n:>7d} " for n in COUNTS) + "  |  c: " + "  ".join(f"{n:>6d}" for n in COUNTS))
    for j in IDS:
        print(f"  S{j}       " + "  ".join(f"{E[(n, m)][j]:7.3f}{star(n, m, j)}" for n in COUNTS) + "  |     " + "  ".join(f"{C[(n, m)][j]:.4f}" for n in COUNTS))
print("  개수 모델 | 중앙값   사분위 (Q1 ~ Q3)     IQR  |  평균   표준편차 | 최소 ~ 최대       | c < 0.8 | Adam 마지막 3분의 1 에 c 가 커진 실행")
for n in COUNTS:
    for m in MODELS:
        e, c, d = E[(n, m)], C[(n, m)], D3[(n, m)]
        q1, q3 = np.percentile(e, [25, 75])
        print(f"  {n:4d}  {m}   | {np.median(e):6.2f}   {q1:6.2f} ~ {q3:6.2f}   {q3 - q1:6.2f} | {e.mean():6.2f}   {e.std(ddof=1):6.2f}  | "
              f"{e.min():6.3f} ~ {e.max():6.2f} |  {int((c < C_TRUE).sum()):2d}/10  | {int((d > 0).sum()):2d}/10")
for ns in ((12, 16, 24), (16, 24)):
    print(f"  {', '.join(map(str, ns))}개 {20 * len(ns)}회: c < 0.8 {sum(int((C[(n, m)] < C_TRUE).sum()) for n in ns for m in MODELS)}/{20 * len(ns)} | c 가 0.8 위인 실행",
          [(f"{n}개 S{j} {m}", round(float(C[(n, m)][j]), 4)) for n in ns for j in IDS for m in MODELS if C[(n, m)][j] >= C_TRUE])
print("  부호 있는 오차 (c - 0.8)/0.8 [%] 의 중앙값:", ", ".join(f"{n}{m} {np.median(signed(C[(n, m)])):+.2f}" for n in COUNTS for m in MODELS))
print("  |Adam 마지막 3분의 1 의 c 변화| 의 중앙값:", ", ".join(f"{n}{m} {np.median(np.abs(D3[(n, m)])):.4f}" for n in COUNTS for m in MODELS))

print("=" * 100)
print("[4] 같은 계열에서 센서를 더할 때 (더한 뒤 - 앞. E_c 는 %p)")
STEP = list(zip(COUNTS, COUNTS[1:]))
U = {(n, m): val(n, m, "relative_L2_error") for n in COUNTS for m in MODELS}
U0 = {(n, m): val(n, m, "initial_displacement_error") for n in COUNTS for m in MODELS}
print("  모델   개수    | E_c 가 준 계열 | 변화의 중앙값   최소 ~ 최대       | c 가 작아진 계열 | c 가 0.8 위에서 아래로 넘어간 계열 | 파동장 오차가 준 계열, 초기 변위 오차가 준 계열")
for m in MODELS:
    for a, b in STEP + [(4, 36), (8, 36), (12, 24), (12, 36)]:
        d = E[(b, m)] - E[(a, m)]
        cross = (C[(a, m)] >= C_TRUE) & (C[(b, m)] < C_TRUE)
        print(f"  {m}    {a:2d} -> {b:2d}  | {int((d < 0).sum()):2d}/10          | {np.median(d):+7.2f}   {d.min():+7.2f} ~ {d.max():+6.2f} | {int((C[(b, m)] < C[(a, m)]).sum()):2d}/10            | "
              f"{int(cross.sum()):2d}/10                              | {int((U[(b, m)] < U[(a, m)]).sum()):2d}/10, {int((U0[(b, m)] < U0[(a, m)]).sum()):2d}/10")
fell = lambda X, m: sum(int((X[(b, m)] < X[(a, m)]).sum()) for a, b in STEP)
print("  이웃한 개수 사이 50곳(계열 10개 x 5)에서 준 곳: " + " | ".join(f"Model {m}: E_c {fell(E, m)}, 파동장 오차 {fell(U, m)}, 초기 변위 오차 {fell(U0, m)}" for m in MODELS))
up = [(m, a, b, j) for m in MODELS for a, b in STEP for j in IDS if E[(b, m)][j] > E[(a, m)][j]]
print(f"  이웃한 개수 사이에서 E_c 가 커진 곳 {len(up)}/{len(STEP) * 20} (Model A {sum(u[0] == 'A' for u in up)}/50, Model B {sum(u[0] == 'B' for u in up)}/50). * 는 예산 민감 표시")
for m, a, b, j in up:
    print(f"    {m} S{j} {a:2d} -> {b:2d}: E_c {E[(a, m)][j]:5.2f}{star(a, m, j)} -> {E[(b, m)][j]:5.2f}{star(b, m, j)} ({E[(b, m)][j] - E[(a, m)][j]:+.2f}) | c {C[(a, m)][j]:.4f} -> {C[(b, m)][j]:.4f}")
size = [E[(b, m)][j] - E[(a, m)][j] for m, a, b, j in up]
print(f"  그 크기: 중앙값 {np.median(size):+.2f}, 최대 {max(size):+.2f}%p, 0.2%p 이하 {sum(x <= 0.2 for x in size)}, 1%p 넘음 {sum(x > 1 for x in size)}")
print(f"  더한 쪽에 표시가 있는 곳 {sum(star(b, m, j) == '*' for m, a, b, j in up)}, 앞쪽에 표시가 있는 곳 {sum(star(a, m, j) == '*' for m, a, b, j in up)}"
      f" | 더한 쪽의 c 가 더 작은 곳 {sum(bool(C[(b, m)][j] < C[(a, m)][j]) for m, a, b, j in up)}, 더한 쪽의 c 가 0.8 아래인 곳 {sum(bool(C[(b, m)][j] < C_TRUE) for m, a, b, j in up)}"
      f" (그 가운데 앞쪽은 0.8 위였던 곳 {sum(bool(C[(b, m)][j] < C_TRUE <= C[(a, m)][j]) for m, a, b, j in up)})")
print(f"  그 {len(up)}곳에서 파동장 오차가 준 곳 {sum(bool(U[(b, m)][j] < U[(a, m)][j]) for m, a, b, j in up)}, 초기 변위 오차가 준 곳 {sum(bool(U0[(b, m)][j] < U0[(a, m)][j]) for m, a, b, j in up)}")
print("  더할 때마다 E_c 가 줄기만 한 계열:", ", ".join(f"Model {m} " + (" ".join(f"S{j}" for j in IDS if all(E[(b, m)][j] < E[(a, m)][j] for a, b in STEP)) or "없음") for m in MODELS))
print("  E_c 가 가장 작은 개수 (계열 10개에서 센 수): " + " | ".join(f"Model {m} " + ", ".join(
    f"{n}개 {k}" for n, k in zip(COUNTS, np.bincount(np.array([E[(n, m)] for n in COUNTS]).argmin(0), minlength=len(COUNTS)))) for m in MODELS))

print("=" * 100)
print(f"[5] 같은 개수, 같은 학습 seed {SEED} 의 독립 배치 10개와 비교 (36개는 같은 실행이라 뺀다)")
print("  개수 모델 | 중앙값: nested, 독립 | 최소 ~ 최대: nested | 독립              | E_c > 5%: nested, 독립 | 부호 있는 오차의 중앙값: nested, 독립 | c < 0.8: nested, 독립")
for n in OWN:
    for m in MODELS:
        e, q, c, p = E[(n, m)], ind(n, m, "E_c"), C[(n, m)], ind(n, m, "c_raw")
        print(f"  {n:4d}  {m}   | {np.median(e):6.2f}, {np.median(q):6.2f}       | {e.min():6.2f} ~ {e.max():5.2f}      | {q.min():6.2f} ~ {q.max():5.2f}    | {int((e > 5).sum()):2d}, {int((q > 5).sum()):2d}                 | "
              f"{np.median(signed(c)):+6.2f}, {np.median(signed(p)):+6.2f}                        | {int((c < C_TRUE).sum()):2d}, {int((p < C_TRUE).sum()):2d}")
print("  배치를 새로 뽑을 때와 seed 를 바꿀 때: nested 의 중앙값이 독립 배치 10개의 중앙값 다섯 개(seed 0 ~ 4)의 범위 안에 드는지")
for n in OWN:
    out = []
    for m in MODELS:
        med = [float(np.median(ind(n, m, "E_c", s))) for s in range(5)]
        x = float(np.median(E[(n, m)]))
        out.append(f"{m} {x:6.2f} (독립 {span(med)}, {'안' if min(med) <= x <= max(med) else '밖'})")
    print(f"  {n:4d}개: " + " | ".join(out))
print("  센서 4개에서 c > 1.2 인 실행 (nested 는 이 seed, 독립 배치는 seed 0 ~ 4 모두): c, E_c, 같은 배치의 다른 모델의 E_c, 전체 손실, 센서 손실/잡음 분산, 마지막 3분의 1 의 변화")
for name, src in ((f"nested seed {SEED}", {k: r for k, r in NEST.items() if k[0] == SEED}), ("독립", IND)):
    for k, r in sorted(src.items()):
        if k[1] == 4 and f(r["c_raw"]) > 1.2:
            other = src[(*k[:3], "B" if k[3] == "A" else "A")]
            print(f"    {name}{'' if name != '독립' else f' seed {k[0]}'} {'S' if name != '독립' else 'L'}{k[2]} {k[3]}: {f(r['c_raw']):.4f} {f(r['E_c']):5.2f}%{'*' if moving(r) else ' '} (다른 모델 {f(other['E_c']):5.2f}%) "
                  f"{f(r['total_loss']):.2e} {f(r['data_misfit_ratio']):.3f} {f(r['c_change_last_third']):+.5f}")
rest = [f(BLOCK[(4, j, "A")]["total_loss"]) for j in IDS if f(BLOCK[(4, j, "A")]["c_raw"]) <= 1.2]
print(f"    4개 A 의 전체 손실: 나머지 {len(rest)}개 계열(c 가 1.2 이하) {min(rest):.2e} ~ {max(rest):.2e} (배치가 달라 참고로만 견준다)")

print("=" * 100)
print("[6] A - B (E_c, %p. 같은 배치, 같은 seed 의 짝)")
AB = {n: E[(n, "A")] - E[(n, "B")] for n in COUNTS}
print("  계열   " + "  ".join(f"{n:>7d}" for n in COUNTS))
for j in IDS:
    print(f"  S{j}     " + "  ".join(f"{AB[n][j]:+7.2f}" for n in COUNTS))
print("  개수 | 중앙값   사분위 (Q1 ~ Q3)     | 최소 ~ 최대         | A 가 작은 배치 | 독립 배치: 중앙값, A 가 작은 배치")
for n in COUNTS:
    q1, q3 = np.percentile(AB[n], [25, 75])
    d = ind(n, "A", "E_c") - ind(n, "B", "E_c")
    print(f"  {n:4d} | {np.median(AB[n]):+6.2f}   {q1:+7.2f} ~ {q3:+6.2f}   | {AB[n].min():+7.2f} ~ {AB[n].max():+6.2f}   | {int((AB[n] < 0).sum()):2d}/10          | {np.median(d):+6.2f}, {int((d < 0).sum()):2d}/10")

print("  A 의 오차가 작은 배치 (10개 중), 파동장 / 초기 변위: nested | 독립 배치")
for n in COUNTS:
    less = lambda get: " / ".join(f"{int((get(n, 'A', c) < get(n, 'B', c)).sum()):2d}" for c in ("relative_L2_error", "initial_displacement_error"))
    print(f"  {n:4d} | {less(val)} | {less(ind)}")

print("=" * 100)
print(f"[7] 예산 민감 표시 (|c_change_last_third| > {FLAG_TOL}, 실행 전에 정함. 빼지 않는다) 와 c_not_settled")
mine = {(n, m): int((np.abs(D3[(n, m)]) > FLAG_TOL).sum()) for n in OWN for m in MODELS}
settle = {(n, m): sum("c_not_settled" in BLOCK[(n, j, m)]["flags"] for j in IDS) for n in OWN for m in MODELS}
print("  개수 모델 | 표시: nested, 독립 | c_not_settled")
for n in OWN:
    for m in MODELS:
        print(f"  {n:4d}  {m}   | {mine[(n, m)]:2d}/10, {int((np.abs(ind(n, m, 'c_change_last_third')) > FLAG_TOL).sum()):2d}/10     | {settle[(n, m)]:2d}/10")
print(f"  모두: 표시 {sum(mine.values())}/{len(BLOCK)}, c_not_settled {sum(settle.values())}/{len(BLOCK)}"
      f" | 4, 8개 {sum(mine[(n, m)] for n in (4, 8) for m in MODELS)}/40, 12, 16개 {sum(mine[(n, m)] for n in (12, 16) for m in MODELS)}/40, 24개 {sum(mine[(24, m)] for m in MODELS)}/20")
print("  c_not_settled 인 실행:", ", ".join(f"{n}개 S{j} {m} (E_c {f(r['E_c']):.2f}%, 변화 {f(r['c_change_last_third']):+.4f})" for (n, j, m), r in sorted(BLOCK.items()) if "c_not_settled" in r["flags"]) or "없음")
print("  12개 이상에서 표시가 있는 실행, 그리고 기준에 가까운 실행 (변화의 크기 0.0025 이상): c, E_c, 마지막 3분의 1 의 변화")
for (n, j, m), r in sorted(BLOCK.items()):
    if n >= 12 and abs(f(r["c_change_last_third"])) >= 0.0025:
        print(f"    {n}개 S{j} {m}: c {f(r['c_raw']):.4f}, E_c {f(r['E_c']):.2f}%, 변화 {f(r['c_change_last_third']):+.5f}{'*' if moving(r) else ''} {r['flags']}")
LOGTXT = open(os.path.join(S4, "local_logs", ANALYSIS_LOG), encoding="utf-8", newline="").read().replace("\r\n", "\n")
cum = {(n, m): sum(int((np.abs(val(n, m, "c_change_last_third", s)) > FLAG_TOL).sum()) for s in range(SEED + 1)) for n, m in mine}
cell13 = {(int(a), b): int(c) for a, b, c in re.findall(rf"^\s*nested\s+(\d+)\s+([AB])\s+{10 * (SEED + 1)}\s+(\d+)\s*$", LOGTXT, flags=re.M)}
print(f"  Cell 13 의 표와 같은 칸 {sum(cell13.get(k) == v for k, v in cum.items())}/{len(cum)}"
      + ("" if SEED == 0 else f" (Cell 13 은 seed 를 나누지 않으므로 seed 0 ~ {SEED} 을 더해 비교. 모두 {sum(cum.values())}/{len(BLOCK) * (SEED + 1)})"))

print("=" * 100)
print("[8] c 의 경로 (500걸음마다의 기록, c 고정이 풀린 뒤인 2,500걸음부터). 오차 = (c - 0.8)/0.8 [%], 계열 10개의 중앙값")
path = {k: {t: f(r[f"c{t}"]) for t in STEPS} for k, r in clog.items()}
if SEED == 0:                           # seed 0 의 L0 은 첫 묶음 (한 줄에 한 걸음)
    for r in load_csv(os.path.join(S4, f"stage4_first_c_log500_{HASH}_rtx2080.csv")):
        if r["budget"] == S2 and int(r["sensor_count"]) == 36:
            path.setdefault((36, 0, r["model"]), {})[int(r["step"])] = f(r["c"])
for r in load_csv(os.path.join(S4, f"stage4_ind_s{SEED}_c_log500_{HASH}.csv")):
    if int(r["sensor_count"]) == 36:
        path[(36, int(r["layout_key"].split("_L")[1]), r["model"])] = {t: f(r[f"c{t}"]) for t in STEPS}
print(f"  경로의 끝이 stage4_runs 의 c_raw 와 같은 실행 {sum(p[K15] == f(run(SEED, *k)['c_raw']) for k, p in path.items())}/{len(path)}")
steps = np.array([t for t in STEPS if t >= 2500])
print("  개수 모델 | 가장 낮은 c: 걸음, 오차 | 5,000걸음, 10,000걸음, 끝(15,000)의 오차 | 10,000걸음 전에 가장 낮은 실행, 끝이 그보다 위인 실행")
for n in COUNTS:
    for m in MODELS:
        c = np.array([[path[(n, j, m)][t] for t in steps] for j in IDS])
        at, pc = steps[c.argmin(1)], signed(c)
        print(f"  {n:4d}  {m}   |   {np.median(at):6.0f}   {np.median(pc.min(1)):+6.2f}     |   {np.median(pc[:, steps == 5000]):+6.2f}   {np.median(pc[:, steps == K10]):+6.2f}   {np.median(pc[:, -1]):+6.2f}"
              f"                    | {int((at < K10).sum()):2d}/10, {int((c[:, -1] > c.min(1)).sum()):2d}/10")

print("=" * 100)
print("[9] 그 밖의 지표 (배치 10개의 중앙값: nested | 같은 seed 의 독립 배치)")
cols = [("relative_L2_error", "파동장 E_u"), ("initial_displacement_error", "초기 변위"), ("initial_velocity_error", "초기 속도 E_v"), ("data_misfit_ratio", "센서 손실/잡음 분산")]
print("  개수 모델 | " + " | ".join(f"{h:^17s}" for _, h in cols))
for n in COUNTS:
    for m in MODELS:
        print(f"  {n:4d}  {m}   | " + " | ".join(f"{np.median(val(n, m, c)):7.3f} | {np.median(ind(n, m, c)):7.3f}" for c, _ in cols))

print("=" * 100)
print("[10] 시간 (프로세스 2개)")
ends = sorted((datetime.datetime.fromisoformat(r["timestamp"]), f(r["wall_time"]), r["model"]) for r in g)
edges = [T.min] + INFO["cuts"] + [T.max]
total = 0.0
for i, (lo, hi) in enumerate(zip(edges, edges[1:]), 1):
    part = [x for x in ends if lo <= x[0] < hi]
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
print(f"  학습한 시간 {total / 3600:.2f}시간 | 처리량 {len(g) / (total / 3600):.2f}회/시간 = 프로세스 1개 ({60 / ((ONE_PROC['A'] + ONE_PROC['B']) / 2):.2f}회/시간) 의 "
      f"{len(g) / (total / 3600) / (60 / ((ONE_PROC['A'] + ONE_PROC['B']) / 2)):.2f}배")
blocks = {a: int(b) for a, b in re.findall(r"^\s*(?:-> )?(\w+)\s+(\d+)회\s+T4 약", LOGTXT, flags=re.M)}
left = {k: v for k, v in blocks.items() if k.startswith("nested_s") and int(k[8:]) > SEED}
print(f"  남은 묶음 {len(left)}개 {sum(left.values())}회: 묶음마다 {100 / 2 * pair / 60:.1f}시간, 모두 {sum(left.values()) / 2 * pair / 60:.0f}시간 ({sum(left.values()) / 2 * pair / 60 / 24:.1f}일, 쉬지 않고 돌릴 때)")
if HAVE_LOCAL:
    for name in INFO["gpu"]:
        with open(os.path.join(LOCAL, "local_logs", name), encoding="utf-8-sig") as fh:
            q = [r for r in csv.DictReader(fh)]
        u, mem = [f(r["gpu_util_pct"]) for r in q], [f(r["mem_used_MiB"]) for r in q]
        print(f"  GPU 기록 {name} (저장소에 넣지 않음): {len(q)}번, 사용률 평균 {np.mean(u):.1f}%, 메모리 최대 {max(mem):.0f} MiB")

if SEED >= 1:                           # 앞 묶음(nested_s0)의 출력이 바뀌지 않게 맨 뒤에 둔다. 36개는 독립 배치의 실행이라 (a), (c), (f), (g), (i) 에서 세지 않거나 따로 적는다
    SS = range(SEED + 1)
    join = lambda v, spec: " / ".join(format(x, spec) for x in v)
    cells = [(n, m) for n in COUNTS for m in MODELS]
    own = [(n, m) for n in OWN for m in MODELS]
    ES = {k: np.array([val(*k, "E_c", s) for s in SS]) for k in cells}                       # seed x 계열
    CS = {k: np.array([val(*k, "c_raw", s) for s in SS]) for k in cells}
    FS = {k: np.array([np.abs(val(*k, "c_change_last_third", s)) > FLAG_TOL for s in SS]) for k in cells}
    LS = {k: np.array([val(*k, "total_loss", s) for s in SS]) for k in cells}
    names = lambda js: " ".join(f"S{j}" for j in js) or "없음"
    pairs = [(a, b) for a in SS for b in SS if a < b]
    print("=" * 100)
    print(f"[11] seed 비교 (nested, 학습 seed {' / '.join(map(str, SS))}. 같은 계열, 같은 개수끼리. 배치, 자료, 잡음은 같고 초기 가중치, Fourier 행렬, 콜로케이션 점이 다르다. 기술 통계)")
    same = ("layout_hash", "config_hash", "budget", "adam_steps", "lr_end", "c_warmup", "n_f", "data_seed", "noise", "gpu_name", "torch_version")
    print("  배치, 설정, 자료, 환경이 seed 0 의 같은 실행과 같은 실행: " + ", ".join(f"seed {s} {sum(all(NEST[(s, *k)][c] == NEST[(0, *k)][c] for c in same) for k in BLOCK)}/{len(BLOCK)}" for s in SS if s))
    print("  (a) E_c [%] 의 중앙값과, 같은 계열에서 seed 에 따른 폭 (최대 - 최소, %p). IQR 은 계열 사이의 사분위 폭 (seed 마다 구해 평균)")
    print("  개수 모델 | 중앙값 | IQR | 폭의 중앙값, 최대 (계열) | 5%p 넘게 다른 계열")
    for k in cells:
        w = ES[k].max(0) - ES[k].min(0)
        iqr = np.mean([np.subtract(*np.percentile(x, [75, 25])) for x in ES[k]])
        print(f"  {k[0]:4d}  {k[1]}   | {join(np.median(ES[k], 1), '.2f')} | {iqr:.2f} | {np.median(w):.2f}, {w.max():.2f} (S{int(w.argmax())}) | {names(np.flatnonzero(w > 5))}")
    print("  (b) c 가 0.8 아래인 계열의 수와 부호 있는 오차 (c - 0.8)/0.8 의 중앙값 [%]")
    print("  개수 모델 | c < 0.8 | 모든 seed 에서 0.8 아래 | 부호 있는 오차의 중앙값")
    for k in cells:
        print(f"  {k[0]:4d}  {k[1]}   | {join((CS[k] < C_TRUE).sum(1), 'd')} | {int((CS[k] < C_TRUE).all(0).sum())}/10 | {join(np.median(signed(CS[k]), 1), '+.2f')}")
    for m in MODELS:
        c = np.array([np.median(signed(CS[(n, m)]), 1) for n in COUNTS[2:]])                 # 12개부터
        print(f"  Model {m}: 12개부터 센서가 많을수록 중앙값이 0 에 가까워지기만 하는 seed {names([]) if not any((np.diff(np.abs(c), axis=0) < 0).all(0)) else ', '.join(str(s) for s in SS if (np.diff(np.abs(c), axis=0) < 0).all(0)[s])}"
              f" | 12 -> 36개에서 c 가 커진 계열 {join((CS[(36, m)] > CS[(12, m)]).sum(1), 'd')}, E_c 가 준 계열 {join((ES[(36, m)] < ES[(12, m)]).sum(1), 'd')} (10개 중)")
    print("  (c) 뒤의 seed 에서 c 가 더 큰 계열의 수 (10개 중. a -> b 는 seed a 와 b)")
    print("  개수 모델 | " + ", ".join(f"{a} -> {b}" for a, b in pairs) + " | 부호 있는 오차의 변화의 중앙값 [%p] | 계열별 c 의 상관")
    more = {k: [int((CS[k][b] > CS[k][a]).sum()) for a, b in pairs] for k in cells}
    for k in cells:
        print(f"  {k[0]:4d}  {k[1]}   | " + ", ".join(f"{x:2d}" for x in more[k]) + " | " + ", ".join(f"{np.median(signed(CS[k][b]) - signed(CS[k][a])):+.2f}" for a, b in pairs)
              + " | " + ", ".join(f"{np.corrcoef(CS[k][a], CS[k][b])[0, 1]:+.2f}" for a, b in pairs))
    for i, (a, b) in enumerate(pairs):
        k = min(cells, key=lambda k: np.corrcoef(CS[k][a], CS[k][b])[0, 1])
        j = int(np.abs(CS[k][a] - CS[k][b]).argmax())
        print(f"  {a} -> {b} 의 상관이 가장 낮은 칸 {k[0]}{k[1]} {np.corrcoef(CS[k][a], CS[k][b])[0, 1]:+.2f}: 가장 크게 달라진 S{j} 를 빼면 {np.corrcoef(np.delete(CS[k][a], j), np.delete(CS[k][b], j))[0, 1]:+.2f}")
    for ns in ((4, 8), (12, 16), (24,), tuple(OWN)):
        ks = [k for k in own if k[0] in ns]
        print(f"  {', '.join(map(str, ns))}개 {10 * len(ks)}쌍: " + ", ".join(f"{a} -> {b} {sum(more[k][i] for k in ks)}" for i, (a, b) in enumerate(pairs)))
    print("  (d) 이웃한 개수 사이에서 E_c 가 커진 계열 (10개 중). 겹칠 수 = seed 마다의 수만 맞고 계열은 제멋대로일 때 모든 seed 에서 커질 계열의 기대값")
    print("  모델   개수    | seed 마다 | 모든 seed 에서 커진 계열 (겹칠 수) | 모든 seed 에서 준 계열의 수 | 변화의 중앙값 [%p]")
    RISE = {(m, a, b): ES[(b, m)] > ES[(a, m)] for m in MODELS for a, b in STEP}
    for (m, a, b), r in RISE.items():
        print(f"  {m}    {a:2d} -> {b:2d}  | {join(r.sum(1), 'd')} | {int(r.all(0).sum())}: {names(np.flatnonzero(r.all(0)))} ({10 * np.prod(r.mean(1)):.1f}) | {int((~r).all(0).sum())} | "
              f"{join(np.median(ES[(b, m)] - ES[(a, m)], 1), '+.2f')}")
    allup = [(m, a, b, j) for (m, a, b), r in RISE.items() for j in np.flatnonzero(r.all(0))]
    print(f"  모두 (100곳): 커진 곳 {join([sum(int(r[s].sum()) for r in RISE.values()) for s in SS], 'd')} | 모든 seed 에서 커진 곳 {len(allup)} (겹칠 수 {sum(10 * np.prod(r.mean(1)) for r in RISE.values()):.1f}),"
          f" 모든 seed 에서 준 곳 {sum(int((~r).all(0).sum()) for r in RISE.values())}, seed 에 따라 갈린 곳 {sum(int((r.any(0) & ~r.all(0)).sum()) for r in RISE.values())}")
    big = [[(m, a, b, j) for (m, a, b), r in RISE.items() for j in IDS if (ES[(b, m)] - ES[(a, m)])[s, j] > 1] for s in SS]
    print("  1%p 넘게 커진 곳 가운데 모든 seed 에서 커진 곳: " + ", ".join(f"seed {s} {sum(x in allup for x in big[s])}/{len(big[s])}" for s in SS)
          + " | 아닌 곳 " + (", ".join(f"seed {s} {m} S{j} {a} -> {b}개 ({join((ES[(b, m)] - ES[(a, m)])[:, j], '+.2f')})" for s in SS for m, a, b, j in big[s] if (m, a, b, j) not in allup) or "없음"))
    print(f"  모든 seed 에서 커진 {len(allup)}곳 가운데 더한 쪽의 c 가 모든 seed 에서 0.8 아래인 곳 {sum(bool((CS[(b, m)][:, j] < C_TRUE).all()) for m, a, b, j in allup)},"
          f" 더한 쪽에 예산 민감 표시가 있는 곳 {sum(bool(FS[(b, m)][:, j].any()) for m, a, b, j in allup)}")
    print("  모든 seed 에서 커진 곳의 증가 [%p] 와 더한 쪽의 c")
    for m, a, b, j in allup:
        print(f"    {m} S{j} {a:2d} -> {b:2d}: {join(ES[(b, m)][:, j] - ES[(a, m)][:, j], '+.2f')} | c {join(CS[(b, m)][:, j], '.4f')}")
    US = {k: np.array([val(*k, "relative_L2_error", s) for s in SS]) for k in cells}
    IS = {k: np.array([val(*k, "initial_displacement_error", s) for s in SS]) for k in cells}
    for name, X in (("파동장 오차", US), ("초기 변위 오차", IS)):
        bad = [(s, m, a, b, j) for s in SS for m in MODELS for a, b in STEP for j in IDS if X[(b, m)][s, j] >= X[(a, m)][s, j]]
        print(f"  {name}가 커진 곳 (100곳 중): {join([sum(x[0] == s for x in bad) for s in SS], 'd')} | " + (", ".join(f"seed {s} {m} S{j} {a} -> {b}개 ({X[(a, m)][s, j]:.3f} -> {X[(b, m)][s, j]:.3f})" for s, m, a, b, j in bad) or "없음"))
    print("  (e) 센서 4개: c > 1.2 인 계열, 오차가 가장 작은 세 계열 (작은 것부터)")
    for m in MODELS:
        print(f"  Model {m}: c > 1.2 " + " | ".join(f"seed {s} {names(np.flatnonzero(CS[(4, m)][s] > 1.2))}" for s in SS) + " || 가장 작은 셋 " + " | ".join(f"seed {s} {names(np.argsort(ES[(4, m)][s])[:3])}" for s in SS))
    logs = [{int(r["layout_key"].split("_S")[1]): r for r in load_csv(os.path.join(S4, f"stage4_nested_s{s}_c_log500_{HASH}.csv")) if r["sensor_count"] == "4" and r["model"] == "A"} for s in SS]
    for j in np.flatnonzero((CS[(4, "A")] > 1.2).any(0)):
        print(f"    S{j} A: c 2,500걸음 {join([f(q[j]['c2500']) for q in logs], '.4f')} -> 끝 {join(CS[(4, 'A')][:, j], '.4f')} | 마지막 3분의 1 의 변화 {join([f(run(s, 4, j, 'A')['c_change_last_third']) for s in SS], '+.4f')} | 전체 손실 {join(LS[(4, 'A')][:, j], '.2e')}")
    rest = [j for j in IDS if not (CS[(4, "A")][:, j] > 1.2).any()]
    print(f"    나머지 {len(rest)}개 계열의 c: 2,500걸음 -> 끝까지 내려온 폭 " + ", ".join(f"seed {s} {span([f(logs[s][j]['c2500']) - CS[(4, 'A')][s, j] for j in rest], 3)}" for s in SS))
    print("  (f) A - B (E_c, %p)")
    print("  개수 | 중앙값 | A 가 작은 계열 | 모든 seed 에서 A 가 작은 계열 | 부호가 모든 seed 에서 같은 계열 | 독립 배치의 중앙값 (같은 seed)")
    for n in COUNTS:
        d = ES[(n, "A")] - ES[(n, "B")]
        q = [np.median(ind(n, "A", "E_c", s) - ind(n, "B", "E_c", s)) for s in SS]
        print(f"  {n:4d} | {join(np.median(d, 1), '+.2f')} | {join((d < 0).sum(1), 'd')} | {int((d < 0).all(0).sum())}/10 | {int((np.sign(d) == np.sign(d[0])).all(0).sum())}/10 | {join(q, '+.2f')}")
    print("  A 의 파동장 / 초기 변위 오차가 작은 계열: " + ", ".join(f"{n}개 {join((US[(n, 'A')] < US[(n, 'B')]).sum(1), 'd')} ; {join((IS[(n, 'A')] < IS[(n, 'B')]).sum(1), 'd')}" for n in COUNTS))
    print("  (g) 예산 민감 표시")
    for k in own:
        print(f"  {k[0]:4d}  {k[1]}   | {join(FS[k].sum(1), 'd')} | 모든 seed 에서 {names(np.flatnonzero(FS[k].all(0)))}")
    print(f"  모두 (100회 중): {join([sum(int(FS[k][s].sum()) for k in own) for s in SS], 'd')} | 모든 seed 에서 {sum(int(FS[k].all(0).sum()) for k in own)}"
          f" | c_not_settled {join([sum('c_not_settled' in r['flags'] for k, r in NEST.items() if k[0] == s) for s in SS], 'd')}")
    print("  (h) 같은 계열의 seed 끼리: 전체 손실이 작은 쪽이 E_c 도 작은 짝 (손실은 seed 와 무관한 고정 평가점에서 잰 값. 상관없으면 반쯤)")
    for m in MODELS:
        print(f"  Model {m}: " + ", ".join(f"{n}개 {sum(int(((LS[(n, m)][a] < LS[(n, m)][b]) == (ES[(n, m)][a] < ES[(n, m)][b])).sum()) for a, b in pairs)}/{10 * len(pairs)}" for n in COUNTS)
              + " | 손실의 최대/최소의 중앙값 " + ", ".join(f"{n}개 {np.median(LS[(n, m)].max(0) / LS[(n, m)].min(0)):.2f}" for n in COUNTS))
    for s in SS:
        q = sorted((r for k, r in NEST.items() if k[0] == s), key=lambda r: -f(r["total_loss"]))
        tag = lambda r: f"{r['sensor_count']}개 S{r['layout_id']} {r['model']}"
        print(f"  seed {s}: 전체 손실이 가장 큰 셋 " + ", ".join(f"{tag(r)} {f(r['total_loss']):.2e}" for r in q[:3])
              + " | 센서 손실이 잡음 분산보다 큰 실행 " + (", ".join(f"{tag(r)} {f(r['data_misfit_ratio']):.3f}" for r in q if f(r["data_misfit_ratio"]) > 1) or "없음"))
    print("  손실이 가장 작은 seed (계열 10개에서 센 수): " + " | ".join(f"{n}{m} {join(np.bincount(LS[(n, m)].argmin(0), minlength=len(SS)), 'd')}" for n, m in cells))
    print("  (i) E_c 가 seed 에 따라 크게 다른 계열 (4, 8개는 5%p, 12개 이상은 1%p 넘게): c, E_c, 전체 손실, 센서 손실/잡음 분산, 마지막 3분의 1 의 변화 (* 는 예산 민감 표시)")
    for k in cells:
        for j in np.flatnonzero(np.ptp(ES[k], axis=0) > (5 if k[0] < 12 else 1)):
            print(f"    {k[0]}개 S{j} {k[1]}: " + " | ".join(f"seed {s} {CS[k][s, j]:.4f} {ES[k][s, j]:5.2f}%{'*' if FS[k][s, j] else ' '} {LS[k][s, j]:.2e} {f(run(s, k[0], j, k[1])['data_misfit_ratio']):.3f} "
                                                              f"{f(run(s, k[0], j, k[1])['c_change_last_third']):+.4f}" for s in SS)
                  + f" | 전체 손실의 최대/최소 {LS[k][:, j].max() / LS[k][:, j].min():.1f}")
    print("  (j) 같은 seed 의 독립 배치 10개와 E_c 의 중앙값을 견줄 때 어느 쪽이 큰지 (nested - 독립, %p)")
    way = {k: np.array([np.median(ES[k][s]) - np.median(ind(*k, "E_c", s)) for s in SS]) for k in own}
    print("  " + " | ".join(f"{n}{m} {join(v, '+.2f')}" for (n, m), v in way.items()))
    print(f"  모든 seed 에서 방향이 같은 칸 {sum(bool((np.sign(v) == np.sign(v[0])).all()) for v in way.values())}/{len(way)}")

if SEED >= 2:                           # seed 0 ~ K-1 에서 본 것이 seed K 에서 되풀이되는지 (보고서 5장에 이 묶음의 값을 보기 전에 적은 물음)
    print(f"  (k) 앞의 seed (0 ~ {SEED - 1}) 에서 본 것이 seed {SEED} 에서 되풀이되는지. 제멋대로일 때 = seed {SEED} 에서 커진 계열의 수만 맞고 계열은 무작위일 때의 기대값")
    spots = [(c, j) for c in RISE for j in IDS]                                               # c = (모델, 앞 개수, 뒤 개수)
    before = {x: [bool(RISE[x[0]][s, x[1]]) for s in SS[:-1]] for x in spots}
    now = {x: bool(RISE[x[0]][SEED, x[1]]) for x in spots}
    rate = {c: r[SEED].mean() for c, r in RISE.items()}
    alls, none = [x for x in spots if all(before[x])], [x for x in spots if not any(before[x])]
    split = [x for x in spots if any(before[x]) and not all(before[x])]
    print(f"    앞에서 모두 커진 {len(alls)}곳: 또 커진 곳 {sum(now[x] for x in alls)} (제멋대로일 때 {sum(rate[x[0]] for x in alls):.1f}) | 앞에서 모두 준 {len(none)}곳: 또 준 곳 {sum(not now[x] for x in none)}"
          f" (제멋대로일 때 {sum(1 - rate[x[0]] for x in none):.1f}) | 앞에서 갈린 {len(split)}곳: 커진 곳 {sum(now[x] for x in split)}")
    print(f"    커진 seed 의 수별로 센 곳 (0 ~ {SEED + 1}개): {join(np.bincount([sum(before[x]) + now[x] for x in spots], minlength=SEED + 2), 'd')} | 두 seed 씩 모두 커진 곳: "
          + ", ".join(f"{a} 와 {b} {sum(int((r[a] & r[b]).sum()) for r in RISE.values())}" for a, b in pairs))
    print(f"    모든 seed 에서 커진 곳이 있는 계열: {names(sorted({j for *_, j in allup}))}")
    print(f"    앞에서 모두 커졌는데 seed {SEED} 에서 준 곳: 변화 [%p] | 앞쪽의 c | 더한 쪽의 c")
    for (m, a, b), j in alls:
        if not now[((m, a, b), j)]:
            print(f"      {m} S{j} {a:2d} -> {b:2d}: {join(ES[(b, m)][:, j] - ES[(a, m)][:, j], '+.2f')} | {join(CS[(a, m)][:, j], '.4f')} | {join(CS[(b, m)][:, j], '.4f')}")
    fresh = [x for x in none if now[x]]
    if fresh:                           # seed 2 까지는 이런 곳이 없었다
        print(f"    앞에서 모두 줄었는데 seed {SEED} 에서 커진 곳: 변화 [%p] | 앞쪽의 c | 더한 쪽의 c")
        for (m, a, b), j in fresh:
            print(f"      {m} S{j} {a:2d} -> {b:2d}: {join(ES[(b, m)][:, j] - ES[(a, m)][:, j], '+.3f')} | {join(CS[(a, m)][:, j], '.4f')} | {join(CS[(b, m)][:, j], '.4f')}")
    ok = {(a, b): (LS[(4, "A")][a] < LS[(4, "A")][b]) == (ES[(4, "A")][a] < ES[(4, "A")][b]) for a, b in pairs}
    print("    4개 A 에서 전체 손실이 작은 seed 가 E_c 도 작은 계열: " + ", ".join(f"{a} 와 {b} {int(v.sum())}/10" + ("" if v.all() else f" (아닌 계열 {names(np.flatnonzero(~v))})") for (a, b), v in ok.items()))
    n, j, m = 8, 3, "B"                 # nested_s1 에서 센서를 더했는데 오차가 가장 크게 커진 실행
    print(f"    {n}개 S{j} {m} 의 c 경로 (걸음: " + ", ".join(map(str, range(2500, K15 + 1, 2500))) + ")")
    for s in SS:
        q = next(r for r in load_csv(os.path.join(S4, f"stage4_nested_s{s}_c_log500_{HASH}.csv")) if r["layout_key"] == f"nested{n}_S{j}" and r["model"] == m)
        print(f"      seed {s}: " + ", ".join(f"{f(q[f'c{t}']):.4f}" for t in range(2500, K15 + 1, 2500)) + f" | 전체 손실 {LS[(n, m)][s, j]:.2e}")
    s2 = [r for r in list(NEST.values()) + list(IND.values())]
    top = sorted(s2, key=lambda r: -abs(f(r["c_change_last_third"])))[:3]
    print(f"    마지막 3분의 1 에 c 가 가장 크게 움직인 실행 (독립 {len(IND)}회와 nested {len(NEST)}회 가운데): " + ", ".join(
        f"{'S' if r['design'] == 'nested' else 'L'}{r['layout_id']} {r['sensor_count']}개 {r['model']} seed {r['training_seed']} ({f(r['c_change_last_third']):+.4f})" for r in top))

if SEED >= 3:                           # seed 가 넷이 되면서 더한 것
    print(f"  (l) seed 0 ~ {SEED} 를 함께 본 것 (nested 100가지 = 개수 5 x 모델 2 x 계열 10. 36개는 넣지 않는다)")
    for ns in ((4,), (8,), (4, 8), (12, 16), (24,), tuple(OWN)):
        c = np.hstack([CS[k] for k in own if k[0] in ns])                                    # seed x 가지
        above, below = int((c[SEED] > c[:SEED].max(0)).sum()), int((c[SEED] < c[:SEED].min(0)).sum())
        print(f"    {', '.join(map(str, ns))}개 {c.shape[1]}가지: c 가 가장 큰 seed {join(np.bincount(c.argmax(0), minlength=SEED + 1), 'd')}, 가장 작은 seed {join(np.bincount(c.argmin(0), minlength=SEED + 1), 'd')}"
              f" | seed {SEED} 의 c 가 앞의 seed 모두보다 큰 것 {above}, 모두보다 작은 것 {below}, 그 사이 {c.shape[1] - above - below}")
    print("    E_c 의 중앙값이 가장 작은 seed, 가장 큰 seed: " + ", ".join(f"{n}{m} {int(np.median(ES[(n, m)], 1).argmin())} {int(np.median(ES[(n, m)], 1).argmax())}" for n, m in cells))
    corr = lambda k, js: [np.corrcoef(CS[k][a][js], CS[k][b][js])[0, 1] for a, b in pairs]
    for k in cells:
        if min(corr(k, range(10))) < 0.7:                                                      # 상관이 낮은 칸에서 seed 에 따라 가장 크게 벌어진 계열 하나를 빼 본다
            j = int(np.ptp(CS[k], axis=0).argmax())
            print(f"    계열별 c 의 상관이 낮은 칸 {k[0]}{k[1]}: {join(corr(k, range(10)), '+.2f')} -> 가장 크게 벌어진 S{j} 를 빼면 {join(corr(k, [i for i in range(10) if i != j]), '+.2f')}")
    print("    이웃한 개수 사이 100곳에서 seed 를 하나씩 더할 때 (0, 0 ~ 1, ...): 모두 커진 곳 " + join([sum(int(r[:s + 1].all(0).sum()) for r in RISE.values()) for s in SS], "d")
          + " | 모두 준 곳 " + join([sum(int((~r[:s + 1]).all(0).sum()) for r in RISE.values()) for s in SS], "d"))
    tag = lambda k, j: f"{k[0]}개 S{j} {k[1]}"
    wide = [(k, j) for k in own for j in np.flatnonzero(np.ptp(ES[k], axis=0) > 5)]
    off = [x for x in wide if (np.argsort(ES[x[0]][:, x[1]]) != np.argsort(LS[x[0]][:, x[1]])).any()]
    print(f"    E_c 가 5%p 넘게 벌어진 {len(wide)}가지 (10%p 넘게 {sum(bool(np.ptp(ES[k][:, j]) > 10) for k, j in wide)}가지: {', '.join(tag(k, j) for k, j in wide if np.ptp(ES[k][:, j]) > 10)})")
    print(f"      전체 손실이 작은 차례와 E_c 가 작은 차례가 같은 것 {len(wide) - len(off)}. 아닌 것: " + (", ".join(f"{tag(k, j)} (E_c 차례 {join(np.argsort(ES[k][:, j]), 'd')}, 손실 차례 {join(np.argsort(LS[k][:, j]), 'd')})" for k, j in off) or "없음"))
    print(f"      모든 seed 에 예산 민감 표시가 있는 것 {sum(bool(FS[k][:, j].all()) for k, j in wide)}. 아닌 것: " + (", ".join(f"{tag(k, j)} (표시가 있는 seed {join(np.flatnonzero(FS[k][:, j]), 'd')})" for k, j in wide if not FS[k][:, j].all()) or "없음"))
    print(f"      E_c 가 가장 큰 seed: {join(np.bincount([int(ES[k][:, j].argmax()) for k, j in wide], minlength=SEED + 1), 'd')} | seed {SEED} 이 아닌 것: "
          + (", ".join(f"{tag(k, j)} (seed {int(ES[k][:, j].argmax())})" for k, j in wide if ES[k][:, j].argmax() != SEED) or "없음"))
    still = {(k, j): ES[k][~FS[k][:, j], j] for k, j in wide}
    print("      표시가 없는 seed 끼리만 견줘도 5%p 넘게 다른 것: " + (", ".join(f"{tag(*x)} ({join(v, '.2f')}%)" for x, v in still.items() if len(v) > 1 and np.ptp(v) > 5) or "없음"))
    print(f"    4개 A 에서 seed {SEED} 이 든 짝 가운데 전체 손실이 작은 쪽이 E_c 도 작은 것 {sum(int(v.sum()) for (a, b), v in ok.items() if b == SEED)}/{10 * SEED}")
    by = [{(r["layout_key"], r["model"]): r for r in load_csv(os.path.join(S4, f"stage4_nested_s{s}_c_log500_{HASH}.csv"))} for s in SS]
    grid = range(2500, K15 + 1, 500)
    far = {j: [max(abs(f(by[s][(f"nested4_S{j}", "A")][f"c{t}"]) - f(by[s][(f"nested4_S{j}", "A")][f"c{K15}"])) for t in grid) for s in SS] for j in range(10) if (CS[(4, "A")][:, j] > 1.2).all()}
    print("    4개 A 에서 모든 seed 에 c 가 1.2 위인 계열: 2,500걸음부터의 c 가 끝값에서 가장 멀었던 폭 " + ", ".join(f"S{j} {join(v, '.4f')}" for j, v in far.items()))
    for n, j, m in ((4, 3, "A"), (4, 3, "B"), (8, 6, "A"), (8, 9, "A")):
        print(f"    {tag((n, m), j)} 의 c 경로 (걸음: " + ", ".join(map(str, range(2500, K15 + 1, 2500))) + "): "
              + " | ".join(f"seed {s} " + ", ".join(f"{f(by[s][(f'nested{n}_S{j}', m)][f'c{t}']):.4f}" for t in range(2500, K15 + 1, 2500)) for s in SS))
    top = sorted(s2, key=lambda r: -f(r["total_loss"]))[:4]
    print(f"    전체 손실이 가장 큰 실행 (독립 {len(IND)}회와 nested {len(NEST)}회 가운데): " + ", ".join(
        f"{'S' if r['design'] == 'nested' else 'L'}{r['layout_id']} {r['sensor_count']}개 {r['model']} seed {r['training_seed']} ({f(r['total_loss']):.2e}, E_c {f(r['E_c']):.2f}%)" for r in top))
