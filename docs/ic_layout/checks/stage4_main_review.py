# 4단계 본 실험(독립 무작위 배치, S2) 묶음 검토. 보고서(4단계_본실험_묶음검토.md)에 쓴 ind_s0 의 수치를 저장소의 파일에서 다시 계산한다.
# 실행: python stage4_main_review.py [로컬 결과 폴더] > stage4_main_review_out.txt   (CPU, 몇 초. 학습은 하지 않는다. numpy 만 쓴다)
#   로컬 결과 폴더(기본 C:\PINNS\pinn_ic_layout)가 있으면 [0] 에서 저장소 파일이 원본과 같은지, [2] 에서 학습 기록 전체(npz)도 본다.
#   폴더가 없으면 그 부분만 건너뛴다.
# c 경로 CSV 만들기: python stage4_main_review.py [로컬 결과 폴더] --export-c-log
#   학습 기록(npz)에서 ind_s0 108회의 c (Adam 1걸음과 500걸음마다)를 꺼내 ../results/stage4/stage4_ind_s0_c_log500_1daae0a005.csv 로 쓴다.
#   노트북 Cell 14 가 conv_s0 에 대해 쓰는 파일과 같은 모양이고, training_seed 열만 더했다 (Cell 14 는 ind_s0 의 것을 쓰지 않는다).
# 그림 만들기: python stage4_main_review.py --fig  ->  ../figures/stage4/stage4_ind_s0_Ec_vs_count.png  (matplotlib 필요)
# 입력 (저장소, 모두 로컬 PC 의 RTX 2080 실행)
#   ../results/stage4/stage4_runs_1daae0a005.csv : Cell 14 가 저장한 4단계 결과. 묶음이 끝날 때마다 행이 늘어난다
#   ../results/stage4/stage4_ind_s0_c_log500_1daae0a005.csv : 위에서 만든 c 경로
#   ../results/stage4/stage4_conv_s0_c_log500_1daae0a005.csv : conv_s0 (30,000회) 의 c 경로
#   ../results/stage3_runs_8d941f680f.csv : 3단계 결과 30회 ([3] 에서 c 가 0.8 의 어느 쪽인지 견준다)
#   ../results/stage4/local_logs/run_20261223_151748.log : --analysis-only 의 로그 (Cell 4 의 묶음, Cell 13 의 예산 민감 표시와 비교)
# seed 하나라 기술 통계만 낸다. 사전 등록한 예측 P1 ~ P6 (4단계_배치수학지표.md 8장)은 seed 5개와 nested 가 끝난 뒤에 확인하므로 여기서 판정하지 않는다.
# CSV 는 csv 모듈과 float() 로 읽는다 (README "CSV를 읽는 방식"). timestamp 는 이 PC 의 시각이고 실행이 끝난 때다.
import csv, datetime, math, os, re, sys
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S4 = os.path.join(HERE, "..", "results", "stage4")
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
LOCAL = ARGS[0] if ARGS else r"C:\PINNS\pinn_ic_layout"
HAVE_LOCAL = os.path.isdir(LOCAL)
HASH = "1daae0a005"
C_TRUE = 0.8
FLAG_TOL = 0.0029                       # 노트북 Cell 1 의 BUDGET_SENS_TOL (실행 전에 정함)
COUNTS = [4, 8, 12, 16, 24, 36]
LAYOUTS = [f"L{j}" for j in range(10)]
MODELS = ("A", "B")
S2, L30 = "full_lr1e-4", "long30k"
K10, K15 = 10000, 15000
STEPS = [1] + list(range(500, K15 + 1, 500))
SEED = 0
CLOG = f"stage4_ind_s{SEED}_c_log500_{HASH}.csv"
ONE_PROC = {"A": 9.64, "B": 8.40}       # 프로세스 1개일 때의 S2 1회 [분] (4단계_conv_s0.md 표 1.2, 첫 묶음 12회)
ANALYSIS_LOG = "run_20261223_151748.log"
WORKER_LOGS = ["run_20261222_204059_w1of2.log", "run_20261222_204059_w2of2.log",
               "run_20261223_052207_w1of2.log", "run_20261223_052207_w2of2.log"]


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


RUNS = load_csv(os.path.join(S4, f"stage4_runs_{HASH}.csv"))
MAIN = {(int(r["sensor_count"]), layout(r), r["model"]): r for r in RUNS
        if r["design"] == "independent" and r["budget"] == S2 and int(r["training_seed"]) == SEED}
BLOCK = {k: r for k, r in MAIN.items() if k[1] != "L0"}        # ind_s0 = L1 ~ L9. L0 은 첫 묶음에서 돌았다
R30 = {(int(r["sensor_count"]), layout(r), r["model"]): r for r in RUNS if r["budget"] == L30}

if "--export-c-log" in sys.argv:
    out = os.path.join(S4, CLOG)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sensor_count", "layout_key", "model", "training_seed", "budget", "adam_steps"] + [f"c{s}" for s in STEPS])
        for n in COUNTS:
            for l in LAYOUTS[1:]:
                for m in MODELS:
                    r = BLOCK[(n, l, m)]
                    h = npz(r)
                    w.writerow([n, r["layout_key"], m, r["training_seed"], r["budget"], int(h["adam_steps"])]
                               + [repr(float(h["c"][s - 1])) for s in STEPS])
    print(f"{len(BLOCK)}줄을 썼습니다: {os.path.normpath(out)}")
    sys.exit(0)

if "--fig" in sys.argv:                 # 색은 layout_math_figures.py 와 같다 (Model A 파랑, Model B 주황)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL, INK, INK2, GRID = {"A": "#257de0", "B": "#f47230"}, "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.8})
    fig = plt.figure(figsize=(11, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1, 2], hspace=0.36, wspace=0.17)
    top, left, right = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    jit = np.linspace(-0.14, 0.14, len(LAYOUTS))                          # 묶음 안에서 왼쪽부터 L0 ~ L9
    for m, dx in (("A", -0.2), ("B", 0.2)):
        med = []
        for i, n in enumerate(COUNTS):
            for j, l in enumerate(LAYOUTS):
                r = MAIN[(n, l, m)]
                moving = abs(f(r["c_change_last_third"])) > FLAG_TOL
                top.scatter(i + dx + jit[j], f(r["E_c"]), s=34, zorder=3, linewidth=1.3 if moving else 0.8,
                            facecolor="white" if moving else COL[m], edgecolor=COL[m] if moving else "white")
            med.append(np.median([f(MAIN[(n, l, m)]["E_c"]) for l in LAYOUTS]))
            top.plot([i + dx - 0.17, i + dx + 0.17], [med[-1]] * 2, color=INK, lw=2, zorder=4, solid_capstyle="butt")
        top.plot(np.arange(len(COUNTS)) + dx, med, color=COL[m], lw=1.2, alpha=0.7, zorder=2)
        top.annotate(f"Model {m}: {med[-1]:.2f}%", (len(COUNTS) - 1 + 0.2, med[-1]), xytext=(20, 0), textcoords="offset points",
                     va="center", color=INK, fontsize=9)
    top.set_yscale("log")
    top.set_ylim(0.008, 110)
    top.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    top.minorticks_off()
    top.set_xlim(-0.5, len(COUNTS) + 0.05)
    top.set_ylabel("error of c, E_c [%]  (log scale)")
    top.set_title("(a) Error of c by number of sensors", fontsize=10.5, loc="left", color=INK)
    dot = lambda **k: plt.Line2D([], [], ls="", marker="o", ms=6, **k)
    top.legend(handles=[dot(mfc=COL["A"], mec="white", label="Model A (v0 = 0 known)"), dot(mfc=COL["B"], mec="white", label="Model B (v0 unknown)"),
                        dot(mfc="white", mec=INK2, mew=1.3, label="open: c still moving (last third of Adam > 0.0029)"),
                        plt.Line2D([], [], color=INK, lw=2, label="median of 10 layouts")], loc="upper right", frameon=False, fontsize=9)
    for ax, ns, title in ((left, COUNTS[:2], "(b) A - B, 4 and 8 sensors"), (right, COUNTS[2:], "(c) A - B, 12 to 36 sensors (different y scale)")):
        for i, n in enumerate(ns):
            d = [f(MAIN[(n, l, "A")]["E_c"]) - f(MAIN[(n, l, "B")]["E_c"]) for l in LAYOUTS]
            ax.scatter(i + 1.6 * jit, d, s=34, color=INK2, edgecolor="white", linewidth=0.8, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color=INK, lw=2, zorder=4, solid_capstyle="butt")
            ax.annotate(f"{np.median(d):+.2f}", (i + 0.28, np.median(d)), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        ax.set_xlim(-0.5, len(ns) - 0.35)
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
    left.set_ylabel("E_c(A) - E_c(B) [%p]")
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
want = {(n, l, m) for n in COUNTS for l in LAYOUTS[1:] for m in MODELS}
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
pairs = [(BLOCK[(n, l, "A")], BLOCK[(n, l, "B")]) for n in COUNTS for l in LAYOUTS[1:]]
print("  A/B 짝: 배치 해시, 학습 seed, 데이터 seed, 잡음이 모두 같은 짝",
      sum(all(a[c] == b[c] for c in ("layout_hash", "training_seed", "data_seed", "noise")) for a, b in pairs), "/", len(pairs))
print("  표시(flags):", dict(Counter(r["flags"] or "없음" for r in g)))

print("=" * 100)
print("[2] 같은 계산인지: 프로세스 2개로 돌린 S2 (센서 4, 8개 L1 ~ L9) 와 프로세스 1개로 돌린 30,000회 실행(conv_s0)의 앞 15,000걸음")
clog = {(int(r["sensor_count"]), r["layout_key"].split("_")[1], r["model"]): r for r in load_csv(os.path.join(S4, CLOG))}
conv = {(int(r["sensor_count"]), r["layout_key"].split("_")[1], r["model"]): r
        for r in load_csv(os.path.join(S4, f"stage4_conv_s0_c_log500_{HASH}.csv"))}
print(f"  c 경로 CSV {len(clog)}줄 | c15000 == stage4_runs 의 c_raw {sum(f(clog[k][f'c{K15}']) == f(BLOCK[k]['c_raw']) for k in BLOCK)}/{len(BLOCK)}")
print(f"  500걸음 기록점 {len(STEPS)}개가 conv_s0 와 모두 같은 실행 (CSV 글자 그대로) "
      f"{sum(all(clog[k][f'c{s}'] == conv[k][f'c{s}'] for s in STEPS) for k in conv)}/{len(conv)}")
if HAVE_LOCAL:
    names, ok, own = ("c", "total", "pde", "data", "u0", "v0"), Counter(), 0
    for k in conv:
        a, b = npz(BLOCK[k]), npz(R30[k])
        for x in names:
            ok[x] += np.array_equal(a[x][:K15], b[x][:K15], equal_nan=True)
    for k in BLOCK:
        h = npz(BLOCK[k])
        own += all(repr(float(h["c"][s - 1])) == clog[k][f"c{s}"] for s in STEPS)
    print(f"  학습 기록 전체(npz)의 앞 {K15}걸음이 비트 단위로 같은 실행:", ", ".join(f"{x} {ok[x]}/{len(conv)}" for x in names))
    print(f"  c 경로 CSV 가 학습 기록(npz)과 같은 실행 {own}/{len(BLOCK)}")

print("=" * 100)
print(f"[3] E_c [%] (개수 x 모델마다 배치 10개: L0 은 첫 묶음, L1 ~ L9 은 ind_s{SEED}. 학습 seed {SEED} 하나)")
print("  배치   " + "  ".join(f"{str(n) + m:>7s}" for n in COUNTS for m in MODELS))
for l in LAYOUTS:
    print(f"  {l:4s}   " + "  ".join(f"{f(MAIN[(n, l, m)]['E_c']):7.3f}" for n in COUNTS for m in MODELS))
print("  개수 모델 | 중앙값   사분위 (Q1 ~ Q3)     IQR  |  평균   표준편차 | 최소 ~ 최대       | c < 0.8 | Adam 마지막 3분의 1 에 c 가 커진 실행")
E, C, D3 = {}, {}, {}
for n in COUNTS:
    for m in MODELS:
        rs = [MAIN[(n, l, m)] for l in LAYOUTS]
        e = E[(n, m)] = np.array([f(r["E_c"]) for r in rs])
        c = C[(n, m)] = np.array([f(r["c_raw"]) for r in rs])
        d = D3[(n, m)] = np.array([f(r["c_change_last_third"]) for r in rs])
        q1, q3 = np.percentile(e, [25, 75])
        print(f"  {n:4d}  {m}   | {np.median(e):6.2f}   {q1:6.2f} ~ {q3:6.2f}   {q3 - q1:6.2f} | {e.mean():6.2f}   {e.std(ddof=1):6.2f}  | "
              f"{e.min():6.3f} ~ {e.max():6.2f} |  {int((c < C_TRUE).sum()):2d}/10  | {int((d > 0).sum()):2d}/10")
hi = [(n, m) for n in COUNTS if n >= 12 for m in MODELS]
print(f"  12개 이상 80칸: c < 0.8 {sum(int((C[k] < C_TRUE).sum()) for k in hi)}/80 | c 가 0.8 위인 실행",
      [(f"{n}개 {l} {m}", round(f(MAIN[(n, l, m)]["c_raw"]), 4)) for n in COUNTS if n >= 12 for l in LAYOUTS for m in MODELS
       if f(MAIN[(n, l, m)]["c_raw"]) >= C_TRUE])
print("  12개 이상 부호 있는 오차 (c - 0.8)/0.8 [%] 중앙값:", ", ".join(f"{n}{m} {np.median((C[(n, m)] - C_TRUE) / C_TRUE * 100):+.2f}" for n, m in hi))
k30 = [(n, "L0", m) for n in COUNTS if n >= 12 for m in MODELS]
print(f"  12개 이상 L0 의 30,000회 실행: c < 0.8 {sum(f(R30[k]['c_raw']) < C_TRUE for k in k30)}/{len(k30)}",
      "(" + ", ".join(f"{n}{m} {f(R30[(n, l, m)]['c_raw']):.4f}" for n, l, m in k30) + ")")
ST3 = load_csv(os.path.join(HERE, "..", "results", "stage3_runs_8d941f680f.csv"))
print(f"  참고: 3단계 (4 x 4 격자 16개, 학습률 끝값 1e-5, seed 5개) 는 c > 0.8 {sum(f(r['c_raw']) > C_TRUE for r in ST3)}/{len(ST3)}",
      "(" + ", ".join(f"{m} {span([f(r['c_raw']) for r in ST3 if r['model'] == m], 4)}" for m in MODELS) + ")")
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
cell13 = {(int(a), b): int(c) for a, b, c in re.findall(r"^independent\s+(\d+)\s+([AB])\s+10\s+(\d+)\s*$", LOGTXT, flags=re.M)}
print(f"  Cell 13 의 표와 같은 칸 {sum(cell13.get(k) == v for k, v in mine.items())}/12")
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
cut = datetime.datetime(2026, 12, 23)
total = 0.0
for name, part in (("1차", [x for x in ends if x[0] < cut]), ("2차", [x for x in ends if x[0] >= cut])):
    a = min(t - datetime.timedelta(seconds=w) for t, w, _ in part)
    b = max(t for t, _, _ in part)
    total += (b - a).total_seconds()
    print(f"  {name}: 저장된 실행 {len(part)}회, {a.isoformat(timespec='seconds')} ~ {b.isoformat(timespec='seconds')} ({(b - a).total_seconds() / 3600:.2f}시간)")
two = {}
for m in MODELS:
    w = [x[1] / 60 for x in ends if x[2] == m]
    two[m] = float(np.mean(w))
    print(f"  Model {m}: 1회 {two[m]:.2f}분 ({span(w)}), {len(w)}회 | 프로세스 1개일 때 {ONE_PROC[m]:.2f}분의 {two[m] / ONE_PROC[m]:.2f}배")
pair = (two["A"] + two["B"]) / 2
print(f"  두 차례 합 {total / 3600:.2f}시간 | 처리량 {len(g) / (total / 3600):.2f}회/시간 = 프로세스 1개 ({60 / ((ONE_PROC['A'] + ONE_PROC['B']) / 2):.2f}회/시간) 의 "
      f"{len(g) / (total / 3600) / (60 / ((ONE_PROC['A'] + ONE_PROC['B']) / 2)):.2f}배")
blocks = {a: int(b) for a, b in re.findall(r"^\s*(?:-> )?(\w+)\s+(\d+)회\s+T4 약", LOGTXT, flags=re.M)}
left = {k: v for k, v in blocks.items() if k not in ("first", "conv_s0", "ind_s0")}
for k in ("ind_s1", "nested_s0"):
    print(f"  {k} {left[k]}회: {left[k] / 2 * pair / 60:.1f}시간")
print(f"  남은 묶음 {len(left)}개 {sum(left.values())}회: {sum(left.values()) / 2 * pair / 60:.0f}시간 ({sum(left.values()) / 2 * pair / 60 / 24:.1f}일, 쉬지 않고 돌릴 때)")
if HAVE_LOCAL:
    for name in ("gpu_ind_s0.csv", "gpu_ind_s0_resume.csv"):
        with open(os.path.join(LOCAL, "local_logs", name), encoding="utf-8-sig") as fh:
            q = [r for r in csv.DictReader(fh)]
        u, mem = [f(r["gpu_util_pct"]) for r in q], [f(r["mem_used_MiB"]) for r in q]
        print(f"  GPU 기록 {name} (저장소에 넣지 않음): {len(q)}번, 사용률 평균 {np.mean(u):.1f}%, 메모리 최대 {max(mem):.0f} MiB")
