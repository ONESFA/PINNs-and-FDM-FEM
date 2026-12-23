# 4단계 conv_s0 (30,000회 점검 2) 결과 요약 계산. 보고서(4단계_conv_s0.md)에 쓴 수치를 저장소의 파일에서 다시 계산한다.
# 실행: python stage4_conv_s0_summary.py [로컬 결과 폴더] > stage4_conv_s0_summary_out.txt   (CPU, 몇 초. 학습은 하지 않는다. numpy 만 쓴다)
#   로컬 결과 폴더(기본 C:\PINNS\pinn_ic_layout)가 있으면 [0] 에서 저장소 파일이 원본과 같은지,
#   [2] 에서 conv_s0 표가 학습 기록 전체(npz, 걸음마다의 c)와 같은지도 본다. 폴더가 없으면 그 부분만 건너뛴다.
# 입력 (저장소, 모두 로컬 PC 의 RTX 2080 실행. 2026-12-22)
#   ../results/stage4/stage4_runs_1daae0a005.csv : Cell 14 가 저장한 4단계 결과. 묶음이 끝날 때마다 행이 늘어난다 (ind_s0 뒤 168행).
#     여기서는 첫 묶음 24행과 conv_s0 36행, 모두 60행만 쓴다 (2026-12-23 에 고르는 줄을 더했다. 출력은 그 전과 같다)
#   ../results/stage4/stage4_conv_s0_table_1daae0a005.csv : Cell 13 의 conv_s0 표 40행 (개수 2 x 배치 10 x A/B. L0 은 첫 묶음)
#   ../results/stage4/stage4_conv_s0_c_log500_1daae0a005.csv : conv_s0 36회의 c (Adam 1걸음과 500걸음마다, 실행마다 한 줄)
#   ../results/stage4/stage4_first_c_log500_1daae0a005_rtx2080.csv : 로컬 첫 묶음 24회의 c (같은 간격, 한 줄에 한 걸음)
#   ../results/stage4/local_logs/run_20261222_034614.log : run_local.py 의 실행 로그 (Cell 13 출력과 비교한다)
#   ../results/math/stage4_layout_math.csv : 배치의 정보 지표 (사전 등록한 예측 P6 에 쓴다)
#   ../results/stage3_runs_8d941f680f.csv : LAG_TOL, BUDGET_SENS_TOL 의 근거 (3단계 Model B 의 seed 간 표준편차)
# CSV 는 csv 모듈과 float() 로 읽는다 (README "CSV를 읽는 방식").
# timestamp 는 이 PC 의 시각(한국 시각)이고 실행이 끝난 때다. 시작 시각 = timestamp - wall_time.
import csv, datetime, math, os, re, sys
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
S4 = os.path.join(RES, "stage4")
LOCAL = sys.argv[1] if len(sys.argv) > 1 else r"C:\PINNS\pinn_ic_layout"
HAVE_LOCAL = os.path.isdir(LOCAL)
HASH = "1daae0a005"
C_TRUE = 0.8
LAG_TOL = 0.0058          # 노트북 Cell 1 (실행 전에 정함)
FLAG_TOL = 0.0029         # BUDGET_SENS_TOL (실행 전에 정함)
COUNTS = [4, 8]
LAYOUTS = [f"L{j}" for j in range(10)]
S2, L30 = "full_lr1e-4", "long30k"
K10, K15, K30 = 10000, 15000, 30000
MAIN_TOTAL = 1100         # 4단계 본 실험 수 (README "4단계 30,000회 점검 2")
REF = "NVIDIA_GeForce_RTX_2080_2.14.1+cu130"


def load_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(x):
    return float(x) if x not in ("", None) else math.nan


def ec(c):
    return abs(abs(c) - C_TRUE) / C_TRUE * 100


def rank(x):
    """순위 (1부터, 같은 값은 평균 순위)"""
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


RUNS = [r for r in load_csv(os.path.join(S4, f"stage4_runs_{HASH}.csv"))        # 첫 묶음과 conv_s0 의 60행만
        if r["budget"] == L30 or (r["design"] == "independent" and r["layout_key"].endswith("_L0") and r["training_seed"] == "0")]
TAB = load_csv(os.path.join(S4, f"stage4_conv_s0_table_{HASH}.csv"))
CLOG = load_csv(os.path.join(S4, f"stage4_conv_s0_c_log500_{HASH}.csv"))
FLOG = load_csv(os.path.join(S4, f"stage4_first_c_log500_{HASH}_rtx2080.csv"))
MATH = {r["layout_key"]: r for r in load_csv(os.path.join(RES, "math", "stage4_layout_math.csv")) if r["design"] == "independent"}
LOGTXT = open(os.path.join(S4, "local_logs", "run_20261222_034614.log"), encoding="utf-8").read()

run_by_id = {r["experiment_id"]: r for r in RUNS}
tab = {(int(r["sensor_count"]), r["layout"], r["model"]): r for r in TAB}
KEYS = [(n, l, m) for n in COUNTS for l in LAYOUTS for m in ("A", "B")]
cpath = {}                                        # (개수, 배치, 모델) -> {걸음: c} (30k 실행, Adam)
for r in CLOG:
    lay = r["layout_key"].split("_")[1]
    cpath[(int(r["sensor_count"]), lay, r["model"])] = {int(k[1:]): float(v) for k, v in r.items() if re.fullmatch(r"c\d+", k)}
for r in FLOG:
    if r["budget"] == L30 and int(r["sensor_count"]) in COUNTS:
        cpath.setdefault((int(r["sensor_count"]), "L0", r["model"]), {})[int(r["step"])] = float(r["c"])
conv_ids = [tab[k]["experiment_id_30k"] for k in KEYS if k[1] != "L0"]
CONV = [run_by_id[e] for e in conv_ids]

print("=" * 100)
print("[0] 저장소 파일과 로컬 원본")
if HAVE_LOCAL:
    pairs = [(f"stage4_runs_{HASH}.csv", f"stage4_runs_{HASH}.csv", False),
             (f"stage4_conv_s0_table_{HASH}.csv", f"stage4_conv_s0_table_{HASH}.csv", False),
             (f"stage4_conv_s0_c_log500_{HASH}.csv", f"stage4_conv_s0_c_log500_{HASH}.csv", False),
             (f"stage4_first_c_log500_{HASH}.csv", f"stage4_first_c_log500_{HASH}_rtx2080.csv", False),
             (f"stage4_first_gate_{HASH}.csv", f"stage4_first_gate_{HASH}_rtx2080.csv", False),
             ("local_logs/run_20261222_034614.log", "local_logs/run_20261222_034614.log", False),
             (f"stage4_summary_{HASH}.json", f"stage4_summary_{HASH}.json", True),
             (f"ref_check/ref_check_{REF}.json", f"ref_check/ref_check_{REF}.json", True)]
    for src, dst, conv in pairs:
        a = open(os.path.join(LOCAL, src), "rb").read()
        b = open(os.path.join(S4, dst), "rb").read()
        if conv:
            print(f"  {dst}: 원본(cp949)을 풀어 쓴 글자와 저장소(UTF-8)의 글자가 같음 {a.decode('cp949') == b.decode('utf-8')}")
        else:
            print(f"  {dst}: 바이트까지 같음 {a == b}")
    print("  (노트북은 이 두 JSON 을 open() 의 기본 인코딩으로 쓴다. Windows 한국어 환경에서는 cp949 라, 저장소에는 UTF-8 로 바꿔 넣었다)")
else:
    print(f"  로컬 결과 폴더 {LOCAL} 가 없어 건너뜀")

print("=" * 100)
print("[1] 실행 사실")
print(f"  stage4_runs 행 {len(RUNS)} | 실행 id 서로 다름 {len(run_by_id)} | run_label {dict(Counter(r['run_label'] for r in RUNS))}")
print(f"  conv_s0 표 {len(TAB)}행 | 묶음 {dict(Counter(r['block'] for r in TAB))} | conv_s0 실행 (L1 ~ L9) {len(CONV)}회")
print("  conv_s0 36회")
print("    설정 해시", dict(Counter(r["config_hash"] for r in CONV)), "| 학습 seed", dict(Counter(r["training_seed"] for r in CONV)),
      "| 데이터 seed", dict(Counter(r["data_seed"] for r in CONV)), "| 잡음", dict(Counter(r["noise"] for r in CONV)),
      "| c 매개변수화", dict(Counter(r["c_param"] for r in CONV)))
print("    환경", dict(Counter((r["device"], r["gpu_name"], r["torch_version"]) for r in CONV)))
print("    상태", dict(Counter(r["convergence_status"] for r in CONV)), "| 오류 문장이 있는 행", sum(bool(r["error_message"].strip()) for r in CONV),
      "| 표시(flags)", [(r["layout_key"], r["model"], r["flags"]) for r in CONV if r["flags"].strip()] or "없음")
print("    학습 길이", dict(Counter((r["budget"], r["adam_steps"], r["lr_end"]) for r in CONV)), "| c 고정", dict(Counter(r["c_warmup"] for r in CONV)),
      "| L-BFGS 평가 수", min(int(r["lbfgs_evals"]) for r in CONV), "~", max(int(r["lbfgs_evals"]) for r in CONV))
print("    c_raw == c_adam_end:", sum(f(r["c_raw"]) == f(r["c_adam_end"]) for r in CONV), "/ 36 | c_raw > 0:",
      sum(f(r["c_raw"]) > 0 for r in CONV), "| sign_flips", dict(Counter(r["sign_flips"] for r in CONV)))
print("    E_c = ||c_raw| - 0.8| / 0.8 x 100 과 같음 (차이 1e-12 이하):",
      sum(abs(ec(f(r["c_raw"])) - f(r["E_c"])) <= 1e-12 for r in CONV), "/ 36")
print("  실행 시간 [분] (wall_time 평균, 최소 ~ 최대) | Adam 평균 | L-BFGS 평균")
for m in ("A", "B"):
    g = [r for r in CONV if r["model"] == m]
    w = [f(r["wall_time"]) / 60 for r in g]
    print(f"    conv_s0 {m}: {np.mean(w):6.2f} ({min(w):.2f} ~ {max(w):.2f}), {len(g)}회 | "
          f"{np.mean([f(r['adam_time']) for r in g]) / 60:6.2f} | {np.mean([f(r['lbfgs_time']) for r in g]) / 60:5.2f}")
ends = sorted(((datetime.datetime.fromisoformat(r["timestamp"]), f(r["wall_time"])) for r in CONV), key=lambda x: x[0])
gaps = [((e2 - datetime.timedelta(seconds=w2)) - e1).total_seconds() for (e1, _), (e2, w2) in zip(ends, ends[1:])]
print(f"    첫 실행 시작 {(ends[0][0] - datetime.timedelta(seconds=ends[0][1])).isoformat(timespec='seconds')} ~ 마지막 실행 끝 "
      f"{ends[-1][0].isoformat(timespec='seconds')} (로컬 시각) | wall_time 합 {sum(w for _, w in ends) / 3600:.2f}시간")
print(f"    실행 사이 (앞 실행이 끝나고 다음 실행이 시작하기까지) {min(gaps):+.1f} ~ {max(gaps):+.1f}초")

print("=" * 100)
print("[2] conv_s0 표 다시 계산 (c 경로 CSV 에서. L0 은 로컬 첫 묶음의 c 경로)")
rows = []
for k in KEYS:
    n, l, m = k
    t, p = tab[k], cpath[k]
    c10, c15, c30 = p[K10], p[K15], p[K30]
    x = dict(n=n, l=l, m=m, c10=c10, c15=c15, c30=c30, lag=c15 - c30, chg=c15 - c10, E15=ec(c15), E30=ec(c30),
             run=run_by_id[t["experiment_id_30k"]], t=t)
    x["over"] = abs(x["lag"]) > LAG_TOL
    x["flag"] = abs(x["chg"]) > FLAG_TOL
    rows.append(x)
R = {(x["n"], x["l"], x["m"]): x for x in rows}
chk = [("c15", "c15"), ("c30", "c30"), ("lag", "lag"), ("chg", "change_10k_15k"), ("E15", "E_c15"), ("E30", "E_c30")]
for a, b in chk:
    eq = sum(x[a] == f(x["t"][b]) for x in rows)
    mx = max(abs(x[a] - f(x["t"][b])) for x in rows)
    print(f"  {b:15s}: 비트 단위로 같은 칸 {eq}/40 (차이 최대 {mx:.1e})")
print("  lag_over_tol 같음", sum(str(x["over"]) == x["t"]["lag_over_tol"] for x in rows), "/ 40 | budget_flag 같음",
      sum(str(x["flag"]) == x["t"]["budget_flag"] for x in rows), "/ 40")
print("  c30 == c_raw (stage4_runs):", sum(x["c30"] == f(x["run"]["c_raw"]) for x in rows), "/ 40 | 상태",
      dict(Counter(x["t"]["status_30k"] for x in rows)))
print("  S2 실행이 있는 칸 (L0): same_as_s2", [x["t"]["same_as_s2"] for x in rows if x["l"] == "L0"],
      "| adam_prefix_same", [x["t"]["adam_prefix_same"] for x in rows if x["l"] == "L0"])
if HAVE_LOCAL:
    eq15 = eq30 = eq10 = pts = 0
    for x in rows:
        h = np.load(os.path.join(LOCAL, "histories", f"{x['t']['experiment_id_30k']}__{HASH}.npz"))
        c = np.asarray(h["c"][: int(h["adam_steps"])], dtype=float)
        eq10 += float(c[K10 - 1]) == x["c10"]
        eq15 += float(c[K15 - 1]) == x["c15"]
        eq30 += float(c[K30 - 1]) == x["c30"]
        p = cpath[(x["n"], x["l"], x["m"])]
        pts += all(float(c[s - 1]) == v for s, v in p.items())
    print(f"  학습 기록 전체(npz)의 c: c(10000) {eq10}/40, c(15000) {eq15}/40, c(30000) {eq30}/40 이 표와 같음 | "
          f"500걸음 기록점이 모두 c[k-1] 과 같은 실행 {pts}/40")

print("=" * 100)
print("[3] 실행 전에 정한 보고 항목 1: 개수 x 모델마다 배치 10개 (L0 ~ L9)")
print("  개수 모델  지연 중앙값   최소       최대     |지연|>0.0058  지연>0   E_c15 중앙값 (최소 ~ 최대)   E_c30 중앙값 (최소 ~ 최대)   "
      "E_c15-E_c30 중앙값 (최대)")
item1 = {}
for n in COUNTS:
    for m in ("A", "B"):
        g = [R[(n, l, m)] for l in LAYOUTS]
        lag = np.array([x["lag"] for x in g])
        e15 = np.array([x["E15"] for x in g])
        e30 = np.array([x["E30"] for x in g])
        item1[(n, m)] = [np.median(lag), lag.min(), lag.max(), int((np.abs(lag) > LAG_TOL).sum()),
                         np.median(e15), e15.min(), e15.max(), np.median(e30), e30.min(), e30.max()]
        print(f"  {n:4d}  {m}   {np.median(lag):+.6f}  {lag.min():+.6f}  {lag.max():+.6f}     {int((np.abs(lag) > LAG_TOL).sum()):2d}/10"
              f"       {int((lag > 0).sum()):2d}/10    {np.median(e15):6.2f} ({e15.min():.3f} ~ {e15.max():.2f})"
              f"      {np.median(e30):6.2f} ({e30.min():.3f} ~ {e30.max():.2f})      {np.median(e15 - e30):.3f} ({(e15 - e30).max():.3f})")
print(f"  |지연| > {LAG_TOL}: 모두 {sum(x['over'] for x in rows)}/40 칸")
blk = LOGTXT.split("[실행 전에 정한 보고 항목 1]")[1].split("\n")[3:7]
same = 0
for line in blk:
    t = line.split()
    n, m = int(t[0]), t[1]
    nums = [float(t[i]) for i in (3, 4, 5)] + [int(t[6])] + [float(t[i]) for i in range(7, 13)]
    mine = item1[(n, m)]
    same += all((a == b) if isinstance(b, int) else abs(a - b) <= 1e-3 * max(abs(b), 1e-9) for a, b in zip(mine, nums))
print(f"  Cell 13 출력(로그, 유효숫자 4개)과 같은 줄: {same}/4")

print("=" * 100)
print("[4] 실행 전에 정한 보고 항목 2: A - B (E_c, %p, 같은 배치와 seed 의 짝)")
print("  개수 배치   15000걸음   30000걸음   30000-15000")
ab = defaultdict(list)
for n in COUNTS:
    for l in LAYOUTS:
        d15 = R[(n, l, "A")]["E15"] - R[(n, l, "B")]["E15"]
        d30 = R[(n, l, "A")]["E30"] - R[(n, l, "B")]["E30"]
        ab[n].append((d15, d30))
        print(f"  {n:4d}  {l}   {d15:+9.3f}   {d30:+9.3f}   {d30 - d15:+9.3f}")
print("  개수  15000걸음 중앙값 (최소 ~ 최대)  A<B 인 배치 | 30000걸음 중앙값 (최소 ~ 최대)  A<B 인 배치 | 30000-15000 중앙값 (최소 ~ 최대)")
for n in COUNTS:
    a15 = np.array([d[0] for d in ab[n]])
    a30 = np.array([d[1] for d in ab[n]])
    print(f"  {n:4d}  {np.median(a15):+7.3f} ({a15.min():+.2f} ~ {a15.max():+.2f})        {int((a15 < 0).sum()):2d}/10   | "
          f"{np.median(a30):+7.3f} ({a30.min():+.2f} ~ {a30.max():+.2f})        {int((a30 < 0).sum()):2d}/10   | "
          f"{np.median(a30 - a15):+.3f} ({(a30 - a15).min():+.3f} ~ {(a30 - a15).max():+.3f})")
sm = LOGTXT.split("A_minus_B_15k_median")[1].split("\n")[1:3]
print("  Cell 13 출력의 요약 줄:", [" ".join(s.split()) for s in sm])

print("=" * 100)
print(f"[5] 예산 민감 표시 (|c(15000) - c(10000)| > {FLAG_TOL}) 와 |지연| > {LAG_TOL} 의 교차표")
ff = sum(x["flag"] and x["over"] for x in rows)
fn = sum(x["flag"] and not x["over"] for x in rows)
nf = sum(not x["flag"] and x["over"] for x in rows)
nn = sum(not x["flag"] and not x["over"] for x in rows)
print(f"                 |지연|>기준  |지연|<=기준")
print(f"  표시 있음        {ff:4d}         {fn:4d}")
print(f"  표시 없음        {nf:4d}         {nn:4d}")
print(f"  |지연|>기준 인 칸 중 표시가 있는 칸 {ff}/{ff + nf} | 표시가 있는 칸 중 |지연|>기준 인 칸 {ff}/{ff + fn}")
xt = LOGTXT.split("[표시와 지연]")[1].split("\n")[2:4]
print("  Cell 13 출력:", [" ".join(s.split()[-2:]) for s in xt])
for model in ("A", "B"):
    g = [x for x in rows if x["m"] == model]
    print(f"  Model {model}: 표시 {sum(x['flag'] for x in g)}/20, |지연|>기준 {sum(x['over'] for x in g)}/20, 둘 다 {sum(x['flag'] and x['over'] for x in g)}")
dis = [x for x in rows if x["flag"] != x["over"]]
print(f"  둘이 다른 칸 {len(dis)}개: |지연| 최대 {max(abs(x['lag']) for x in dis):.5f}, |변화| 범위 "
      f"{min(abs(x['chg']) for x in dis):.5f} ~ {max(abs(x['chg']) for x in dis):.5f}")
over = [x for x in rows if x["over"]]
print(f"  |지연|>기준 인 칸의 |변화| 최소 {min(abs(x['chg']) for x in over):.5f} | 표시 없는 칸의 |지연| 최대 "
      f"{max(abs(x['lag']) for x in rows if not x['flag']):.5f}")
lag_all = np.array([x["lag"] for x in rows])
chg_all = np.array([x["chg"] for x in rows])
print(f"  상관 (지연, -변화) {np.corrcoef(lag_all, -chg_all)[0, 1]:.3f} (40칸) | 지연/(-변화) 중앙값 {np.median(lag_all / -chg_all):.2f}, "
      f"범위 {np.min(lag_all / -chg_all):.2f} ~ {np.max(lag_all / -chg_all):.2f}")
print(f"  지연 > 0 인 칸 {int((lag_all > 0).sum())}/40 | 변화 < 0 인 칸 {int((chg_all < 0).sum())}/40")

print("=" * 100)
print("[6] 30,000회 실행의 c 경로 (500걸음 기록)")
print("  개수 배치 모델  c(15000)  c(30000)  15k->20k   20k->25k   25k->30k   c(15000) 뒤 0.8 의 어느 쪽")
side = Counter()
for x in rows:
    p = cpath[(x["n"], x["l"], x["m"])]
    v = [p[s] for s in sorted(p) if s >= K15]
    sd = "위" if min(v) > C_TRUE else ("아래" if max(v) < C_TRUE else "양쪽")
    side[(x["n"], x["m"], sd)] += 1
    print(f"  {x['n']:4d}  {x['l']}  {x['m']}    {p[K15]:.5f}   {p[K30]:.5f}   {p[20000] - p[K15]:+.5f}   {p[25000] - p[20000]:+.5f}"
          f"   {p[K30] - p[25000]:+.5f}   {sd}")
print("  어느 쪽 (개수, 모델, 쪽): 칸 수", dict(side))
last5 = np.array([cpath[(x["n"], x["l"], x["m"])][K30] - cpath[(x["n"], x["l"], x["m"])][25000] for x in rows])
lt30 = np.array([f(x["t"]["change_last_third_30k"]) for x in rows])
print(f"  마지막 5,000걸음 변화 |c(30000) - c(25000)|: 중앙값 {np.median(np.abs(last5)):.5f}, 최대 {np.max(np.abs(last5)):.5f}, "
      f"> {FLAG_TOL} 인 칸 {int((np.abs(last5) > FLAG_TOL).sum())}/40")
print(f"  30k 실행의 c_change_last_third (= c(30000) - c(20000)): |값| > {FLAG_TOL} 인 칸 {int((np.abs(lt30) > FLAG_TOL).sum())}/40, "
      f"최대 |값| {np.max(np.abs(lt30)):.5f}")
print("  E_c30 < E_c15 (15,000걸음 뒤 c 가 0.8 쪽으로 감) 인 칸:", sum(x["E30"] < x["E15"] for x in rows), "/ 40",
      "| 아닌 칸:", [(x["n"], x["l"], x["m"], round(x["E15"], 3), round(x["E30"], 3)) for x in rows if x["E30"] >= x["E15"]])

print("=" * 100)
print("[7] 사전 등록한 예측 P6 (4단계_배치수학지표.md 8장): 같은 개수·모델 안에서 정보가 작은 배치일수록 c 가 늦게까지 움직인다")
print("  conv_s0 는 칸마다 배치 9개(L1 ~ L9)라 서술로만 쓴다 (사전 등록). L0 은 P6 을 적기 전에 본 첫 묶음이라 넣지 않는다")
print("  주 지표 I(alpha=1e-2), 보조 지표 I(alpha=1e-4). Model A 는 I_A, Model B 는 I_B. 예측한 방향은 Spearman < 0")
print("  개수 모델 | Spearman(I 1e-2, |지연|)  Spearman(I 1e-4, |지연|) | 참고: Spearman(I 1e-2, |c(15000)-c(10000)|)")
pool = defaultdict(list)
for n in COUNTS:
    for m in ("A", "B"):
        g = [R[(n, f"L{j}", m)] for j in range(1, 10)]
        i2 = [f(MATH[f"random{n}_{x['l']}"][f"I_{m}_0.01"]) for x in g]
        i4 = [f(MATH[f"random{n}_{x['l']}"][f"I_{m}_0.0001"]) for x in g]
        al = [abs(x["lag"]) for x in g]
        ac = [abs(x["chg"]) for x in g]
        print(f"  {n:4d}  {m}   |        {spearman(i2, al):+.3f}                    {spearman(i4, al):+.3f}           |      {spearman(i2, ac):+.3f}")
        pool["i2"] += list(rank(i2)); pool["i4"] += list(rank(i4)); pool["al"] += list(rank(al)); pool["ac"] += list(rank(ac))
print(f"  칸 안의 순위로 바꿔 합친 Spearman (36점): I 1e-2 와 |지연| {np.corrcoef(pool['i2'], pool['al'])[0, 1]:+.3f}, "
      f"I 1e-4 와 |지연| {np.corrcoef(pool['i4'], pool['al'])[0, 1]:+.3f} | 참고: I 1e-2 와 |변화| {np.corrcoef(pool['i2'], pool['ac'])[0, 1]:+.3f}")
print("  칸마다 정보가 작은 배치부터 (배치, I 1e-2, |지연|)")
for n in COUNTS:
    for m in ("A", "B"):
        g = sorted(((x["l"], f(MATH[f"random{n}_{x['l']}"][f"I_{m}_0.01"]), abs(x["lag"])) for x in
                    (R[(n, f"L{j}", m)] for j in range(1, 10))), key=lambda z: z[1])
        print(f"    {n}{m}: " + ", ".join(f"{l} {i:.3g} {a:.4f}" for l, i, a in g))

print("=" * 100)
print("[8] 실행 시간과 남은 실행 [계산] (로컬 RTX 2080 에서 잰 평균. 모델 A, B 가 같은 수라 평균을 반씩 섞는다)")
s2 = [r for r in RUNS if r["budget"] == S2]
l3 = [r for r in RUNS if r["budget"] == L30]
mean = {(b, m): np.mean([f(r["wall_time"]) / 60 for r in (s2 if b == S2 else l3) if r["model"] == m]) for b in (S2, L30) for m in ("A", "B")}
t2 = (mean[(S2, "A")] + mean[(S2, "B")]) / 2
t3 = (mean[(L30, "A")] + mean[(L30, "B")]) / 2
print(f"  S2 {len(s2)}회: A {mean[(S2, 'A')]:.2f}분, B {mean[(S2, 'B')]:.2f}분 -> {t2:.2f}분 | 30k {len(l3)}회: A {mean[(L30, 'A')]:.2f}분, "
      f"B {mean[(L30, 'B')]:.2f}분 -> {t3:.2f}분 (실행 사이 시간은 1초 안이라 넣지 않음)")
left_a = MAIN_TOTAL - len(s2)
left_d = MAIN_TOTAL - len(l3)
print(f"  (가) S2 로 계속: 본 실험 {MAIN_TOTAL}회 중 S2 {len(s2)}회 (첫 묶음 L0) 가 끝남 -> {left_a}회 x {t2:.2f}분 = {left_a * t2 / 60:.1f}시간 "
      f"({left_a * t2 / 60 / 24:.1f}일)")
print(f"  (다) 30,000회로 바꿈: 첫 묶음의 30k {sum(1 for r in l3 if r['run_label'] == 'S4-conv30k' and r['layout_key'].endswith('_L0'))}회와 "
      f"conv_s0 {len(CONV)}회가 본 실험이 됨 -> {left_d}회 x {t3:.2f}분 = {left_d * t3 / 60:.1f}시간 ({left_d * t3 / 60 / 24:.1f}일)")
print(f"  (다) - (가) = {left_d * t3 / 60 - left_a * t2 / 60:.1f}시간 | (다)/(가) = {left_d * t3 / (left_a * t2):.2f}")
print(f"  참고: 첫 묶음의 T4 평균 (EST_MIN) S2 9.62분, 30k 18.47분 -> 로컬/T4 S2 {t2 / 9.62:.3f}, 30k {t3 / 18.47:.3f}")
