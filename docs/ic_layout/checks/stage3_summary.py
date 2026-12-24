# 3단계 결과 요약 계산. 보고서(3단계_seed비교.md)에 쓴 수치를 Colab 결과 CSV 에서 다시 계산한다.
# 실행: python stage3_summary.py > stage3_summary_out.txt   (CPU, 몇 초. 학습은 하지 않는다)
# 입력: ../results/stage3_runs_8d941f680f.csv  (3단계 노트북 Cell 14 의 출력을 그대로 옮긴 것)
#       ../results/stage2_runs_8d941f680f.csv  (2단계, 세션 간 재현 비교용)
# 통계는 seed 5개(같은 배치, 같은 자료)의 짝 비교다. 결론은 이 배치 하나(4x4 격자, 잡음 1%, data seed 0)에 한정된다.
import csv, math, os
from collections import Counter
from datetime import datetime
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


s3, s2 = load("stage3_runs_8d941f680f.csv"), load("stage2_runs_8d941f680f.csv")
PARAMS, MODELS, SEEDS = ("exp", "raw", "softplus"), ("A", "B"), (0, 1, 2, 3, 4)
METRICS = (("E_c", "E_c [%]"), ("logEc", "log10 E_c"), ("relative_L2_error", "파동장 rel. L2"),
           ("initial_displacement_error", "초기 변위 rel. L2"), ("initial_velocity_error", "E_v"))


def val(r, k):
    return math.log10(float(r["E_c"])) if k == "logEc" else float(r[k])


def get(param, model, seed):
    hit = [r for r in s3 if r["c_param"] == param and r["model"] == model and int(r["training_seed"]) == seed]
    assert len(hit) == 1, (param, model, seed, len(hit))
    return hit[0]


def paired(a, b):
    """a - b 의 짝 비교: 평균, 95% 신뢰구간(t), 차이의 표준편차, d_z, t 검정 p, Wilcoxon 정확 p, a<b 개수."""
    d = np.asarray(a) - np.asarray(b)
    n, m, sd = len(d), d.mean(), d.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    p_t = stats.ttest_rel(a, b).pvalue
    p_w = stats.wilcoxon(a, b, method="exact").pvalue
    return m, m - h, m + h, sd, m / sd, p_t, p_w, int((d < 0).sum())


print("=" * 100)
print("[1] 실행 상태와 환경")
print("실행 수", len(s3), "| 상태", dict(Counter(r["convergence_status"] for r in s3)),
      "| 표시", dict(Counter(r["flags"] or "(없음)" for r in s3)),
      "| 오류 메시지", sum(1 for r in s3 if r["error_message"]))
for k in ("config_hash", "gpu_name", "torch_version", "device", "budget", "epochs_adam", "c_warmup", "lbfgs_chunks",
          "n_f", "sensor_count", "layout_key", "layout_hash", "data_seed", "noise", "initial_displacement_known"):
    print(f"  {k}: {dict(Counter(r[k] for r in s3))}")
print("  (param, model) 별 seed:", {(p, m): sorted(int(r["training_seed"]) for r in s3 if r["c_param"] == p and r["model"] == m)
                                  for p in PARAMS for m in MODELS})
print("  initial_velocity_known 별 model:", dict(Counter((r["model"], r["initial_velocity_known"]) for r in s3)))

print("=" * 100)
print("[2] 실행 시각 (timestamp 는 실행이 끝난 시각). 앞 실행이 끝난 뒤 다음 실행이 끝날 때까지 걸린 시간이")
print("    그 실행의 wall_time 보다 30분 이상 길면 그 사이를 세션 사이의 빈 시간으로 본다")
order = sorted(s3, key=lambda r: r["timestamp"])
ts = [datetime.fromisoformat(r["timestamp"]) for r in order]
sessions, cur = [], [order[0]]
for i in range(1, len(order)):
    gap = (ts[i] - ts[i - 1]).total_seconds() - float(order[i]["wall_time"])
    if gap > 1800:
        sessions.append(cur)
        cur = []
        print(f"  빈 시간 {gap / 60:.0f}분: {order[i - 1]['timestamp']} 과 {order[i]['timestamp']} 사이")
    cur.append(order[i])
sessions.append(cur)
for i, ss in enumerate(sessions, 1):
    start = datetime.fromisoformat(ss[0]["timestamp"]).timestamp() - float(ss[0]["wall_time"])
    span = (datetime.fromisoformat(ss[-1]["timestamp"]).timestamp() - start) / 3600
    print(f"  세션 {i}: 실행 {len(ss)}개, 첫 실행 시작 약 {datetime.fromtimestamp(start).isoformat(timespec='minutes')}, "
          f"마지막 실행 끝 {ss[-1]['timestamp']} (약 {span:.1f}시간) | 첫 실행 {ss[0]['experiment_id']}, "
          f"마지막 실행 {ss[-1]['experiment_id']}")
print(f"  처음 끝난 실행 {order[0]['timestamp']}, 마지막 {order[-1]['timestamp']}, "
      f"경과 {(ts[-1] - ts[0]).total_seconds() / 3600:.1f}시간")
print("  실행 순서가 계획(exp -> raw -> softplus, seed 0..4, A/B)과 같은가:",
      [(r["c_param"], int(r["training_seed"]), r["model"]) for r in order] ==
      [(p, s, m) for p in PARAMS for s in SEEDS for m in MODELS])

print("=" * 100)
print("[3] seed 별 결과")
for p in PARAMS:
    print(f"--- {p}")
    print("  seed | A: c_raw      E_c[%]  파동장  초기변위  E_v    | B: c_raw      E_c[%]  파동장  초기변위  E_v    | E_c B/A")
    for s in SEEDS:
        a, b = get(p, "A", s), get(p, "B", s)
        line = f"  {s}    |"
        for r in (a, b):
            line += (f" {float(r['c_raw']):.6f}  {float(r['E_c']):6.3f}  {float(r['relative_L2_error']):.3f}   "
                     f"{float(r['initial_displacement_error']):.3f}    {float(r['initial_velocity_error']):.4f} |")
        print(line + f" {float(b['E_c']) / float(a['E_c']):.2f}")
    for m in MODELS:
        ec = np.array([float(get(p, m, s)["E_c"]) for s in SEEDS])
        lec = np.log10(ec)
        print(f"  {m}: E_c 평균 {ec.mean():.3f}, 표준편차 {ec.std(ddof=1):.3f}, 범위 {ec.min():.3f}~{ec.max():.3f} | "
              f"log10 E_c 평균 {lec.mean():.3f}, 표준편차 {lec.std(ddof=1):.3f}")
    ea = np.array([float(get(p, "A", s)["E_c"]) for s in SEEDS])
    eb = np.array([float(get(p, "B", s)["E_c"]) for s in SEEDS])
    print(f"  E_c 비 B/A: 기하평균 {np.exp(np.mean(np.log(eb / ea))):.2f}, 범위 {np.min(eb / ea):.2f}~{np.max(eb / ea):.2f} | "
          f"seed 간 A 와 B 의 상관 (E_c) {np.corrcoef(ea, eb)[0, 1]:.3f}, (log10 E_c) {np.corrcoef(np.log10(ea), np.log10(eb))[0, 1]:.3f}")

print("=" * 100)
print("[4] Model A - Model B 짝 비교 (같은 seed 끼리, n = 5). 95% 신뢰구간은 t 분포, Wilcoxon 은 정확 검정(양측)")
print("    n = 5 에서 Wilcoxon 양측 p 의 최솟값은 2/2^5 = 0.0625 이다")
for p in PARAMS:
    print(f"--- {p}")
    for k, name in METRICS:
        a = [val(get(p, "A", s), k) for s in SEEDS]
        b = [val(get(p, "B", s), k) for s in SEEDS]
        m, lo, hi, sd, dz, pt, pw, nneg = paired(a, b)
        print(f"  {name:16s} A {np.mean(a):8.4f}  B {np.mean(b):8.4f} | A-B {m:+.4f} [{lo:+.4f}, {hi:+.4f}] "
              f"sd {sd:.4f} d_z {dz:+.1f} | t p {pt:.2e} | Wilcoxon p {pw:.4f} | A<B {nneg}/5")

print("=" * 100)
print("[5] 매개변수화 비교 (같은 모델, 같은 seed 끼리 짝, n = 5)")
for m in MODELS:
    for p in ("raw", "softplus"):
        dc = [float(get(p, m, s)["c_raw"]) - float(get("exp", m, s)["c_raw"]) for s in SEEDS]
        a = [float(get(p, m, s)["E_c"]) for s in SEEDS]
        b = [float(get("exp", m, s)["E_c"]) for s in SEEDS]
        mm, lo, hi, sd, dz, pt, pw, nneg = paired(a, b)
        print(f"  Model {m}, {p:8s} - exp: c_raw 차이 {min(dc):+.2e} ~ {max(dc):+.2e} | "
              f"E_c 차이 {mm:+.4f}%p [{lo:+.4f}, {hi:+.4f}] | t p {pt:.2e} | Wilcoxon p {pw:.4f}")
    for p in PARAMS:
        steps = []
        for s in SEEDS:
            c = float(get(p, m, s)["c_raw"])
            steps.append({"exp": c, "raw": 1.0, "softplus": 1.0 - math.exp(-c)}[p])
        print(f"  Model {m}, {p:8s}: 끝 값에서 dc/dtheta = {min(steps):.3f} ~ {max(steps):.3f}")

print("=" * 100)
print("[6] 부호")
cr = np.array([float(r["c_raw"]) for r in s3])
print(f"  c_raw 최솟값 {cr.min():.6f}, 최댓값 {cr.max():.6f}, 음수 {int((cr < 0).sum())}개")
print(f"  c_signed_error 최솟값 {min(float(r['c_signed_error']) for r in s3):.6f} (모두 양수면 모두 참값보다 큼)")
print(f"  학습 중 c 최솟값의 최솟값 {min(float(r['c_min_during']) for r in s3):.6f}, "
      f"sign_flips 합 {sum(int(r['sign_flips']) for r in s3)}, "
      f"c_positive 가 |c_raw| 와 같음: {all(float(r['c_positive']) == abs(float(r['c_raw'])) for r in s3)}")
raw = [r for r in s3 if r["c_param"] == "raw"]
print("  raw: c_theta == c_raw (abs 없이 저장):", all(float(r["c_theta"]) == float(r["c_raw"]) for r in raw))

print("=" * 100)
print("[7] 수렴 진단")
for m in MODELS:
    rr = [r for r in s3 if r["model"] == m]
    dr = [float(r["c_drift_last10"]) for r in rr]
    mr = [float(r["data_misfit_ratio"]) for r in rr]
    print(f"  Model {m}: c 변화(Adam 마지막 10%) {min(dr):.4f}~{max(dr):.4f} (기준 0.005) | "
          f"센서 손실/잡음 분산 {min(mr):.3f}~{max(mr):.3f}")
print("  c_adam_end 와 c_raw 가 같음 (L-BFGS 에서 c 고정):",
      all(float(r["c_adam_end"]) == float(r["c_raw"]) for r in s3))
for m in MODELS:
    rr = [r for r in s3 if r["model"] == m]
    print(f"  Model {m}: 학습 마지막 PDE 손실 {min(float(r['train_pde_last']) for r in rr):.2e}~"
          f"{max(float(r['train_pde_last']) for r in rr):.2e}, 센서 손실 {min(float(r['train_data_last']) for r in rr):.2e}~"
          f"{max(float(r['train_data_last']) for r in rr):.2e}")

print("=" * 100)
print("[8] 세션 간 재현: 3단계의 실행 중 2단계와 experiment_id 가 같은 실행을 열마다 비교 (문자열 그대로)")
TIME_COLS = {"training_time", "adam_time", "lbfgs_time", "wall_time", "timestamp"}
by2 = {r["experiment_id"]: r for r in s2}
for r in s3:
    if r["experiment_id"] in by2:
        q = by2[r["experiment_id"]]
        diff = [k for k in r if k in q and r[k] != q[k]]
        same = [k for k in r if k in q and r[k] == q[k] and k not in TIME_COLS]
        print(f"  {r['experiment_id']}: 시간 열이 아닌 열 중 같은 열 {len(same)}개, 다른 열 {[k for k in diff if k not in TIME_COLS]} "
              f"| 시간 열 {sorted(set(diff) & TIME_COLS)}")
        print(f"     c_raw 3단계 {r['c_raw']} / 2단계 {q['c_raw']}, 파동장 {r['relative_L2_error']} / {q['relative_L2_error']}, "
              f"2단계 시각 {q['timestamp']}, 3단계 시각 {r['timestamp']}")

print("=" * 100)
print("[9] 시간")
for m in MODELS:
    for p in PARAMS:
        rr = [r for r in s3 if r["model"] == m and r["c_param"] == p]
        print(f"  Model {m}, {p:8s}: wall {np.mean([float(r['wall_time']) for r in rr]):.1f}s, "
              f"Adam {np.mean([float(r['adam_time']) for r in rr]):.1f}s "
              f"({1000 * np.mean([float(r['adam_time']) / float(r['adam_steps']) for r in rr]):.1f} ms/걸음), "
              f"L-BFGS {np.mean([float(r['lbfgs_time']) for r in rr]):.1f}s")
    rr = [r for r in s3 if r["model"] == m]
    print(f"  Model {m} 전체: wall 평균 {np.mean([float(r['wall_time']) for r in rr]):.1f}s, "
          f"Adam {np.mean([float(r['adam_time']) for r in rr]):.1f}s, L-BFGS {np.mean([float(r['lbfgs_time']) for r in rr]):.1f}s, "
          f"그 밖(평가, 저장) {np.mean([float(r['wall_time']) - float(r['adam_time']) - float(r['lbfgs_time']) for r in rr]):.1f}s")
wall = np.array([float(r["wall_time"]) for r in s3])
per_run_min = wall.mean() / 60
print(f"  30회 합계 {wall.sum() / 3600:.2f}시간, 한 번 평균 {per_run_min:.2f}분 (A, B 같은 수). 예상은 9.4분 x 30 = 4.7시간")

print("=" * 100)
print(f"[10] 4~5단계 실행 수와 예상 시간 (한 번 {per_run_min:.2f}분, A/B 같은 수, 3단계 T4 측정값)")
print("     시간은 센서 수에 따라 크게 달라지지 않는다고 가정했다(콜로케이션 점 10,000개가 대부분) [추론, 측정 안 함]")
COUNTS, NL, NS = 6, 10, 5


def hours(n):
    return n * per_run_min / 60


designs = [
    ("4단계 독립 무작위 (개수 6 x 배치 10 x seed 5 x A/B)", COUNTS * NL * NS * 2),
    ("4단계 nested (개수 5 x 계열 10 x seed 5 x A/B, 36개는 독립 배치와 공유)", (COUNTS - 1) * NL * NS * 2),
    ("5단계 (개수 2 x 유형 3 x 배치 10 x seed 5 x A/B, Random 은 4단계와 공유)", 2 * 3 * NL * NS * 2),
    ("seed 1개 묶음: 4단계 독립 (개수 6 x 배치 10 x A/B)", COUNTS * NL * 2),
    ("seed 1개 묶음: 4단계 nested", (COUNTS - 1) * NL * 2),
    ("seed 2개: 4단계 독립", COUNTS * NL * 2 * 2),
    ("seed 2개: 4단계 독립 + nested", COUNTS * NL * 2 * 2 + (COUNTS - 1) * NL * 2 * 2),
]
for name, n in designs:
    print(f"  {name}: {n}회, {hours(n):.1f}시간")
n4 = COUNTS * NL * NS * 2 + (COUNTS - 1) * NL * NS * 2
print(f"  4단계 합계 {n4}회 {hours(n4):.1f}시간, 4~5단계 합계 {n4 + 600}회 {hours(n4 + 600):.1f}시간")

print("=" * 100)
print("[11] 통계 계산 (1단계 8.4절 표를 다시 계산, 3단계 seed 표준편차를 넣어 본 것)")
for n in (5, 6, 10, 20):
    tq = stats.t.ppf(0.975, n - 1)
    # 검정력 80% 의 최소 검출 차이(짝 t 검정): 비중심 t 로 푼다
    lo, hi = 0.01, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        power = 1 - stats.nct.cdf(tq, n - 1, mid * math.sqrt(n)) + stats.nct.cdf(-tq, n - 1, mid * math.sqrt(n))
        lo, hi = (lo, mid) if power > 0.8 else (mid, hi)
    print(f"  n = {n:2d}: 95% 신뢰구간 반폭 {tq / math.sqrt(n):.2f} SD, 검정력 80% 최소 검출 차이 {hi:.2f} SD")
for df in (4, 8, 40, 60, 200):
    lo_f = math.sqrt(df / stats.chi2.ppf(0.975, df))
    hi_f = math.sqrt(df / stats.chi2.ppf(0.025, df))
    print(f"  표준편차 추정의 95% 구간 (자유도 {df}): 추정값의 {1 / hi_f:.2f}~{1 / lo_f:.2f}배 -> 참값은 추정값의 {lo_f:.2f}~{hi_f:.2f}배")
sA = np.log10([float(get("exp", "A", s)["E_c"]) for s in SEEDS]).std(ddof=1)
sB = np.log10([float(get("exp", "B", s)["E_c"]) for s in SEEDS]).std(ddof=1)
dlog = np.log10([float(get("exp", "A", s)["E_c"]) for s in SEEDS]) - np.log10([float(get("exp", "B", s)["E_c"]) for s in SEEDS])
print(f"  3단계 exp 의 seed 간 표준편차 (log10 E_c): A {sA:.3f}, B {sB:.3f}, A-B 차이 {dlog.std(ddof=1):.3f}")
print("  배치 평균의 표준오차 비 (seed 2개 / seed 5개) = sqrt((r^2 + 1/2) / (r^2 + 1/5)), r = 배치 간 표준편차 / seed 간 표준편차")
for r_ in (0.25, 0.5, 1.0, 2.0, 4.0):
    print(f"    r = {r_:4.2f}: {math.sqrt((r_ ** 2 + 0.5) / (r_ ** 2 + 0.2)):.3f}배")
print("  개수 두 개 비교 (독립 배치, 개수마다 배치 10개, 두 표본 t, 양측 5%, 검정력 80%):")
for n in (6, 10):
    df = 2 * n - 2
    tq = stats.t.ppf(0.975, df)
    lo, hi = 0.01, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        nc = mid / math.sqrt(2 / n)
        power = 1 - stats.nct.cdf(tq, df, nc) + stats.nct.cdf(-tq, df, nc)
        lo, hi = (lo, mid) if power > 0.8 else (mid, hi)
    print(f"    배치 {n}개씩: 최소 검출 차이 {hi:.2f} SD (SD = 배치 평균들의 표준편차)")
