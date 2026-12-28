# 5단계의 판정 방법(stage5_predictions.py)을 고른 근거. 4단계의 무작위 배치와 배치의 정보 지표만 쓴다. 5단계의 PINN 결과는 쓰지 않는다.
#   (1) 유형의 차이가 없는데 95% 구간이 1배를 빼는 비율: 배치 부트스트랩과 Welch t
#   (2) 오차가 정보 지표의 비만큼 (또는 로그로 그 절반만큼) 다를 때 T1 ~ T4 와 T8 의 방향이 맞고 구간이 1배를 빼는 비율
# 방법: 4단계 무작위 배치 10개의 log10 (seed 5개 평균 E_c) 에서 유형마다 10개를 되돌려 뽑아 가짜 실험을 만든다 (4,000번).
#       네 유형의 퍼짐이 무작위 배치와 같다고 놓은 어림이다.
# 실행: python stage5_design_power.py > stage5_design_power_out.txt  (CPU, 1분 안쪽)
import csv, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
N = (8, 12, 24)
REP, DRAWS = 4000, 1000
rng = np.random.default_rng(20261228)


def load(*p):
    with open(os.path.join(RES, *p), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


rows = [r for r in load("stage4", "stage4_layout_means_1daae0a005.csv") if r["design"] == "independent"]
Y = {(n, m): np.log10([float(r["E_c_mean"]) for r in rows if int(r["sensor_count"]) == n and r["model"] == m]) for n in N for m in "AB"}
for n in N:
    Y[(n, "B/A")] = Y[(n, "B")] - Y[(n, "A")]
G = {}
for r in load("math", "stage5_layout_math.csv"):
    for m in "AB":
        G.setdefault((r["layout_type"], int(r["sensor_count"]), m), []).append(np.log10(float(r[f"SE_{m}_0.01_pct"])))
G = {k: float(np.mean(v)) for k, v in G.items()}


def simulate(base, shift, want_boot=False):
    """base: 개수마다 배치 10개의 값, shift: 개수마다 log10 의 차이. 반환: 구간이 0 을 빼고 방향도 shift 와 같은 비율 (차이가 0 이면 빼는 비율)"""
    k = len(base)
    x = np.stack([v[rng.integers(0, 10, (REP, 10))] + s for v, s in zip(base, shift)])          # (개수, 되풀이, 배치)
    y = np.stack([v[rng.integers(0, 10, (REP, 10))] for v in base])
    d = (x.mean(-1) - y.mean(-1)).mean(0)
    v = np.concatenate([x.var(-1, ddof=1), y.var(-1, ddof=1)]) / 10
    w = stats.t.ppf(0.975, v.sum(0) ** 2 / (v ** 2 / 9).sum(0)) * np.sqrt(v.sum(0)) / k
    sign = np.sign(np.mean(shift))
    ok = lambda lo, hi: float(np.mean((lo > 0) | (hi < 0))) if sign == 0 else float(np.mean(lo > 0 if sign > 0 else hi < 0))
    out = [ok(d - w, d + w)]
    if want_boot:
        b = np.empty((DRAWS, REP))
        for i in range(DRAWS):
            ix, iy = rng.integers(0, 10, (2, k, REP, 10))
            b[i] = (np.take_along_axis(x, ix, -1).mean(-1) - np.take_along_axis(y, iy, -1).mean(-1)).mean(0)
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        out.append(ok(lo, hi))
    return out


def simulate8(scale, null=False):
    """T8: 24개의 군집/균등 배율이 12 -> 24개로 줄어든 배율보다 큰가. 유형마다 무작위 배치의 값에 지표의 비 x scale 을 더한다 (null: 두 배율이 같게 옮긴다)"""
    kinds = ("uniform", "random", "clustered", "boundary")
    sh = {(k, n): scale * (G[(k, n, "A")] - G[("random", n, "A")]) for k in kinds for n in (12, 24)}
    own = dict(uniform=-1, random=0, clustered=1, boundary=0)
    coef = {(k, n): own[k] + 0.25 if n == 24 else -0.25 for k in kinds for n in (12, 24)}
    true = sum(c * (Y[(n, "A")].mean() + sh[(k, n)]) for (k, n), c in coef.items())
    x = {(k, n): Y[(n, "A")][rng.integers(0, 10, (REP, 10))] + sh[(k, n)] for k, n in coef}
    d = sum(c * x[q].mean(-1) for q, c in coef.items()) - (true if null else 0)
    v = np.array([c * c * x[q].var(-1, ddof=1) / 10 for q, c in coef.items()])
    w = stats.t.ppf(0.975, v.sum(0) ** 2 / (v ** 2 / 9).sum(0)) * np.sqrt(v.sum(0))
    return float(np.mean(np.abs(d) > w) if null else np.mean(d - w > 0)), 10 ** true


print("[1] 유형의 차이가 없는데 95% 구간이 1배를 빼는 비율 (목표 5%). 배치 10개 대 10개")
print("    값                 | Welch t | 배치 부트스트랩")
for m in ("A", "B", "B/A"):
    t, b = simulate([Y[(n, m)] for n in N], [0] * 3, True)
    print(f"    {m:<3} 세 개수를 합침 | {t:.1%} | {b:.1%}")
    for n in N:
        t, b = simulate([Y[(n, m)]], [0], True)
        print(f"    {m:<3} {n:2d}개만        | {t:.1%} | {b:.1%}")

print(f"    T8 의 결합 (두 배율이 같을 때) | {simulate8(1, True)[0]:.1%} |")

print("\n[2] 정보 지표(alpha = 0.01)의 비와, PINN 의 오차가 그만큼 다를 때 '맞음'이 나올 비율 (Welch t)")
f = {"T1 A, 군집/균등": ("A", N, lambda n: G[("clustered", n, "A")] - G[("uniform", n, "A")]),
     "T2 B, 군집/균등": ("B", N, lambda n: G[("clustered", n, "B")] - G[("uniform", n, "B")]),
     "T3 B/A, 군집/균등": ("B/A", N, lambda n: G[("clustered", n, "B")] - G[("clustered", n, "A")] - G[("uniform", n, "B")] + G[("uniform", n, "A")]),
     "T4 A 24개, 경계/무작위": ("A", (24,), lambda n: G[("boundary", n, "A")] - G[("random", n, "A")])}
for name, (m, ns, g) in f.items():
    sh = [g(n) for n in ns]
    print(f"    {name}: 지표의 비 {', '.join(f'{10 ** x:.2f}' for x in sh)} | 그만큼 다를 때 {simulate([Y[(n, m)] for n in ns], sh)[0]:.0%}, 로그로 절반만 다를 때 {simulate([Y[(n, m)] for n in ns], [x / 2 for x in sh])[0]:.0%}")
(p1, r1), (p2, r2) = simulate8(1), simulate8(0.5)
print(f"    T8 A, 24개의 군집/균등 과 12 -> 24개의 배율의 비: 그만큼 다를 때 {r1:.2f}배, {p1:.0%}, 로그로 절반만 다를 때 {r2:.2f}배, {p2:.0%}")
