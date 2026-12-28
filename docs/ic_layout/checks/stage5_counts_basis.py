# 5단계(배치 유형)의 센서 개수를 고를 때 볼 값. 4단계_종합.md 1.4절에서 정한 기준대로 4단계 결과만 쓴다.
# 5단계 배치(균등, 군집, 경계 집중)의 정보 지표는 여기서 계산하지도 보지도 않는다. 개수를 정한 뒤에 계산한다.
# 실행 (CPU, 몇 초. 학습은 하지 않는다. numpy 만 쓴다)
#   python stage5_counts_basis.py  > stage5_counts_basis_out.txt
# 입력: stage4_predictions.py 가 읽는 것과 같다 (S2 실행 1,100회).
# 찾을 수 있는 가장 작은 차이: 두 유형의 배치를 10개씩 견줄 때(배치마다 seed 5개의 평균, 두 표본 t 검정, 양쪽 5%, 검정력 80%).
#   배치 사이의 퍼짐은 4단계 무작위 배치 10개의 것을 쓴다. 다른 유형의 퍼짐은 아직 모른다. log10 E_c 가 정규분포라고 본 어림이다.
import math
import numpy as np
from stage4_predictions import C, E, IND, MODELS, N, NES, PAIRS, RUNS, U, W, FLAG_TOL, grid, head, iqr, mean5

HOURS_TOTAL, RUNS_TOTAL = 113.4, 1088   # 4단계_본실험_묶음검토.md 표 4.1 의 합 (프로세스 2개, 멈춘 시간 제외)


def t_cdf(t, df):
    k = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    x = np.linspace(0, abs(t), 20001)
    y = k * (1 + x * x / df) ** (-(df + 1) / 2)
    a = float(((y[1:] + y[:-1]) / 2).sum() * (x[1] - x[0]))
    return 0.5 + math.copysign(a, t)


def t_crit(alpha, df):
    """양쪽 alpha 의 경곗값"""
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 1 - t_cdf(mid, df) > alpha / 2 else (lo, mid)
    return (lo + hi) / 2


def power(delta, df, tc):
    """비중심 t 분포에서 |T| > tc 일 확률. s/sigma 의 분포로 적분한다"""
    s = np.linspace(1e-4, 4, 40001)
    logf = math.log(2) + (df / 2) * math.log(df / 2) - math.lgamma(df / 2) + (df - 1) * np.log(s) - df * s * s / 2
    phi = lambda z: 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    g = np.exp(logf) * (1 - phi(tc * s - delta) + phi(-tc * s - delta))
    return float(((g[1:] + g[:-1]) / 2).sum() * (s[1] - s[0]))


def smallest(df, scale, alpha=0.05, target=0.8):
    """검정력 80%가 되는 차이 (표준편차 단위). delta = 차이 x scale"""
    tc, lo, hi = t_crit(alpha, df), 0.0, 10.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power(mid * scale, df, tc) < target else (lo, mid)
    return (lo + hi) / 2


def main():
    v = mean5(E[IND])
    head("[1] 곡선: 독립 배치 10개의 seed 평균 E_c")
    for m in MODELS:
        g = [np.log10(v[(n, m)]).mean() for n in N]
        print(f"  {m}: 중앙값 [%] " + ", ".join(f"{n}개 {np.median(v[(n, m)]):.2f}" for n in N) + " | 기하평균 " + ", ".join(f"{10 ** x:.2f}" for x in g))
        print(f"     이웃한 개수 사이의 배율 (기하평균, 뒤/앞): " + ", ".join(f"{a}->{b} {10 ** (y - x):.2f}" for (a, b), x, y in zip(PAIRS, g, g[1:])))
        print(f"     5%를 넘은 배치 (10개 중): " + ", ".join(f"{n}개 {int((v[(n, m)] > 5).sum())}" for n in N))

    head("[2] 예산 민감 표시 (|c_change_last_third| > 0.0029). 배치 10개 x seed 5개 = 칸마다 50회")
    for d in (IND, NES):
        for m in MODELS:
            print(f"  {d} {m}: " + ", ".join(f"{n}개 {int((W[d][(n, m)] > FLAG_TOL).sum())}/50" for n in (N if d == IND else N[:-1])))
    lag = {m: [float(np.median(W[IND][(n, m)].mean(0))) for n in N] for m in MODELS}
    for m in MODELS:
        print(f"  {m}: 마지막 3분의 1에서 c 가 움직인 폭의 중앙값을 0.8 로 나눈 값 [%] " + ", ".join(f"{n}개 {100 * x / 0.8:.2f}" for n, x in zip(N, lag[m])))

    head("[3] 배치 사이의 퍼짐과, 두 유형을 배치 10개씩 견줄 때 찾을 수 있는 가장 작은 차이")
    pair, two = smallest(9, math.sqrt(10)), smallest(18, math.sqrt(5))
    two6 = smallest(18, math.sqrt(5), alpha=0.05 / 6)
    print(f"  표준편차 단위: 짝지은 10쌍 {pair:.2f} (1단계 보고서 표 8.2 의 1.00 과 같아야 한다), 따로 뽑은 10개와 10개 {two:.2f}, 유형 넷의 여섯 짝을 모두 볼 때(0.05/6) {two6:.2f}")
    sds = {}
    for m in MODELS:
        sd = [np.log10(v[(n, m)]).std(ddof=1) for n in N]
        sds[m] = sd
        print(f"  {m}: log10 E_c 의 표준편차 " + ", ".join(f"{n}개 {x:.3f}" for n, x in zip(N, sd)))
        print(f"     찾을 수 있는 가장 작은 배율: " + ", ".join(f"{n}개 {10 ** (two * x):.1f}배" for n, x in zip(N, sd)) + " | 여섯 짝을 모두 볼 때 " + ", ".join(f"{n}개 {10 ** (two6 * x):.1f}배" for n, x in zip(N, sd)))
        print(f"     사분위 범위 [%p] " + ", ".join(f"{n}개 {float(iqr(v[(n, m)])):.2f}" for n in N))
    u = mean5(U[IND])
    for m in MODELS:
        sd = [np.log10(u[(n, m)]).std(ddof=1) for n in N]
        print(f"  {m}: 파동장 오차(log10)의 표준편차 " + ", ".join(f"{n}개 {x:.3f}" for n, x in zip(N, sd)) + " | 가장 작은 배율 " + ", ".join(f"{n}개 {10 ** (two * x):.2f}배" for n, x in zip(N, sd)))

    head("[4] 걸리는 시간 (이 PC, 프로세스 2개)")
    wall = {(n, m): grid(IND, n, m, "wall_time").mean() / 60 for n in N for m in MODELS}
    print("  독립 배치 1회의 평균 시간 [분]: " + " | ".join(f"{m} " + ", ".join(f"{n}개 {wall[(n, m)]:.2f}" for n in N) for m in MODELS))
    rate = RUNS_TOTAL / HOURS_TOTAL
    print(f"  4단계 본 실험에서 한 시간에 끝난 실행: {rate:.2f}회 ({RUNS_TOTAL}회 / {HOURS_TOTAL}시간)")
    per = lambda n: 150 * (wall[(n, "A")] + wall[(n, "B")]) / 2 / 60
    print("  개수 하나 = 새 유형 3 x 배치 10 x seed 5 x A/B = 300회 (무작위 100회는 4단계 것을 쓴다). 개수마다의 시간: " + ", ".join(f"{n}개 {per(n):.1f}시간" for n in N) + f" | 평균 속도로는 {300 / rate:.1f}시간")
    for s in ((8, 24), (12, 24), (8, 16), (8, 12, 24), (8, 16, 24), (8, 12, 16, 24), tuple(N)):
        k = 300 * len(s)
        print(f"  {list(s)}: 새 실행 {k}회, {k / rate:.0f}시간 ({k / rate / 24:.1f}일)")
    print(f"  학습 seed 하나를 한 묶음으로 하면 (개수 둘): 새 실행 {600 // 5}회, {600 / 5 / rate:.1f}시간")


if __name__ == "__main__":
    main()
