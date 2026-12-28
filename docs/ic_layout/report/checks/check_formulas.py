"""연구보고서 4장의 식과 계산 예, 그리고 2 ~ 6장에 나오는 유도값을 수치로 확인한다. PINN 은 학습하지 않는다.

식 번호는 연구보고서의 번호다. 무작위 값으로 만든 작은 문제에서 양변을 따로 계산해 비교하거나, 본문의 표를 다시 계산한다.
실행: python3 check_formulas.py  (CPU, 1분 이내). 표준 출력을 check_formulas_out.txt 로 저장해 두었다.
"""
import csv
import math
import os
import sys
import time

import numpy as np
from scipy import optimize, stats

rng = np.random.default_rng(0)
PI = math.pi
C, SIG, W = 0.8, 0.01, 0.06                         # 참 파속, 잡음의 표준편차, 봉우리의 폭
STONES = [(0.30, 0.35, 1.00), (0.68, 0.30, 0.70), (0.55, 0.72, 0.85)]
TS = np.arange(101) / 100.0
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"[{'통과' if ok else '실패'}] {name}" + (f": {detail}" if detail else ""))


def near(name, got, want, tol):
    check(name, abs(got - want) <= tol, f"계산 {got:.6g}, 본문 {want:g} (허용 {tol:g})")


def modes(M):
    MM, NN = np.meshgrid(np.arange(1, M + 1), np.arange(1, M + 1), indexing="ij")
    return MM.ravel(), NN.ravel()


def phi(x, y, MM, NN):                              # (센서, 모드)
    return 2 * np.sin(PI * np.outer(x, MM)) * np.sin(PI * np.outer(y, NN))


def obs_matrices(x, y, MM, NN, c=C, scaled=False, ts=TS):
    """(4.4) 의 H_A, H_b. scaled=True 이면 b_k 대신 b_k / omega_k 를 미지수로 둔다. 행의 순서는 (시각, 센서)."""
    om = c * PI * np.sqrt(MM ** 2 + NN ** 2)
    P = phi(x, y, MM, NN)
    HA = (np.cos(np.outer(ts, om))[:, None, :] * P[None]).reshape(-1, MM.size)
    Hb = (np.sin(np.outer(ts, om))[:, None, :] * P[None]).reshape(-1, MM.size)
    return HA, Hb if scaled else Hb / om


def u_series(x, y, t, a, b, MM, NN, c):             # (4.2)
    om = c * PI * np.sqrt(MM ** 2 + NN ** 2)
    ph = 2 * np.sin(PI * MM * x) * np.sin(PI * NN * y)
    return np.sum((a * np.cos(om * t) + b / om * np.sin(om * t)) * ph)


def coef(MM, NN):                                   # 가우시안 봉우리의 모드 계수 (전 평면 적분. 경계 밖의 꼬리는 무시할 만하다)
    a = np.zeros(MM.size)
    for xs, ys, d in STONES:
        a += d * 4 * PI * W ** 2 * np.exp(-W ** 2 * PI ** 2 * (MM ** 2 + NN ** 2) / 2) * np.sin(MM * PI * xs) * np.sin(NN * PI * ys)
    return a


def info(Jc, H, gam=0.0):                           # (4.14), gam > 0 이면 사전 정보를 넣은 값
    U, s, _ = np.linalg.svd(H, full_matrices=False)
    p = U.T @ Jc
    if gam == 0:
        r = s > s[0] * max(H.shape) * np.finfo(float).eps
        absorbed = np.sum(p[r] ** 2)
    else:
        absorbed = np.sum(s ** 2 / (s ** 2 + gam) * p ** 2)
    return max(Jc @ Jc - absorbed, 0.0) / SIG ** 2


t0 = time.time()
print("--- 2장, 3장의 유도값")
edge = np.linspace(0, 1, 20001)
u0 = lambda x, y: sum(d * np.exp(-((x - xs) ** 2 + (y - ys) ** 2) / (2 * W ** 2)) for xs, ys, d in STONES)
near("(2.4) 네 변에서 u_0 의 최댓값", max(max(np.max(u0(edge, q + 0 * edge)), np.max(u0(q + 0 * edge, edge))) for q in (0.0, 1.0)), 1.6e-5, 1e-6)
near("CFL 수", C * 0.0025 / 0.005, 0.4, 1e-12)
g = np.linspace(0, 1, 401)
near("(3.2) x(1-x)y(1-y) 의 최댓값 x 16", 16 * np.max(np.outer(g * (1 - g), g * (1 - g))), 1.0, 1e-12)
near("신경망 파라미터의 수", (128 * 64 + 64) + 4 * (64 * 64 + 64) + (64 + 1), 24961, 0)
lr = lambda n, N, lr0: lr0 * 100 ** (-n / N)
near("고정을 풀 때 zeta 의 학습률, 짧은 학습 (1e-3)", 1e3 * lr(1000, 3000, 5e-3), 1.1, 0.05)
near("고정을 풀 때 zeta 의 학습률, 전체 학습 (1e-3)", 1e3 * lr(2000, 15000, 5e-3), 2.7, 0.05)
near("3,000걸음에서 신경망의 학습률, 전체 학습 (1e-4)", 1e4 * lr(3000, 15000, 1e-3), 4.0, 0.05)
near("zeta 의 학습률 합, 짧은 학습", sum(lr(n, 3000, 5e-3) for n in range(1000, 3000)), 0.67, 0.005)
near("zeta 의 학습률 합, 전체 학습", sum(lr(n, 15000, 5e-3) for n in range(2000, 15000)), 8.7, 0.06)
near("시작값에서 참값까지 zeta 의 거리", math.log(1.3 / 0.8), 0.49, 0.005)

print("--- 4.1절")
MM, NN = modes(5)
a, b = rng.normal(size=(2, MM.size))
h, worst = 1e-3, 0.0
for x, y, t in rng.uniform(0.2, 0.8, (20, 3)):
    f = lambda dx=0, dy=0, dt=0: u_series(x + dx, y + dy, t + dt, a, b, MM, NN, C)
    d2 = lambda **k: (-f(**{q: 2 * v for q, v in k.items()}) + 16 * f(**k) - 30 * f() + 16 * f(**{q: -v for q, v in k.items()})
                      - f(**{q: -2 * v for q, v in k.items()})) / (12 * h * h)
    lap = d2(dx=h) + d2(dy=h)
    worst = max(worst, abs(d2(dt=h) - C ** 2 * lap) / (abs(C ** 2 * lap) + 1))
check("(4.2) 가 파동방정식을 만족한다 (4차 차분, 무작위 계수와 위치)", worst < 1e-5, f"최대 상대 잔차 {worst:.1e}")
q = (np.arange(400) + 0.5) / 400
X, Y = np.meshgrid(q, q, indexing="ij")
P = phi(X.ravel(), Y.ravel(), MM, NN)
check("(4.1) 고유함수의 정규직교성", np.abs(P.T @ P / q.size ** 2 - np.eye(MM.size)).max() < 1e-10)
M20, N20 = modes(20)
a20 = coef(M20, N20)
P20 = phi(X.ravel(), Y.ravel(), M20, N20)
aq = P20.T @ u0(X, Y).ravel() / q.size ** 2
check("참 초기 변위의 모드 계수 (닫힌 식과 구적)", np.abs(aq - a20).max() < 1e-6, f"최대 차이 {np.abs(aq - a20).max():.1e}")
near("모드 계수의 최대 크기", np.abs(a20).max(), 0.081, 5e-4)
M60, N60 = modes(60)
a60 = coef(M60, N60)
out = (M60 > 20) | (N60 > 20)
near("m, n <= 20 밖의 에너지 비율 (1e-7)", 1e7 * np.sum(a60[out] ** 2) / np.sum(a60 ** 2), 1.2, 0.05)

xs, ys = rng.uniform(0.1, 0.9, (2, 7))
HA, Hb = obs_matrices(xs, ys, MM, NN)
om = C * PI * np.sqrt(MM ** 2 + NN ** 2)
Ph, Ct = phi(xs, ys, MM, NN), np.cos(np.outer(TS, om))
check("(4.5) 두 열의 내적 = 공간 인수 x 시간 인수", np.allclose(HA.T @ HA, (Ph.T @ Ph) * (Ct.T @ Ct), rtol=1e-12))


def grid(n):
    s = np.round(np.linspace(0.1, 0.9, n) * 100) / 100
    GX, GY = np.meshgrid(s, s)
    return GX.ravel(), GY.ravel()


inv = np.max(np.abs(phi(*grid(3), M20, N20)), axis=0) < 1e-12
check("3 x 3 격자에서 보이지 않는 모드 76개, m 또는 n 이 10, 20", inv.sum() == 76 and np.array_equal(inv, (M20 % 10 == 0) | (N20 % 10 == 0)))
check("4 x 4 격자에서 보이지 않는 모드 없음", not np.any(np.max(np.abs(phi(*grid(4), M20, N20)), axis=0) < 1e-12))
dx = rng.uniform(0.1, 0.9, 6)
Pd = phi(dx, dx, np.array([2, 5]), np.array([5, 2]))
check("센서가 y = x 위에 있으면 모드 (2,5) 와 (5,2) 를 구별할 수 없다", np.allclose(Pd[:, 0], Pd[:, 1]))

store = {}
for n, want in ((4, dict(rA=371, rB=608)), (6, dict(rA=400, rB=800))):
    x, y = grid(n)
    HA, Hb = obs_matrices(x, y, M20, N20, scaled=True)
    HB = np.hstack([HA, Hb])
    sA, sB = (np.linalg.svd(H, compute_uv=False) for H in (HA, HB))
    rA, rB = (int(np.sum(s > s[0] * max(H.shape) * np.finfo(float).eps)) for s, H in ((sA, HA), (sB, HB)))
    store[n] = (x, y, HA, HB)
    check(f"표 4.1 {n} x {n} 격자의 랭크", (rA, rB) == (want["rA"], want["rB"]), f"관측값 {HA.shape[0]}개, 랭크 {rA} / 400, {rB} / 800")
    check(f"  최소 특이값: H_B 가 H_A 보다 크지 않다 ({n} x {n})", sB[-1] <= sA[-1] * (1 + 1e-9) + 1e-12)
    if n == 6:
        near("표 4.1 kappa_2(H_A) (1e4)", sA[0] / sA[-1] / 1e4, 1.4, 0.05)
        near("표 4.1 kappa_2(H_B) (1e9)", sB[0] / sB[-1] / 1e9, 4.0, 0.05)
        near("6 x 6 격자 s_min(H_B) (1e-8)", sB[-1] * 1e8, 2.6, 0.05)
        near("6 x 6 격자 sigma / s_min(H_B) (1e5)", SIG / sB[-1] / 1e5, 3.8, 0.05)

H = rng.normal(size=(30, 6)) @ np.diag([5, 3, 1, 0.5, 0.1, 0.02])
al, eps = rng.normal(size=6), rng.normal(size=30) * SIG
U, s, Vt = np.linalg.svd(H, full_matrices=False)
z = H @ al + eps
lsq = np.linalg.lstsq(H, z, rcond=None)[0]
check("(4.6) 최소제곱 추정값의 두 표현", np.allclose(lsq, Vt.T @ (U.T @ z / s)) and np.allclose(lsq, al + Vt.T @ (U.T @ eps / s)))
ok = True
for _ in range(2000):
    dz = rng.normal(size=30)
    da = np.linalg.pinv(H) @ dz
    ok &= np.linalg.norm(da) <= np.linalg.norm(dz) / s[-1] * (1 + 1e-12)
    ok &= np.linalg.norm(da) / np.linalg.norm(al) <= s[0] / s[-1] * np.linalg.norm(dz) / np.linalg.norm(H @ al) * (1 + 1e-12)
check("(4.7) 두 부등식 (무작위 2,000번)", bool(ok))
gam = 0.3
direct = np.linalg.solve(H.T @ H + gam * np.eye(6), H.T @ z)
check("(4.8) 능형 추정값의 특이값 표현", np.allclose(direct, Vt.T @ (s ** 2 / (s ** 2 + gam) * (U.T @ z) / s)))
post = np.linalg.solve(H.T @ H / SIG ** 2 + np.eye(6) / (SIG ** 2 / gam), H.T @ z / SIG ** 2)
check("(4.8) 사전분포 N(0, sigma^2 / gamma) 의 사후 평균과 같다", np.allclose(direct, post))

print("--- 4.2절")
x, y = rng.uniform(0.1, 0.9, (2, 5))


def Fvec(c, al_, two=True):
    HA_, Hb_ = obs_matrices(x, y, MM, NN, c)
    return HA_ @ al_[:MM.size] + (Hb_ @ al_[MM.size:] if two else 0)


lam = PI ** 2 * (MM ** 2 + NN ** 2)
om = C * np.sqrt(lam)
Ph = phi(x, y, MM, NN)
tw = np.outer(TS, om)
T_ = TS[:, None]
time_part = np.sqrt(lam) * (-a * T_ * np.sin(tw) + b * (T_ * np.cos(tw) / om - np.sin(tw) / om ** 2))
J410 = (time_part @ Ph.T).ravel()
ab, hc = np.concatenate([a, b]), 1e-5
Jfd = (Fvec(C + hc, ab) - Fvec(C - hc, ab)) / (2 * hc)
check("(4.10) 민감도 (c 의 중심차분과 비교, 무작위 a, b)", np.linalg.norm(J410 - Jfd) < 1e-6 * np.linalg.norm(Jfd),
      f"상대 차이 {np.linalg.norm(J410 - Jfd) / np.linalg.norm(Jfd):.1e}")
ut = ((-a * om * np.sin(tw)) @ Ph.T)
Jc0 = (np.sqrt(lam) * (-a * T_ * np.sin(tw)) @ Ph.T)
check("(4.11) v_0 = 0 이면 du/dc = (t/c) u_t", np.allclose(Jc0, T_ / C * ut))
near("(4.13) I_0 의 두 표현의 비", (np.sum(Jc0 ** 2) / SIG ** 2) / (np.sum(TS[:, None] ** 2 * ut ** 2) / (C ** 2 * SIG ** 2)), 1.0, 1e-12)

M3, N3 = modes(3)
a3 = coef(M3, N3)
xx, yy = rng.uniform(0.1, 0.9, (2, 8))
HA3, Hb3 = obs_matrices(xx, yy, M3, N3)
om3 = C * PI * np.sqrt(M3 ** 2 + N3 ** 2)
P3 = phi(xx, yy, M3, N3)
Jc3 = ((-a3 * TS[:, None] * om3 / C * np.sin(np.outer(TS, om3))) @ P3.T).ravel()
for nm, H3 in (("A", HA3), ("B", np.hstack([HA3, Hb3]))):
    J3 = np.hstack([Jc3[:, None], H3])
    Fi = J3.T @ J3 / SIG ** 2
    schur = Fi[0, 0] - Fi[0, 1:] @ np.linalg.solve(Fi[1:, 1:], Fi[1:, 0])
    Ic = info(Jc3, H3)
    check(f"(4.14) 사영 = 슈어 보수 = 1/[역행렬]_cc (Model {nm}, 모드 9개)", abs(schur / Ic - 1) < 1e-6 and abs(1 / np.linalg.inv(Fi)[0, 0] / Ic - 1) < 1e-6)
    gam = 1e-2
    S = (H3.T @ H3 + gam * np.eye(H3.shape[1])) / SIG ** 2
    Ig = Fi[0, 0] - Fi[0, 1:] @ np.linalg.solve(S, Fi[1:, 0])
    check(f"  사전 정보를 넣은 정보 = c 의 사후 분산의 역수 (Model {nm})", abs(Ig / info(Jc3, H3, gam) - 1) < 1e-8)

bad_add = bad_ab = bad_lam = 0
for _ in range(40):
    n = rng.integers(3, 9)
    xx, yy = rng.integers(10, 91, (2, n + 1)) / 100
    M6, N6 = modes(6)
    a6, om6 = coef(M6, N6), C * PI * np.sqrt(M6 ** 2 + N6 ** 2)

    def pieces(k):
        HA_, Hb_ = obs_matrices(xx[:k], yy[:k], M6, N6, scaled=True)
        ut_ = (-a6 * om6 * np.sin(np.outer(TS, om6))) @ phi(xx[:k], yy[:k], M6, N6).T
        return HA_, np.hstack([HA_, Hb_]), (TS[:, None] / C * ut_).ravel(), ut_

    HA1, HB1, J1, ut1 = pieces(n)
    HA2, HB2, J2, _ = pieces(n + 1)
    I0 = J1 @ J1 / SIG ** 2
    for g_ in (0.0, 1e-4, 1e-2):
        bad_add += info(J1, HA1, g_) > info(J2, HA2, g_) * (1 + 1e-9) + 1e-9 * I0
        bad_add += info(J1, HB1, g_) > info(J2, HB2, g_) * (1 + 1e-9) + 1e-9 * I0
        bad_ab += info(J1, HB1, g_) > info(J1, HA1, g_) * (1 + 1e-9) + 1e-9 * I0
    Wt = np.sum(ut1 ** 2, axis=1)
    m1, m2 = np.sum(Wt * TS) / Wt.sum(), np.sum(Wt * TS ** 2) / Wt.sum()
    Lam = m2 / (m2 - m1 ** 2)
    direct = (J1 @ J1 - (J1 @ ut1.ravel()) ** 2 / np.sum(ut1 ** 2)) / SIG ** 2
    bad_lam += abs(direct / (I0 / Lam) - 1) > 1e-9 or info(J1, HB1) > I0 / Lam * (1 + 1e-9) + 1e-9 * I0
check("성질 (가) 센서를 더하면 I_c 가 줄지 않는다 (무작위 배치 40개)", bad_add == 0)
check("성질 (나) I_c 는 Model B 가 Model A 보다 크지 않다", bad_ab == 0)
check("(4.16) 시간 이동 방향의 사영 = I_0 / Lambda, 그리고 Model B 의 I_c 는 이를 넘지 않는다", bad_lam == 0)
HA1, Hb1 = obs_matrices(xx, yy, M6, N6)
ut_all = ((-a6 * om6 * np.sin(np.outer(TS, om6))) @ phi(xx, yy, M6, N6).T).ravel()
check("(4.15) 시간 이동의 계수 변화 (delta a = 0, delta b = -omega^2 a) 가 센서에서 u_t 를 만든다", np.allclose(Hb1 @ (-om6 ** 2 * a6), ut_all))
tc = (np.arange(200000) + 0.5) / 200000
L_ = lambda w: (np.sum(w * tc ** 2) / w.sum()) / (np.sum(w * tc ** 2) / w.sum() - (np.sum(w * tc) / w.sum()) ** 2)
near("신호의 크기가 일정할 때의 Lambda (관측 시각이 연속일 때)", L_(np.ones_like(tc)), 4.0, 1e-3)


def single(wT, ts):                                 # 모드 하나, 센서 하나
    Jc_ = ts * np.sin(wT * ts)
    c1, s1 = np.cos(wT * ts), np.sin(wT * ts)
    r = []
    for H1 in (c1[:, None], np.stack([c1, s1], 1)):
        Q1, _ = np.linalg.qr(H1)
        r.append(1 - np.sum((Q1.T @ Jc_) ** 2) / (Jc_ @ Jc_))
    return r


for (m, n), (wa, wb, wr, wT) in {(1, 1): (0.975, 0.085, 11.4, 3.55), (2, 1): (0.997, 0.209, 4.78, 5.62),
                                 (2, 2): (0.999, 0.230, 4.35, 7.11), (10, 10): (1.000, 0.250, 4.01, 35.5)}.items():
    wt = C * PI * math.hypot(m, n)
    ra, rb = single(wt, TS)
    check(f"표 4.2 모드 ({m}, {n})", abs(ra - wa) < 6e-4 and abs(rb - wb) < 6e-4 and abs(ra / rb - wr) < 0.06 and abs(wt - wT) < 0.06,
          f"omega T {wt:.2f}, {ra:.3f}, {rb:.3f}, 비 {ra / rb:.2f}")
ra, rb = single(0.02, tc)
check("표 4.2 극한 omega T -> 0", abs(ra - 4 / 9) < 1e-3 and abs(rb - 1 / 36) < 1e-3, f"{ra:.4f}, {rb:.4f}")
ra, rb = single(4000.0, tc)
check("표 4.2 극한 omega T -> 무한대", abs(ra - 1) < 2e-3 and abs(rb - 0.25) < 2e-3, f"{ra:.4f}, {rb:.4f}")
rat = [np.divide(*single(w_, TS)) for w_ in np.linspace(0.05, 120, 6000)]
check("omega T 0.05 ~ 120 에서 비가 4보다 작아지지 않는다", min(rat) >= 4.0, f"최솟값 {min(rat):.4f}")

x, y, HA, HB = store[4]
om20 = C * PI * np.sqrt(M20 ** 2 + N20 ** 2)
Jc = (TS[:, None] / C * ((-a20 * om20 * np.sin(np.outer(TS, om20))) @ phi(x, y, M20, N20).T)).ravel()
I0 = Jc @ Jc / SIG ** 2
se = lambda I: 100 / (C * math.sqrt(I))
for g_, rA, sA, rB, sB in ((0.0, 0.18, 0.058, None, None), (1e-4, 0.22, 0.052, 6.2e-5, 3.1), (1e-2, 0.32, 0.043, 6.4e-4, 0.97)):
    IA, IB = info(Jc, HA, g_), info(Jc, HB, g_)
    ok = abs(IA / I0 - rA) < 5.5e-3 and abs(se(IA) - sA) < 6e-4
    ok &= (IB / I0 < 1e-12) if rB is None else (abs(IB / I0 / rB - 1) < 0.02 and abs(se(IB) / sB - 1) < 0.02)
    check(f"표 4.3 gamma = {g_:g}", ok, f"A {IA / I0:.3f}, {se(IA):.4f}% / B {IB / I0:.2e}" + ("" if rB is None else f", {se(IB):.3f}%"))
near("사전 표준편차 sigma / sqrt(gamma), gamma = 1e-4", SIG / math.sqrt(1e-4), 1.0, 1e-9)
near("사전 표준편차 sigma / sqrt(gamma), gamma = 1e-2", SIG / math.sqrt(1e-2), 0.1, 1e-9)

print("--- 4.3절")
utt, lapu = rng.normal(size=(2, 500))
Lp = lambda zt: 10 * np.mean((W ** 2 * (utt - math.exp(zt) ** 2 * lapu)) ** 2)
zt = math.log(1.1)
r = utt - math.exp(zt) ** 2 * lapu
an = -4 * 10 * W ** 4 * math.exp(zt) ** 2 / 500 * np.sum(r * lapu)
fd = (Lp(zt + 1e-6) - Lp(zt - 1e-6)) / 2e-6
check("(4.17) zeta 에 대한 기울기", abs(an / fd - 1) < 1e-6, f"식 {an:.6e}, 차분 {fd:.6e}")
utt2 = 0.7 * lapu + 0.3 * utt
c2 = np.sum(utt2 * lapu) / np.sum(lapu ** 2)
best = optimize.minimize_scalar(lambda q_: np.mean((utt2 - q_ * lapu) ** 2), bounds=(0, 3), method="bounded", options=dict(xatol=1e-12)).x
near("(4.18) 고정한 파동장에서 가장 잘 맞는 c^2", c2, best, 1e-6)
sg = [(cc, np.sum((utt2 - cc * lapu) * lapu), np.sum(lapu ** 2) * (c2 - cc)) for cc in (0.2, 0.5, 0.9, 1.69)]
check("(4.17)의 합 = ((4.18)의 값 - c^2) * sum (lap u)^2, 부호도 같음", all(abs(a_ - b_) < 1e-9 and (a_ > 0) == (cc < c2) for cc, a_, b_ in sg), f"(4.18)의 값 {c2:.3f}")
near("시간에 따라 변하지 않는 오차의 PDE 계수, 모드 (1, 1)", (W ** 2 * C ** 2 * 2 * PI ** 2) ** 2, 0.0021, 5e-5)
near("시간에 따라 변하지 않는 오차의 PDE 계수, 모드 (20, 20)", (W ** 2 * C ** 2 * 800 * PI ** 2) ** 2, 331, 0.5)
G = np.diag([2.0, 0.5])
stable = lambda tau: np.linalg.norm(np.linalg.matrix_power(np.eye(2) - 2 * tau * G, 400) @ np.ones(2)) < 1
check("경사하강법의 안정 조건 tau < 1 / g_max", stable(0.499) and not stable(0.501))
bad = 0
for _ in range(200):
    JRa = rng.normal(size=(40, 9)) @ np.diag(rng.uniform(0.01, 2, 9))
    gc = lambda A_: np.sum((A_[:, 0] - A_[:, 1:] @ np.linalg.lstsq(A_[:, 1:], A_[:, 0], rcond=None)[0]) ** 2)
    bad += gc(JRa[:32]) > gc(JRa) * (1 + 1e-10)
check("(4.21) R 의 성분을 빼면 g_c 는 커지지 않는다 (무작위 200번)", bad == 0)
n_R, n_th = 10000 + 16 * 101 + 2000, 24961                              # 전체 학습의 Model A. N_f + N_d + N_ic 와 신경망 파라미터의 수
near("전체 학습의 Model A 에서 잔차의 수 (파라미터 24,961개보다 적다)", n_R, 13616, 0 if n_R < n_th else -1)
JRa = rng.normal(size=(12, 1 + 22))                                     # 같은 비율의 작은 문제: 잔차 12개, 신경망 파라미터 22개
check("파라미터가 잔차보다 많고 J_{R,theta} 의 행이 일차독립이면, 고정한 점에서 g_c = 0", gc(JRa) < 1e-20 * np.sum(JRa[:, 0] ** 2) + 1e-24)
Nd = Jc3.size
for nm, H3 in (("A", HA3), ("B", np.hstack([HA3, Hb3]))):
    JR = math.sqrt(1.0 / Nd) * np.hstack([C * Jc3[:, None], H3])
    gc_ = np.sum((JR[:, 0] - JR[:, 1:] @ np.linalg.lstsq(JR[:, 1:], JR[:, 0], rcond=None)[0]) ** 2)
    check(f"이상적인 경우 g_c = (mu_d sigma^2 / N_d) c^2 I_c (Model {nm})", abs(gc_ / (SIG ** 2 / Nd * C ** 2 * info(Jc3, H3)) - 1) < 1e-6)
# Model A 의 v_0 = 0 은 손실 L_v 로만 요구한다. 표본 평균 대신 적분을 쓰면 L_v = ||delta b||^2 이다. 4 x 4 격자, 모드 400개
_, _, HA_, HB_ = store[4]
Z_, Nd_ = np.zeros((400, 401)), Jc.size
JB = math.sqrt(1.0 / Nd_) * np.hstack([C * Jc[:, None], HB_])
JA = np.vstack([JB, np.hstack([Z_, 0.06 * np.diag(om20)])])            # sqrt(mu_v) = 0.06, 미지수는 b / omega
gcv = lambda A_: np.sum((A_[:, 0] - A_[:, 1:] @ np.linalg.lstsq(A_[:, 1:], A_[:, 0], rcond=None)[0]) ** 2)
gB, gA, gA_hard = gcv(JB), gcv(JA), SIG ** 2 / Nd_ * C ** 2 * info(Jc, HA_)
check("L_v 를 손실로만 요구하면 g_c (Model B) <= g_c (Model A) <= v_0 = 0 을 정확히 지킬 때의 값", gB <= gA <= gA_hard * (1 + 1e-9))
near("  4 x 4 격자에서 g_c (Model A) / 정확히 지킬 때의 값", gA / gA_hard, 0.51, 0.005)

print("--- 4.1절의 센서 하나가 주는 방향의 수, 4.2절의 (라), 6.6절의 1.6배")


def time_rank(M):                                   # 시간 함수 행렬의 수치 랭크 (표 4.1 과 같은 배정밀도 기준). 열은 H_A, H_B 와 같은 수
    MM, NN = modes(M)
    om = C * PI * np.sqrt(MM ** 2 + NN ** 2)
    co, si = np.cos(np.outer(TS, om)), np.sin(np.outer(TS, om))
    return np.linalg.matrix_rank(co), np.linalg.matrix_rank(np.hstack([co, si]))


rA, rB = time_rank(20)
near("시간 함수 행렬의 랭크, Model A", rA, 35, 0)
near("시간 함수 행렬의 랭크, Model B", rB, 44, 0)
MM, NN = modes(20)
bad = 0
for _ in range(20):                                 # 무작위 센서 1개, 3개: 랭크 <= 센서 수 x 시간 함수의 랭크
    for k_ in (1, 3):
        xy = rng.integers(10, 91, (k_, 2)) / 100
        HA_, Hb_ = obs_matrices(xy[:, 0], xy[:, 1], MM, NN, scaled=True)
        bad += np.linalg.matrix_rank(HA_) > k_ * rA or np.linalg.matrix_rank(np.hstack([HA_, Hb_])) > k_ * rB
check("센서 하나가 늘리는 랭크는 시간 함수 행렬의 랭크를 넘지 않는다 (무작위 센서 1개와 3개, 40번)", bad == 0)
near("초기조건을 모두 정하는 데 필요한 최소 센서 수, Model A", math.ceil(400 / rA), 12, 0)
near("초기조건을 모두 정하는 데 필요한 최소 센서 수, Model B", math.ceil(800 / rB), 19, 0)
near("Model B 에 필요한 센서의 배수 2 x 35 / 44", 2 * rA / rB, 1.6, 0.05)
rat = {M: 2 * np.divide(*time_rank(M)) for M in range(12, 25, 2)}
check("M 을 12 ~ 24 로 바꾸어도 이 배수는 반올림하여 1.5 또는 1.6", {round(v, 1) for v in rat.values()} <= {1.5, 1.6}, ", ".join(f"M={M}: {v:.2f}" for M, v in rat.items()))
near("  M = 12 와 M = 24 에서 Model A 의 최소 센서 수의 차이 (개수 자체는 M 에 따라 바뀐다)", math.ceil(576 / time_rank(24)[0]) - math.ceil(144 / time_rank(12)[0]), 9, 0)
rows = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "math", "stage4_layout_math.csv"), encoding="utf-8")))
check("계산해 둔 배치 전부에서 rank H_A <= 35 N_s, rank H_B <= 44 N_s", all(int(r["rank_A"]) <= rA * int(r["sensor_count"]) and int(r["rank_B"]) <= rB * int(r["sensor_count"]) for r in rows), f"배치 {len(rows)}개")
bad = tot = 0
for sq in {r["sequence"] for r in rows if r["design"] == "nested"}:
    q_ = sorted((r for r in rows if r["design"] == "nested" and r["sequence"] == sq), key=lambda r: int(r["sensor_count"]))
    for g_ in ("0.0001", "0.01"):
        for tau in np.geomspace(0.02, 200, 60):
            first = [next((int(r["sensor_count"]) for r in q_ if float(r[f"SE_{m}_{g_}_pct"]) <= tau), 999) for m in "AB"]
            tot += 1
            bad += first[1] < first[0]
check("(라) 센서를 더해 가는 계열에서 Model B 가 Model A 보다 적은 센서로 같은 표준오차에 이르는 경우가 없다", bad == 0 and tot == 1200, f"{tot}가지 중 {bad}")

print("--- 4.5절, 5.4절")
p1, p2 = rng.uniform(0, 1, (2, 20000, 2))
p2 = np.clip(p1 + (p2 - p1) * rng.uniform(0, 1, (20000, 1)) ** 3, 0, 1)
mm, nn = rng.integers(1, 21, (2, 20000))
f_ = lambda p: 2 * np.sin(mm * PI * p[:, 0]) * np.sin(nn * PI * p[:, 1])
lhs, rhs = np.abs(f_(p1) - f_(p2)), 2 * PI * np.maximum(mm, nn) * np.linalg.norm(p1 - p2, axis=1)
check("(4.22) 두 센서의 모드 값 차이 (무작위 20,000쌍)", np.all(lhs <= rhs * (1 + 1e-12) + 1e-14), f"좌변 / 우변의 최댓값 {np.max(lhs / np.maximum(rhs, 1e-300)):.3f}")
near("x 를 0.5 에서 0.51 로 옮길 때 m = 2 의 값 (최댓값의 %)", 100 * abs(math.sin(2 * PI * 0.51)), 6, 0.5)
near("95% 신뢰구간의 반폭 / 표준편차 (짝 5개)", stats.t.ppf(0.975, 4) / math.sqrt(5), 1.24, 0.005)
power = lambda d_: 1 - stats.nct.cdf(stats.t.ppf(0.975, 4), 4, d_ * math.sqrt(5)) + stats.nct.cdf(-stats.t.ppf(0.975, 4), 4, d_ * math.sqrt(5))
near("80% 검정력으로 찾을 수 있는 차이 / 표준편차", optimize.brentq(lambda d_: power(d_) - 0.8, 0.5, 4), 1.68, 0.005)
near("윌콕슨 양측 p 의 최솟값", 2 / 2 ** 5, 0.0625, 0)
near("자유도 4 표준편차의 하한 배수", math.sqrt(4 / stats.chi2.ppf(0.975, 4)), 0.60, 0.005)
near("자유도 4 표준편차의 상한 배수", math.sqrt(4 / stats.chi2.ppf(0.025, 4)), 2.87, 0.005)
print(f"\n실패 {fails}건, {time.time() - t0:.0f}초 (numpy {np.__version__})")
sys.exit(fails > 0)
