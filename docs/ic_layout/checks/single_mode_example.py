"""6단계 수학 절의 재료: 모드 하나만 따로 보이는 이상적인 경우의 예제 계산. PINN, FDM 실험이 아니다.

모드 하나에서 Model A 는 a cos(wt) 만 쓴다 (v0 = 0 을 앎). Model B 는 a cos(wt) + b sin(wt) 를 쓴다 (v0 모름).
참값(b = 0)에서 c 방향은 du/dc = -a W t sin(wt) 다. 초기조건 방향은 A 에서 cos(wt), B 에서 cos(wt) 와 sin(wt) 다.
rho = (초기조건 방향으로 설명되지 않고 남는 c 방향의 제곱 노름) / (c 방향의 제곱 노름).
잡음이 백색이고 정칙화가 없으면, 초기조건을 모를 때의 c 정보는 rho x (초기조건을 알 때의 c 정보) 다.
Lambda = E_w[t^2] / Var_w(t) 이고, 가중치 w(t) = sin^2(wt) 는 u_t^2 의 시간 모양이다.
B 의 초기조건에는 시간 이동한 상태도 들어가므로 rho_B <= 1/Lambda 이어야 한다 (README TODO "수학 절").
실행: python3 single_mode_example.py (CPU 몇 초)
"""
import numpy as np


def rho(t, w):
    g = t * np.sin(w * t)
    out = []
    for cols in ([np.cos(w * t)], [np.cos(w * t), np.sin(w * t)]):
        X = np.stack(cols, 1)
        r = g - X @ np.linalg.lstsq(X, g, rcond=None)[0]
        out.append(float(r @ r / (g @ g)))
    wt = np.sin(w * t) ** 2
    tbar = float((wt * t).sum() / wt.sum())
    lam = float((wt * t * t).sum() / (wt * (t - tbar) ** 2).sum())
    return out[0], out[1], lam


print("1) 창이 아주 짧은 극한 (연속 시간을 점 200,001개로 근사)")
tc = np.linspace(0.0, 1.0, 200001)
for L in (0.01, 0.1):
    a, b, _ = rho(tc, L)
    print(f"   wT = {L:<4}: rho_A = {a:.4f} (4/9 = {4 / 9:.4f}), rho_B = {b:.4f} (1/36 = {1 / 36:.4f}), A/B = {a / b:.2f}")

C, T, NT = 0.8, 1.0, 101          # 이 연구의 C_TRUE, T, N_T_OBS (Cell 1)
t = np.linspace(0.0, T, NT)
print(f"2) c = {C}, T = {T}, 관측 시각 {NT}개. 모드 (m, n) 의 w = c pi sqrt(m^2 + n^2)")
for m, n in [(1, 1), (2, 1), (2, 2), (3, 3), (5, 5), (10, 10)]:
    w = C * np.pi * np.hypot(m, n)
    a, b, lam = rho(t, w)
    print(f"   ({m:2d},{n:2d}) wT = {w * T:6.2f} (주기 {w * T / (2 * np.pi):4.2f}개): rho_A = {a:.3f}, rho_B = {b:.3f}, "
          f"A/B = {a / b:6.2f}, 1/Lambda = {1 / lam:.3f}")

print("3) wT 를 0.05 ~ 120 에서 24,000점으로 훑기 (관측 시각 101개)")
ws = np.linspace(0.05, 120.0, 24000)
R = np.array([rho(t, w) for w in ws])
ratio = R[:, 0] / R[:, 1]
print(f"   A/B 의 최솟값 {ratio.min():.3f} (wT = {ws[ratio.argmin()]:.2f})")
print(f"   rho_B > 1/Lambda 인 점: {(R[:, 1] > 1 / R[:, 2] + 1e-12).sum()} / {len(ws)}")
