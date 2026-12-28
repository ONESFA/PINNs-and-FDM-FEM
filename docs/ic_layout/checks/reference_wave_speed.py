# 정답 자료(201 격자 FDM)와 잡음 자체가 가리키는 파속을 잰다. PINN 학습은 하지 않는다 (CPU, 약 1분).
# 왜: 4단계에서 센서가 많을 때 PINN 의 c 가 0.8 보다 조금 작게 나온다 (4단계_종합.md 3장). 그 까닭이 자료에 있는지 본다.
#   [1] 정답 자료 전체에 가장 잘 맞는 c. 초기 변위를 격자의 사인 모드로 바꾸면 정확한 해가 cos(c w t) 로 움직인다.
#       모드마다의 계수를 FDM 자료에서 구해, 제곱 차이가 가장 작은 c 를 찾는다 (잡음 없음)
#   [2] PINN 이 본 것과 같은 자료(잡음 포함)를 배치마다 모드 모형에 맞춘 c (센서 24, 36개. Model A 는 12, 16개도).
#       A: 초기 변위의 계수 400개를 모름, 초기 속도 0. B: 초기 속도의 계수 400개도 모름.
#       계수에는 1단계 6장, layout_math_indicators.py 와 같은 능형 alpha 를 둔다. c 마다 계수를 최소제곱으로 구하고, 목적 함수가 가장 작은 c 를 찾는다
# 실행: python reference_wave_speed.py > reference_wave_speed_out.txt
import csv
import functools
import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage4_check as s4  # noqa: E402  (노트북 셀 실행 도구)

M = 20                          # 모드 m, n = 1 .. M (layout_math_indicators.py 와 같음)
ALPHAS = (1e-2, 1e-4)
RUNS = os.path.join(HERE, "..", "results", "stage4", "stage4_runs_1daae0a005.csv")


def lowest(f, rounds=3):
    """0.76 ~ 0.84 를 0.01 간격으로 보고, 가장 작은 곳의 양옆을 4배씩 촘촘히 다시 본다 (0.0025, 0.000625). 마지막에 포물선으로 다듬는다.
    살펴보는 c 가 늘 같은 눈금 위에 있어서, 한 번 계산한 삼각함수를 다른 배치에서도 쓴다"""
    seen, step, center = {}, 0.01, 0.80
    for _ in range(rounds):
        x = np.round(center + step * np.arange(-4, 5), 6)
        for v in x:
            if v not in seen:
                seen[v] = f(float(v))
        y = np.array([seen[v] for v in x])
        k = int(np.clip(y.argmin(), 1, 7))
        center, d, step = x[k], step, step / 4
    a, b, c = y[k - 1], y[k], y[k + 1]
    return float(x[k] + 0.5 * d * (a - c) / (a - 2 * b + c))


def main():
    tmp = tempfile.mkdtemp(prefix="reference_c_")
    try:
        ns = s4.run_nb(s4.NB_PATH, 4, os.path.join(tmp, "nbout"), run=False, stop_after=3)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    C, NOISE, AMP = ns["C_TRUE"], ns["NOISE"], ns["AMP"]
    ts = np.asarray(ns["ts_obs"], float)
    U = np.asarray(ns["U_true"], float) / AMP                    # [시각, iy, ix], 201 격자
    info = ns["info_true"]
    print(f"정답 FDM: 격자 {info['nx']}, 시간 걸음 {info['nt']}, c dt/h = {info['cfl']:.3f}, 참 c = {C}, 시각 {ts.size}개")

    # ---------------- [1] 정답 자료 전체에 가장 잘 맞는 c ----------------
    n = U.shape[1] - 1
    m = np.arange(1, n)
    S = np.sin(math.pi * np.outer(m, m) / n)                     # 격자의 사인 변환 (자기 자신이 역변환 x 2/n)
    A = np.stack([(2 / n) ** 2 * S @ u[1:-1, 1:-1] @ S for u in U])   # 시각마다의 모드 계수
    w = math.pi * np.sqrt(m[:, None] ** 2 + m[None, :] ** 2)
    back = S @ A[0] @ S
    print(f"\n[1] 정답 자료 전체 (잡음 없음). 사인 변환을 되돌린 차이의 최댓값 {np.abs(back - U[0][1:-1, 1:-1]).max():.1e}")
    sse = lambda c: float(sum(((A[k] - A[0] * np.cos(c * w * t)) ** 2).sum() for k, t in enumerate(ts)))
    best = lowest(sse)
    tot = float((A ** 2).sum())
    print(f"  가장 잘 맞는 c = {best:.6f} (0.8 과의 차이 {100 * (best - C) / C:+.4f}%)")
    print(f"  상대 차이(L2): c = 0.8 에서 {math.sqrt(sse(C) / tot):.2e}, 가장 잘 맞는 c 에서 {math.sqrt(sse(best) / tot):.2e}")

    # ---------------- [2] 같은 자료를 모드 모형에 맞춘 c ----------------
    q = np.arange(1, M + 1)
    MM, NN = (z.ravel() for z in np.meshgrid(q, q, indexing="ij"))
    W = math.pi * np.sqrt(MM ** 2 + NN ** 2)
    pinn = {}
    with open(RUNS, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["budget"] == "full_lr1e-4":
                pinn.setdefault((r["layout_key"], r["model"]), []).append(float(r["c_raw"]))

    @functools.lru_cache(maxsize=None)
    def trig(c):
        ct, st = np.cos(c * np.outer(ts, W)), np.sin(c * np.outer(ts, W))
        return ct, st, ct.T @ ct, ct.T @ st, st.T @ st

    def data(lay):
        """센서의 기록 (시각, 센서). 노트북 make_observations 의 d_obs 를 진폭으로 나눈 값"""
        ix, iy = np.asarray(lay["ix"]), np.asarray(lay["iy"])
        return U[:, 2 * iy, 2 * ix] + NOISE * ns["NOISE_FIELD"][:, iy, ix]

    def estimate(lay, model, alpha):
        ix, iy, d = np.asarray(lay["ix"]), np.asarray(lay["iy"]), data(lay)
        Phi = 2 * np.sin(math.pi * np.outer(ix / 100, MM)) * np.sin(math.pi * np.outer(iy / 100, NN))   # (센서, 모드)

        def cost(c):
            """정규방정식으로 계수를 없앤 목적 함수 ||d - H a||^2 + alpha ||a||^2"""
            ct, st, cc, cs, ss = trig(c)
            hd, G = (Pd * ct.T).sum(1), P * cc
            if model == "B":
                hd = np.concatenate([hd, (Pd * st.T).sum(1)])
                G = np.block([[G, P * cs], [P * cs.T, P * ss]])
            G[np.diag_indices(len(G))] += alpha
            return float((d ** 2).sum() - hd @ np.linalg.solve(G, hd))

        P, Pd = Phi.T @ Phi, Phi.T @ d.T
        return lowest(cost)

    lay = ns["LAYOUTS"]["random36_L0"]
    same = np.abs(ns["make_observations"](lay, NOISE)["d_obs"] / AMP - data(lay)).max()
    print("\n[2] 배치마다 같은 자료(잡음 포함)를 모드 모형에 맞춘 c 의 치우침 (c - 0.8) / 0.8 [%]. PINN 은 seed 5개 평균 c")
    print(f"  노트북 make_observations 의 자료와의 차이(random36_L0): 최대 {same:.0e}")
    print("  배치 10개: 중앙값 (최소 ~ 최대), 0 아래인 배치 수")
    med = lambda x: f"{np.median(x):+.3f} ({min(x):+.3f} ~ {max(x):+.3f}), {int((np.array(x) < 0).sum())}/10"
    for name, tag, models in (("nested12_S", "nested 12개", "A"), ("nested16_S", "nested 16개", "A"), ("nested24_S", "nested 24개", "AB"),
                              ("random24_L", "독립 배치 24개", "AB"), ("random36_L", "36개 (두 설계가 같은 배치)", "AB")):
        keys = [f"{name}{j}" for j in range(10)]
        for model in models:
            p = [100 * (np.mean(pinn[(k, model)]) - C) / C for k in keys]
            print(f"  {tag} {model}: PINN {med(p)}")
            print("      배치 0~9, PINN: " + ", ".join(f"{x:+.3f}" for x in p))
            for a in ALPHAS:
                e = [100 * (estimate(ns["LAYOUTS"][k], model, a) - C) / C for k in keys]
                near = sum(abs(x) < abs(y) for x, y in zip(e, p))
                print(f"      모드 모형, alpha {a:g}: {med(e)} | PINN 보다 0.8 에 가까운 배치 {near}/10")
                print(f"      배치 0~9, alpha {a:g}: " + ", ".join(f"{x:+.3f}" for x in e))


if __name__ == "__main__":
    main()
