"""4단계 배치의 수학 지표 (PINN 학습 없음, CPU). PINN 결과를 보기 전에 계산해 두는 사전 등록용이다.

노트북 PINNS_inverse_ic_layout.ipynb 의 Cell 1 ~ 3 을 그대로 실행해 정답 자료(201 격자 FDM), DUDC, 배치를 만든다
(stage4_check.run_nb, 학습 없음). 그 배치마다 다음을 계산한다.

  기하      q_X = 센서 사이 최소 거리의 절반 (separation distance). fill_dist 등은 노트북 Cell 3 의 값
  신호      S_c = ||dd/dc|| / (NOISE * AMP) (노트북 Cell 3 의 info_sens_c 와 같은 값)
  시간      Lambda = E_w[t^2] / Var_w(t), w(t) = sum_s u_t(x_s, t)^2. 스케일 항등식 du/dc = (t/c) u_t 로 DUDC 에서 계산
  공간      Phi_X (센서 x 모드 400개) 의 특이값과 조건수, 모든 센서에서 0 인 모드의 수와 그 에너지 비율
  모드 모형 (1단계 보고서 6장, 부록 C.4 와 같은 모형, 모드 m, n <= 20)
            관측 행렬 H_A = [phi_k(x_s) cos(w_k t_l)], H_B = [H_A, phi_k(x_s) sin(w_k t_l)] 의 랭크, 특이값, 조건수
            초기조건을 모를 때 c 에 대한 정보 I(alpha) = (1/s^2) min_theta (||J_c - H theta||^2 + alpha ||theta||^2)
            alpha = 0 (사전 정보 없음), 1e-8, 1e-6 (0 으로 가는 경향), 1e-4, 1e-2 (1단계 6장과 같은 두 값).
            rho = I / I_0, I_0 = ||J_c||^2 / s^2. alpha = 0 은 수치 랭크(numpy 기본 허용오차) 밖의 방향만 남긴 값이다
            정보로 본 표준오차 SE = 1 / sqrt(I) (c 의 백분율). alpha = 0 이면 불편 추정량의 Cramer-Rao 하한이고,
            alpha > 0 이면 그 정규 사전분포 아래의 사후 표준편차(선형화)다. PINN 오차의 하한이 아니다.
            유효 자유도 df(alpha) = sum s_i^2 / (s_i^2 + alpha)

검산: 첫 묶음 CSV 와 배치 해시, info_sens_c 비교 / 모드 계수(구적 대 해석식) / 모드 모형과 FDM 의 S_c 비교 /
      스케일 항등식 (c DUDC / t 대 시간 4차 중심차분 u_t) / nested 계열의 단조성 (센서를 더하면 정보가 줄지 않음) /
      시간 이동 상계 I_B(0) <= I_0 / Lambda / I_B <= I_A (B 의 성가신 방향이 A 의 것을 포함).
실행: python3 layout_math_indicators.py  (CPU 몇 분) -> ../results/math/stage4_layout_math.csv, 표준 출력은 *_out.txt 로 저장
"""
import csv
import math
import os
import shutil
import sys
import tempfile
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage4_check as s4  # noqa: E402  (노트북 셀 실행 도구)

M = 20                                    # 모드 m, n = 1 .. M (1단계 6장, 부록 C.4 와 같음)
ALPHAS = (0.0, 1e-8, 1e-6, 1e-4, 1e-2)
OUT_CSV = os.path.normpath(os.path.join(HERE, "..", "results", "math", "stage4_layout_math.csv"))
REF_GRIDS = (4, 9, 16, 36)                # 기존 노트북의 격자 배치 (grid16 은 2 ~ 3단계의 고정 배치)


def akey(a):
    return "0" if a == 0 else f"{a:g}"


def pct(x):
    return f"{x:.3g}"


def med_range(v):
    v = np.asarray(v, float)
    return f"{np.median(v):.3g} [{v.min():.3g}, {v.max():.3g}]"


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    return float(rx @ ry / math.sqrt((rx @ rx) * (ry @ ry)))


def mode_env(ns):
    """배치와 상관없는 양: 정규화한 정답 자료, 모드 400개, 참 계수(초기 변위를 구적), 시간 인자."""
    C, NOISE, AMP = ns["C_TRUE"], ns["NOISE"], ns["AMP"]
    ts = np.asarray(ns["ts_obs"], float)
    U0 = ns["U_true"][0] / AMP                                   # 정규화한 초기 변위 (201 x 201, [iy, ix])
    DUDC = ns["DUDC"] / AMP                                      # [시각, iy, ix] (101 격자)
    sig = NOISE                                                  # 정규화한 자료에서 잡음 표준편차
    m = np.arange(1, M + 1)
    MM, NN = np.meshgrid(m, m, indexing="ij"); MM, NN = MM.ravel(), NN.ravel()
    Wk = math.pi * np.sqrt(MM ** 2 + NN ** 2)
    K = Wk.size
    x201 = np.linspace(0.0, 1.0, U0.shape[0]); h = x201[1] - x201[0]
    wq = np.full(x201.size, h); wq[[0, -1]] = h / 2              # 사다리꼴 가중치
    Sm = np.sin(math.pi * np.outer(x201, m))                      # (201, M)
    A2 = 2.0 * (Sm * wq[:, None]).T @ U0.T @ (Sm * wq[:, None])   # A2[m, n] = int int u0 phi_mn
    a = A2.ravel()                                                # (m, n) 순서 = MM, NN
    Ct = np.cos(C * np.outer(ts, Wk))                            # (T, K)
    St = np.sin(C * np.outer(ts, Wk))
    Dt = -ts[:, None] * Wk[None, :] * St                         # d/dc cos(c W t)
    return types.SimpleNamespace(DUDC=DUDC, ts=ts, sig=sig, C=C, NOISE=NOISE, AMP=AMP, K=K, MM=MM, NN=NN, a=a, Ct=Ct, St=St, Dt=Dt)


def layout_record(key, design, seq, lay, E):
    """배치 하나의 지표. E 는 mode_env 가 만든 것이다. 5단계 배치도 이 함수로 계산한다 (stage5_layout_math.py)."""
    DUDC, ts, sig, C, NOISE, AMP, K = E.DUDC, E.ts, E.sig, E.C, E.NOISE, E.AMP, E.K
    MM, NN, a, Ct, St, Dt = E.MM, E.NN, E.a, E.Ct, E.St, E.Dt
    ix, iy = np.asarray(lay["ix"]), np.asarray(lay["iy"])
    sx, sy = ix / 100.0, iy / 100.0
    S = sx.size
    P = 2.0 * np.sin(math.pi * np.outer(sx, MM)) * np.sin(math.pi * np.outer(sy, NN))   # (S, K)
    # 기하
    Dm = np.sqrt((sx[:, None] - sx[None, :]) ** 2 + (sy[:, None] - sy[None, :]) ** 2)
    np.fill_diagonal(Dm, np.inf)
    qX = 0.5 * Dm.min()
    # 공간 행렬
    sP = np.linalg.svd(P, compute_uv=False)
    invis = np.max(np.abs(P), axis=0) < 1e-12
    # 시간 지표 (FDM 의 DUDC)
    Jf = DUDC[:, iy, ix]                                    # (T, S)
    g = np.zeros_like(Jf); g[1:] = Jf[1:] / ts[1:, None]    # u_t / c
    JJ = np.sum(Jf * Jf)
    lam = JJ / (JJ - np.sum(Jf * g) ** 2 / np.sum(g * g))
    # 모드 모형
    Jc = (Dt[:, None, :] * (P * a[None, :])[None, :, :]).sum(-1).ravel()        # (T*S,)
    HA = (Ct[:, None, :] * P[None, :, :]).reshape(-1, K)
    HB = np.concatenate([HA, (St[:, None, :] * P[None, :, :]).reshape(-1, K)], axis=1)
    I0 = float(Jc @ Jc) / sig ** 2
    gm = np.zeros((ts.size, S)); gm[1:] = Jc.reshape(ts.size, S)[1:] / ts[1:, None]
    gm = gm.ravel()
    lam_mode = float(Jc @ Jc) / (float(Jc @ Jc) - float(Jc @ gm) ** 2 / float(gm @ gm))
    rec = dict(layout_key=key, design=design, sequence=seq, sensor_count=S, layout_hash=lay["layout_hash"],
               q_X=qX, fill_dist=lay["fill_dist"], nn_mean=lay["nn_mean"], voronoi_cv=lay["voronoi_cv"],
               S_c=lay["info_sens_c"] / (NOISE * AMP), S_c_mode=math.sqrt(I0), Lambda=lam, Lambda_mode=lam_mode,
               kappa_Phi=float(sP[0] / sP[-1]), invisible_modes=int(invis.sum()),
               invisible_energy=float(np.sum(a[invis] ** 2) / np.sum(a ** 2)))
    for name, H in (("A", HA), ("B", HB)):
        U, s, _ = np.linalg.svd(H, full_matrices=False)
        tol = s[0] * max(H.shape) * np.finfo(float).eps
        r = int(np.sum(s > tol))
        p = U.T @ Jc
        rec[f"rank_{name}"] = r
        rec[f"ncols_{name}"] = H.shape[1]
        rec[f"smin_{name}"] = float(s[-1])
        rec[f"kappa_{name}"] = float(s[0] / s[-1]) if s[-1] > tol else float("inf")
        for al in ALPHAS:
            if al == 0:
                absorbed = float(np.sum(p[:r] ** 2))
            else:
                absorbed = float(np.sum(s ** 2 / (s ** 2 + al) * p ** 2))
                rec[f"df_{name}_{akey(al)}"] = float(np.sum(s ** 2 / (s ** 2 + al)))
            I = max(float(Jc @ Jc) - absorbed, 0.0) / sig ** 2
            rec[f"I_{name}_{akey(al)}"] = I
            rec[f"rho_{name}_{akey(al)}"] = I / I0
            rec[f"SE_{name}_{akey(al)}_pct"] = (100.0 / (C * math.sqrt(I))) if I > 0 else float("inf")
    return rec


def main():
    t_start = time.time()
    tmp = tempfile.mkdtemp(prefix="layout_math_")
    try:
        ns = s4.run_nb(s4.NB_PATH, 4, os.path.join(tmp, "nbout"), run=False, stop_after=3)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    L = ns["LAYOUTS"]
    E = mode_env(ns)
    C, NOISE, AMP, ts, DUDC, sig = E.C, E.NOISE, E.AMP, E.ts, E.DUDC, E.sig
    print(f"노트북 Cell 1 ~ 3 실행: {time.time() - t_start:.0f}s, 배치 {len(L)}개, AMP = {AMP:.10f}, "
          f"c = {C}, NOISE = {NOISE}, 시각 {ts.size}개")

    # ---------------- 검산 1: 첫 묶음 CSV 와 같은 배치, 같은 info_sens_c ----------------
    first = {}
    with open(s4.FIRST_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            first[r["layout_key"]] = r
    worst = 0.0
    for k, r in sorted(first.items()):
        lay = L[k]
        assert lay["layout_hash"] == r["layout_hash"], k
        worst = max(worst, abs(lay["info_sens_c"] / float(r["info_sens_c"]) - 1))
    print(f"[검산 1] 첫 묶음 CSV 의 배치 {len(first)}개: 해시 모두 같음, info_sens_c 최대 상대 차이 {worst:.1e}")

    # ---------------- 모드와 참 계수 ----------------
    MM, NN, a = E.MM, E.NN, E.a
    a_quad = a
    sg = ns["SIGMA"]
    a_ana = np.zeros(E.K)
    for xs_, ys_, amp in ns["STONES"]:
        a_ana += amp * 2 * (2 * math.pi * sg ** 2) * np.exp(-sg ** 2 * math.pi ** 2 * (MM ** 2 + NN ** 2) / 2) \
            * np.sin(MM * math.pi * xs_) * np.sin(NN * math.pi * ys_)
    a_ana /= AMP
    print(f"[검산 2] 모드 계수: 구적 대 해석식 최대 차이 {np.abs(a_quad - a_ana).max():.1e} "
          f"(|a| 최대 {np.abs(a).max():.4f}, RMS {np.sqrt(np.mean(a ** 2)):.4f}). "
          f"m, n <= {M} 밖의 에너지 비율 (해석식으로 m, n <= 40 과 비교) 은 아래")
    m40 = np.arange(1, 41)
    M40, N40 = np.meshgrid(m40, m40, indexing="ij")
    a40 = np.zeros(M40.shape)
    for xs_, ys_, amp in ns["STONES"]:
        a40 += amp * 2 * (2 * math.pi * sg ** 2) * np.exp(-sg ** 2 * math.pi ** 2 * (M40 ** 2 + N40 ** 2) / 2) \
            * np.sin(M40 * math.pi * xs_) * np.sin(N40 * math.pi * ys_)
    inside = (M40 <= M) & (N40 <= M)
    print(f"         초기 변위 에너지 중 m 또는 n > {M} 인 부분: {np.sum(a40[~inside] ** 2) / np.sum(a40 ** 2):.1e}")
    print(f"         참고: 능형 alpha 는 계수에 표준편차 s / sqrt(alpha) 의 정규 사전분포를 둔 것과 같다 "
          f"(alpha = 1e-4: {sig / math.sqrt(1e-4):.2f}, 1e-2: {sig / math.sqrt(1e-2):.2f})")

    # ---------------- 검산 3: 스케일 항등식 du/dc = (t/c) u_t ----------------
    U101 = ns["U_true"][:, ::2, ::2] / AMP
    dt = ts[1] - ts[0]
    l = np.arange(2, ts.size - 2)
    ut4 = (-U101[l + 2] + 8 * U101[l + 1] - 8 * U101[l - 1] + U101[l - 2]) / (12 * dt)
    ut_from_dudc = C * DUDC[l] / ts[l][:, None, None]
    rel_si = np.linalg.norm(ut_from_dudc - ut4) / np.linalg.norm(ut4)
    print(f"[검산 3] 스케일 항등식: || c DUDC / t - u_t || / || u_t || = {rel_si:.1e} "
          f"(u_t 는 시간 4차 중심차분, t = 0.02 ~ 0.98, 101 x 101 격자점 전체)")

    # ---------------- 배치 목록 ----------------
    todo = []
    for j in range(ns["N_LAYOUTS"]):
        for n in ns["SENSOR_COUNTS"]:
            todo.append((f"random{n}_L{j}", "independent", f"L{j}"))
    for j in range(ns["N_NESTED"]):
        for n in ns["SENSOR_COUNTS"]:
            key = f"random{n}_L{j}" if n == max(ns["SENSOR_COUNTS"]) else f"nested{n}_S{j}"
            todo.append((key, "nested", f"S{j}"))
    grid_layouts = {}
    for n in REF_GRIDS:
        lay = ns["make_layout"]("grid", n)
        grid_layouts[lay["key"]] = lay
        todo.append((lay["key"], "grid", "grid"))

    cache, rows = {}, []
    t0 = time.time()
    for key, design, seq in todo:
        lay = L.get(key) or grid_layouts[key]
        if key not in cache:
            cache[key] = layout_record(key, design, seq, lay, E)
        rec = dict(cache[key]); rec["design"] = design; rec["sequence"] = seq
        rows.append(rec)
    print(f"배치 {len(cache)}개 (중복 제외) 계산: {time.time() - t0:.0f}s")

    # ---------------- 검산 4 ~ 6 ----------------
    ratio = np.array([r["S_c_mode"] / r["S_c"] for r in cache.values()])
    print(f"[검산 4] 모드 모형의 sqrt(I_0) / FDM 의 S_c: {ratio.min():.4f} ~ {ratio.max():.4f}")
    viol, checked = 0, 0
    for j in range(ns["N_NESTED"]):
        seqrows = [r for r in rows if r["design"] == "nested" and r["sequence"] == f"S{j}"]
        seqrows.sort(key=lambda r: r["sensor_count"])
        L36 = L[f"random{max(ns['SENSOR_COUNTS'])}_L{j}"]
        pts36 = set(zip(L36["ix"], L36["iy"]))
        for r in seqrows:
            lay = L.get(r["layout_key"])
            assert set(zip(lay["ix"], lay["iy"])) <= pts36
        for q in ["S_c"] + [f"I_{mm}_{akey(al)}" for mm in "AB" for al in ALPHAS]:
            for r1, r2 in zip(seqrows[:-1], seqrows[1:]):
                u, w = r1[q], r2[q]
                scale = r1["S_c_mode"] ** 2 if q.startswith("I_") else r1["S_c"]
                checked += 1
                if w < u - 1e-9 * u - 1e-12 * scale:     # 1e-12 * I_0 아래는 부동소수점 반올림으로 본다
                    viol += 1
    print(f"[검산 5] nested 계열 {ns['N_NESTED']}개: 작은 배치가 큰 배치의 부분집합임을 확인. "
          f"S_c 와 I(A, B, alpha {len(ALPHAS)}개)가 개수에 따라 줄어든 곳 {viol} / {checked} "
          f"(허용오차: 상대 1e-9 + I_0 의 1e-12)")
    bad = sum(1 for r in cache.values() if r["I_B_0"] > r["S_c_mode"] ** 2 / r["Lambda_mode"] * (1 + 1e-9) + 1e-9)
    print(f"[검산 6] 시간 이동 상계 I_B(alpha=0) <= I_0 / Lambda (모드 모형): 어긴 배치 {bad} / {len(cache)}. "
          f"Lambda 의 FDM 대 모드 모형 차이 최대 "
          f"{max(abs(r['Lambda'] / r['Lambda_mode'] - 1) for r in cache.values()):.1e}")

    badAB = sum(1 for r in cache.values() for al in ALPHAS
                if r[f"I_B_{akey(al)}"] > r[f"I_A_{akey(al)}"] * (1 + 1e-9) + 1e-12 * r["S_c_mode"] ** 2)
    print(f"[검산 7] I_B <= I_A (B 의 성가신 방향이 A 의 것을 포함): 어긴 경우 {badAB} / {len(cache) * len(ALPHAS)}")

    # ---------------- 저장 ----------------
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    cols = list(rows[0].keys())
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"저장: {os.path.relpath(OUT_CSV, HERE)} ({len(rows)}행)")

    # ---------------- 요약 1: 개수별 (독립 무작위 배치 L0 ~ L9) ----------------
    counts = ns["SENSOR_COUNTS"]
    ind = [r for r in rows if r["design"] == "independent"]
    by = {n: [r for r in ind if r["sensor_count"] == n] for n in counts}
    print("\n[요약 1] 독립 무작위 배치 10개의 중앙값 [최소, 최대]")
    print("  개수 | 관측 수 | rank H_A /400 | rank H_B /800 | S_c | Lambda | kappa(Phi_X) | q_X | fill_dist")
    for n in counts:
        R = by[n]
        print(f"  {n:4d} | {n * ts.size:6d} | {med_range([r['rank_A'] for r in R])} | {med_range([r['rank_B'] for r in R])} | "
              f"{med_range([r['S_c'] for r in R])} | {med_range([r['Lambda'] for r in R])} | "
              f"{med_range([r['kappa_Phi'] for r in R])} | {med_range([r['q_X'] for r in R])} | "
              f"{med_range([r['fill_dist'] for r in R])}")
    print("\n  센서 하나가 더하는 수치 랭크 (rank / 개수): " + ", ".join(
        f"{n}: A {np.median([r['rank_A'] for r in by[n]]) / n:.1f}, B {np.median([r['rank_B'] for r in by[n]]) / n:.1f}"
        for n in counts))
    for al in (1e-4, 1e-2):
        print(f"\n  alpha = {akey(al)}: 남는 정보 비율 rho 와 정보로 본 SE (c 의 %)")
        print("  개수 | rho_A | rho_B | SE_A % | SE_B % | SE_B / SE_A")
        for n in counts:
            R = by[n]
            print(f"  {n:4d} | {med_range([r[f'rho_A_{akey(al)}'] for r in R])} | {med_range([r[f'rho_B_{akey(al)}'] for r in R])} | "
                  f"{med_range([r[f'SE_A_{akey(al)}_pct'] for r in R])} | {med_range([r[f'SE_B_{akey(al)}_pct'] for r in R])} | "
                  f"{med_range([r[f'SE_B_{akey(al)}_pct'] / r[f'SE_A_{akey(al)}_pct'] for r in R])}")
    print("\n  사전 정보의 세기에 따른 SE 의 중앙값 (c 의 %, 계수 사전 표준편차 = 0.01 / sqrt(alpha))")
    print("  개수 | " + " | ".join(f"A a={akey(al)}" for al in ALPHAS) + " | " + " | ".join(f"B a={akey(al)}" for al in ALPHAS))
    for n in counts:
        R = by[n]
        print(f"  {n:4d} | " + " | ".join(pct(np.median([r[f'SE_A_{akey(al)}_pct'] for r in R])) for al in ALPHAS) + " | "
              + " | ".join(pct(np.median([r[f'SE_B_{akey(al)}_pct'] for r in R])) for al in ALPHAS))
    print("\n  유효 자유도 df (초기조건 계수 중 자료가 정하는 수)")
    print("  개수 | df_A(1e-4) | df_B(1e-4) | df_A(1e-2) | df_B(1e-2)")
    for n in counts:
        R = by[n]
        print(f"  {n:4d} | {med_range([r['df_A_0.0001'] for r in R])} | {med_range([r['df_B_0.0001'] for r in R])} | "
              f"{med_range([r['df_A_0.01'] for r in R])} | {med_range([r['df_B_0.01'] for r in R])}")

    # ---------------- 요약 2: 개수 효과와 위치 효과의 크기 ----------------
    print("\n[요약 2] log10 I 의 분산 나누기 (독립 무작위 배치 60개): 개수 사이 / 같은 개수 안(배치)")
    for mm in "AB":
        for al in ALPHAS:
            q = f"I_{mm}_{akey(al)}"
            v = np.array([math.log10(r[q]) if r[q] > 0 else np.nan for r in ind])
            if np.isnan(v).any():
                print(f"  {q}: 0 인 배치가 있어 생략 ({int(np.isnan(v).sum())}개)")
                continue
            grp = np.array([r["sensor_count"] for r in ind])
            tot = np.var(v)
            within = np.mean([np.var(v[grp == n]) * (grp == n).sum() for n in counts]) * len(counts) / len(v)
            print(f"  {q:10s}: 전체 분산 {tot:.3f}, 같은 개수 안 {within:.3f} ({within / tot:.0%}), "
                  f"개수별 최대/최소 비: " + ", ".join(
                      f"{n}:{max(r[q] for r in by[n]) / min(r[q] for r in by[n]):.3g}" for n in counts))

    # ---------------- 요약 3: 같은 개수 안의 상관 (배치 지표와 정보) ----------------
    print("\n[요약 3] 같은 개수 안에서 순위 상관 (개수마다 Spearman, 6개 개수의 값)")
    for q in ("I_A_0.0001", "I_B_0.0001", "I_B_0.01"):
        for x in ("S_c", "fill_dist", "q_X", "Lambda", "kappa_Phi"):
            rs = [spearman([r[x] for r in by[n]], [r[q] for r in by[n]]) for n in counts]
            print(f"  {q:10s} 대 {x:9s}: " + ", ".join(f"{n}:{v:+.2f}" for n, v in zip(counts, rs)))

    # ---------------- 요약 4: 기존 격자 배치 ----------------
    print("\n[요약 4] 기존 노트북의 격자 배치 (grid16 은 2 ~ 3단계 고정 배치)")
    print("  배치 | 보이지 않는 모드 (에너지 비율) | S_c | Lambda | rho_A(1e-4) | rho_B(1e-4) | SE_A(1e-4)% | SE_B(1e-4)% | SE_A(1e-2)% | SE_B(1e-2)% | rank H_A | rank H_B")
    for key in grid_layouts:
        r = cache[key]
        print(f"  {key:7s} | {r['invisible_modes']:3d} ({r['invisible_energy']:.1e}) | {r['S_c']:.4g} | {r['Lambda']:.3g} | "
              f"{r['rho_A_0.0001']:.3g} | {r['rho_B_0.0001']:.3g} | {pct(r['SE_A_0.0001_pct'])} | {pct(r['SE_B_0.0001_pct'])} | "
              f"{pct(r['SE_A_0.01_pct'])} | {pct(r['SE_B_0.01_pct'])} | {r['rank_A']} | {r['rank_B']}")
    print(f"\n전체 {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
