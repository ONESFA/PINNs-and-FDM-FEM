"""5단계 배치(유형 네 가지)의 수학 지표. PINN 학습은 하지 않는다 (CPU). 5단계의 PINN 결과를 보기 전에 계산해 둔다.

센서 개수 8, 12, 24 (사용자 결정, 2026-12-28) x 유형 4 (uniform, random, clustered, boundary) x 배치 10 = 120개.
배치는 노트북 Cell 3 이 만든 것이고 5단계의 실행 목록(stage5_specs)이 쓰는 것과 같다. random 30개는 4단계의 독립 배치다.
지표의 식은 4단계와 같은 함수(layout_math_indicators.py 의 mode_env, layout_record)를 쓴다. 뜻은 4단계_배치수학지표.md 2장.

검산: random 30개의 값이 4단계 CSV 와 같은지 / I_B <= I_A / 시간 이동 상계 I_B(0) <= I_0 / Lambda.
실행: python stage5_layout_math.py  (CPU 1분 안쪽) -> ../results/math/stage5_layout_math.csv, 표준 출력은 *_out.txt 로 저장
"""
import csv
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout_math_indicators as lm  # noqa: E402
import stage4_check as s4  # noqa: E402

COUNTS = (8, 12, 24)
KINDS = ("uniform", "random", "clustered", "boundary")
KO = dict(uniform="균등", random="무작위", clustered="군집", boundary="경계")
LAYOUTS = 10
MATH = os.path.normpath(os.path.join(HERE, "..", "results", "math"))
OUT_CSV = os.path.join(MATH, "stage5_layout_math.csv")
S4_CSV = os.path.join(MATH, "stage4_layout_math.csv")


def main():
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="layout_math5_")
    try:
        ns = s4.run_nb(s4.NB_PATH, 4, os.path.join(tmp, "nbout"), run=False, stop_after=3)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    L, E = ns["LAYOUTS"], lm.mode_env(ns)
    rows = []
    for n in COUNTS:
        for kind in KINDS:
            for j in range(LAYOUTS):
                key = f"{kind}{n}_L{j}"
                rows.append(dict(layout_type=kind, **lm.layout_record(key, "type", f"L{j}", L[key], E)))
    print(f"노트북 Cell 1 ~ 3 의 배치 {len(L)}개 가운데 5단계의 {len(rows)}개를 계산했다 (센서 {', '.join(map(str, COUNTS))}개 x 유형 4 x 배치 {LAYOUTS})")

    # ---------------- 검산 ----------------
    with open(S4_CSV, encoding="utf-8", newline="") as f:
        old = {r["layout_key"]: r for r in csv.DictReader(f) if r["design"] == "independent"}
    worst, cells = 0.0, 0
    for r in rows:
        if r["layout_type"] != "random":
            continue
        o = old[r["layout_key"]]
        assert o["layout_hash"] == r["layout_hash"], r["layout_key"]
        for k, v in r.items():
            if k in ("layout_type", "design", "sequence", "layout_key", "layout_hash"):
                continue
            a, b = float(o[k]), float(v)
            if k.endswith("_0") or k.endswith("_0_pct") or k.startswith(("smin_", "kappa_")):
                continue                                    # 반올림 크기의 값이 섞이는 열 (alpha = 0, 가장 작은 특이값)은 비교하지 않는다
            cells += 1
            worst = max(worst, 0.0 if a == b else abs(b / a - 1))
    print(f"[검산 1] random 30개는 4단계 CSV 와 배치 해시가 같다. 값 {cells:,}개의 최대 상대 차이 {worst:.1e} (alpha = 0 과 가장 작은 특이값의 열은 뺐다)")
    bad = sum(r[f"I_B_{lm.akey(al)}"] > r[f"I_A_{lm.akey(al)}"] * (1 + 1e-9) + 1e-12 * r["S_c_mode"] ** 2 for r in rows for al in lm.ALPHAS)
    print(f"[검산 2] I_B <= I_A: 어긴 경우 {bad} / {len(rows) * len(lm.ALPHAS)}")
    bad = sum(r["I_B_0"] > r["S_c_mode"] ** 2 / r["Lambda_mode"] * (1 + 1e-9) + 1e-9 for r in rows)
    print(f"[검산 3] 시간 이동 상계 I_B(0) <= I_0 / Lambda: 어긴 배치 {bad} / {len(rows)}")
    print(f"[검산 4] 모드 모형의 sqrt(I_0) / FDM 의 S_c: {min(r['S_c_mode'] / r['S_c'] for r in rows):.4f} ~ {max(r['S_c_mode'] / r['S_c'] for r in rows):.4f}")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"저장: {os.path.relpath(OUT_CSV, HERE).replace(os.sep, '/')} ({len(rows)}행)")

    by = {(n, k): [r for r in rows if r["sensor_count"] == n and r["layout_type"] == k] for n in COUNTS for k in KINDS}
    col = lambda n, k, q: np.array([r[q] for r in by[(n, k)]], float)

    # ---------------- 요약 ----------------
    print("\n[요약 1] 배치의 모양과 신호. 배치 10개의 중앙값 [최소, 최대]")
    print("  개수 유형   | 가장 가까운 센서까지 평균 거리 | 가장 큰 빈 원의 반지름 | 신호 S_c | 시간 원점 지수 Lambda | 못 보는 모드")
    for n in COUNTS:
        for k in KINDS:
            print(f"  {n:4d} {KO[k]:<4} | " + " | ".join(lm.med_range(col(n, k, q)) for q in ("nn_mean", "fill_dist", "S_c", "Lambda", "invisible_modes")))
    for al in (1e-2, 1e-4):
        a = lm.akey(al)
        print(f"\n[요약 2] 정보로 본 SE (c 의 %), alpha = {a}{' (주 지표)' if al == 1e-2 else ' (보조 지표)'}. 배치 10개의 중앙값 [최소, 최대]")
        print("  개수 유형   | A | B | 무작위의 몇 배인지 (기하평균의 비) A, B")
        for n in COUNTS:
            for k in KINDS:
                r = [math.exp(np.log(col(n, k, f"SE_{m}_{a}_pct")).mean() - np.log(col(n, "random", f"SE_{m}_{a}_pct")).mean()) for m in "AB"]
                print(f"  {n:4d} {KO[k]:<4} | " + " | ".join(lm.med_range(col(n, k, f"SE_{m}_{a}_pct")) for m in "AB") + f" | {r[0]:.2f}, {r[1]:.2f}")
    print("\n[요약 3] 두 유형 사이의 비 (기하평균, 왼쪽 / 오른쪽)와 왼쪽의 SE 가 더 작은 배치 쌍의 수 (10 x 10 = 100쌍)")
    pairs = [(a, b) for i, a in enumerate(KINDS) for b in KINDS[i + 1:]]
    for al in (1e-2, 1e-4):
        a = lm.akey(al)
        print(f"  alpha = {a}")
        for n in COUNTS:
            for m in "AB":
                out = []
                for k1, k2 in pairs:
                    x, y = col(n, k1, f"SE_{m}_{a}_pct"), col(n, k2, f"SE_{m}_{a}_pct")
                    out.append(f"{KO[k1]}/{KO[k2]} {math.exp(np.log(x).mean() - np.log(y).mean()):.2f} ({int((x[:, None] < y[None, :]).sum())})")
                print(f"    {n:2d}개 {m}: " + ", ".join(out))
    print("\n[요약 4] SE 가 작은 유형부터 (기하평균)")
    for al in lm.ALPHAS[1:]:
        a = lm.akey(al)
        for m in "AB":
            print(f"  alpha = {a:>6} {m}: " + " | ".join(f"{n}개 " + " < ".join(KO[k] for k in sorted(KINDS, key=lambda k: np.log(col(n, k, f"SE_{m}_{a}_pct")).mean())) for n in COUNTS))
    print("\n[요약 5] 같은 개수 안 (배치 40개)에서 SE (alpha = 0.01) 와 배치 모양의 순위 상관 (Spearman)")
    for q in ("nn_mean", "fill_dist", "voronoi_cv", "S_c", "Lambda"):
        out = []
        for m in "AB":
            for n in COUNTS:
                rr = [r for k in KINDS for r in by[(n, k)]]
                out.append(f"{m}{n} {lm.spearman([r[q] for r in rr], [r[f'SE_{m}_0.01_pct'] for r in rr]):+.2f}")
        print(f"  {q:<10}: " + ", ".join(out))
    print(f"\n걸린 시간 {time.time() - t0:.0f}초", file=sys.stderr)


if __name__ == "__main__":
    main()
