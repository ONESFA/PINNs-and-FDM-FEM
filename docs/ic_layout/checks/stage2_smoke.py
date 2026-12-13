# 2단계 점검 T2: 새 노트북(PINNS_inverse_ic_layout.ipynb)의 코드 셀 14개를 아주 짧은 학습 설정으로 처음부터 끝까지 돌린다.
# 결과 값은 의미가 없다 (학습이 수십 epoch). 코드 경로, 저장 형식, 이어 하기, 실패 기록이 동작하는지만 본다.
#
#   1) 2단계 9회 실행 -> results.csv 9줄, 열, c 관련 값의 정의, 파일, 그림, 요약
#   2) 같은 폴더에서 다시 실행 -> 모두 건너뜀 (이어 하기)
#   3) 마지막 2줄을 지우고 다시 실행 -> 그 2회만 다시 돎
#   4) 실패 경로: Adam 중 NaN -> nan_adam, L-BFGS 중 NaN -> lbfgs_restored, 평가 중 Python 오류 -> error:... 로 기록되고
#      오류 줄은 다음 실행에서 다시 시도됨
#   5) 3단계 (공유 실행 4개 건너뜀, 26회 실행, 분석과 그림)
#   6) 4, 5단계 실행 목록의 크기와 공유 (학습하지 않음)
# 실행: python stage2_smoke.py   (CPU 로 수 분)
import json
import math
import os
import re
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
NB_NEW = os.path.normpath(os.path.join(HERE, "..", "..", "..", "notebooks", "PINNS_inverse_ic_layout.ipynb"))
TINY = dict(BUDGETS={"short": dict(epochs_adam=30, c_warmup=10, lbfgs_chunks=2, n_f=200),
                     "full": dict(epochs_adam=40, c_warmup=10, lbfgs_chunks=2, n_f=300)},
            LBFGS_ITERS_PER_CHUNK=3, PRINT_EVERY=10 ** 9)
DIRECTIVE_COLUMNS = ["experiment_id", "sensor_count", "layout_type", "layout_id", "training_seed", "data_seed",
                     "initial_velocity_known", "c_raw", "c_squared", "c_positive", "c_signed_error", "c_absolute_error",
                     "relative_L2_error", "initial_displacement_error", "initial_velocity_error", "PDE_loss", "BC_loss",
                     "IC_loss", "velocity_loss", "observation_loss", "total_loss", "training_time", "convergence_status"]
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""), flush=True)


def code_cells():
    nb = json.load(open(NB_NEW, encoding="utf-8"))
    cells = {}
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            m = re.search(r"# Cell (\d+)\.", src)
            cells[int(m.group(1))] = src
    assert sorted(cells) == list(range(1, 15)), sorted(cells)
    return cells


def run_nb(stage, out_dir, run=True, extra=None, stop_after=14):
    """노트북처럼 Cell 1 부터 차례로 실행한다 (새 이름공간). Cell 1 의 저장 위치와 단계만 바꾸고, 학습 길이는 줄인다."""
    import matplotlib.pyplot as plt
    cells = code_cells()
    c1 = cells[1]
    for old, new in (("USE_DRIVE = True", "USE_DRIVE = False"), ('LOCAL_DIR = "pinn_ic_layout"', f"LOCAL_DIR = {out_dir!r}"),
                     ("STAGE = 2 ", f"STAGE = {stage} ")):
        assert c1.count(old) == 1, old
        c1 = c1.replace(old, new)
    ns = {"__name__": "__main__"}
    exec(c1, ns)
    ns.update(TINY)
    ns["RUN_EXPERIMENTS"] = run
    ns.update(extra or {})
    for k in range(2, stop_after + 1):
        exec(cells[k], ns)
    plt.close("all")
    return ns


def main():
    import numpy as np
    import pandas as pd
    out = tempfile.mkdtemp(prefix="stage2_smoke_")
    t0 = time.time()

    # 1) 2단계
    ns = run_nb(2, out)
    csv_path = os.path.join(out, "results.csv")
    df = pd.read_csv(csv_path)
    check("2단계 9회가 results.csv 에 9줄로 기록됨", len(df) == 9, f"{len(df)}줄")
    check("지시서 12장의 23개 열이 모두 있음", all(c in df.columns for c in DIRECTIVE_COLUMNS))
    check("모든 실행 상태 ok", (df["convergence_status"] == "ok").all(), str(df["convergence_status"].tolist()))
    sp = lambda th: max(th, 0.0) + math.log1p(math.exp(-abs(th)))
    inv = {"exp": math.exp, "raw": lambda th: th, "softplus": sp}
    ok_def = all(abs(r.c_raw - inv[r.c_param](r.c_theta)) <= 1e-12 * max(1, abs(r.c_raw)) for r in df.itertuples())
    check("c_raw 가 매개변수화의 값과 같음 (raw 는 theta 그대로, abs 없음)", ok_def)
    ok_err = (np.allclose(df.c_squared, df.c_raw ** 2) and np.allclose(df.c_positive, df.c_raw.abs())
              and np.allclose(df.c_signed_error, df.c_raw - 0.8) and np.allclose(df.c_absolute_error, df.c_raw.abs() - 0.8)
              and np.allclose(df.E_c, (df.c_raw.abs() - 0.8).abs() / 0.8 * 100))
    check("c_squared, c_positive, c_signed_error, c_absolute_error, E_c 의 정의", ok_err)
    check("BC_loss 가 0 (hard BC)", (df.BC_loss.abs() < 1e-12).all(), f"최대 {df.BC_loss.abs().max():.1e}")
    tot = (10 * df.PDE_loss + df.observation_loss + np.where(df.initial_displacement_known, df.IC_loss, 0)
           + np.where(df.initial_velocity_known, 0.0036 * df.velocity_loss, 0))
    check("total_loss = 각 실행의 목적함수 (고정 평가점)", np.allclose(df.total_loss, tot, rtol=1e-9))
    b = df.set_index("run_label")
    check("S2-04 와 S2-05 (같은 설정 반복) 의 c_raw 가 같음 (CPU)", b.loc["S2-04", "c_raw"] == b.loc["S2-05", "c_raw"],
          f"{b.loc['S2-04', 'c_raw']!r} / {b.loc['S2-05', 'c_raw']!r}")
    check("Model A 만 velocity 를 알고, u0 는 S2-02 만 앎",
          list(df.initial_velocity_known) == [False, True, True, False, False, False, False, True, False]
          and list(df.initial_displacement_known) == [False, True] + [False] * 7)
    need = ["config.json", "layouts.json", f"stage2_runs_{ns['CONFIG_HASH']}.csv",
            f"stage2_summary_{ns['CONFIG_HASH']}.json", "pinn_ic_layout_stage2.zip"]
    check("설정·배치·요약·zip 파일", all(os.path.exists(os.path.join(out, n)) for n in need))
    figs = sorted(os.listdir(os.path.join(out, "figures")))
    check("그림 5개 (그래프 9, c 학습 곡선, 그래프 2, 6, 7)", len(figs) == 5, ", ".join(figs))
    counts = {d: len(os.listdir(os.path.join(out, d))) for d in ("histories", "models", "fields")}
    check("실행마다 학습 기록, 모델, 파동장 저장", counts == {"histories": 9, "models": 9, "fields": 9}, str(counts))
    summ = json.load(open(os.path.join(out, need[3])))["summary"]
    check("2단계 요약에 재현·결정론·매개변수화·A/B·짧은/전체 항목", all(k in summ for k in (
        "regression_S2-01", "regression_S2-02", "determinism", "param", "A_vs_B_short", "short_vs_full_A", "short_vs_full_B")))
    lay = json.load(open(os.path.join(out, "layouts.json")))
    check("layouts.json 에 배치 291개 (grid16 + 4유형 x 6개수 x 10 + nested 50)", len(lay) == 291, str(len(lay)))

    # 2) 이어 하기: 다시 실행하면 모두 건너뜀
    ns = run_nb(2, out)
    check("다시 실행하면 9회 모두 건너뜀 (줄 수 그대로)", len(pd.read_csv(csv_path)) == 9)

    # 3) 마지막 2줄을 지우고 다시 실행 -> 2회만 다시
    pd.read_csv(csv_path).iloc[:-2].to_csv(csv_path, index=False)
    ns = run_nb(2, out)
    df = pd.read_csv(csv_path)
    check("지운 2회만 다시 실행됨", len(df) == 9 and sorted(df.run_label) == sorted(f"S2-0{i}" for i in range(1, 10)))

    # 4) 실패 경로 (실행 목록에 없는 id 로 기록하므로 분석에는 섞이지 않는다)
    base = dict(ns["SPECS"][3])                       # S2-04 (Model B, 잡음 1%)
    orig_loss, orig_eval = ns["inverse_loss"], ns["evaluate_run"]
    calls = {"n": 0}

    def nan_after(limit):
        def f(*a, **k):
            calls["n"] += 1
            L, parts = orig_loss(*a, **k)
            return (L * float("nan"), parts) if calls["n"] > limit else (L, parts)
        return f

    ns["inverse_loss"] = nan_after(5)
    calls["n"] = 0
    r1 = ns["run_one"](dict(base, experiment_id="test_nan_adam", run_label="T-nan-adam"), verbose=False)
    ns["inverse_loss"] = nan_after(TINY["BUDGETS"]["short"]["epochs_adam"] + 2)
    calls["n"] = 0
    r2 = ns["run_one"](dict(base, experiment_id="test_lbfgs_nan", run_label="T-lbfgs-nan"), verbose=False)
    ns["inverse_loss"] = orig_loss

    def boom(*a, **k):
        raise RuntimeError("시험용 오류")

    ns["evaluate_run"] = boom
    r3 = ns["run_one"](dict(base, experiment_id="test_error", run_label="T-error"), verbose=False)
    ns["evaluate_run"] = orig_eval
    check("Adam 중 NaN -> nan_adam 으로 기록, 학습 중단", r1["convergence_status"] == "nan_adam" and r1["adam_steps"] == 6,
          f"{r1['convergence_status']}, adam_steps {r1['adam_steps']}")
    check("L-BFGS 중 NaN -> lbfgs_restored, c 와 평가는 유한", r2["convergence_status"] == "lbfgs_restored"
          and math.isfinite(r2["c_raw"]) and math.isfinite(r2["relative_L2_error"]),
          f"{r2['convergence_status']}, c_raw {r2['c_raw']}")
    check("평가 중 Python 오류 -> error:RuntimeError 로 한 줄 기록", r3["convergence_status"] == "error:RuntimeError")
    keys = ns["completed_keys"]()
    check("오류 줄은 끝난 실행에서 빠지고(다시 시도), NaN 실행은 끝난 실행으로 남음",
          ("test_error", ns["CONFIG_HASH"], base["layout_hash"]) not in keys
          and ("test_nan_adam", ns["CONFIG_HASH"], base["layout_hash"]) in keys)
    df = pd.read_csv(csv_path)
    check("실패한 실행도 results.csv 에 남음 (9 + 3줄)", len(df) == 12, f"{len(df)}줄")

    # 5) 3단계: 2단계와 공유하는 4회는 건너뛰고 26회 실행, 분석과 그림
    ns3 = run_nb(3, out)
    df = pd.read_csv(csv_path)
    check("3단계 실행 목록 30개, 새로 26회 실행 (공유 4회)", len(ns3["SPECS"]) == 30 and len(df) == 12 + 26, f"{len(df)}줄")
    d3 = ns3["current_rows"]()
    check("3단계 분석에 30개 실행", len(d3) == 30, str(len(d3)))
    s3 = ns3["STAGE_SUMMARY"]
    pa = [r for r in s3.get("paired_A_minus_B", []) if r["metric"] == "E_c"]
    check("A-B 짝 비교 (매개변수화 3개 x 짝 5개)", len(pa) == 3 and all(r["n_pairs"] == 5 for r in pa))
    figs = sorted(os.listdir(os.path.join(out, "figures")))
    check("3단계 그림 (그래프 2, 5, 8)", all(any(f.startswith(p) and "stage3" in f for f in figs)
                                           for p in ("graph02", "graph05", "graph08")), ", ".join(figs))

    # 6) 4, 5단계 실행 목록 (학습하지 않음)
    ns4 = run_nb(4, out, run=False, stop_after=4)
    ids4 = {s["experiment_id"] for s in ns4["SPECS"]}
    check("4단계 실행 목록 1,100개 (독립 600 + nested 500)", len(ns4["SPECS"]) == 1100, str(len(ns4["SPECS"])))
    ns5 = run_nb(5, out, run=False, extra={"STAGE5_COUNTS": [12, 24]}, stop_after=4)
    ids5 = {s["experiment_id"] for s in ns5["SPECS"]}
    check("5단계 (개수 2개) 실행 목록 800개, 그중 Random 200개는 4단계와 공유", len(ids5) == 800 and len(ids5 & ids4) == 200,
          f"{len(ids5)}개, 공유 {len(ids5 & ids4)}")
    try:
        run_nb(5, out, run=False, stop_after=4)
        check("STAGE5_COUNTS 가 없으면 5단계 목록을 만들지 않음", False)
    except ValueError:
        check("STAGE5_COUNTS 가 없으면 5단계 목록을 만들지 않음", True)

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n결과: {len(RESULTS) - n_fail}/{len(RESULTS)} 통과 ({time.time() - t0:.0f}s) | 폴더 {out}")
    return n_fail == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
