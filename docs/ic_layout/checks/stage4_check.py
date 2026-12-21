# 점검: 4단계 노트북(notebooks/PINNS_inverse_ic_layout.ipynb, STAGE = 4)을 CPU 에서 확인한다.
# 결과 값은 의미가 없다 (학습이 수십 걸음, 또는 아주 작은 신경망). 코드 경로와 계산이 같은지만 본다.
#
#   0) 실제 설정 (학습하지 않음)
#      - Cell 1 기본값, STAGE 2, 3 의 설정 해시가 그대로 8d941f680f, 2, 3단계 실행 목록이 Colab 결과 CSV 와 같음
#      - 4단계: 학습 길이 4개, 설정 해시가 첫 묶음 Colab 실행과 같음 (1daae0a005), conv_s0 를 뺀 실행 목록이 첫 묶음을 돌린
#        노트북(커밋 8c4f0f8)과 같음, 묶음 순서와 실행 수, 첫 묶음 24회와 conv_s0 36회의 순서와 설정, T4 예상 시간
#      - 30,000회로 바꾸면 첫 묶음의 30k 12회와 conv_s0 36회가 그대로 본 실험(seed 0)이 됨 (설정 해시와 id 가 같음)
#      - S2 와 long30k 의 한 걸음 학습률 감쇠율(gamma)이 비트 단위로 같음
#      - Cell 1 의 REF_RUN 값이 2단계 CSV 의 글자와 같음, STAGE3_ENV 가 3단계 CSV 의 환경과 같음, LAG_TOL = 2 x 0.0029,
#        BUDGET_SENS_TOL = 0.0029, EST_MIN 이 첫 묶음 CSV 의 실행 시간 평균과 같음
#      - pandas 기본 읽기가 숫자 17개에서 자르는 것, 저장소 2, 3단계 CSV 의 위치 표기 숫자가 모두 17자리 이하인 것
#   1) 이전 노트북(커밋 01f65f2, 3단계)과 새 노트북의 계산이 같음: STAGE = 3, 짧은 학습 길이, 실제 신경망.
#      실행 3개(짧은 B, 짧은 A, 전체 A raw)의 CSV 값과 학습 기록이 비트 단위로 같음 (시간 열과 새 열 제외)
#   2) S2 실행의 c = 30,000회 실행의 15,000걸음 c (실제 걸음 수 15,000 / 30,000, 아주 작은 신경망으로)
#   3) 4단계 첫 묶음 전체 (짧은 학습 길이, STAGE4_RUN_UNTIL = "first"): 예전 열의 results.csv(3단계 30줄)를 열 맞춤 -> 24회
#      -> 판정 표, 그림, zip, 출력. 다시 실행(건너뜀), 2줄 지우고 다시 실행.
#      이어서 conv_s0 (기본값 "conv_s0"): 첫 묶음은 건너뛰고 36회 -> 표를 학습 기록과 results.csv 로 다시 계산해 비교,
#      보고 항목 1, 2, 교차표, 같은 계산 확인, 예산 민감 표시, 그림, 파일, zip, 출력한 CSV 가 파일과 같음, 첫 묶음 분석은 그대로,
#      2줄 지우고 다시 실행. 실패한 실행이 있을 때 (첫 묶음 판정 보류, conv_s0 표와 요약에 남음), 판정 함수, 다음 묶음 목록
#   4) 환경 점검과 기준 실행: 환경이 같으면 안 함, 다르면 따로 돌려 비교 -> 다르면 멈춤 (본 results.csv 에 쓰지 않음),
#      같은 환경이면 기준 실행이 이전 노트북(STAGE 2)의 S2-04 계산과 비트 단위로 같음,
#      저장된 결과 재사용, ALLOW_ENV_CHANGE = True 면 계속, 같으면 계속, 비교 허용 오차
#   5) Drive 연결 실패: 4단계는 Cell 1 에서 멈춤, ALLOW_LOCAL_RESULTS = True 면 계속
#   6) 새 코드로 3단계를 다시 분석 (STAGE = 3, 학습 없음): 열 맞춤 뒤에도 30회가 끝난 것으로 보이고 3단계 분석이 돎
# 실행: python stage4_check.py [--nb 노트북] [--only 0,1,...]   (CPU 4개로 약 10분)
import argparse
import ast
import copy
import csv
import glob
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
NB_PATH = os.path.join(REPO, "notebooks", "PINNS_inverse_ic_layout.ipynb")
OLD_COMMIT = "01f65f2"                                  # 3단계 노트북 (2026-12-16 까지의 본 노트북)
OLD4_COMMIT = "8c4f0f8"                                 # 4단계 첫 묶음을 Colab 에서 돌리고 저장한 노트북 (코드는 656695e 와 같음)
STAGE2_CSV = os.path.join(REPO, "docs", "ic_layout", "results", "stage2_runs_8d941f680f.csv")
STAGE3_CSV = os.path.join(REPO, "docs", "ic_layout", "results", "stage3_runs_8d941f680f.csv")
FIRST_CSV = os.path.join(REPO, "docs", "ic_layout", "results", "stage4", "stage4_first_runs_1daae0a005.csv")
STAGE23_HASH = "8d941f680f"
STAGE4_HASH = "1daae0a005"                              # 4단계 첫 묶음 Colab 실행의 설정 해시
UNTIL_FIRST = ('STAGE4_RUN_UNTIL = "conv_s0"', 'STAGE4_RUN_UNTIL = "first"')   # 첫 묶음까지만 돌리게 하는 Cell 1 바꿈
TIME_COLS = {"training_time", "adam_time", "lbfgs_time", "wall_time", "timestamp"}
NEW_COLS = {"lr_end", "c_change_last_third"}
TINY_OLD = dict(BUDGETS={"short": dict(epochs_adam=30, c_warmup=10, lbfgs_chunks=2, n_f=200),
                         "full": dict(epochs_adam=40, c_warmup=10, lbfgs_chunks=2, n_f=300)},
                LBFGS_ITERS_PER_CHUNK=3, PRINT_EVERY=10 ** 9)
TINY4 = dict(BUDGETS={"short": dict(epochs_adam=30, c_warmup=10, lbfgs_chunks=2, n_f=200),
                      "full": dict(epochs_adam=40, c_warmup=10, lbfgs_chunks=2, n_f=300),
                      "full_lr1e-4": dict(epochs_adam=40, c_warmup=10, lbfgs_chunks=2, n_f=200, lr_end=1e-4),
                      "long30k": dict(epochs_adam=80, c_warmup=10, lbfgs_chunks=2, n_f=200)},
             LBFGS_ITERS_PER_CHUNK=3, PRINT_EVERY=10 ** 9, N_EVAL_F=2000, N_EVAL_IC=500)
SMALL_NET = dict(WIDTH=8, DEPTH=2, N_FOURIER=4, N_IC=32, N_EVAL_F=500, N_EVAL_IC=100, PRINT_EVERY=5000,
                 LBFGS_ITERS_PER_CHUNK=3)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""), flush=True)


def code_cells(nb_path):
    nb = json.load(open(nb_path, encoding="utf-8"))
    cells = {}
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            m = re.search(r"# Cell (\d+)\.", src)
            cells[int(m.group(1))] = src
    assert sorted(cells) == list(range(1, 15)), sorted(cells)
    return cells


def old_notebook(tmp, commit=OLD_COMMIT, name="old_main.ipynb"):
    p = os.path.join(tmp, name)
    txt = subprocess.run(["git", "-C", REPO, "show", f"{commit}:notebooks/PINNS_inverse_ic_layout.ipynb"],
                         capture_output=True, text=True, check=True).stdout
    open(p, "w", encoding="utf-8").write(txt)
    return p


class Quiet:
    """학습 로그를 숨긴다 (판정 줄만 보이게). 마지막 출력은 .text 에 남긴다."""
    def __enter__(self):
        self.buf, self.old = io.StringIO(), sys.stdout
        sys.stdout = self.buf
        return self

    def __exit__(self, *a):
        sys.stdout = self.old
        self.text = self.buf.getvalue()
        return False


def run_nb(nb_path, stage, out_dir, run=True, extra=None, stop_after=14, tiny=None, use_drive=False, c1_patches=(),
           quiet=True):
    """노트북처럼 Cell 1 부터 차례로 실행한다 (새 이름공간). Cell 1 의 글자를 바꿔 저장 위치와 단계를 정하고,
    Cell 1 다음에 tiny 의 값으로 학습 길이 등을 바꾼다 (설정 해시도 바뀐다). extra 는 그 뒤에 넣는다."""
    import matplotlib.pyplot as plt
    cells = code_cells(nb_path)
    c1 = cells[1]
    cur = re.search(r"^STAGE = (\d) ", c1, re.M).group(0)
    subs = [('LOCAL_DIR = "pinn_ic_layout"', f"LOCAL_DIR = {out_dir!r}"), (cur, f"STAGE = {stage} ")]
    if not use_drive:
        subs.append(("USE_DRIVE = True", "USE_DRIVE = False"))
    for old, new in subs + list(c1_patches):
        assert c1.count(old) == 1, old
        c1 = c1.replace(old, new)
    ns = {"__name__": "__main__"}
    q = Quiet() if quiet else None
    try:
        if q:
            q.__enter__()
        exec(compile(c1, "<Cell 1>", "exec"), ns)
        if tiny:
            ns.update(copy.deepcopy(tiny))
        ns["RUN_EXPERIMENTS"] = run
        ns.update(extra or {})
        for k in range(2, stop_after + 1):
            exec(compile(cells[k], f"<Cell {k}>", "exec"), ns)
    finally:
        if q:
            q.__exit__()
            ns["_OUT"] = q.text
        plt.close("all")
    return ns


def csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def old_columns(nb_path):
    """이전 노트북 Cell 9 의 CSV_COLUMNS"""
    tree = ast.parse(code_cells(nb_path)[9])
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CSV_COLUMNS":
            return ast.literal_eval(node.value)
    raise RuntimeError("CSV_COLUMNS 없음")


def write_old_results(path, old_cols):
    """Drive 의 results.csv 와 같은 모양: 이전 열(CSV_COLUMNS) 순서로 3단계 30줄. 값은 저장소 3단계 CSV 의 글자."""
    rows = csv_rows(STAGE3_CSV)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=old_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    import numpy as np
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default=NB_PATH)
    ap.add_argument("--only", default="0,1,2,3,4,5,6")
    args = ap.parse_args()
    NB = os.path.abspath(args.nb)
    only = {int(x) for x in args.only.split(",")}
    tmp = tempfile.mkdtemp(prefix="stage4_check_")
    t0 = time.time()
    OLD_NB = old_notebook(tmp)
    OLD_COLS = old_columns(OLD_NB)
    print(f"새 노트북: {NB}\n이전 노트북: 커밋 {OLD_COMMIT}\n작업 폴더: {tmp}\n")

    if 0 in only:
        print("--- 0) 실제 설정 (학습하지 않음)")
        c1 = code_cells(NB)[1]
        defaults = ("STAGE = 4 ", 'STAGE4_RUN_UNTIL = "conv_s0"', "ALLOW_LOCAL_RESULTS = False", "USE_DRIVE = True",
                    "ALLOW_ENV_CHANGE = False", 'REF_CHECK = "auto"', "LAG_TOL = 0.0058", "CONV_S0_COUNTS = [4, 8]",
                    "CONV_S0_LAYOUTS = list(range(1, N_LAYOUTS))", "BUDGET_SENS_TOL = 0.0029", "import shutil")
        check("Cell 1 기본값: " + ", ".join(defaults), all(c1.count(t) == 1 for t in defaults))
        s2 = pd.read_csv(STAGE2_CSV, dtype=str)
        s3 = pd.read_csv(STAGE3_CSV, dtype=str)
        ns2 = run_nb(NB, 2, os.path.join(tmp, "real2"), run=False, stop_after=4)
        ns3 = run_nb(NB, 3, os.path.join(tmp, "real3"), run=False, stop_after=4)
        check("STAGE = 2, 3 의 설정 해시가 2, 3단계 Colab 실행과 같음 (8d941f680f)",
              ns2["CONFIG_HASH"] == ns3["CONFIG_HASH"] == STAGE23_HASH == s2.config_hash.iloc[0] == s3.config_hash.iloc[0],
              f"{ns2['CONFIG_HASH']}, {ns3['CONFIG_HASH']}")
        check("STAGE = 2, 3 의 학습 길이는 short, full 두 개뿐이고 MAIN_BUDGET = full",
              list(ns3["BUDGETS"]) == ["short", "full"] and ns3["MAIN_BUDGET"] == "full" and ns2["MAIN_BUDGET"] == "full")
        check("2단계 실행 목록(id, 학습 길이, 배치 해시)이 2단계 CSV 와 같음",
              [s["experiment_id"] for s in ns2["SPECS"]] == list(s2.experiment_id)
              and [s["budget"] for s in ns2["SPECS"]] == list(s2.budget)
              and [s["layout_hash"] for s in ns2["SPECS"]] == list(s2.layout_hash))
        check("3단계 실행 목록(id, 학습 길이, 배치 해시)이 3단계 CSV 와 같음 (순서 포함)",
              [s["experiment_id"] for s in ns3["SPECS"]] == list(s3.experiment_id)
              and [s["budget"] for s in ns3["SPECS"]] == list(s3.budget)
              and [s["layout_hash"] for s in ns3["SPECS"]] == list(s3.layout_hash))
        ns4 = run_nb(NB, 4, os.path.join(tmp, "real4"), run=False, stop_after=4)
        B = ns4["BUDGETS"]
        check("4단계: 학습 길이 4개, MAIN_BUDGET = full_lr1e-4, 설정 해시가 2, 3단계와 다름",
              list(B) == ["short", "full", "full_lr1e-4", "long30k"] and ns4["MAIN_BUDGET"] == "full_lr1e-4"
              and ns4["CONFIG_HASH"] != STAGE23_HASH, f"4단계 해시 {ns4['CONFIG_HASH']}")
        check("S2 = full_lr1e-4: Adam 15000, c 고정 2000, L-BFGS 20, N_f 10000, lr_end 1e-4 (나머지는 full 과 같음)",
              B["full_lr1e-4"] == dict(B["full"], lr_end=1e-4)
              and B["full"] == dict(epochs_adam=15000, c_warmup=2000, lbfgs_chunks=20, n_f=10000))
        check("long30k: Adam 30000, c 고정 2000, L-BFGS 20, N_f 10000, lr_end 없음 (LR_END = 1e-5)",
              B["long30k"] == dict(epochs_adam=30000, c_warmup=2000, lbfgs_chunks=20, n_f=10000) and ns4["LR_END"] == 1e-5)
        g2 = (B["full_lr1e-4"]["lr_end"] / ns4["LR_START"]) ** (1.0 / B["full_lr1e-4"]["epochs_adam"])
        g3 = (ns4["LR_END"] / ns4["LR_START"]) ** (1.0 / B["long30k"]["epochs_adam"])
        check("S2 와 long30k 의 한 걸음 감쇠율 gamma 가 비트 단위로 같음 (Cell 7 과 같은 식)", g2 == g3, repr(g2))
        A, S = ns4["SPECS_ALL"], ns4["SPECS"]
        blocks = ns4["STAGE4_BLOCKS"]
        first_csv = csv_rows(FIRST_CSV)
        OLD4_NB = old_notebook(tmp, OLD4_COMMIT, "old_stage4_first.ipynb")
        nso4 = run_nb(OLD4_NB, 4, os.path.join(tmp, "old4"), run=False, stop_after=4)
        check("conv_s0 를 넣어도 4단계 설정 해시가 첫 묶음 Colab 실행과 같음 (1daae0a005, 커밋 8c4f0f8 노트북과 같음)",
              ns4["CONFIG_HASH"] == nso4["CONFIG_HASH"] == STAGE4_HASH
              and {r["config_hash"] for r in first_csv} == {STAGE4_HASH}, ns4["CONFIG_HASH"])
        old_all = {s["experiment_id"]: s for s in nso4["SPECS_ALL"]}
        new_rest = [s for s in A if s["block"] != "conv_s0"]
        check("conv_s0 를 뺀 1,112회가 커밋 8c4f0f8 노트북의 실행 목록과 같음 (id, 설정, 묶음, 순서 모두)",
              [s["experiment_id"] for s in new_rest] == list(old_all)
              and all(s == old_all[s["experiment_id"]] for s in new_rest), f"{len(new_rest)}회 / 이전 {len(old_all)}회")
        cnt = {b: sum(s["block"] == b for s in A) for b in blocks}
        check("4단계 전체 1,148회 = 첫 묶음 24 + conv_s0 36 + 독립 600 - 공유 12 + nested 500, 묶음 순서",
              len(A) == 1148 and len({s["experiment_id"] for s in A}) == 1148
              and blocks == ["first", "conv_s0"] + [f"ind_s{i}" for i in range(5)] + [f"nested_s{i}" for i in range(5)]
              and cnt == dict(first=24, conv_s0=36, ind_s0=108, **{f"ind_s{i}": 120 for i in range(1, 5)},
                              **{f"nested_s{i}": 100 for i in range(5)}), str(cnt))
        check("실행 순서가 묶음 순서와 같음 (첫 묶음 -> conv_s0 -> 독립 seed 0 ~ 4 -> nested seed 0 ~ 4)",
              [blocks.index(s["block"]) for s in A] == sorted(blocks.index(s["block"]) for s in A))
        exp_first = []
        for n in [4, 8, 12, 16, 24, 36]:
            for bud in ("full_lr1e-4", "long30k"):
                for m in ("A", "B"):
                    exp_first.append(f"random{n}_L0_nz0.01_ds0_s0_{m}_exp_{bud}")
        exp_conv = [f"random{n}_L{j}_nz0.01_ds0_s0_{m}_exp_long30k" for j in range(1, 10) for n in (4, 8) for m in "AB"]
        check("STAGE4_RUN_UNTIL = conv_s0: 이번 실행 60회 = 첫 묶음 24 (개수마다 S2 A, S2 B, 30k A, 30k B) + conv_s0 36 "
              "(배치 L1 ~ L9 -> 개수 4, 8 -> 모델 A, B)",
              [s["experiment_id"] for s in S] == exp_first + exp_conv
              and [s["block"] for s in S] == ["first"] * 24 + ["conv_s0"] * 36)
        check("첫 묶음 24회가 저장소 첫 묶음 CSV 의 실행 (id, 배치 해시) 과 같음",
              sorted((s["experiment_id"], s["layout_hash"]) for s in S[:24])
              == sorted((r["experiment_id"], r["layout_hash"]) for r in first_csv))
        okset = all(s["training_seed"] == 0 and s["noise"] == 0.01 and s["c_param"] == "exp"
                    and s["initial_displacement_known"] is False and s["initial_velocity_known"] == (s["model"] == "A")
                    for s in S)
        check("첫 묶음과 conv_s0: seed 0, 잡음 1%, exp, u0 모름, v0 는 A 만 앎", okset
              and all(s["layout_key"].endswith("_L0") for s in S[:24]))
        lab = {(s["block"], s["budget"], s["run_label"], s["design"]) for s in S}
        check("이름: 첫 묶음 S2 는 S4-independent (본 실험), 첫 묶음 30k 와 conv_s0 는 S4-conv30k (design convergence)",
              lab == {("first", "full_lr1e-4", "S4-independent", "independent"),
                      ("first", "long30k", "S4-conv30k", "convergence"),
                      ("conv_s0", "long30k", "S4-conv30k", "convergence")})
        by_first = {(s["model"], ns4["LAYOUTS"][s["layout_key"]]["sensor_count"]): s for s in S[:24]
                    if s["budget"] == "long30k"}
        diffk = set()
        for s in S[24:]:
            f0 = by_first[(s["model"], ns4["LAYOUTS"][s["layout_key"]]["sensor_count"])]
            diffk |= {k for k in set(s) | set(f0) if s.get(k) != f0.get(k)}
        check("conv_s0 실행의 설정은 같은 개수, 같은 모델의 첫 묶음 30k 실행과 배치(와 id, 설명, 묶음)만 다름",
              diffk == {"experiment_id", "layout_key", "layout_hash", "note", "block"}, ", ".join(sorted(diffk)))
        ind0 = [s for s in A if s["block"] == "ind_s0"]
        check("ind_s0 108회 = seed 0 독립 배치 120 - 첫 묶음 S2 12 (L1 ~ L9), 배치 번호가 가장 바깥",
              all(s["training_seed"] == 0 and s["budget"] == "full_lr1e-4" for s in ind0)
              and [s["layout_key"].split("_L")[1] for s in ind0] == [str(j) for j in range(1, 10) for _ in range(12)])
        nest = [s for s in A if s["block"].startswith("nested")]
        check("nested 500회: 가장 큰 개수(36)는 독립 배치와 공유해 목록에 없음",
              len(nest) == 500 and all(ns4["LAYOUTS"][s["layout_key"]]["sensor_count"] != 36 for s in nest))
        wt = {b: [float(r["wall_time"]) / 60 for r in first_csv if r["budget"] == b] for b in ("full_lr1e-4", "long30k")}
        check("EST_MIN 의 S2, 30k 값 = 첫 묶음 CSV 의 실행 시간(wall_time) 평균을 소수 둘째 자리로 반올림 (각 12회)",
              all(len(v) == 12 and ns4["EST_MIN"][b] == round(sum(v) / len(v), 2) for b, v in wt.items()),
              ", ".join(f"{b} {sum(v) / len(v):.4f}분" for b, v in wt.items()))
        est = {b: sum(ns4["EST_MIN"][s["budget"]] for s in A if s["block"] == b) for b in blocks}
        est_all = sum(est.values())
        check("T4 예상: 첫 묶음 12 x 9.62 + 12 x 18.47 = 337.1분, conv_s0 36 x 18.47 = 664.9분 (11.1시간)",
              abs(est["first"] - (12 * 9.62 + 12 * 18.47)) < 1e-9 and abs(est["conv_s0"] - 36 * 18.47) < 1e-9,
              f"첫 묶음 {est['first']:.1f}분, conv_s0 {est['conv_s0'] / 60:.2f}시간, ind_s0 {est['ind_s0'] / 60:.1f}시간, "
              f"4단계 전체 {est_all / 60:.1f}시간")
        ref = s2.set_index("run_label").loc["S2-04"]
        vals = ns4["REF_RUN"]["values"]
        check("REF_RUN(Cell 1)의 id 와 값 24개가 2단계 CSV 의 S2-04 글자와 같음",
              ns4["REF_RUN"]["experiment_id"] == ref["experiment_id"] and len(vals) == 24
              and all(ref[k] == v for k, v in vals.items()), ", ".join(k for k, v in vals.items() if ref[k] != v))
        env3 = set(zip(s3.gpu_name, s3.torch_version)) | set(zip(s2.gpu_name, s2.torch_version))
        check("STAGE3_ENV 가 2, 3단계 CSV 의 환경과 같음 (Tesla T4, torch 2.14.1+cu130)",
              env3 == {(ns4["STAGE3_ENV"]["gpu_name"], ns4["STAGE3_ENV"]["torch_version"])}, str(env3))
        b3 = pd.to_numeric(s3[(s3.model == "B") & (s3.c_param == "exp")].c_raw)
        check("LAG_TOL = 2 x (3단계 B 의 seed 간 표준편차를 소수 넷째 자리로 반올림한 값)",
              ns4["LAG_TOL"] == 2 * round(float(b3.std(ddof=1)), 4), f"표준편차 {b3.std(ddof=1):.6f}")
        check("BUDGET_SENS_TOL = 3단계 B 의 seed 간 표준편차를 소수 넷째 자리로 반올림한 값 (0.0029)",
              ns4["BUDGET_SENS_TOL"] == round(float(b3.std(ddof=1)), 4) == 0.0029)
        try:
            run_nb(NB, 4, os.path.join(tmp, "bad_until"), run=False, stop_after=4,
                   c1_patches=[('STAGE4_RUN_UNTIL = "conv_s0"', 'STAGE4_RUN_UNTIL = "ind_s9"')])
            check("STAGE4_RUN_UNTIL 이 묶음 이름이 아니면 멈춤 (ValueError)", False)
        except ValueError as e:
            check("STAGE4_RUN_UNTIL 이 묶음 이름이 아니면 멈춤 (ValueError)", True, str(e)[:60])
        ns4a = run_nb(NB, 4, os.path.join(tmp, "real4a"), run=False, stop_after=4, c1_patches=[UNTIL_FIRST])
        check("STAGE4_RUN_UNTIL = first: 이번 실행은 첫 묶음 24회 (커밋 8c4f0f8 노트북의 목록과 같음)",
              ns4a["SPECS"] == nso4["SPECS"] and len(ns4a["SPECS"]) == 24)
        ns4b = run_nb(NB, 4, os.path.join(tmp, "real4b"), run=False, stop_after=4,
                      c1_patches=[('STAGE4_RUN_UNTIL = "conv_s0"', 'STAGE4_RUN_UNTIL = "ind_s1"')])
        check("STAGE4_RUN_UNTIL = ind_s1: 이번 실행 24 + 36 + 108 + 120 = 288회", len(ns4b["SPECS"]) == 288)
        # 30,000회로 바꾸게 되면: MAIN_BUDGET 만 바꿔도 설정 해시가 같고, 첫 묶음의 30k 12회와 conv_s0 36회가 본 실험이 된다
        ns4c = run_nb(NB, 4, os.path.join(tmp, "real4c"), run=False, stop_after=4,
                      c1_patches=[('MAIN_BUDGET = "full" if STAGE <= 3 else "full_lr1e-4"',
                                   'MAIN_BUDGET = "full" if STAGE <= 3 else "long30k"')])
        conv = {s["experiment_id"] for s in ns4["SPECS_ALL"] if s.get("block") == "first" and s["budget"] == "long30k"}
        conv36 = {s["experiment_id"] for s in ns4["SPECS_ALL"] if s.get("block") == "conv_s0"}
        main30 = [s for s in ns4c["SPECS_ALL"] if s.get("block") in ("first", "conv_s0", "ind_s0")]
        l0 = {s["experiment_id"] for s in main30 if s["layout_key"].endswith("_L0")}
        m48 = {s["experiment_id"] for s in main30
               if ns4c["LAYOUTS"][s["layout_key"]]["sensor_count"] in (4, 8) and not s["layout_key"].endswith("_L0")}
        keep = {s["experiment_id"]: (s["block"], s["design"]) for s in ns4c["SPECS_ALL"]}
        check("MAIN_BUDGET 을 long30k 로 바꿔도 설정 해시가 같고, 첫 묶음의 30k 12회가 본 실험(seed 0)의 L0, conv_s0 36회가 "
              "4, 8개의 L1 ~ L9 실행이 됨 (conv_s0 묶음과 design convergence 로 남음, 전체 1,100회)",
              ns4c["CONFIG_HASH"] == ns4["CONFIG_HASH"] and l0 == conv and m48 == conv36 and len(main30) == 120
              and len({s["experiment_id"] for s in main30}) == 120 and len(ns4c["SPECS_ALL"]) == 1100
              and all(keep[e] == ("conv_s0", "convergence") for e in conv36),
              f"해시 {ns4c['CONFIG_HASH']}, L0 {len(l0)}개, 4, 8개 L1 ~ L9 {len(m48)}개, seed 0 본 실험 {len(main30)}회")
        # pandas 기본 읽기 (준비 시험 보고서 2.2절 보충): 숫자 글자를 17개까지만 쓰고 나머지는 버린다 (앞쪽의 0 도 센다)
        s_long = "-0.00010716122252489993"
        dflt = float(pd.read_csv(io.StringIO("x\n" + s_long + "\n"))["x"][0])
        rt = float(pd.read_csv(io.StringIO("x\n" + s_long + "\n"), float_precision="round_trip")["x"][0])
        check(f"pandas {pd.__version__} 기본 읽기는 숫자 17개에서 자름 ({s_long} -> {dflt!r}), round_trip 은 정확",
              repr(dflt) == "-0.0001071612225248" and rt == float(s_long), f"절대 차이 {abs(dflt - float(s_long)):.1e}")

        def n_digits(t):
            m = re.fullmatch(r"-?(\d+)\.(\d+)", t)
            return len(m.group(1)) + len(m.group(2)) if m else None
        nd = [n_digits(v) for p in (STAGE2_CSV, STAGE3_CSV) for r in csv_rows(p) for v in r.values()]
        nd = [x for x in nd if x is not None]
        check("저장소 2, 3단계 CSV 의 위치 표기 숫자는 모두 17자리 이하 (Cell 14 가 pandas 기본 읽기 뒤에 출력한 값)",
              max(nd) <= 17, f"{len(nd)}개, 최대 {max(nd)}자리")

    if 1 in only:
        print("\n--- 1) 이전 노트북(3단계)과 새 노트북의 계산이 같음 (STAGE = 3, 짧은 학습 길이, 실제 신경망)")
        nso = run_nb(OLD_NB, 3, os.path.join(tmp, "eq_old"), run=False, stop_after=11, tiny=TINY_OLD)
        nsn = run_nb(NB, 3, os.path.join(tmp, "eq_new"), run=False, stop_after=11, tiny=TINY_OLD)
        check("같은 설정에서 이전과 새 노트북의 설정 해시가 같음", nso["CONFIG_HASH"] == nsn["CONFIG_HASH"],
              nso["CONFIG_HASH"])
        picks = []
        for label, m, param, bud in (("E1", "B", "exp", "short"), ("E2", "A", "exp", "short"), ("E3", "A", "raw", "full")):
            picks.append((label, dict(nsn["run_spec"](3, label, "grid16", m, 0, param=param, budget=bud))))
        all_same, hist_same, ncol = True, True, 0
        for label, spec in picks:
            with Quiet():
                ro = nso["run_one"](copy.deepcopy(spec), verbose=False)
                rn = nsn["run_one"](copy.deepcopy(spec), verbose=False)
            cols = [c for c in OLD_COLS if c not in TIME_COLS]
            diff = [c for c in cols if str(ro.get(c, "")) != str(rn.get(c, ""))]
            ncol = len(cols)
            ho = np.load(os.path.join(nso["HIST_DIR"], f"{spec['experiment_id']}__{nso['CONFIG_HASH']}.npz"))
            hn = np.load(os.path.join(nsn["HIST_DIR"], f"{spec['experiment_id']}__{nsn['CONFIG_HASH']}.npz"))
            hs = sorted(ho.files) == sorted(hn.files) and all(np.array_equal(ho[k], hn[k]) for k in ho.files)
            all_same &= not diff
            hist_same &= hs
            print(f"    {label} {spec['experiment_id']}: c_raw {ro['c_raw']!r} / {rn['c_raw']!r} | 다른 열 {diff or '없음'}"
                  f" | 학습 기록 {'같음' if hs else '다름'}")
        check(f"실행 3개(짧은 B, 짧은 A, 전체 A raw)의 CSV 값 {ncol}개 열이 글자 그대로 같음 (시간 열 제외)", all_same)
        check("실행 3개의 학습 기록(손실, c, Adam 걸음 수)이 비트 단위로 같음", hist_same)
        check("새 열: lr_end = 1e-5 (기본값), c_change_last_third = c(끝) - c(2/3 지점)",
              rn["lr_end"] == 1e-5 and rn["c_change_last_third"] == float(hn["c"][39] - hn["c"][26]),
              f"lr_end {rn['lr_end']}, c_change_last_third {rn['c_change_last_third']!r}")

    if 2 in only:
        print("\n--- 2) S2 의 c = 30,000회 실행의 15,000걸음 c (실제 걸음 수, 아주 작은 신경망, CPU 수 분)")
        t2 = time.time()
        budgets = dict(copy.deepcopy(TINY4["BUDGETS"]),
                       **{"full_lr1e-4": dict(epochs_adam=15000, c_warmup=2000, lbfgs_chunks=1, n_f=32, lr_end=1e-4),
                          "long30k": dict(epochs_adam=30000, c_warmup=2000, lbfgs_chunks=1, n_f=32)})
        ns = run_nb(NB, 4, os.path.join(tmp, "prefix"), run=False, stop_after=11, tiny=SMALL_NET,
                    extra={"BUDGETS": budgets})
        s2spec = ns["run_spec"](4, "P-S2", "random4_L0", "B", 0, budget="full_lr1e-4")
        s3spec = ns["run_spec"](4, "P-30k", "random4_L0", "B", 0, budget="long30k")
        with Quiet():
            r2 = ns["run_one"](s2spec, verbose=False)
            r3 = ns["run_one"](s3spec, verbose=False)
        h2 = np.load(os.path.join(ns["HIST_DIR"], f"{s2spec['experiment_id']}__{ns['CONFIG_HASH']}.npz"))
        h3 = np.load(os.path.join(ns["HIST_DIR"], f"{s3spec['experiment_id']}__{ns['CONFIG_HASH']}.npz"))
        c2, c3 = h2["c"][:int(h2["adam_steps"])], h3["c"][:int(h3["adam_steps"])]
        check("두 실행 모두 끝까지 학습 (Adam 15000 / 30000걸음, 상태 ok)",
              r2["convergence_status"] == "ok" and r3["convergence_status"] == "ok" and len(c2) == 15000
              and len(c3) == 30000, f"{r2['convergence_status']}, {r3['convergence_status']}")
        check("S2 의 c_raw = 30,000회 실행의 c(15000) (비트 단위)", r2["c_raw"] == float(c3[14999]),
              f"{r2['c_raw']!r} / {float(c3[14999])!r}")
        check("Adam 15000걸음의 c 와 손실 경로 전체가 같음",
              np.array_equal(c2, c3[:15000]) and all(np.array_equal(h2[k][:15000], h3[k][:15000])
                                                    for k in ("total", "pde", "data", "u0", "v0")))
        check("30,000회 실행에서 15000걸음 뒤에도 c 가 움직임 (학습률이 1e-4 아래로 계속 줄며 학습)",
              float(c3[-1]) != float(c3[14999]), f"c(30000) - c(15000) = {float(c3[-1] - c3[14999]):+.3e}")
        print(f"    ({time.time() - t2:.0f}s)")

    if 3 in only:
        print("\n--- 3) 4단계 첫 묶음 전체 (짧은 학습 길이, 실제 신경망, STAGE4_RUN_UNTIL = first) 와 이어서 conv_s0")
        out = os.path.join(tmp, "first")
        os.makedirs(out)
        rcsv = os.path.join(out, "results.csv")
        old_rows = write_old_results(rcsv, OLD_COLS)
        orig_bytes = open(rcsv, "rb").read()
        import torch
        import zipfile
        cpu_env = dict(gpu_name="cpu", torch_version=torch.__version__)
        ex = {"STAGE3_ENV": cpu_env, "LOG_EVERY": 10}     # 이 CPU 를 3단계 환경으로 두어 기준 실행을 하지 않게 한다
        ns = run_nb(NB, 4, out, tiny=TINY4, extra=ex, c1_patches=[UNTIL_FIRST])
        out1 = ns["_OUT"]
        baks = [f for f in os.listdir(out) if f.startswith("results_backup_")]
        check("열이 다른 results.csv 를 백업 (백업 파일이 원본과 바이트 단위로 같음)",
              len(baks) == 1 and open(os.path.join(out, baks[0]), "rb").read() == orig_bytes, ", ".join(baks))
        rows = csv_rows(rcsv)
        with open(rcsv, newline="") as f:
            header = next(csv.reader(f))
        check("새 열 순서로 다시 씀 (lr_end, c_change_last_third 추가)", header == ns["CSV_COLUMNS"]
              and set(ns["CSV_COLUMNS"]) - set(OLD_COLS) == NEW_COLS)
        kept = all(rows[i][c] == old_rows[i][c] for i in range(len(old_rows)) for c in OLD_COLS)
        blank = all(rows[i][c] == "" for i in range(len(old_rows)) for c in NEW_COLS)
        check("이전 30줄의 모든 칸이 글자 그대로 남고 새 열은 빈칸", len(rows) >= 30 and kept and blank)
        new = rows[30:]
        check("첫 묶음 24회가 results.csv 에 기록됨 (상태 ok)", len(new) == 24
              and all(r["convergence_status"] == "ok" for r in new), f"{len(new)}줄")
        check("lr_end: S2 는 0.0001, 30k 는 1e-05",
              all(float(r["lr_end"]) == (1e-4 if r["budget"] == "full_lr1e-4" else 1e-5) for r in new))
        ok_ch = True
        for r in new:
            h = np.load(os.path.join(ns["HIST_DIR"], f"{r['experiment_id']}__{ns['CONFIG_HASH']}.npz"))
            n_ad = int(h["adam_steps"])
            ok_ch &= float(r["c_change_last_third"]) == float(h["c"][n_ad - 1] - h["c"][round(2 * n_ad / 3) - 1])
        check("c_change_last_third = c(Adam 끝) - c(round(2/3 x 걸음 수)) (학습 기록으로 다시 계산)", ok_ch)
        check("3단계 줄의 설정 해시는 그대로, 새 줄은 4단계 해시",
              {r["config_hash"] for r in rows[:30]} == {STAGE23_HASH}
              and {r["config_hash"] for r in new} == {ns["CONFIG_HASH"]})
        fb = ns["STAGE_SUMMARY"]["first_block"]
        t = pd.DataFrame(fb["table"])
        check("판정 표 12줄 (개수 6 x 모델 2), S2 와 30k 의 상태 ok", len(t) == 12
              and set(t.status_s2) == {"ok"} and set(t.status_30k) == {"ok"})
        check("S2 의 c = 30k 의 c(40) (12짝 모두 비트 단위), Adam 40걸음 경로 전체도 같음",
              fb["same_at_s2_end"] == "12/12" and fb["adam_prefix_same"] == "12/12",
              f"{fb['same_at_s2_end']}, {fb['adam_prefix_same']}")
        lag_ok = all(r["lag"] == r["c_s2"] - r["c_30k"] and r["within_tol"] == (abs(r["lag"]) <= 0.0058)
                     for r in fb["table"])
        check("지연 = c_S2 - c_30k, 기준 0.0058 과 비교", lag_ok)
        check("판정 문장이 세 가지 중 하나 (짧은 학습이라 값은 의미 없음)",
              fb["passed"] in (True, False) and fb["verdict"].startswith(("기준 충족", "기준 초과")), fb["verdict"][:70])
        figs = sorted(os.listdir(os.path.join(out, "figures")))
        need = ["stage4_first_Ec_vs_count.png", "stage4_first_c_history.png", "stage4_first_lag.png"]
        check("첫 묶음 그림 3개", all(f in figs for f in need), ", ".join(f for f in figs if "stage4" in f))
        h4 = ns["CONFIG_HASH"]
        files = [f"stage4_runs_{h4}.csv", f"stage4_summary_{h4}.json", f"stage4_first_gate_{h4}.csv",
                 f"stage4_first_c_log10_{h4}.csv", "pinn_ic_layout_stage4.zip"]
        check("표, 요약, 판정 표, c 경로 표, zip 파일", all(os.path.exists(os.path.join(out, f)) for f in files))
        zn = zipfile.ZipFile(os.path.join(out, "pinn_ic_layout_stage4.zip")).namelist()
        check("zip 에 첫 묶음 학습 기록 24개와 그림 3개", sum(n.startswith("histories/") for n in zn) == 24
              and all(f"figures/{f}" in zn for f in need))
        log = pd.read_csv(os.path.join(out, f"stage4_first_c_log10_{h4}.csv"))
        check("c 경로 표: S2 12회 x 5점 + 30k 12회 x 9점 = 168줄", len(log) == 12 * 5 + 12 * 9, f"{len(log)}줄")
        check("Cell 14 출력에 첫 묶음 결과 CSV 와 c 경로 CSV (conv_s0 의 분석과 출력은 없음)",
              "stage4 results (first block) (CSV)" in out1 and "stage4 first block: c every 10 Adam steps (CSV)" in out1
              and "stage4 results (conv_s0)" not in out1 and "stage4 conv_s0: c" not in out1
              and "[30,000회 점검 2" not in out1)
        check("Cell 11 출력: 환경이 같다고 보고 기준 실행 안 함, 묶음 안내",
              "기준 실행은 하지 않습니다 (환경이 3단계와 같음)" in out1 and "'first' 묶음까지 끝났습니다" in out1)
        check("기준 실행 폴더를 만들지 않음", not os.path.exists(os.path.join(out, "ref_check")))
        prog = {r["block"]: r for r in ns["STAGE_SUMMARY"]["progress"]}
        check("[진행] 첫 묶음 24/24, conv_s0 남은 36, ind_s0 남은 108", prog["first"]["done"] == 24
              and prog["conv_s0"]["left"] == 36 and prog["ind_s0"]["left"] == 108 and prog["first"]["failed"] == 0)
        bs = ns["STAGE_SUMMARY"]["budget_sensitivity"]
        check("STAGE4_RUN_UNTIL = first 에서도 [예산 민감 표시] 는 첫 묶음 S2 12회를 셈 (conv_s0 분석은 없음)",
              bs["runs"] == 12 and "conv_s0" not in ns["STAGE_SUMMARY"], f"{bs['flagged']}/{bs['runs']}")

        # 다시 실행: 모두 건너뜀
        ns = run_nb(NB, 4, out, tiny=TINY4, extra=ex, c1_patches=[UNTIL_FIRST])
        check("다시 실행하면 24회 모두 건너뜀 (줄 수 그대로)", len(csv_rows(rcsv)) == 54
              and "실행 24개 중 24개는 이미 끝남 -> 0개 실행" in ns["_OUT"])
        # 마지막 2줄을 지우고 다시 실행
        rows = csv_rows(rcsv)
        with open(rcsv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows[:-2])
        ns = run_nb(NB, 4, out, tiny=TINY4, extra=ex, c1_patches=[UNTIL_FIRST])
        rows2 = csv_rows(rcsv)
        check("지운 2회만 다시 실행됨 (같은 값)", len(rows2) == 54 and "실행 24개 중 22개는 이미 끝남 -> 2개 실행" in ns["_OUT"]
              and all(rows2[i][c] == rows[i][c] for i in (52, 53) for c in ("experiment_id", "c_raw", "total_loss")))
        fb_before = ns["STAGE_SUMMARY"]["first_block"]

        # conv_s0: 기본값 (STAGE4_RUN_UNTIL = "conv_s0") 으로 다시 실행하면 첫 묶음 24회는 건너뛰고 36회를 돈다
        ns = run_nb(NB, 4, out, tiny=TINY4, extra=ex)
        outc = ns["_OUT"]
        rows3 = csv_rows(rcsv)
        conv_ids = [s["experiment_id"] for s in ns["SPECS"] if s["block"] == "conv_s0"]
        check("conv_s0: 첫 묶음 24회는 건너뛰고 36회만 실행 (results.csv 에 배치 -> 개수 -> 모델 순서, 상태 ok, long30k)",
              "실행 60개 중 24개는 이미 끝남 -> 36개 실행" in outc and len(rows3) == 90
              and [r["experiment_id"] for r in rows3[54:]] == conv_ids and len(conv_ids) == 36
              and all(r["convergence_status"] == "ok" and r["budget"] == "long30k" and r["design"] == "convergence"
                      and r["config_hash"] == ns["CONFIG_HASH"] for r in rows3[54:]), f"{len(rows3)}줄")
        check("Cell 11 출력: conv_s0 묶음 안내", "'conv_s0' 묶음까지 끝났습니다" in outc)
        h4 = ns["CONFIG_HASH"]
        k15, k30 = TINY4["BUDGETS"]["full_lr1e-4"]["epochs_adam"], TINY4["BUDGETS"]["long30k"]["epochs_adam"]
        k10 = int(round(2 * k15 / 3))
        byid = {r["experiment_id"]: r for r in rows3}

        def hist_c(eid, folder=out):
            h = np.load(os.path.join(folder, "histories", f"{eid}__{h4}.npz"))
            return h["c"][:int(h["adam_steps"])]

        def close(a, b):
            return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)

        cs = ns["STAGE_SUMMARY"]["conv_s0"]
        t = pd.DataFrame(cs["table"])
        exp_cells = [(n, f"L{j}", m) for n in (4, 8) for j in range(10) for m in "AB"]
        check("conv_s0 표 40줄 = 개수 4, 8 x 배치 L0 (첫 묶음) ~ L9 (conv_s0) x 모델 A, B, 상태 ok",
              list(zip(t.sensor_count, t.layout, t.model)) == exp_cells and set(t.status_30k) == {"ok"}
              and set(t[t.layout == "L0"].block) == {"first"} and set(t[t.layout != "L0"].block) == {"conv_s0"})
        ok_vals = True
        for r in t.itertuples():
            e3 = f"random{r.sensor_count}_{r.layout}_nz0.01_ds0_s0_{r.model}_exp_long30k"
            c = hist_c(e3)
            c15, c10, c30 = float(c[k15 - 1]), float(c[k10 - 1]), float(byid[e3]["c_raw"])
            ok_vals &= bool(r.experiment_id_30k == e3 and r.c15 == c15 and r.c30 == c30 and c30 == float(c[-1])
                            and r.lag == c15 - c30 and r.change_10k_15k == c15 - c10
                            and r.E_c15 == abs(abs(c15) - 0.8) / 0.8 * 100 and r.E_c30 == float(byid[e3]["E_c"])
                            and r.lag_over_tol == (abs(c15 - c30) > 0.0058) and r.budget_flag == (abs(c15 - c10) > 0.0029))
        check(f"conv_s0 표의 c({k15}), c({k30}), 지연, c({k15}) - c({k10}), E_c, 두 기준을 학습 기록과 results.csv 로 "
              "다시 계산한 값과 같음 (비트 단위)", ok_vals)
        summ = pd.DataFrame(cs["summary"])
        ok_s = len(summ) == 4
        for r in summ.itertuples():
            g = t[(t.sensor_count == r.sensor_count) & (t.model == r.model)]
            lag = g.lag.astype(float).values
            ok_s &= bool(r.layouts == "10/10" and close(r.lag_median, float(np.median(lag))) and r.lag_min == lag.min()
                         and r.lag_max == lag.max() and r.n_abs_lag_over_tol == int((np.abs(lag) > 0.0058).sum())
                         and close(r.E_c15_median, float(np.median(g.E_c15))) and r.E_c15_min == g.E_c15.min()
                         and r.E_c15_max == g.E_c15.max() and close(r.E_c30_median, float(np.median(g.E_c30)))
                         and r.E_c30_min == g.E_c30.min() and r.E_c30_max == g.E_c30.max() and r.not_used == "")
        check("보고 항목 1: 개수 x 모델 4줄, 배치 10/10, 지연의 중앙값, 범위, 기준을 넘은 수, 두 학습 길이 E_c 의 중앙값, "
              "범위가 표로 다시 계산한 값과 같음", ok_s)
        ab = pd.DataFrame(cs["A_minus_B"])
        abs_ = pd.DataFrame(cs["A_minus_B_summary"])
        ok_ab = len(ab) == 20 and bool(ab.both_usable.all()) and len(abs_) == 2
        for r in ab.itertuples():
            a = t[(t.sensor_count == r.sensor_count) & (t.layout == r.layout) & (t.model == "A")].iloc[0]
            b = t[(t.sensor_count == r.sensor_count) & (t.layout == r.layout) & (t.model == "B")].iloc[0]
            ok_ab &= bool(r.A_minus_B_15k == a["E_c15"] - b["E_c15"] and r.A_minus_B_30k == a["E_c30"] - b["E_c30"])
        for r in abs_.itertuples():
            g = ab[ab.sensor_count == r.sensor_count]
            ok_ab &= bool(r.layouts == "10/10" and close(r.A_minus_B_15k_median, float(np.median(g.A_minus_B_15k)))
                          and r.A_minus_B_15k_min == g.A_minus_B_15k.min() and r.A_minus_B_15k_max == g.A_minus_B_15k.max()
                          and close(r.A_minus_B_30k_median, float(np.median(g.A_minus_B_30k)))
                          and r.A_minus_B_30k_min == g.A_minus_B_30k.min() and r.A_minus_B_30k_max == g.A_minus_B_30k.max())
        check("보고 항목 2: 배치별 A - B 20줄 (개수 2 x 배치 10) 과 개수별 중앙값, 범위가 표로 다시 계산한 값과 같음", ok_ab)
        over = (t.lag.astype(float).abs() > 0.0058).values
        flag = (t.change_10k_15k.astype(float).abs() > 0.0029).values
        exp_tab = {"|lag| > 0.0058": {"flag (|c15 - c10| > 0.0029)": int((flag & over).sum()),
                                      "no flag": int((~flag & over).sum())},
                   "|lag| <= 0.0058": {"flag (|c15 - c10| > 0.0029)": int((flag & ~over).sum()),
                                       "no flag": int((~flag & ~over).sum())}}
        check("교차표: 예산 민감 표시 x |지연| > 0.0058, 40칸, 표로 다시 센 값과 같음",
              cs["flag_table"] == exp_tab and cs["flag_cells"] == 40 and len(cs["flag_mismatch"]) == int((flag != over).sum()),
              str(cs["flag_table"]))
        check("같은 계산 확인: S2 실행이 있는 칸은 L0 의 4칸 (첫 묶음), 4/4 비트 단위로 같고 Adam 경로도 같음",
              cs["same_as_s2"] == "4/4" and cs["adam_prefix_same"] == "4/4"
              and set(t[t.layout != "L0"].status_s2) == {"ind_s0 묶음에서 돎"} and set(t[t.layout == "L0"].status_s2) == {"ok"},
              f"{cs['same_as_s2']}, {cs['adam_prefix_same']}")
        bs = ns["STAGE_SUMMARY"]["budget_sensitivity"]
        s2rows = [r for r in rows3 if r["budget"] == "full_lr1e-4" and r["config_hash"] == h4]
        fl = sorted(r["experiment_id"] for r in s2rows if abs(float(r["c_change_last_third"])) > 0.0029)
        check("예산 민감 표시: 분석 대상 S2 실행 12회 (첫 묶음) 중 |c_change_last_third| > 0.0029 인 실행이 results.csv 로 "
              "고른 것과 같음", bs["runs"] == 12 == len(s2rows) and bs["undetermined"] == 0
              and sorted(bs["flagged_ids"]) == fl and bs["flagged"] == len(fl), f"{bs['flagged']}/{bs['runs']}")
        check("Cell 13 출력: conv_s0 표, 보고 항목 1, 2, 교차표, 같은 계산 확인, 판정 없음, 예산 민감 표시",
              all(s in outc for s in ("[30,000회 점검 2 (conv_s0)]", "[실행 전에 정한 보고 항목 1]",
                                      "[실행 전에 정한 보고 항목 2]", "[표시와 지연]", "[같은 계산 확인] S2 실행이",
                                      "[판정 없음]", "[예산 민감 표시]")))
        fb_after = ns["STAGE_SUMMARY"]["first_block"]
        check("conv_s0 를 돌린 뒤에도 첫 묶음 분석 (판정, 12짝의 지연, 같은 계산 확인) 은 그대로",
              fb_after["verdict"] == fb_before["verdict"] and fb_after["same_at_s2_end"] == fb_before["same_at_s2_end"]
              and [r["lag"] for r in fb_after["table"]] == [r["lag"] for r in fb_before["table"]], fb_after["verdict"][:40])
        figs = sorted(os.listdir(os.path.join(out, "figures")))
        needc = ["stage4_conv_s0_Ec.png", "stage4_conv_s0_c_history.png", "stage4_conv_s0_lag.png"]
        check("conv_s0 그림 3개 (첫 묶음 그림 3개도 있음)", all(f in figs for f in needc + need),
              ", ".join(f for f in figs if "conv" in f))
        cfiles = [f"stage4_conv_s0_table_{h4}.csv", f"stage4_conv_s0_c_log10_{h4}.csv"]
        check("conv_s0 표와 c 경로 표 파일", all(os.path.exists(os.path.join(out, f)) for f in cfiles))
        clog = pd.read_csv(os.path.join(out, cfiles[1]), float_precision="round_trip")
        steps = [1] + list(range(10, k30 + 1, 10))
        ok_log = (len(clog) == 36 and list(clog.columns) == ["sensor_count", "layout_key", "model", "budget", "adam_steps"]
                  + [f"c{k}" for k in steps] and [f"{k}_nz0.01_ds0_s0_{m}_exp_long30k" for k, m in
                                                  zip(clog.layout_key, clog.model)] == conv_ids)
        for r in clog.to_dict("records"):
            c = hist_c(f"{r['layout_key']}_nz0.01_ds0_s0_{r['model']}_exp_long30k")
            ok_log &= bool(r["adam_steps"] == k30 and all(r[f"c{k}"] == float(c[k - 1]) for k in steps))
        check("conv_s0 c 경로 표: 실행마다 한 줄 (36줄, 실행 순서), 1걸음과 10걸음마다의 c 가 학습 기록과 같음", ok_log)
        zn = zipfile.ZipFile(os.path.join(out, "pinn_ic_layout_stage4.zip")).namelist()
        check("zip 에 학습 기록 60개 (첫 묶음 24 + conv_s0 36), conv_s0 그림 3개, 표 파일 2개",
              sum(n.startswith("histories/") for n in zn) == 60 and all(f"figures/{f}" in zn for f in needc)
              and all(f in zn for f in cfiles))

        def printed(text, title):
            m = re.search(r"^----- " + re.escape(title) + r" \(CSV\) -----\n(.*?)(?=\n----- |\Z)", text, flags=re.M | re.S)
            return m.group(1) if m else None

        def same_cell(a, b):
            if a == b:
                return True
            try:
                fa, fb_ = float(a), float(b)
            except ValueError:
                return False
            return fa == fb_ or (math.isnan(fa) and math.isnan(fb_))

        pr = printed(outc, "stage4 results (conv_s0)")
        prow = list(csv.DictReader(io.StringIO(pr))) if pr else []
        ok_pr = ([r["experiment_id"] for r in prow] == conv_ids
                 and all(same_cell(v, byid[r["experiment_id"]][k]) for r in prow for k, v in r.items()))
        lg = printed(outc, "stage4 conv_s0: c (one row per run) every 10 Adam steps")
        check("Cell 14 출력: conv_s0 결과 36줄이 results.csv 와 같은 값, c 경로 CSV 가 파일과 글자 그대로 같음, 첫 묶음 출력도 있음",
              ok_pr and lg is not None and lg.rstrip("\n") == open(os.path.join(out, cfiles[1])).read().rstrip("\n")
              and printed(outc, "stage4 results (first block)") is not None
              and printed(outc, "stage4 first block: c every 10 Adam steps") is not None, f"출력 {len(prow)}줄")
        prog = {r["block"]: r for r in ns["STAGE_SUMMARY"]["progress"]}
        check("[진행] 첫 묶음 24/24, conv_s0 36/36, ind_s0 남은 108", prog["first"]["done"] == 24
              and prog["conv_s0"]["done"] == 36 and prog["conv_s0"]["failed"] == 0 and prog["ind_s0"]["left"] == 108)
        # conv_s0 에서 마지막 2줄을 지우고 다시 실행
        rows = csv_rows(rcsv)
        with open(rcsv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows[:-2])
        ns = run_nb(NB, 4, out, tiny=TINY4, extra=ex)
        rows4 = csv_rows(rcsv)
        check("conv_s0 에서 지운 2회만 다시 실행됨 (같은 값)", len(rows4) == 90
              and "실행 60개 중 58개는 이미 끝남 -> 2개 실행" in ns["_OUT"]
              and all(rows4[i][c] == rows[i][c] for i in (88, 89) for c in ("experiment_id", "c_raw", "total_loss")))

        # 실패한 실행이 있을 때: 새 폴더, 30k 실행 둘 (첫 묶음 8개 B, conv_s0 L3 4개 B) 에서 Adam 중 NaN
        outf = os.path.join(tmp, "first_fail")
        os.makedirs(outf)
        nsf = run_nb(NB, 4, outf, tiny=TINY4, extra=dict(ex, RUN_EXPERIMENTS=False), stop_after=11)
        orig = nsf["inverse_loss"]
        targets = {"random8_L0_nz0.01_ds0_s0_B_exp_long30k", "random4_L3_nz0.01_ds0_s0_B_exp_long30k"}
        state = {"n": 0, "on": False}

        def maybe_nan(*a, **k):
            L, parts = orig(*a, **k)
            if state["on"]:
                state["n"] += 1
                if state["n"] > 20:
                    return L * float("nan"), parts
            return L, parts

        nsf["inverse_loss"] = maybe_nan
        orig_run_one = nsf["run_one"]

        def run_one_flag(spec, verbose=True):
            state.update(n=0, on=spec["experiment_id"] in targets)
            return orig_run_one(spec, verbose)

        nsf["run_one"] = run_one_flag
        with Quiet():
            nsf["run_list"](nsf["SPECS"])
        ns = run_nb(NB, 4, outf, tiny=TINY4, extra=dict(ex, RUN_EXPERIMENTS=False))
        fb = ns["STAGE_SUMMARY"]["first_block"]
        t = pd.DataFrame(fb["table"])
        bad = t[(t.sensor_count == 8) & (t.model == "B")].iloc[0]
        check("Adam 중 NaN 인 실행도 기록되고 판정 표에 남음 (nan_adam)", bad.status_30k == "nan_adam"
              and len(csv_rows(os.path.join(outf, "results.csv"))) == 60, bad.status_30k)
        check("실패한 짝이 있으면 판정 보류 (그 짝을 적음)", fb["passed"] is None and fb["verdict"].startswith("판정 보류")
              and "8개 B" in fb["verdict"], fb["verdict"][:80])
        prog = {r["block"]: r for r in ns["STAGE_SUMMARY"]["progress"]}
        check("[진행] 실패를 끝난 실행으로 세고 묶음마다 failed 1 (첫 묶음, conv_s0)", prog["first"]["done"] == 24
              and prog["first"]["failed"] == 1 and prog["conv_s0"]["done"] == 36 and prog["conv_s0"]["failed"] == 1)
        cs = ns["STAGE_SUMMARY"]["conv_s0"]
        tc = pd.DataFrame(cs["table"])
        st = {(r.sensor_count, r.layout, r.model): r.status_30k for r in tc.itertuples()}
        sm = {(r.sensor_count, r.model): r for r in pd.DataFrame(cs["summary"]).itertuples()}
        check("conv_s0: 실패한 30k 실행 2개 (L0 8개 B, L3 4개 B) 가 표 40줄에 nan_adam 으로 남고, 요약에서는 '9/10' 과 "
              "not_used 에 적힘 (나머지 칸은 10/10), 교차표는 38칸",
              len(tc) == 40 and st[(8, "L0", "B")] == "nan_adam" and st[(4, "L3", "B")] == "nan_adam"
              and sum(v != "ok" for v in st.values()) == 2
              and sm[(8, "B")].layouts == "9/10" and sm[(8, "B")].not_used == "L0 (nan_adam)"
              and sm[(4, "B")].layouts == "9/10" and sm[(4, "B")].not_used == "L3 (nan_adam)"
              and sm[(4, "A")].layouts == sm[(8, "A")].layouts == "10/10" and cs["flag_cells"] == 38,
              f"{sm[(4, 'B')].layouts} {sm[(4, 'B')].not_used} / {sm[(8, 'B')].layouts} {sm[(8, 'B')].not_used}")
        abf = pd.DataFrame(cs["A_minus_B"])
        abm = pd.DataFrame(cs["A_minus_B_summary"]).set_index("sensor_count")
        check("A - B 요약은 두 실행을 모두 쓸 수 있는 배치만 (4개 9/10, 8개 9/10), 빠진 배치는 표에 both_usable False 로 남음",
              abm.loc[4, "layouts"] == "9/10" and abm.loc[8, "layouts"] == "9/10" and len(abf) == 20
              and {(r.sensor_count, r.layout) for r in abf.itertuples() if not r.both_usable} == {(8, "L0"), (4, "L3")})

        # 판정 함수 (실행 전에 정한 기준) 를 만든 표로 확인
        vf = ns["first_block_verdict"]

        def table(lags, st="ok"):
            return pd.DataFrame([dict(sensor_count=n, model=m, status_s2=st, status_30k="ok", lag=l)
                                 for (n, m), l in zip([(n, m) for n in [4, 8, 12, 16, 24, 36] for m in "AB"], lags)])
        v1 = vf(table([0.001] * 11 + [-0.0058]))
        v2 = vf(table([0.001] * 11 + [-0.0059]))
        v3 = vf(table([0.001] * 12, st="아직 안 돌림"))
        v4 = vf(table([0.001] * 11 + [float("nan")]))
        v5 = vf(table([0.001] * 12, st="lbfgs_restored"))
        check("판정 함수: |지연| <= 0.0058 이면 충족 (경계 포함), 0.0059 면 초과, 안 돈 실행/NaN 이면 보류, lbfgs_restored 는 판정에 씀",
              v1[1] is True and v2[1] is False and "36개 B -0.0059" in v2[0] and v3[1] is None and v4[1] is None
              and v5[1] is True, f"{v1[0][:30]} | {v2[0][:40]} | {v3[0][:20]}")

        # 다음 묶음 목록 (학습 없음): ind_s0 까지
        nsn = run_nb(NB, 4, out, tiny=TINY4, run=False,
                     extra=ex, c1_patches=[('STAGE4_RUN_UNTIL = "conv_s0"', 'STAGE4_RUN_UNTIL = "ind_s0"')])
        tn = pd.DataFrame(nsn["STAGE_SUMMARY"]["conv_s0"]["table"])
        check("STAGE4_RUN_UNTIL = ind_s0: 이번 목록 168회, 분석은 첫 묶음, conv_s0 (L1 ~ L9 의 S2 는 '아직 안 돌림'), 진행 표",
              len(nsn["SPECS"]) == 168 and "first_block" in nsn["STAGE_SUMMARY"] and "4단계 본 분석" in nsn["_OUT"]
              and set(tn[tn.layout != "L0"].status_s2) == {"아직 안 돌림"})

    if 4 in only:
        print("\n--- 4) 환경 점검과 기준 실행 (짧은 학습 길이, STAGE4_RUN_UNTIL = first)")
        import torch
        out = os.path.join(tmp, "ref")
        os.makedirs(out)
        rcsv = os.path.join(out, "results.csv")
        write_old_results(rcsv, OLD_COLS)
        try:
            run_nb(NB, 4, out, tiny=TINY4, c1_patches=[UNTIL_FIRST])
            check("환경이 3단계와 다르고 기준 실행이 2단계 값과 다르면 4단계 실행 전에 멈춤 (RuntimeError)", False)
        except RuntimeError as e:
            check("환경이 3단계와 다르고 기준 실행이 2단계 값과 다르면 4단계 실행 전에 멈춤 (RuntimeError)",
                  "ALLOW_ENV_CHANGE" in str(e), str(e).splitlines()[0][:80])
        refdir = os.path.join(out, "ref_check")
        rrows = csv_rows(os.path.join(refdir, "results.csv"))
        main_rows = csv_rows(rcsv)
        check("기준 실행은 ref_check/ 에만 1줄 (본 results.csv 는 3단계 30줄 그대로, 4단계 줄 없음)",
              len(rrows) == 1 and rrows[0]["experiment_id"] == "grid16_nz0.01_ds0_s0_B_exp_short"
              and len(main_rows) == 30, f"ref {len(rrows)}줄, 본 {len(main_rows)}줄")
        js = [f for f in os.listdir(refdir) if f.endswith(".json")]
        res = json.load(open(os.path.join(refdir, js[0])))
        check("기준 실행 결과 JSON: 환경, 판정 '다름', 열 24개 비교", len(js) == 1 and res["same"] is False
              and res["verdict"].startswith("다름") and len(res["comparison"]) == 24
              and res["torch_version"] == torch.__version__, res["verdict"])
        # 같은 환경이면 기준 실행 = 2단계 계산: 이전 노트북(01f65f2, STAGE 2)으로 S2-04 를 같은 짧은 길이로 돌려 비교.
        # 이것이 같아야 Colab 에서 '같음' 이 나올 수 있다 (위의 '다름' 은 이 CPU 와 짧은 학습 길이 때문)
        eid = rrows[0]["experiment_id"]
        out_old = os.path.join(tmp, "ref_old_stage2")
        nso = run_nb(OLD_NB, 2, out_old, run=False, stop_after=11,
                     tiny=dict(copy.deepcopy(TINY_OLD), N_EVAL_F=TINY4["N_EVAL_F"], N_EVAL_IC=TINY4["N_EVAL_IC"]))
        with Quiet():
            nso["run_list"]([s for s in nso["SPECS"] if s["experiment_id"] == eid])
        orow = csv_rows(os.path.join(out_old, "results.csv"))[0]
        diff = {k for k in orow if orow[k] != rrows[0].get(k)}
        ho = np.load(glob.glob(os.path.join(out_old, "histories", f"{eid}__*.npz"))[0])
        hn = np.load(glob.glob(os.path.join(refdir, "histories", f"{eid}__*.npz"))[0])
        hist_same = sorted(ho.files) == sorted(hn.files) and all(np.array_equal(ho[k], hn[k]) for k in ho.files)
        check("같은 환경이면 기준 실행 = 2단계 계산: 이전 노트북(STAGE 2)의 S2-04 와 모든 열(시간, 설정 해시 제외)과 "
              "학습 기록이 비트 단위로 같음", diff <= TIME_COLS | {"config_hash"} and hist_same
              and all(orow[c["column"]] == rrows[0][c["column"]] for c in res["comparison"]),
              f"다른 열: {', '.join(sorted(diff - TIME_COLS)) or '없음'}, 학습 기록 {'같음' if hist_same else '다름'}")
        try:
            ns = run_nb(NB, 4, out, tiny=TINY4, c1_patches=[UNTIL_FIRST])
            check("같은 환경에서 다시 실행하면 저장된 결과를 쓰고 (다시 돌리지 않음) 다시 멈춤", False)
        except RuntimeError:
            check("같은 환경에서 다시 실행하면 저장된 결과를 쓰고 (다시 돌리지 않음) 다시 멈춤",
                  len(csv_rows(os.path.join(refdir, "results.csv"))) == 1)
        ns = run_nb(NB, 4, out, tiny=TINY4,
                    c1_patches=[UNTIL_FIRST, ("ALLOW_ENV_CHANGE = False", "ALLOW_ENV_CHANGE = True")])
        check("ALLOW_ENV_CHANGE = True: 경고 뒤 첫 묶음 24회 실행", len(csv_rows(rcsv)) == 54
              and "ALLOW_ENV_CHANGE = True 라서 계속합니다" in ns["_OUT"])
        check("[기준 실행] 결과가 4단계 분석 요약에 들어감", len(ns["STAGE_SUMMARY"]["ref_checks"]) == 1
              and ns["STAGE_SUMMARY"]["ref_checks"][0]["same"] is False)
        # 같은 경로: 기준값을 이 CPU 의 기준 실행 값(글자 그대로)으로 바꾸면 '같음' -> 계속
        r0 = rrows[0]
        same_vals = {k: r0[k] for k in ns["REF_RUN"]["values"]}
        out2 = os.path.join(tmp, "ref_same")
        ns2 = run_nb(NB, 4, out2, tiny=TINY4, c1_patches=[UNTIL_FIRST],
                     extra={"REF_RUN": dict(ns["REF_RUN"], values=same_vals)})
        res2 = json.load(open(os.path.join(out2, "ref_check", js[0])))
        check("기준 실행이 기준값과 같으면 '같음' 으로 기록하고 첫 묶음을 실행", res2["same"] is True
              and len(csv_rows(os.path.join(out2, "results.csv"))) == 24, res2["verdict"])
        # 비교 허용 오차
        cmp = ns2["compare_ref"]
        base = {"c_raw": "0.0002245767973363", "flags": "c_not_settled", "adam_steps": "3000"}
        x = float(base["c_raw"])
        t1 = cmp(dict(c_raw=0.00022457679733633995, flags="c_not_settled", adam_steps=3000), base)
        t2 = cmp(dict(c_raw=x + 2e-15, flags="c_not_settled", adam_steps=3000), base)
        t3 = cmp(dict(c_raw=x, flags="", adam_steps=3001), base)
        t4 = cmp(dict(c_raw=float("nan"), flags="c_not_settled", adam_steps=""), base)
        check("비교: 17자리에서 잘린 값과 정확한 값은 같음, 2e-15 차이는 다름, 문자열과 정수는 글자/값 그대로, 빈 값은 다름",
              all(c["same"] for c in t1) and not t2[0]["same"] and [c["same"] for c in t3] == [True, False, False]
              and [c["same"] for c in t4] == [False, True, False])
        # REF_CHECK = True: 환경이 같아도 기준 실행
        out3 = os.path.join(tmp, "ref_forced")
        cpu_env = dict(gpu_name="cpu", torch_version=torch.__version__)
        ns3 = run_nb(NB, 4, out3, tiny=TINY4, run=False,
                     extra={"STAGE3_ENV": cpu_env, "REF_RUN": dict(ns["REF_RUN"], values=same_vals)},
                     c1_patches=[('REF_CHECK = "auto"', "REF_CHECK = True")], stop_after=11)
        with Quiet() as q:
            r3 = ns3["environment_check"]()
        check("REF_CHECK = True: 환경이 같아도 기준 실행을 함 ('같음')", r3 is not None and r3["same"] is True
              and os.path.exists(os.path.join(out3, "ref_check", js[0])) and "[환경]" in q.text, r3 and r3["verdict"])
        ns4 = run_nb(NB, 4, os.path.join(tmp, "ref_off"), tiny=TINY4, run=False, stop_after=11,
                     c1_patches=[('REF_CHECK = "auto"', "REF_CHECK = False")])
        with Quiet() as q:
            r4 = ns4["environment_check"]()
        check("REF_CHECK = False: 환경이 달라도 기준 실행을 하지 않음", r4 is None and "REF_CHECK = False" in q.text
              and not os.path.exists(os.path.join(tmp, "ref_off", "ref_check")))

    if 5 in only:
        print("\n--- 5) Drive 연결 실패 (여기에는 google.colab 이 없음)")
        g = os.path.join(tmp, "drive_guard")
        try:
            run_nb(NB, 4, g, use_drive=True, stop_after=1)
            check("4단계: Drive 연결 실패 시 Cell 1 에서 멈춤 (RuntimeError)", False)
        except RuntimeError as e:
            check("4단계: Drive 연결 실패 시 Cell 1 에서 멈춤 (RuntimeError)",
                  "ALLOW_LOCAL_RESULTS" in str(e) and not os.path.exists(g), str(e).splitlines()[0][:70])
        nsg = run_nb(NB, 4, g, use_drive=True, stop_after=1,
                     c1_patches=[("ALLOW_LOCAL_RESULTS = False", "ALLOW_LOCAL_RESULTS = True")])
        check("4단계 + ALLOW_LOCAL_RESULTS = True: 경고 뒤 로컬 폴더로 계속", nsg["OUT_DIR"] == g and os.path.isdir(g))

    if 6 in only:
        print("\n--- 6) 새 코드로 3단계를 다시 분석 (STAGE = 3, 실제 설정, 학습 없음)")
        out = os.path.join(tmp, "stage3_again")
        os.makedirs(out)
        rcsv = os.path.join(out, "results.csv")
        write_old_results(rcsv, OLD_COLS)
        ns = run_nb(NB, 3, out, run=False, stop_after=11)
        with Quiet() as q:
            ns["run_list"](ns["SPECS"])
        check("열 맞춤 뒤에도 3단계 30회가 모두 끝난 것으로 보임 (설정 해시 8d941f680f)",
              ns["CONFIG_HASH"] == STAGE23_HASH and "실행 30개 중 30개는 이미 끝남 -> 0개 실행" in q.text, q.text.strip()[:60])
        for k in (12, 13):
            with Quiet():
                exec(compile(code_cells(NB)[k], f"<Cell {k}>", "exec"), ns)
        S = ns["STAGE_SUMMARY"]
        s3 = pd.read_csv(STAGE3_CSV, dtype={"experiment_id": str}, float_precision="round_trip")
        pa = [r for r in S["paired_A_minus_B"] if r["metric"] == "E_c" and r["c_param"] == "exp"][0]
        ref = s3[s3.c_param == "exp"].pivot_table(index="training_seed", columns="model", values="E_c")
        check("3단계 분석이 돌고 A - B (exp, E_c) 짝 비교가 저장소 3단계 CSV 로 계산한 값과 같음",
              pa["n_pairs"] == 5 and abs(pa["mean_diff"] - float((ref["A"] - ref["B"]).mean())) < 1e-12,
              f"차이 평균 {pa['mean_diff']:+.4f}")

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n결과: {len(RESULTS) - n_fail}/{len(RESULTS)} 통과 ({time.time() - t0:.0f}s)")
    shutil.rmtree(tmp, ignore_errors=True)
    return n_fail == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
