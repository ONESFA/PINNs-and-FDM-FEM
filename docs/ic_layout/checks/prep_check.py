# 점검: 4단계 준비 시험 노트북(notebooks/PINNS_inverse_ic_layout_prep.ipynb)을 CPU 에서 확인한다. 학습 결과 값은 의미가 없다.
#   1) 공통 코드: 준비 시험 노트북의 ic_prep_core.py 셀과 본 노트북 Cell 1 ~ 11 의 차이를 그대로 출력한다
#      바꾸지 않은 셀(Cell 2, 5 ~ 10)이 글자 하나 다르지 않고 들어 있는지
#   2) 설정 해시와 실행 id: 공통 코드를 실제 설정 그대로 실행한다 (학습 없음. FDM 과 배치 3개만 만든다)
#      - 학습 길이를 더하지 않으면 본 실험의 해시(8d941f680f)와 같은지
#      - 2단계 S2-03, S2-04 의 id 와 배치 해시가 2단계 CSV 와 같은지 (속도 시험 1 이 2단계와 같은 실행인지)
#      - long30k 를 더하면 해시가 달라지는지 (그래서 본 실험 결과와 같은 실행으로 인식되지 않는다)
#      - long30k 가 전체 학습(full)과 Adam 걸음 수만 다른지, 실행 id 가 3단계 CSV 의 id 와 학습 길이만 다른지
#   3) 스모크: 노트북 코드 셀을 SMOKE = True 로 처음부터 끝까지 돌린다 (CPU, 약 1분)
#      - 가짜 본 실험 폴더(pinn_ic_layout: results.csv 와 3단계 c 학습 기록 3개)를 두고, 노트북이 그 폴더를 바꾸지 않는지
#      - 그 학습 기록을 읽어 15,000회 곡선의 중간값 표를 만드는지
#      - 같은 폴더에서 한 번 더: 속도 시험은 끝난 결과를 쓰고, 학습 길이 점검은 모두 건너뛰는지
#   GPU 에서만 확인할 수 있는 것(시간, GPU 난수 상태 복사, nvidia-smi 기록, Drive, GPU 에서의 비트 단위 일치)은 여기서 확인하지 않는다
# 실행: python prep_check.py   (CPU 로 약 2분)
import csv
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
NB_COMMIT = "01f65f2"   # 이 점검은 3단계 노트북을 대상으로 썼다(코드가 커밋 50a5503 과 같음). 4단계 노트북은 stage4_check.py 로 본다


def notebook_at(commit):
    """그 커밋의 본 노트북을 임시 파일로 꺼낸다. 점검을 쓴 때의 노트북으로 다시 실행할 수 있게 한다"""
    import atexit
    import subprocess
    import tempfile
    txt = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "show",
                          f"{commit}:notebooks/PINNS_inverse_ic_layout.ipynb"], capture_output=True, text=True, check=True).stdout
    d = tempfile.mkdtemp(prefix=f"nb_{commit}_")
    atexit.register(__import__("shutil").rmtree, d, True)
    p = os.path.join(d, "PINNS_inverse_ic_layout.ipynb")
    with open(p, "w", encoding="utf-8") as f:
        f.write(txt)
    return p


NB_MAIN = notebook_at(NB_COMMIT)   # 지금 저장소의 노트북(4단계)이 아니라 위 커밋의 노트북
NB_PREP = os.path.join(REPO, "notebooks", "PINNS_inverse_ic_layout_prep.ipynb")
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
MAIN_HASH = "8d941f680f"
LONG_RUNS = [("B", 0), ("B", 1), ("A", 0)]
FAIL = []


def check(ok, msg):
    print(("  [통과] " if ok else "  [실패] ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def code_cells(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def writefile_cells(path):
    out = {}
    for src in code_cells(path):
        if src.startswith("%%writefile"):
            first, rest = src.split("\n", 1)
            out[first.split()[1]] = rest + "\n"
    return out


def read_csv(name):
    with open(os.path.join(RES, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------- 노트북 실행기 (이 파일을 --run-notebook 으로 다시 부른다) ----------------
def run_notebook(nb_path, work):
    """노트북 코드 셀을 Jupyter 없이 차례로 실행한다. %%writefile 셀은 파일로 쓰고, 나머지는 같은 이름공간에서 exec 한다.
    Cell P1 의 SMOKE = False 를 True 로 바꾼다 (CPU 점검용으로 아주 짧게)."""
    import matplotlib
    matplotlib.use("Agg")
    os.chdir(work)
    ns = {"__name__": "__main__"}
    for i, src in enumerate(code_cells(nb_path)):
        if src.startswith("%%writefile"):
            first, rest = src.split("\n", 1)
            with open(first.split()[1], "w", encoding="utf-8") as f:
                f.write(rest + "\n")
            continue
        assert src.count("SMOKE = False ") <= 1
        src = src.replace("SMOKE = False ", "SMOKE = True  ", 1)
        print(f"===== 코드 셀 {i + 1}", flush=True)
        exec(compile(src, f"<코드 셀 {i + 1}>", "exec"), ns)
    print("===== 노트북 끝", flush=True)


# ---------------- 1) 공통 코드 ----------------
def part1():
    print("1) 공통 코드(ic_prep_core.py)와 본 노트북 Cell 1 ~ 11 의 차이 (- 본 노트북, + 준비 시험)", flush=True)
    main = [c.rstrip("\n") + "\n" for c in code_cells(NB_MAIN)]
    files = writefile_cells(NB_PREP)
    check(sorted(files) == ["ic_prep_core.py", "ic_prep_worker.py"], f"%%writefile 셀: {sorted(files)}")
    core = files["ic_prep_core.py"]
    a = "\n".join(main[:11]).splitlines()
    b = core.splitlines()
    diff = list(difflib.unified_diff(a, b, "본 노트북 Cell 1 ~ 11", "ic_prep_core.py", n=1, lineterm=""))
    for line in diff:
        print("    " + line)
    n_minus = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
    n_plus = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    print(f"  차이: 본 노트북에서 뺀 줄 {n_minus}, 더한 줄 {n_plus} (공통 코드 {len(b)}줄)")
    same = [k for k in (2, 5, 6, 7, 8, 9, 10) if main[k - 1] in core]
    check(same == [2, 5, 6, 7, 8, 9, 10], f"글자 하나 다르지 않고 들어 있는 본 노트북 셀: {same} (기대: 2, 5 ~ 10)")
    for word in ("drive.mount", "RUN_EXPERIMENTS", "STAGE = ", "stage3_specs", "stage4_specs", "plt.show"):
        check(word not in core, f"공통 코드에 '{word}' 가 없음")


# ---------------- 2) 설정 해시와 실행 id ----------------
DRIVER = r'''
import json, os, sys
exec(compile(open(sys.argv[1], encoding="utf-8").read(), "ic_prep_core.py", "exec"), globals())
out = dict(config_hash=CONFIG_HASH, budgets=BUDGETS, out_dir=OUT_DIR, save_models=SAVE_MODELS,
           layouts={k: [v["layout_hash"], v["sensor_count"]] for k, v in LAYOUTS.items()},
           stage2={s["run_label"]: [s["experiment_id"], s["layout_hash"], s["budget"]]
                   for s in stage2_specs() if s["run_label"] in ("S2-03", "S2-04")})
if "long30k" in BUDGETS:
    out["long"] = [run_spec("prep", "P-long", "grid16", m, s, budget="long30k")["experiment_id"]
                   for m, s in (("B", 0), ("B", 1), ("A", 0))]
print("@@" + json.dumps(out, default=str))
'''


def run_core(core_path, tmp, extra):
    env = dict(os.environ, IC_OUT_DIR=os.path.join(tmp, "out_" + (extra or "main")), CUBLAS_WORKSPACE_CONFIG=":4096:8",
               MPLBACKEND="Agg", OMP_NUM_THREADS="1")
    for k in ("IC_EXTRA_BUDGET", "IC_SMOKE", "IC_SAVE_MODELS"):
        env.pop(k, None)
    if extra:
        env["IC_EXTRA_BUDGET"] = extra
    p = subprocess.run([sys.executable, "-c", DRIVER, core_path], env=env, capture_output=True, text=True, timeout=600)
    lines = [l for l in p.stdout.splitlines() if l.startswith("@@")]
    if p.returncode != 0 or not lines:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise RuntimeError("공통 코드 실행 실패")
    return json.loads(lines[-1][2:])


def part2(tmp):
    print("\n2) 설정 해시와 실행 id (공통 코드를 실제 설정 그대로 실행, 학습 없음)", flush=True)
    core_path = os.path.join(tmp, "ic_prep_core.py")
    with open(core_path, "w", encoding="utf-8") as f:
        f.write(writefile_cells(NB_PREP)["ic_prep_core.py"])
    m = run_core(core_path, tmp, None)
    x = run_core(core_path, tmp, "long30k")
    print(f"  학습 길이를 더하지 않음: 해시 {m['config_hash']} | 학습 길이 {m['budgets']}")
    print(f"  long30k 를 더함:        해시 {x['config_hash']} | long30k {x['budgets'].get('long30k')}")
    print(f"  배치: {m['layouts']}")
    print(f"  SAVE_MODELS (IC_SAVE_MODELS 없음): {m['save_models']}")
    check(m["config_hash"] == MAIN_HASH, f"본 실험 해시와 같음 ({m['config_hash']} = {MAIN_HASH})")
    check(sorted(m["budgets"]) == ["full", "short"], "학습 길이를 더하지 않으면 short, full 두 개뿐")
    check(x["config_hash"] != MAIN_HASH, f"long30k 를 더하면 해시가 다름 ({x['config_hash']})")
    full, lng = x["budgets"]["full"], x["budgets"]["long30k"]
    check(lng["epochs_adam"] == 2 * full["epochs_adam"] and {k: v for k, v in lng.items() if k != "epochs_adam"}
          == {k: v for k, v in full.items() if k != "epochs_adam"}, "long30k 는 full 과 Adam 걸음 수(2배)만 다름")
    check(x["budgets"]["full"] == m["budgets"]["full"] and x["budgets"]["short"] == m["budgets"]["short"],
          "long30k 를 더해도 short, full 값은 같음")
    s2 = {r["run_label"]: r for r in read_csv(f"stage2_runs_{MAIN_HASH}.csv")}
    for lab in ("S2-03", "S2-04"):
        eid, lh, bud = m["stage2"][lab]
        check(eid == s2[lab]["experiment_id"] and lh == s2[lab]["layout_hash"] and bud == "short",
              f"{lab}: id {eid}, 배치 해시 {lh} 가 2단계 CSV 와 같음")
    s3 = read_csv(f"stage3_runs_{MAIN_HASH}.csv")
    want = []
    for mod, seed in LONG_RUNS:
        r = [r for r in s3 if r["model"] == mod and r["training_seed"] == str(seed) and r["c_param"] == "exp"]
        want.append(r[0]["experiment_id"].replace("_full", "_long30k") if len(r) == 1 else None)
    check(x["long"] == want, f"학습 길이 점검의 id 가 3단계 id 와 학습 길이만 다름: {x['long']}")
    g16 = {r["layout_hash"] for r in s3 if r["layout_key"] == "grid16"}
    check(g16 == {m["layouts"]["grid16"][0]}, f"grid16 배치 해시가 3단계 CSV 와 같음 ({m['layouts']['grid16'][0]})")
    return x["config_hash"]


# ---------------- 3) 스모크 ----------------
def snapshot(folder):
    out = {}
    for root, _, fs in os.walk(folder):
        for fn in fs:
            p = os.path.join(root, fn)
            with open(p, "rb") as f:
                out[os.path.relpath(p, folder)] = hashlib.sha1(f.read()).hexdigest()
    return out


def run_nb(work, tag):
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--run-notebook", NB_PREP, work],
                       env=dict(os.environ, OMP_NUM_THREADS="1", MPLBACKEND="Agg"), capture_output=True, text=True,
                       timeout=1800)
    log = p.stdout + p.stderr
    with open(os.path.join(work, f"smoke_{tag}.txt"), "w", encoding="utf-8") as f:
        f.write(log)
    return p.returncode, log


def show(log, keys):
    for line in log.splitlines():
        if any(k in line for k in keys):
            print("    | " + line.rstrip()[:160])


def part3(tmp):
    import numpy as np
    print("\n3) 스모크 (SMOKE = True, CPU)", flush=True)
    work = os.path.join(tmp, "smoke")
    main_dir = os.path.join(work, "pinn_ic_layout")          # Cell P1 이 Drive 없이 쓰는 본 실험 폴더 이름
    os.makedirs(os.path.join(main_dir, "histories"))
    with open(os.path.join(main_dir, "results.csv"), "w", encoding="utf-8") as f:
        f.write("experiment_id,c_raw\n가짜_본실험_줄,0.8\n")
    s3 = read_csv(f"stage3_runs_{MAIN_HASH}.csv")
    for mod, seed in LONG_RUNS:                              # 가짜 3단계 c 학습 기록 (값은 의미 없음)
        r = [r for r in s3 if r["model"] == mod and r["training_seed"] == str(seed) and r["c_param"] == "exp"][0]
        n = 15000
        c = 0.82 + (1.3 - 0.82) * np.exp(-np.arange(n + 1000) / 3000.0)
        np.savez_compressed(os.path.join(main_dir, "histories", f"{r['experiment_id']}__{MAIN_HASH}.npz"),
                            adam_steps=n, total=np.ones(n + 1000), c=c)
    before = snapshot(main_dir)

    code, log = run_nb(work, "run1")
    show(log, ("S2-03", "S2-04", "같은 값 확인", "실행 3개 중", "[판단", "저장:", "속도 시험:", "Traceback", "Error"))
    check(code == 0 and "Traceback" not in log, f"첫 실행: 종료 코드 {code}, 오류 없음")
    for lab in ("S2-03", "S2-04"):
        check(any(lab in l and "ok / ok" in l and "같음" in l for l in log.splitlines()),
              f"속도 시험 1: {lab} 의 동시 실행 결과가 차례 실행과 같음 (CPU)")
    check("같은 점 True" in log and "|c 차이| 최대 0.0e+00" in log, "묶음 학습: 같은 콜로케이션 점, c 차이 0 (CPU)")
    check("실행 3개 중 0개는 이미 끝남 -> 3개 실행" in log, "학습 길이 점검 3개 실행")
    prep = os.path.join(work, "pinn_ic_layout_prep")
    csvs = sorted(f for f in os.listdir(prep) if f.startswith("prep_") and f.endswith(".csv"))
    check(len(csvs) == 10, f"CSV {len(csvs)}개: {', '.join(csvs)}")
    figs = sorted(os.listdir(os.path.join(prep, "figures")))
    check(figs == ["prep_long30k_c.png", "prep_speed.png"], f"그림: {figs}")
    check(os.path.exists(os.path.join(prep, "prep_summary.json")) and os.path.exists(os.path.join(prep, "pinn_ic_layout_prep.zip")),
          "prep_summary.json, pinn_ic_layout_prep.zip")
    with open(os.path.join(prep, "long30k", "results.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 3 and all(r["experiment_id"].endswith("_long30k") and r["config_hash"] != MAIN_HASH for r in rows),
          f"학습 길이 점검 결과 3줄, 별도 폴더(long30k/results.csv), 본 실험과 다른 해시 ({rows[0]['config_hash'] if rows else '-'})")
    with open(os.path.join(prep, "prep_long30k_c_checkpoints.csv"), encoding="utf-8", newline="") as f:
        ck = list(csv.DictReader(f))
    check(sum(r["adam"] == "15k" for r in ck) == 3 and sum(r["adam"] == "30k" for r in ck) == 3,
          "c 중간값 표: 15k (본 실험 폴더의 기록) 3줄, 30k (이번 실행) 3줄")
    check(snapshot(main_dir) == before, "본 실험 폴더(pinn_ic_layout)의 파일이 그대로 (추가, 변경 없음)")
    n_speed = len([d for d in os.listdir(prep) if d.startswith("speed_")])

    code, log = run_nb(work, "run2")
    show(log, ("속도 시험:", "실행 3개 중", "Traceback", "Error"))
    check(code == 0 and "Traceback" not in log, f"다시 실행: 종료 코드 {code}, 오류 없음")
    check("이미 끝난 결과를 씁니다" in log and len([d for d in os.listdir(prep) if d.startswith("speed_")]) == n_speed,
          "다시 실행: 속도 시험은 끝난 결과를 쓰고 새로 하지 않음")
    check("실행 3개 중 3개는 이미 끝남 -> 0개 실행" in log, "다시 실행: 학습 길이 점검은 모두 건너뜀")
    check(snapshot(main_dir) == before, "다시 실행 뒤에도 본 실험 폴더가 그대로")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--run-notebook":
        run_notebook(sys.argv[2], sys.argv[3])
        sys.exit(0)
    import torch
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | CPU 점검")
    tmp = tempfile.mkdtemp(prefix="prep_check_")
    try:
        part1()
        long_hash = part2(tmp)
        part3(tmp)
    finally:
        if "--keep" in sys.argv:
            print("작업 폴더:", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nlong30k 설정 해시: {long_hash}")
    print("모든 점검 통과" if not FAIL else f"실패 {len(FAIL)}개: {FAIL}")
    sys.exit(1 if FAIL else 0)
