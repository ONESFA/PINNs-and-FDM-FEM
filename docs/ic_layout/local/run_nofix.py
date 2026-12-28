"""파속 c 를 처음에 고정하지 않는 비교 실행 (docs/ic_layout/4단계뒤_파속고정_비교계획.md). 노트북 파일은 바꾸지 않는다.

notebooks/PINNS_inverse_ic_layout.ipynb 의 Cell 1 ~ 11 을 그대로 실행해 함수를 만든 뒤(Cell 1 에서는 저장 폴더와
RUN_EXPERIMENTS 만 바꾼다), 4단계 실행 random16_L0, 학습 seed 0, S2 의 설정에서 c_warmup 만 2,000 -> 0 으로 바꿔 한 번 학습한다.
  --check  먼저 하는 확인. 고정 2,000걸음 그대로 앞 2,500걸음만 돌려, 4단계의 학습 기록(npz)과 걸음마다 비교한다.
           모두 같아야 본 실행을 시작할 수 있다. 결과는 --out/check_<모델>.json
  --dry    학습 없이 바뀌는 설정만 보인다
결과는 --out 폴더에만 쓴다(results.csv, histories/, local_logs/). 4단계 폴더(--ref)는 읽기만 한다.
c_warmup 을 바꾼 설정의 해시를 새로 계산해 적고, experiment_id 끝에 _cw0 을 붙인다. 그래서 4단계의 실행과 섞이지 않는다.

사용 예 (저장소 맨 위 폴더에서. 모델마다 프로세스 하나이고, A 와 B 를 함께 돌려도 된다)
  python docs/ic_layout/local/run_nofix.py --model A --out C:/PINNS/pinn_ic_layout_nofix --ref C:/PINNS/pinn_ic_layout --check
  python docs/ic_layout/local/run_nofix.py --model A --out C:/PINNS/pinn_ic_layout_nofix --ref C:/PINNS/pinn_ic_layout
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_local as rl  # noqa: E402  (cuBLAS 결정론 환경 변수를 torch 보다 먼저 정한다. 셀 읽기, 로그, 잠금 도구도 여기 것을 쓴다)

LAYOUT, SEED, BUDGET, HASH = "random16_L0", 0, "full_lr1e-4", "1daae0a005"
FIXED = dict(epochs_adam=15000, c_warmup=2000, lbfgs_chunks=20, n_f=10000, lr_end=1e-4)      # 기준 실행의 설정 (S2)
CHECK_STEPS = 2500
PLAN = {"A": {2000: "1.3000", 2500: "0.7956"}, "B": {2000: "1.3000", 2500: "0.9012"}}         # 계획 5장의 기준값


class Enough(Exception):
    """확인 실행을 CHECK_STEPS 걸음에서 멈추는 표시"""


def load(out, lock):
    """노트북 Cell 1 ~ 11 을 실행한다. RUN_EXPERIMENTS = False 라서 Cell 11 은 함수만 만들고 학습하지 않는다."""
    cells = rl.code_cells(rl.NB_DEFAULT)
    subs = [("USE_DRIVE = True", "USE_DRIVE = False"), ('LOCAL_DIR = "pinn_ic_layout"', f"LOCAL_DIR = {out!r}"),
            ("RUN_EXPERIMENTS = True", "RUN_EXPERIMENTS = False")]
    cells[1] = rl.patch_cell1(cells[1], subs)
    print("[Cell 1 에서 바꾼 줄]")
    for old, new in subs:
        print(f"  {old}  ->  {new}")
    ns = {"__name__": "__main__"}
    with lock:                                          # 두 프로세스가 준비 파일(config.json 등)을 함께 쓰지 않게 한다
        for k in range(1, 12):
            exec(compile(cells[k], f"<Cell {k}>", "exec"), ns)
    return ns


def config_hash(ns, warmup):
    """노트북 Cell 4 와 같은 식. S2 의 c_warmup 만 warmup 으로 둔다."""
    b = json.loads(json.dumps(ns["BUDGETS"]))
    b[BUDGET]["c_warmup"] = warmup
    return hashlib.sha1(json.dumps(dict(ns["TRAIN_CONFIG"], BUDGETS=b), sort_keys=True).encode()).hexdigest()[:10]


def check(ns, spec, ref):
    """고정 2,000걸음 설정의 앞 CHECK_STEPS 걸음. 학습률 일정은 15,000걸음짜리 그대로 두고, 기록 함수에서 멈춘다."""
    np = ns["np"]
    with np.load(os.path.join(ref, "histories", f"{spec['experiment_id']}__{HASH}.npz")) as z:
        old = {k: z[k][:CHECK_STEPS] for k in ns["new_hist"]()}
    obs = ns["make_observations"](ns["LAYOUTS"][spec["layout_key"]], spec["noise"], spec["data_seed"])
    hist, record = ns["new_hist"](), ns["record"]

    def record_and_stop(*args):
        record(*args)
        if len(hist["c"]) >= CHECK_STEPS:
            raise Enough

    ns["record"] = record_and_stop
    try:
        model, cpar = ns["init_model"](spec["training_seed"], spec["c_param"])
        ns["train_adam"](model, cpar, obs, spec["initial_velocity_known"], spec["initial_displacement_known"],
                         spec["epochs_adam"], spec["c_warmup"], spec["n_f"], hist, print, lr_end=spec["lr_end"])
    except Enough:
        pass
    finally:
        ns["record"] = record
    diff = {k: float(np.abs(np.asarray(hist[k]) - old[k]).max()) for k in old}
    c = {k: f"{hist['c'][k - 1]:.4f}" for k in PLAN[spec["model"]]}
    same = all(len(hist[k]) == CHECK_STEPS for k in old) and all(v == 0 for v in diff.values())
    print(f"\n[확인] {CHECK_STEPS:,}걸음까지 기록 {len(diff)}가지의 가장 큰 차이: " + ", ".join(f"{k} {v:g}" for k, v in diff.items()))
    print(f"[확인] c: {c} | 계획의 기준값 {PLAN[spec['model']]} | {'모두 같음' if same and c == PLAN[spec['model']] else '**다름**'}")
    return dict(model=spec["model"], experiment_id=spec["experiment_id"], steps=CHECK_STEPS, max_abs_diff=diff,
                c={str(k): v for k, v in c.items()}, plan={str(k): v for k, v in PLAN[spec["model"]].items()},
                same=bool(same and c == PLAN[spec["model"]]), gpu_name=ns["GPU_NAME"], torch_version=ns["torch"].__version__,
                timestamp=rl.now())


def main():
    ap = argparse.ArgumentParser(description="파속을 처음에 고정하지 않는 비교 실행 (노트북 파일은 바꾸지 않음)")
    ap.add_argument("--model", required=True, choices=("A", "B"))
    ap.add_argument("--out", required=True, help="새 결과 폴더 (4단계 결과 폴더가 아니어야 한다)")
    ap.add_argument("--ref", required=True, help="4단계 결과 폴더 (읽기만 한다)")
    ap.add_argument("--check", action="store_true", help="고정 2,000걸음 설정으로 2,500걸음까지만 돌려 4단계 기록과 비교")
    ap.add_argument("--dry", action="store_true", help="학습 없이 바뀌는 설정만 보인다")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    out, ref = os.path.abspath(a.out), os.path.abspath(a.ref)
    if os.path.commonpath([out, ref]) in (out, ref):
        raise SystemExit("--out 은 4단계 결과 폴더와 다른 폴더여야 합니다.")
    csv_path, check_path = os.path.join(out, "results.csv"), os.path.join(out, f"check_{a.model}.json")
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            if any("_cw0" not in line for line in f.read().splitlines()[1:]):
                raise SystemExit(f"{csv_path} 에 다른 실행이 들어 있습니다. 새 폴더를 주세요.")
    log_dir = os.path.join(out, "local_logs")
    os.makedirs(log_dir, exist_ok=True)
    kind = "dry" if a.dry else "check" if a.check else "run"
    log = os.path.join(log_dir, f"nofix_{datetime.datetime.now():%Y%m%d_%H%M%S}_{a.model}_{kind}.log")
    sys.stdout, sys.stderr = rl.Tee(sys.__stdout__, log), rl.Tee(sys.__stderr__, log)
    v = rl.versions()
    print(f"[시작] {rl.now()} | Model {a.model}, {kind} | 로그 {log} | pid {os.getpid()}\n[환경] {json.dumps(v, ensure_ascii=False)}")
    if not v.get("cuda_available") and not a.dry:
        raise SystemExit("CUDA GPU 가 없습니다.")
    try:
        ns = load(out, rl.FileLock(os.path.join(log_dir, ".setup.lock")))
        base = [s for s in ns["SPECS_ALL"] if s["experiment_id"] == f"{LAYOUT}_nz0.01_ds0_s{SEED}_{a.model}_exp_{BUDGET}"]
        assert len(base) == 1 and all(base[0][k] == x for k, x in FIXED.items()), base
        assert ns["CONFIG_HASH"] == HASH == config_hash(ns, FIXED["c_warmup"]), ns["CONFIG_HASH"]
        base = base[0]
        new = dict(base, experiment_id=base["experiment_id"] + "_cw0", c_warmup=0, run_label="nofix", design="nofix",
                   note="c 를 처음부터 함께 학습 (고정 0걸음)")
        new.pop("block", None)
        h0 = config_hash(ns, 0)
        print(f"\n[기준] {base['experiment_id']} | 설정 해시 {HASH}\n[새 실행] {new['experiment_id']} | 설정 해시 {h0}")
        for k in base:
            if new.get(k) != base[k]:
                print(f"  다른 값: {k}: {base[k]!r} -> {new.get(k)!r}")
        if a.dry:
            return 0
        if a.check:
            res = check(ns, base, ref)
            with open(check_path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1, ensure_ascii=False)
            print(f"[끝] {rl.now()} -> {check_path}")
            return 0 if res["same"] else 1
        if not (os.path.exists(check_path) and json.load(open(check_path, encoding="utf-8"))["same"]):
            raise SystemExit("먼저 --check 를 돌려 4단계의 기록과 같은 것을 확인해야 합니다.")
        ns["CONFIG_HASH"] = h0
        rl.lock_results_io(ns, rl.FileLock(os.path.join(log_dir, ".results.lock")))
        if ns["run_key"](dict(new, config_hash=h0)) in ns["completed_keys"]():
            print("이미 끝난 실행입니다. 다시 돌리지 않습니다.")
            return 0
        row = ns["run_one"](new)
        print(f"[끝] {rl.now()} | 상태 {row['convergence_status']}")
        return 0 if row["convergence_status"] == "ok" else 1
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
