"""4단계 노트북을 Colab 없이 로컬 컴퓨터(GPU)에서 돌린다. 노트북 파일은 바꾸지 않는다.

notebooks/PINNS_inverse_ic_layout.ipynb 의 코드 셀 1 ~ 14 를 차례로 실행한다. Cell 1 에서는 아래 줄만 바꾸고,
바꾼 줄은 화면과 로그에 모두 적는다.
  USE_DRIVE = True              -> False    (Google Drive 대신 --out 폴더에 저장)
  LOCAL_DIR = "pinn_ic_layout"  -> --out 폴더
  STAGE4_RUN_UNTIL = ...        -> --until 을 주었을 때만
  ALLOW_ENV_CHANGE = False      -> True     (--allow-env-change 를 주었을 때만. 기준 실행 비교를 본 뒤 사용자가 정한다)
  RUN_EXPERIMENTS = True        -> False    (--analysis-only 일 때만. 학습 없이 Cell 13 분석과 Cell 14 저장만)
학습 설정(설정 해시에 들어가는 값)은 바꾸지 않는다. 그래서 설정 해시가 Colab 과 같고, --out 폴더의 results.csv 에
이미 있는 실행은 건너뛴다. 실행마다 GPU 이름과 torch 버전이 결과 CSV 에 기록된다.

사용 예 (저장소 맨 위 폴더에서)
  python docs/ic_layout/local/run_local.py --check                      # 환경만 확인 (학습 없음, 몇 초)
  python docs/ic_layout/local/run_local.py --smoke --out smoke_test     # 아주 짧은 설정으로 끝까지 시험 (실제 결과 아님)
  python docs/ic_layout/local/run_local.py --out D:/pinn_ic_layout      # Drive 에서 받은 폴더로 이어서 실행

프로세스 여러 개로 나눠 돌리기 (--worker K/N, 창마다 하나씩. 예: 창 두 개에서 1/2 와 2/2)
  python docs/ic_layout/local/run_local.py --out D:/pinn_ic_layout --until ind_s0 --worker 1/2
  python docs/ic_layout/local/run_local.py --out D:/pinn_ic_layout --until ind_s0 --worker 2/2
  python docs/ic_layout/local/run_local.py --out D:/pinn_ic_layout --until ind_s0 --analysis-only   # 모두 끝난 뒤 한 번
  - 실행 목록(노트북 Cell 4 의 SPECS)을 N 몫으로 나눠 K 번째 몫만 돈다. 몫은 목록과 그 순서만 보고 정한다.
    그래서 끝난 실행이 있어도, 프로세스를 다른 때에 시작하거나 다시 시작해도 몫이 같고, 몫끼리 겹치거나 빠지는 실행이 없다.
  - 묶음마다 목록 순서대로 보면서, 그 묶음에서 지금까지 맡은 예상 시간(SPLIT_MIN)이 가장 적은 몫에 하나씩 준다.
  - 모두 같은 results.csv 에 쓴다. 준비(Cell 1 ~ 10)와 results.csv 읽기·쓰기는 한 번에 한 프로세스만 한다 (잠금 파일).
  - Cell 12 ~ 14 (분석과 저장)는 건너뛴다. 학습 설정과 계산은 프로세스 하나로 돌릴 때와 같다 (노트북 셀을 바꾸지 않는다).
  - 기준 실행(Cell 11)이 필요한 환경이면, 그 결과가 이미 있어야 시작한다 (여러 프로세스가 함께 돌리지 않도록).
  --only ID,ID,... 는 시험용이다: 이 experiment_id 들만 돌고 Cell 12 ~ 14 는 건너뛴다.

5단계 (배치 유형 실험, 2026-12-28 에 더함. --stage5 개수,개수,...)
  python docs/ic_layout/local/run_local.py --out D:/pinn_ic_layout --stage5 8,12,24 --seeds 0 --worker 1/2
  - Cell 1 에서 STAGE = 4 -> 5, STAGE5_COUNTS = None -> [8, 12, 24] 를 더 바꾼다. 학습 설정과 설정 해시(1daae0a005)는 4단계와 같다.
  - --seeds 는 이번에 돌 학습 seed 다 (묶음 하나 = 학습 seed 하나). 5단계의 학습은 노트북 Cell 12 에 있어서 Cell 12 까지 돌린다.
  - 무작위 배치(random)는 4단계의 실행을 함께 쓴다. 그 실행이 results.csv 에 모두 있고 GPU 와 torch 가 지금과 같아야 시작한다.
자세한 순서: docs/ic_layout/로컬실행.md
"""
import argparse
import csv
import datetime
import json
import os
import platform
import re
import sys
import time
import traceback

os.environ.setdefault("MPLBACKEND", "Agg")          # 창 없이 그림을 파일로만 저장
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # Cell 1 과 같은 cuBLAS 결정론 설정. torch 를 처음 부르기 전에 정해야 한다

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
NB_DEFAULT = os.path.join(REPO, "notebooks", "PINNS_inverse_ic_layout.ipynb")
COLAB_ENV = dict(python="3.13.18", torch="2.14.1+cu130", numpy="2.4.6", gpu="Tesla T4")   # 4단계 첫 묶음 (2026-12-19)

# --smoke 전용: 아주 짧은 학습과 작은 신경망 (docs/ic_layout/checks/stage4_check.py 의 TINY4, SMALL_NET 과 같은 값)
SMOKE = dict(BUDGETS={"short": dict(epochs_adam=30, c_warmup=10, lbfgs_chunks=2, n_f=200),
                      "full": dict(epochs_adam=40, c_warmup=10, lbfgs_chunks=2, n_f=300),
                      "full_lr1e-4": dict(epochs_adam=40, c_warmup=10, lbfgs_chunks=2, n_f=200, lr_end=1e-4),
                      "long30k": dict(epochs_adam=80, c_warmup=10, lbfgs_chunks=2, n_f=200)},
             WIDTH=8, DEPTH=2, N_FOURIER=4, N_IC=32, N_EVAL_F=500, N_EVAL_IC=100, PRINT_EVERY=10 ** 9,
             LBFGS_ITERS_PER_CHUNK=3)
SMOKE_MARK = ".smoke_folder"   # --smoke 가 만든 폴더 표시. --smoke --worker 는 이 표시가 있는 폴더에서만 results.csv 를 함께 쓴다

# --worker 의 몫 나누기에만 쓰는 실행 한 번의 예상 시간 [분]. 학습과 결과에는 영향이 없다.
# 이 컴퓨터(RTX 2080, 프로세스 1개)의 4단계 측정 평균: S2 는 첫 묶음 A/B 6회씩, long30k 는 첫 묶음과 conv_s0 A/B 24회씩.
# 여기에 없는 학습 길이는 노트북의 EST_MIN (T4) 을 쓴다
STAGE4_HASH = "1daae0a005"   # 4단계의 설정 해시. 5단계도 같아야 무작위 배치의 실행을 함께 쓸 수 있다
SPLIT_MIN = {("full_lr1e-4", "A"): 9.64, ("full_lr1e-4", "B"): 8.40, ("long30k", "A"): 18.52, ("long30k", "B"): 16.16}


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


class FileLock:
    """여러 프로세스 사이의 잠금 (한 번에 한 프로세스만). 잠근 프로세스가 죽으면 운영체제가 풀어 준다."""
    def __init__(self, path):
        self.path, self.fd = path, None

    def acquire(self):
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                time.sleep(0.5)
        self.fd = fd

    def release(self):
        if self.fd is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(self.fd, 0, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def split_specs(specs, k, n, est):
    """실행 목록을 n 몫으로 나눠 k 번째 몫(1부터)을 목록 순서대로 돌려준다. 끝났는지는 보지 않는다 (몫이 늘 같도록).
    묶음마다 목록 순서대로 보면서, 그 묶음에서 지금까지 맡은 예상 시간 est(s) 의 합이 가장 적은 몫에 준다 (같으면 앞 번호)."""
    loads, share = {}, []
    for s in specs:
        load = loads.setdefault(s.get("block", ""), [0.0] * n)
        w = min(range(n), key=lambda i: (load[i], i))
        load[w] += est(s)
        if w == k - 1:
            share.append(s)
    return share


def lock_results_io(ns, lock):
    """Cell 9 의 results.csv 읽기·쓰기 함수를 잠금으로 감싼다. Cell 11 의 실행기는 부를 때마다 이 이름을 찾으므로 감싼 것을 쓴다.
    함수 안의 계산과 쓰는 글자는 그대로다."""
    for name in ("append_row", "read_results"):
        def locked(*args, _f=ns[name], **kw):
            with lock:
                return _f(*args, **kw)
        locked.__name__ = name
        ns[name] = locked


def check_ref_ready(ns):
    """프로세스를 나눌 때, 기준 실행(Cell 11 의 reference_check)이 필요한 환경이면 그 결과 파일이 이미 있어야 한다.
    파일 이름과 조건은 Cell 11 의 environment_check(), reference_check() 와 같게 만든다."""
    if ns["STAGE"] != 4 or not ns["RUN_EXPERIMENTS"]:
        return
    gpu, tv = ns["GPU_NAME"], ns["torch"].__version__
    same_env = gpu == ns["STAGE3_ENV"]["gpu_name"] and tv == ns["STAGE3_ENV"]["torch_version"]
    if ns["REF_CHECK"] is False or (ns["REF_CHECK"] == "auto" and same_env):
        return
    tag = "".join(ch if ch.isalnum() or ch in ".+-" else "_" for ch in f"{gpu}_{tv}")
    path = os.path.join(ns["OUT_DIR"], "ref_check", f"ref_check_{tag}.json")
    if not os.path.exists(path):
        raise SystemExit(f"이 환경의 기준 실행 결과가 없습니다 ({path}).\n"
                         "여러 프로세스가 기준 실행을 함께 돌리지 않도록, 먼저 --worker 없이 한 번 돌려 기준 실행을 끝내세요.")
    print(f"[기준 실행] 결과 파일 있음: {path}")


def check_stage5_ready(ns):
    """5단계는 무작위 배치의 실행을 4단계와 함께 쓴다. 그 실행이 모두 끝나 있고, GPU 와 torch 가 지금과 같은지 본다."""
    want = {s["experiment_id"] for s in ns["SPECS_ALL"] if s["layout_key"].startswith("random")}
    with open(ns["RESULTS_CSV"], newline="") as f:         # 노트북과 같은 방식으로 읽는다 (이 컴퓨터의 기본 문자표)
        have = {r["experiment_id"]: (r["gpu_name"], r["torch_version"]) for r in csv.DictReader(f)
                if r["config_hash"] == ns["CONFIG_HASH"] and r["experiment_id"] in want and r["convergence_status"] != "error"}
    here = (ns["GPU_NAME"], ns["torch"].__version__)
    other = sorted({e for e in have.values() if e != here})
    print(f"[5단계] 4단계와 함께 쓰는 무작위 배치의 실행 {len(have)}/{len(want)}개가 results.csv 에 있음, 환경 {here}" + (f", 다른 환경 {other}" if other else ""))
    if len(have) < len(want) or other:
        raise SystemExit("무작위 배치의 실행이 모자라거나 다른 환경에서 돌린 것입니다. 유형끼리 견줄 수 없으므로 시작하지 않습니다.")


def pick_specs(ns, worker, only, tag, seeds=None):
    """--only, --seeds, --worker 에 따라 이번 프로세스가 돌 실행 목록을 고른다 (Cell 11 이 돌기 직전의 SPECS 에서)."""
    specs = ns["SPECS"]
    if seeds is not None:
        specs = [s for s in specs if s["training_seed"] in seeds]
        print(f"{tag}[묶음] 학습 seed {seeds}: 실행 목록 {len(ns['SPECS'])}개 중 {len(specs)}개")
    if only:
        ids = {s["experiment_id"] for s in specs}
        missing = [x for x in only if x not in ids]
        if missing:
            raise SystemExit(f"--only 의 experiment_id 가 이번 실행 목록(--until 까지)에 없습니다: {missing}")
        specs = [s for s in specs if s["experiment_id"] in set(only)]
        print(f"[시험] --only: 실행 목록을 {len(specs)}개로 줄였습니다 (시험용)")
    if worker:
        k, n = worker
        est_min = ns["EST_MIN"]
        est = lambda s: SPLIT_MIN.get((s["budget"], s["model"]), est_min[s["budget"]])
        share = split_specs(specs, k, n, est)
        done, h = ns["completed_keys"](), ns["CONFIG_HASH"]
        todo = [s for s in share if ns["run_key"](dict(s, config_hash=h)) not in done]
        print(f"{tag}실행 목록 {len(specs)}개 중 이 프로세스의 몫 {len(share)}개, 그중 남은 것 {len(todo)}개 "
              f"(이 컴퓨터에서 프로세스 1개로 돌릴 때 예상 약 {sum(map(est, todo)) / 60:.1f}시간)")
        for s in todo:
            print(f"  {s.get('block', ''):<10} {s['run_label']:<15} {s['experiment_id']}")
        specs = share
    return specs


class Tee:
    """화면과 로그 파일에 함께 쓴다."""
    def __init__(self, stream, path):
        self.stream = stream
        self.file = open(path, "a", encoding="utf-8", buffering=1)

    def write(self, s):
        try:
            self.stream.write(s)
        except UnicodeEncodeError:
            self.stream.write(s.encode(self.stream.encoding or "utf-8", "replace").decode(self.stream.encoding or "utf-8"))
        self.file.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def versions():
    out = dict(python=platform.python_version(), platform=platform.platform())
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda_available"] = bool(torch.cuda.is_available())
        out["torch_cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            out["gpu_memory_GB"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except ImportError:
        out["torch"] = "설치 안 됨"
    for mod in ("numpy", "pandas", "scipy", "matplotlib"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = "설치 안 됨"
    return out


def gpu_selftest():
    """2계 자동미분이 GPU 에서 되는지 작게 확인한다 (PDE 잔차에 필요)."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.linspace(0, 1, 64, device=dev).reshape(-1, 1).requires_grad_(True)
    net = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)).to(dev)
    u = net(x)
    ux = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    uxx = torch.autograd.grad(ux, x, torch.ones_like(ux), create_graph=True)[0]
    (uxx ** 2).mean().backward()
    return f"{dev.type}: 2계 자동미분과 역전파 정상"


def code_cells(nb_path):
    nb = json.load(open(nb_path, encoding="utf-8"))
    cells = {}
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            m = re.search(r"# Cell (\d+)\.", src)
            if m:
                cells[int(m.group(1))] = src
    if sorted(cells) != list(range(1, 15)):
        raise SystemExit(f"노트북의 코드 셀 번호가 1 ~ 14 가 아닙니다: {sorted(cells)}")
    return cells


def patch_cell1(src, subs):
    """정확히 한 번 나오는 줄만 바꾼다. 못 찾으면 멈춘다 (노트북이 바뀌었을 수 있음)."""
    for old, new in subs:
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"Cell 1 에서 '{old}' 를 {n}번 찾았습니다 (1번이어야 함). 노트북이 바뀌었는지 확인하세요.")
        src = src.replace(old, new)
    return src


def main():
    ap = argparse.ArgumentParser(description="4단계 노트북을 로컬에서 실행 (노트북 파일은 바꾸지 않음)")
    ap.add_argument("--out", help="결과 폴더. Colab 의 MyDrive/pinn_ic_layout 을 내려받은 폴더를 주면 이어서 실행한다")
    ap.add_argument("--until", help="STAGE4_RUN_UNTIL 을 이 값으로 (주지 않으면 노트북에 적힌 값 그대로)")
    ap.add_argument("--allow-env-change", action="store_true",
                    help="GPU/torch 가 Colab 과 달라 기준 실행이 2단계 값과 달라도 계속한다 (사용자가 정한 뒤에만)")
    ap.add_argument("--analysis-only", action="store_true", help="학습 없이 저장된 results.csv 로 분석과 저장만")
    ap.add_argument("--check", action="store_true", help="환경만 확인하고 끝낸다")
    ap.add_argument("--smoke", action="store_true", help="아주 짧은 설정으로 시험 실행 (결과는 실제 실험이 아님)")
    ap.add_argument("--fresh", action="store_true", help="--out 에 results.csv 가 없어도 처음부터 시작한다")
    ap.add_argument("--allow-cpu", action="store_true", help="GPU 없이 CPU 로 돌린다 (실제 실행은 매우 느림)")
    ap.add_argument("--worker", metavar="K/N",
                    help="프로세스 나누기: 실행 목록을 N 몫으로 나눠 K 번째 몫만 돈다 (예: 창 두 개에서 1/2 와 2/2). "
                         "Cell 12 ~ 14 는 건너뛴다. 모두 끝나면 같은 --out, --until 에 --analysis-only 로 한 번 분석한다")
    ap.add_argument("--only", metavar="ID,ID,...", help="시험용: 이 experiment_id 들만 돈다 (Cell 12 ~ 14 는 건너뛴다)")
    ap.add_argument("--stage5", metavar="N,N,...", help="5단계(배치 유형 실험)를 이 센서 개수들로 돌린다 (예: 8,12,24)")
    ap.add_argument("--seeds", metavar="S,S,...", help="5단계에서 이 학습 seed 들만 돈다 (묶음 하나 = 학습 seed 하나)")
    ap.add_argument("--notebook", default=NB_DEFAULT, help="노트북 경로")
    a = ap.parse_args()

    worker = None
    if a.worker:
        m = re.fullmatch(r"(\d+)/(\d+)", a.worker)
        if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
            raise SystemExit("--worker 는 K/N 꼴로 주세요 (1 <= K <= N). 예: --worker 1/2")
        worker = (int(m.group(1)), int(m.group(2)))
        if a.analysis_only or a.check:
            raise SystemExit("--worker 는 학습할 때만 씁니다 (분석은 모든 프로세스가 끝난 뒤 --analysis-only 로 한 번).")
    only = [x.strip() for x in a.only.split(",") if x.strip()] if a.only else None
    if a.only is not None and not only:
        raise SystemExit("--only 에 experiment_id 를 하나 이상 주세요.")
    counts5 = seeds = None
    try:
        counts5 = [int(x) for x in a.stage5.split(",")] if a.stage5 else None
        seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    except ValueError:
        raise SystemExit("--stage5 와 --seeds 는 쉼표로 나눈 정수로 주세요 (예: --stage5 8,12,24 --seeds 0).")
    if seeds is not None and not counts5:
        raise SystemExit("--seeds 는 --stage5 와 함께만 씁니다.")
    if counts5 and a.until:
        raise SystemExit("--until 은 4단계의 묶음입니다. --stage5 와 함께 쓰지 않습니다.")
    tag = f"[프로세스 {worker[0]}/{worker[1]}] " if worker else ""

    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass

    v = versions()
    print("[환경] " + ", ".join(f"{k} {v[k]}" for k in v))
    diffs = [f"{k}: 로컬 {v.get(k if k != 'gpu' else 'gpu')} / Colab {COLAB_ENV[k]}"
             for k in COLAB_ENV if str(v.get(k)) != COLAB_ENV[k]]
    print("[Colab 과 다른 점] " + ("없음" if not diffs else "; ".join(diffs)))
    if v.get("torch") == "설치 안 됨":
        raise SystemExit("torch 가 없습니다. docs/ic_layout/로컬실행.md 2장대로 설치하세요.")
    if a.check:
        print("[자가 시험] " + gpu_selftest())
        if not v.get("cuda_available"):
            print("[주의] CUDA GPU 를 찾지 못했습니다. 실제 실행은 GPU 에서 하세요 (CPU 는 실행 한 번에 수십 분 이상).")
        return 0

    if not a.out:
        raise SystemExit("--out 결과 폴더를 주세요.")
    out = os.path.abspath(a.out)
    if a.smoke:
        mark = os.path.join(out, SMOKE_MARK)
        if os.path.exists(os.path.join(out, "results.csv")) and not (worker and os.path.exists(mark)):
            raise SystemExit(f"--smoke 는 빈 폴더에서만 돕니다 ({out} 에 results.csv 가 있음). 실제 결과 폴더를 쓰지 마세요.")
        os.makedirs(out, exist_ok=True)
        open(mark, "a").close()
    elif not a.analysis_only and not v.get("cuda_available") and not a.allow_cpu:
        raise SystemExit("CUDA GPU 가 없습니다. 실제 실행은 GPU 에서 하세요. 그래도 CPU 로 돌리려면 --allow-cpu.")
    elif not os.path.exists(os.path.join(out, "results.csv")) and not (a.fresh or a.analysis_only):
        raise SystemExit(f"{out} 에 results.csv 가 없습니다. Colab 의 MyDrive/pinn_ic_layout 폴더를 내려받아 그 폴더를 주세요.\n"
                         "처음부터 다시 돌리려면 --fresh (이미 Colab 에서 끝난 실행도 다시 돕니다).")
    os.makedirs(out, exist_ok=True)

    log_dir = os.path.join(out, "local_logs")
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"run_{stamp}{'_smoke' if a.smoke else ''}"
                                     f"{f'_w{worker[0]}of{worker[1]}' if worker else ''}.log")
    sys.stdout = Tee(sys.__stdout__, log_path)
    sys.stderr = Tee(sys.__stderr__, log_path)
    print(f"[시작] {tag}{now()} | 로그 {log_path} | pid {os.getpid()}")
    print(f"[환경] {json.dumps(v, ensure_ascii=False)}")

    cells = code_cells(a.notebook)
    subs = [("USE_DRIVE = True", "USE_DRIVE = False"), ('LOCAL_DIR = "pinn_ic_layout"', f"LOCAL_DIR = {out!r}")]
    if a.until:
        cur = re.search(r'^STAGE4_RUN_UNTIL = "[^"]*"', cells[1], re.M).group(0)
        subs.append((cur, f'STAGE4_RUN_UNTIL = "{a.until}"'))
    if counts5:                                            # 줄 맨 앞의 것만 바꾼다. 줄 뒤의 설명(주석)은 그대로다
        cur = re.search(r"^STAGE = \d +#", cells[1], re.M).group(0)
        subs.append((cur, cur.replace(cur[:9], "STAGE = 5")))
        subs.append(("STAGE5_COUNTS = None", f"STAGE5_COUNTS = {counts5}"))
    if a.smoke:
        if not counts5:
            cur = re.search(r'^STAGE4_RUN_UNTIL = "[^"]*"', cells[1], re.M).group(0)
            subs.append((cur, 'STAGE4_RUN_UNTIL = "first"'))
        subs.append(('REF_CHECK = "auto"', "REF_CHECK = False"))
    if a.allow_env_change:
        subs.append(("ALLOW_ENV_CHANGE = False", "ALLOW_ENV_CHANGE = True"))
    if a.analysis_only:
        subs.append(("RUN_EXPERIMENTS = True", "RUN_EXPERIMENTS = False"))
    c1 = patch_cell1(cells[1], subs)
    print("[Cell 1 에서 바꾼 줄]")
    for old, new in subs:
        print(f"  {old}  ->  {new}")
    if a.smoke:
        print("[시험 실행] 학습 길이와 신경망을 아주 작게 바꿉니다. 설정 해시가 달라지며, 이 결과는 실제 실험이 아닙니다.")

    if worker:
        print(f"{tag}실행 목록을 {worker[1]}몫으로 나눠 {worker[0]}번째 몫만 돕니다. Cell {13 if counts5 else 12} ~ 14 (분석과 저장)는 건너뜁니다.")
    ns = {"__name__": "__main__"}
    setup_lock = FileLock(os.path.join(log_dir, ".setup.lock")) if worker else None
    results_lock = FileLock(os.path.join(log_dir, ".results.lock")) if worker else None

    def run_cell(k):
        print(f"\n===== Cell {k} =====")
        exec(compile(cells[k], f"<Cell {k}>", "exec"), ns)

    try:
        if worker:
            print(f"{tag}준비(Cell 1 ~ 10)는 한 번에 한 프로세스씩 합니다. 차례를 기다립니다 ...", flush=True)
            setup_lock.acquire()
            print(f"{tag}준비 시작 {now()}")
        exec(compile(c1, "<Cell 1>", "exec"), ns)
        if a.smoke:
            ns.update(json.loads(json.dumps(SMOKE)))
        for k in range(2, 11):
            if k == 9 and worker:                      # Cell 9 는 results.csv 의 열을 맞춘다 (읽기, 필요하면 다시 쓰기)
                with results_lock:
                    run_cell(9)
                lock_results_io(ns, results_lock)
            else:
                run_cell(k)
        if counts5 and not a.smoke:
            if not a.analysis_only and ns["CONFIG_HASH"] != STAGE4_HASH:
                raise SystemExit(f"설정 해시가 4단계({STAGE4_HASH})와 다릅니다: {ns['CONFIG_HASH']}")
            check_stage5_ready(ns)
        if worker:
            check_ref_ready(ns)
            setup_lock.release()
            print(f"{tag}준비 끝 {now()}")
        full_specs = ns["SPECS"]
        if worker or only or seeds is not None:
            ns["SPECS"] = pick_specs(ns, worker, only, tag, seeds)
        run_cell(11)
        if counts5:                                        # 5단계의 학습은 Cell 12 에 있다 (Cell 11 은 함수만 만든다)
            run_cell(12)
        ns["SPECS"] = full_specs
        if worker or only:
            print(f"\n{tag}Cell {13 if counts5 else 12} ~ 14 (분석과 저장)는 건너뜁니다. 모든 프로세스가 끝난 뒤 같은 --out, "
                  f"{'--stage5' if counts5 else '--until'} 에 --analysis-only 를 붙여 한 번 돌리세요.")
        else:
            for k in range(13 if counts5 else 12, 15):
                run_cell(k)
    except KeyboardInterrupt:
        print(f"\n[중단] {tag}Ctrl+C. 끝난 실행은 results.csv 에 있습니다. 같은 명령으로 다시 시작하면 이어서 돕니다.")
        return 130
    except Exception as e:
        traceback.print_exc()
        if "ALLOW_ENV_CHANGE" in str(e):
            print("\n[멈춤] 이 컴퓨터의 기준 실행 결과가 2단계 Colab 값과 다릅니다 (GPU 나 torch 가 다르면 예상되는 일).\n"
                  "       위의 비교 표를 그대로 보내 주세요. 계속할지 정한 뒤에 --allow-env-change 를 붙여 다시 실행합니다.")
        return 1
    finally:
        if setup_lock:
            setup_lock.release()
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
    if worker or only:
        print(f"\n[끝] {tag}{now()}. 로그 {log_path}")
    else:
        print(f"\n[끝] {now()}. 보낼 파일: {out}/pinn_ic_layout_stage{ns.get('STAGE')}.zip 와 로그 {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
