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
자세한 순서: docs/ic_layout/로컬실행.md
"""
import argparse
import datetime
import json
import os
import platform
import re
import sys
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
    ap.add_argument("--notebook", default=NB_DEFAULT, help="노트북 경로")
    a = ap.parse_args()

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
        if os.path.exists(os.path.join(out, "results.csv")):
            raise SystemExit(f"--smoke 는 빈 폴더에서만 돕니다 ({out} 에 results.csv 가 있음). 실제 결과 폴더를 쓰지 마세요.")
    elif not a.analysis_only and not v.get("cuda_available") and not a.allow_cpu:
        raise SystemExit("CUDA GPU 가 없습니다. 실제 실행은 GPU 에서 하세요. 그래도 CPU 로 돌리려면 --allow-cpu.")
    elif not os.path.exists(os.path.join(out, "results.csv")) and not (a.fresh or a.analysis_only):
        raise SystemExit(f"{out} 에 results.csv 가 없습니다. Colab 의 MyDrive/pinn_ic_layout 폴더를 내려받아 그 폴더를 주세요.\n"
                         "처음부터 다시 돌리려면 --fresh (이미 Colab 에서 끝난 실행도 다시 돕니다).")
    os.makedirs(out, exist_ok=True)

    log_dir = os.path.join(out, "local_logs")
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"run_{stamp}{'_smoke' if a.smoke else ''}.log")
    sys.stdout = Tee(sys.__stdout__, log_path)
    sys.stderr = Tee(sys.__stderr__, log_path)
    print(f"[시작] {datetime.datetime.now().isoformat(timespec='seconds')} | 로그 {log_path}")
    print(f"[환경] {json.dumps(v, ensure_ascii=False)}")

    cells = code_cells(a.notebook)
    subs = [("USE_DRIVE = True", "USE_DRIVE = False"), ('LOCAL_DIR = "pinn_ic_layout"', f"LOCAL_DIR = {out!r}")]
    if a.until:
        cur = re.search(r'^STAGE4_RUN_UNTIL = "[^"]*"', cells[1], re.M).group(0)
        subs.append((cur, f'STAGE4_RUN_UNTIL = "{a.until}"'))
    if a.smoke:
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

    ns = {"__name__": "__main__"}
    try:
        exec(compile(c1, "<Cell 1>", "exec"), ns)
        if a.smoke:
            ns.update(json.loads(json.dumps(SMOKE)))
        for k in range(2, 15):
            print(f"\n===== Cell {k} =====")
            exec(compile(cells[k], f"<Cell {k}>", "exec"), ns)
    except KeyboardInterrupt:
        print("\n[중단] Ctrl+C. 끝난 실행은 results.csv 에 있습니다. 같은 명령으로 다시 시작하면 이어서 돕니다.")
        return 130
    except Exception as e:
        traceback.print_exc()
        if "ALLOW_ENV_CHANGE" in str(e):
            print("\n[멈춤] 이 컴퓨터의 기준 실행 결과가 2단계 Colab 값과 다릅니다 (GPU 나 torch 가 다르면 예상되는 일).\n"
                  "       위의 비교 표를 그대로 보내 주세요. 계속할지 정한 뒤에 --allow-env-change 를 붙여 다시 실행합니다.")
        return 1
    finally:
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
    print(f"\n[끝] {datetime.datetime.now().isoformat(timespec='seconds')}. 보낼 파일: {out}/pinn_ic_layout_stage{ns.get('STAGE')}.zip "
          f"와 로그 {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
