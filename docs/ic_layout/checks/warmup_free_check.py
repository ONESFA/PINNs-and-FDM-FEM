# 작은 확인: c 를 처음부터 함께 학습하면(고정 0걸음) 학습 앞부분에서 c 가 어디로 가는가. CPU, 줄인 설정, 조건마다 1회.
#   본 실험이 아니다. 값을 본 실험의 결과와 섞거나 비교하지 않는다. 계획(4단계뒤_파속고정_비교계획.md)을 적기 전에 본 값이다.
#   새 노트북 Cell 1 ~ 7 의 코드를 그대로 쓰고 다음만 줄인다.
#     PDE 점 10,000 -> 1,000, 초기조건 점 2,000 -> 500, Adam 15,000걸음 가운데 앞 2,600걸음만, L-BFGS 없음
#   학습률은 3단계 전체 학습(15,000걸음, 1e-3 -> 1e-5)의 앞부분과 같다. 배치 4 x 4 격자(grid16), 잡음 1%, 학습 seed 0.
#   (4.18)의 c = 그 순간의 파동장에 가장 잘 맞는 c: c^2 = sum(u_tt lap u) / sum((lap u)^2)
# 실행: python3 warmup_free_check.py   (CPU 4개로 약 4분. 네 조건을 프로세스 4개로 함께 돌린다)
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.normpath(os.path.join(HERE, "..", "..", "..", "notebooks", "PINNS_inverse_ic_layout.ipynb"))
STEPS, N_F, N_IC = 2600, 1000, 500
SHOW = (1, 250, 500, 1000, 1500, 2000, 2250, 2600)


def load_notebook(tmp):
    cells = {}
    for c in json.load(open(NB, encoding="utf-8"))["cells"]:
        if c["cell_type"] == "code":
            s = "".join(c["source"])
            m = re.search(r"# Cell (\d+)\.", s)
            if m:
                cells[int(m.group(1))] = s
    c1 = cells[1]
    for a, b in (("USE_DRIVE = True", "USE_DRIVE = False"),
                 ('LOCAL_DIR = "pinn_ic_layout"', f"LOCAL_DIR = {os.path.join(tmp, 'out')!r}")):
        assert c1.count(a) == 1, a
        c1 = c1.replace(a, b)
    c1, n = re.subn(r"(?m)^STAGE = \d\b", "STAGE = 3", c1)
    assert n == 1
    import matplotlib
    matplotlib.use("Agg")
    ns = {"__name__": "notebook"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(c1, "<Cell 1>", "exec"), ns)
        for k in range(2, 8):
            exec(compile(cells[k], f"<Cell {k}>", "exec"), ns)
    return ns


def worker(model_name, warm):
    import torch
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        ns = load_notebook(tmp)
    ns["N_IC"] = N_IC
    obs = ns["make_observations"](ns["LAYOUTS"]["grid16"], 0.01, 0)
    model, cpar = ns["init_model"](0, "exp")
    opt = torch.optim.Adam([{"params": model.parameters(), "lr": ns["LR_START"]}, {"params": [cpar.theta], "lr": ns["LR_C"]}])
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(1e-5 / ns["LR_START"]) ** (1.0 / 15000))
    ns["make_collocation"](N_F)                                   # 노트북과 같은 난수 순서 (학습 전에 한 번 뽑는다)
    cs, rows = [], {}
    for ep in range(STEPS):
        pts = ns["make_collocation"](N_F)
        cpar.theta.requires_grad_(ep >= warm)
        opt.zero_grad()
        L, parts = ns["inverse_loss"](model, cpar, pts, obs, model_name == "A", False)
        L.backward()
        opt.step()
        sch.step()
        cs.append(cpar.value())
        if ep + 1 in SHOW:
            utt = ns["pde_residual"](model, *pts[:3], 0.0).detach()
            lap = utt - ns["pde_residual"](model, *pts[:3], 1.0).detach()
            rows[ep + 1] = (cs[-1], ((utt * lap).sum() / (lap ** 2).sum()).item() ** 0.5, parts["data"].item())
    lo = min(cs)
    print(json.dumps(dict(model=model_name, warm=warm, rows=rows, c_min=lo, step_min=cs.index(lo) + 1, c_last=cs[-1])))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(sys.argv[1], int(sys.argv[2]))
        raise SystemExit
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    jobs = [(m, w) for w in (0, 2000) for m in "AB"]
    procs = [subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), m, str(w)], stdout=subprocess.PIPE, text=True, env=env) for m, w in jobs]
    res = [json.loads(p.communicate()[0].strip().split("\n")[-1]) for p in procs]
    print("c 를 처음부터 학습한 것과 처음 2,000걸음 동안 고정한 것 (CPU, 줄인 설정, 조건마다 1회, 앞 2,600걸음)")
    for r in res:
        print(f"\nModel {r['model']}, 고정 {r['warm']:,}걸음: c 의 최솟값 {r['c_min']:.4f} ({r['step_min']:,}걸음), 2,600걸음의 c {r['c_last']:.4f}")
        print("    걸음      c   (4.18)의 c   센서 손실")
        for k, (c, q, d) in r["rows"].items():
            print(f"  {int(k):6,d}  {c:.4f}   {q:.3f}       {d:.2e}")
    print(f"\n참값 0.8, 시작값 1.3, 잡음 분산 1e-4. {time.time() - t0:.0f}초")
