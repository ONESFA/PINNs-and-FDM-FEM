# 2단계 점검 T1: 새 노트북(PINNS_inverse_ic_layout.ipynb)의 학습 코드가 기존 노트북(PINNS_inverse_pond.ipynb)과
# 같은 계산을 하는지 CPU 에서 비트 단위로 확인한다.
#
#   1) 기존 경우 B  <->  새 Model B           (센서 16개 4x4 격자, 잡음 0, seed 0, 지수 매개변수화)
#   2) 기존 경우 A  <->  새 A_u0 (u0, v0 앎)   (같은 조건)
#      손실 기록(total, pde, data), c 기록, 관측 텐서, 학습 뒤 가중치가 모두 같은지 본다.
#   3) 새 Model A 와 Model B (같은 seed) 가 같은 초기 가중치와 같은 콜로케이션 점을 쓰는지 본다.
#
# 학습 길이는 줄였다 (아래 SETTINGS). 기존 코드와 새 코드는 서로 다른 프로세스에서 돌린다
# (새 코드의 결정론 설정이 기존 코드 실행에 영향을 주지 않도록).
# 실행: python stage2_equivalence.py   (저장소의 두 노트북을 읽는다. CPU 로 수 분)
import copy
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
NB_OLD = os.path.join(ROOT, "notebooks", "PINNS_inverse_pond.ipynb")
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


NB_NEW = notebook_at(NB_COMMIT)   # 지금 저장소의 노트북(4단계)이 아니라 위 커밋의 노트북
SETTINGS = dict(epochs_adam=300, c_warmup=100, lbfgs_chunks=2, lbfgs_iters=5, n_f=500)
NOOP = lambda *a, **k: None


def code_cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def obs_tensors(obs):
    return {k: obs[k].detach().cpu().clone() for k in ("x_d", "y_d", "t_d", "u_d")}


def part_old(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import torch
    cells = code_cells(NB_OLD)                     # 기존 코드 셀: [0] 설정, [1] 정답·관측, [2] PINN, [3] 손실, [4] 학습
    tail = 'res_A = train_inverse(use_ic=True, label="A")\nres_B = train_inverse(use_ic=False, label="B")'
    assert cells[4].rstrip().endswith(tail), "기존 노트북 셀 10 의 끝이 예상과 다르다"
    ns = {"__name__": "old_notebook"}
    exec(cells[0], ns)
    ns["LBFGS_ITERS_PER_CHUNK"] = SETTINGS["lbfgs_iters"]
    for src in (cells[1], cells[2], cells[3], cells[4].rstrip()[:-len(tail)]):
        exec(src, ns)
    for case, use_ic in (("B", False), ("A_u0", True)):
        obs = ns["make_observations"](4, 0.0, 0)  # 한 변 4개 = 16개, 잡음 0, seed 0 (기존 7번 실험과 같음)
        r = ns["train_inverse"](use_ic, case, obs=obs, epochs_adam=SETTINGS["epochs_adam"],
                                c_warmup=SETTINGS["c_warmup"], lbfgs_chunks=SETTINGS["lbfgs_chunks"],
                                n_f=SETTINGS["n_f"], verbose=False)
        torch.save({"hist": {k: torch.tensor(r["hist"][k], dtype=torch.float64) for k in ("total", "pde", "data", "c")},
                    "state": {k: v.detach().cpu().clone() for k, v in r["model"].state_dict().items()},
                    "obs": obs_tensors(obs), "c": r["c"], "torch": str(torch.__version__),
                    "threads": torch.get_num_threads()}, os.path.join(out_dir, f"old_{case}.pt"))
        print(f"[old] {case}: c = {r['c']:.6f}, 기록 {len(r['hist']['total'])}개")


def load_new_namespace(out_dir):
    cells = {}
    for c in code_cells(NB_NEW):
        m = re.search(r"# Cell (\d+)\.", c)
        if m:
            cells[int(m.group(1))] = c
    c1 = cells[1]
    for old, new in (("USE_DRIVE = True", "USE_DRIVE = False"),
                     ('LOCAL_DIR = "pinn_ic_layout"', f"LOCAL_DIR = {os.path.join(out_dir, 'nb_out')!r}")):
        assert c1.count(old) == 1, old
        c1 = c1.replace(old, new)
    ns = {"__name__": "new_notebook"}
    exec(c1, ns)
    ns["LBFGS_ITERS_PER_CHUNK"] = SETTINGS["lbfgs_iters"]
    ns["PRINT_EVERY"] = 10 ** 9
    for k in range(2, 11):                         # 정의 셀만 (Cell 11 부터는 실행)
        exec(cells[k], ns)
    return ns


def part_new(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    ns = load_new_namespace(out_dir)              # 노트북처럼 torch 를 처음 불러오는 것은 Cell 1
    import torch
    lay = ns["LAYOUTS"]["grid16"]
    for case, u0k, v0k in (("B", False, False), ("A_u0", True, True)):
        obs = ns["make_observations"](lay, 0.0)
        hist = ns["new_hist"]()
        model, cpar = ns["init_model"](0, "exp")
        st1, _ = ns["train_adam"](model, cpar, obs, v0k, u0k, SETTINGS["epochs_adam"], SETTINGS["c_warmup"],
                                  SETTINGS["n_f"], hist, NOOP)
        st2, _ = ns["train_lbfgs"](model, cpar, obs, v0k, u0k, SETTINGS["lbfgs_chunks"], SETTINGS["n_f"], hist, NOOP)
        torch.save({"hist": {k: torch.tensor(hist[k], dtype=torch.float64) for k in ("total", "pde", "data", "c")},
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "obs": obs_tensors(obs), "c": cpar.value(), "status": [st1, st2], "torch": str(torch.__version__),
                    "threads": torch.get_num_threads()}, os.path.join(out_dir, f"new_{case}.pt"))
        print(f"[new] {case}: c = {cpar.value():.6f}, 기록 {len(hist['total'])}개, 상태 {st1}/{st2}")

    # 3) Model A 와 B 의 짝 맞춤: 같은 seed 에서 초기 가중치와 콜로케이션 점이 같은가
    orig = ns["make_collocation"]
    rec = {}
    for model_name, v0k in (("A", True), ("B", False)):
        draws = []

        def recording(n_f, _orig=orig, _draws=draws):
            pts = _orig(n_f)
            _draws.append(torch.cat([p.detach().reshape(-1).cpu() for p in pts[:5]]))
            return pts

        ns["make_collocation"] = recording
        obs = ns["make_observations"](lay, 0.01)
        hist = ns["new_hist"]()
        model, cpar = ns["init_model"](0, "exp")
        init_state = copy.deepcopy(model.state_dict())
        ns["train_adam"](model, cpar, obs, v0k, False, 50, 10, 300, hist, NOOP)
        ns["train_lbfgs"](model, cpar, obs, v0k, False, 1, 300, hist, NOOP)
        rec[model_name] = dict(init=init_state, draws=draws, c=cpar.value(), obs=obs_tensors(obs))
    ns["make_collocation"] = orig
    same_init = all(torch.equal(rec["A"]["init"][k], rec["B"]["init"][k]) for k in rec["A"]["init"])
    same_draws = (len(rec["A"]["draws"]) == len(rec["B"]["draws"])
                  and all(torch.equal(a, b) for a, b in zip(rec["A"]["draws"], rec["B"]["draws"])))
    same_obs = all(torch.equal(rec["A"]["obs"][k], rec["B"]["obs"][k]) for k in rec["A"]["obs"])
    print(f"[new] 짝 맞춤 (seed 0, 잡음 1%): 초기 가중치 같음 {same_init}, 콜로케이션 점 같음 {same_draws} "
          f"({len(rec['A']['draws'])}번 뽑음), 관측 자료 같음 {same_obs}, "
          f"c (Model A) {rec['A']['c']:.6f}, c (Model B) {rec['B']['c']:.6f}")
    with open(os.path.join(out_dir, "pairing.json"), "w") as f:
        json.dump(dict(same_init=same_init, same_draws=same_draws, same_obs=same_obs), f)


def compare(out_dir):
    import torch
    ok_all = True
    for case in ("B", "A_u0"):
        o = torch.load(os.path.join(out_dir, f"old_{case}.pt"), weights_only=True)
        n = torch.load(os.path.join(out_dir, f"new_{case}.pt"), weights_only=True)
        lines = []
        for k in ("x_d", "y_d", "t_d", "u_d"):
            eq = torch.equal(o["obs"][k], n["obs"][k])
            ok_all &= eq
            lines.append(f"관측 {k} {'같음' if eq else '다름'}")
        for k in ("total", "pde", "data", "c"):
            a, b = o["hist"][k], n["hist"][k]
            eq = a.shape == b.shape and torch.equal(a, b)
            ok_all &= eq
            if eq:
                msg = "같음"
            elif a.shape == b.shape:
                msg = f"다름: 최대 차이 {(a - b).abs().max().item():.3e}"
            else:
                msg = f"다름: 길이 {len(a)}/{len(b)}"
            lines.append(f"기록 {k} ({len(a)}개) {msg}")
        eqw = all(torch.equal(o["state"][k], n["state"][k]) for k in o["state"])
        ok_all &= eqw
        lines.append(f"학습 뒤 가중치 {len(o['state'])}개 텐서 {'모두 같음' if eqw else '다름'}")
        print(f"[비교] 기존 경우 {'B' if case == 'B' else 'A'} <-> 새 {case}: c {o['c']:.10f} / {n['c']:.10f}")
        for ln in lines:
            print("        " + ln)
    pair = json.load(open(os.path.join(out_dir, "pairing.json")))
    ok_all &= all(pair.values())
    print(f"[비교] Model A/B 짝 맞춤: {pair}")
    print(f"결과: {'통과 (비트 단위로 같음)' if ok_all else '실패'} | torch {o['torch']}, CPU 스레드 {o['threads']}, "
          f"설정 {SETTINGS}")
    return ok_all


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] in ("old", "new"):
        (part_old if sys.argv[1] == "old" else part_new)(sys.argv[2])
    else:
        tmp = tempfile.mkdtemp(prefix="stage2_eq_")
        for part in ("old", "new"):
            subprocess.run([sys.executable, os.path.abspath(__file__), part, tmp], check=True)
        sys.exit(0 if compare(tmp) else 1)
