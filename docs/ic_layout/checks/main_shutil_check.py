# 점검: 본 노트북(notebooks/PINNS_inverse_ic_layout.ipynb) Cell 9 의 prepare_csv 가 shutil 을 불러오지 않고 쓰는 문제
#   저장 폴더에 열이 다른 results.csv 가 있을 때 Cell 1 ~ 9 를 그대로 실행하면 어떻게 되는지 본다 (학습 없음)
#   (가) 열이 다른 results.csv: prepare_csv 가 백업하려고 shutil.copy 를 부른다
#   (나) 대조: results.csv 가 없을 때 (2, 3단계 Colab 실행과 같은 경우)
#   바꾸는 것: Drive 없이 로컬 폴더로 계속하도록 ALLOW_LOCAL_RESULTS = True, 그림 창을 띄우지 않음
# 고치기 전 노트북(커밋 01f65f2, 3단계)과 지금 저장소의 노트북(4단계, 2026-12-17 에 import shutil 을 더함)을 차례로 본다
# 실행: python main_shutil_check.py   (CPU 로 약 2분. 노트북마다 배치 291개와 FDM 을 두 번 만든다)
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NB_MAIN = os.path.normpath(os.path.join(HERE, "..", "..", "..", "notebooks", "PINNS_inverse_ic_layout.ipynb"))
OLD_COMMIT = "01f65f2"        # 고치기 전 본 노트북 (3단계)


def old_notebook():
    """커밋 01f65f2 의 본 노트북을 임시 파일로 꺼낸다"""
    txt = subprocess.run(["git", "-C", HERE, "show", f"{OLD_COMMIT}:notebooks/PINNS_inverse_ic_layout.ipynb"],
                         capture_output=True, text=True, check=True).stdout
    p = os.path.join(tempfile.mkdtemp(prefix="main_shutil_nb_"), "old_main.ipynb")
    with open(p, "w", encoding="utf-8") as f:
        f.write(txt)
    return p


def run_cells(nb_path, work):
    """본 노트북 Cell 1 ~ 9 를 work 폴더에서 차례로 exec 한다. 오류가 나면 그 셀 번호와 오류를 출력한다."""
    import traceback
    import matplotlib
    matplotlib.use("Agg")
    os.chdir(work)
    with open(nb_path, encoding="utf-8") as f:
        code = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__"}
    for i in range(9):
        src = code[i]
        if i == 0:
            assert src.count("ALLOW_LOCAL_RESULTS = False") == 1
            src = src.replace("ALLOW_LOCAL_RESULTS = False", "ALLOW_LOCAL_RESULTS = True", 1)
        src = src.replace("plt.show()", "plt.close('all')")
        try:
            exec(compile(src, f"<Cell {i + 1}>", "exec"), ns)
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)
            where = [f"{t.filename} {t.lineno}행 {t.name}" for t in tb if t.filename.startswith("<Cell")]
            print(f"@@멈춤: Cell {i + 1} | {type(e).__name__}: {e} | {' -> '.join(where)}", flush=True)
            sys.exit(1)
    print("@@Cell 1 ~ 9 오류 없음", flush=True)


def case(nb_path, title, header):
    work = tempfile.mkdtemp(prefix="main_shutil_")
    try:
        os.makedirs(os.path.join(work, "pinn_ic_layout"))
        if header is not None:
            with open(os.path.join(work, "pinn_ic_layout", "results.csv"), "w", encoding="utf-8") as f:
                f.write(header + "\n이전_실행,0.8\n")
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--run", nb_path, work], capture_output=True,
                           text=True, env=dict(os.environ, OMP_NUM_THREADS="2", MPLBACKEND="Agg"), timeout=1800)
        res = [l[2:] for l in p.stdout.splitlines() if l.startswith("@@")]
        print(f"{title}: 종료 코드 {p.returncode} | {res[-1] if res else (p.stdout + p.stderr)[-500:]}")
        return p.returncode
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--run":
        run_cells(sys.argv[2], sys.argv[3])
        sys.exit(0)
    for name, nb, fixed in ((f"고치기 전 노트북 (커밋 {OLD_COMMIT})", old_notebook(), False), ("지금 저장소의 노트북", NB_MAIN, True)):
        print(f"=== {name}")
        with open(nb, encoding="utf-8") as f:
            code = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
        print("본 노트북 코드 셀에 'import shutil':", any("import shutil" in s for s in code))
        print("shutil 을 쓰는 줄:", [f"Cell {i} {l.strip()}" for i, s in enumerate(code, 1) for l in s.split("\n") if "shutil" in l])
        a = case(nb, "(가) 열이 다른 results.csv", "experiment_id,c_raw")
        b = case(nb, "(나) results.csv 없음 (대조)", None)
        if not fixed:
            print("결론:", "열이 다른 results.csv 가 있으면 Cell 9 에서 멈춘다" if a != 0 and b == 0 else "예상과 다름. 위 출력을 보세요")
        else:
            print("결론:", "열이 다른 results.csv 가 있어도 Cell 9 에서 멈추지 않는다 (고쳐짐)" if a == 0 and b == 0
                  else "예상과 다름. 위 출력을 보세요")
