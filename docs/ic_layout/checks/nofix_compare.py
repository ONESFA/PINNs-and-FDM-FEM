# 파속 c 를 처음에 고정한 학습(4단계의 실행)과 처음부터 함께 학습한 실행(새 실행 2회)의 비교.
# 비교하는 값, 판정 기준, 예상 N1 ~ N3 은 4단계뒤_파속고정_비교계획.md 3 ~ 5장에 실행 전에 적은 그대로다.
#   python nofix_compare.py  > nofix_compare_out.txt      저장소의 파일만으로 계산 (학습 없음, 몇 초. numpy 만 쓴다)
#   python nofix_compare.py --export                      로컬 결과 폴더의 results.csv 와 학습 기록(npz)에서 아래 두 파일을 만든다
#   python nofix_compare.py --fig                         그림 ../figures/nofix/nofix_c_history.png (matplotlib 필요)
# 입력: ../results/nofix/nofix_runs.csv (새 실행 2회, results.csv 의 행 그대로),
#       ../results/nofix/nofix_history.csv (네 학습의 기록. 10걸음마다와 c 가 가장 작은 걸음),
#       ../results/stage4/stage4_runs_1daae0a005.csv (고정한 실행, seed 0 ~ 4)
import csv, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures", "nofix", "nofix_c_history.png")
RUNS, HIST = os.path.join(RES, "nofix", "nofix_runs.csv"), os.path.join(RES, "nofix", "nofix_history.csv")
STAGE4 = os.path.join(RES, "stage4", "stage4_runs_1daae0a005.csv")
REF_DIR, NEW_DIR = r"C:\PINNS\pinn_ic_layout", r"C:\PINNS\pinn_ic_layout_nofix"       # --export 에서만 읽는다
HASH = "1daae0a005"
BASE = "random16_L0_nz0.01_ds0_s{s}_{m}_exp_full_lr1e-4"
LIMIT, MOVING, NEAR_ZERO, C_TRUE, NOISE_VAR = 0.0058, 0.0029, 0.1, 0.8, 1e-4            # 계획 3장
STEPS = (500, 1000, 2000, 3000, 5000, 10000, 15000)
PARTS = ("total", "pde", "data", "u0", "v0")
WAY = {"fixed": "고정 2,000걸음", "free": "처음부터 학습"}


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def export():
    os.makedirs(os.path.dirname(RUNS), exist_ok=True)
    with open(os.path.join(NEW_DIR, "results.csv"), newline="") as f:          # 노트북이 이 컴퓨터의 기본 문자표로 쓴다
        rd = csv.DictReader(f)
        rows, cols = list(rd), rd.fieldnames
    with open(RUNS, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    new_hash = {r["model"]: r["config_hash"] for r in rows}
    out = []
    for m in "AB":
        for way, folder, name in (("fixed", REF_DIR, BASE.format(s=0, m=m) + f"__{HASH}"), ("free", NEW_DIR, BASE.format(s=0, m=m) + f"_cw0__{new_hash[m]}")):
            with np.load(os.path.join(folder, "histories", name + ".npz")) as z:
                n = int(z["adam_steps"])
                h = {k: z[k][:n] for k in PARTS + ("c",)}
            keep = sorted(set(range(10, n + 1, 10)) | {1, n, int(np.argmin(h["c"])) + 1})
            out += [dict(model=m, way=way, adam_step=k, c=repr(float(h["c"][k - 1])), **{p: f"{h[p][k - 1]:.6g}" for p in PARTS}) for k in keep]
    with open(HIST, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"새 실행 {len(rows)}개 -> {os.path.relpath(RUNS, HERE)}, 학습 기록 {len(out)}행 -> {os.path.relpath(HIST, HERE)}")


def data():
    s4 = {(r["model"], int(r["training_seed"])): r for r in load(STAGE4)
          if r["layout_key"] == "random16_L0" and r["budget"] == "full_lr1e-4" and r["model"] in "AB"}
    new = {r["model"]: r for r in load(RUNS)}
    hist = {}
    for r in load(HIST):
        hist.setdefault((r["model"], r["way"]), []).append(r)
    H = {k: dict(step=np.array([int(r["adam_step"]) for r in v]), c=np.array([float(r["c"]) for r in v]),
                 data=np.array([float(r["data"]) for r in v])) for k, v in hist.items()}
    return s4, new, H


def at(h, k):
    return float(h["c"][np.flatnonzero(h["step"] == k)[0]])


def main():
    s4, new, H = data()
    print("파속 c 를 처음에 고정한 학습과 처음부터 함께 학습한 실행의 비교 (random16_L0, 센서 16개, S2, 학습 seed 0, 잡음 1%)")
    print("판정 기준과 예상은 4단계뒤_파속고정_비교계획.md 3 ~ 5장 (실행 전에 적음)\n")
    print("[새 실행의 상태]")
    for m in "AB":
        r, b = new[m], s4[(m, 0)]
        same = [k for k in ("layout_hash", "training_seed", "data_seed", "noise", "c_param", "epochs_adam", "lbfgs_chunks", "n_f", "lr_end", "gpu_name", "torch_version") if r[k] != b[k]]
        print(f"  Model {m}: 상태 {r['convergence_status']}, 표시 '{r['flags'] or '없음'}', 오류 '{r['error_message'] or '없음'}', Adam {int(float(r['adam_steps'])):,}걸음, {float(r['wall_time']):.0f}초, "
              f"c_warmup {b['c_warmup']} -> {r['c_warmup']}, 그 밖에 다른 설정 {same or '없음'}")

    print("\n[주 지표] 최종 파속 (c_raw)")
    print("  모델 | 고정함 | 고정 안 함 | Delta | 기준 0.0058 | 고정한 실행 seed 0 ~ 4 의 범위 | 그 범위 안인지 | 마지막 1/3 의 c 변화 (고정함, 고정 안 함)")
    for m in "AB":
        b, r = float(s4[(m, 0)]["c_raw"]), float(new[m]["c_raw"])
        five = [float(s4[(m, s)]["c_raw"]) for s in range(5)]
        mv = [float(x["c_change_last_third"]) for x in (s4[(m, 0)], new[m])]
        print(f"  {m} | {b:.6f} | {r:.6f} | {r - b:+.6f} | {'넘음' if abs(r - b) > LIMIT else '안'} | {min(five):.4f} ~ {max(five):.4f} | {'안' if min(five) <= r <= max(five) else '밖'} | {mv[0]:+.4f}, {mv[1]:+.4f}")
        print(f"      seed 0 ~ 4: {', '.join(f'{x:.4f}' for x in five)}. 새 값은 가장 작은 값보다 {r - min(five):+.4f}, 가장 큰 값보다 {r - max(five):+.4f}")
        print("      판정: " + ("이 조건에서는 고정 여부에 따라 최종 파속이 달라졌다" if abs(r - b) > LIMIT else "이 조건에서는 고정 여부에 따른 최종 파속의 차이를 확인하지 못했다")
              + (". c 가 아직 움직이는 중이라 '15,000걸음에서의 차이'로만 적는다" if abs(mv[1]) > MOVING else ". 새 실행의 c 는 마지막 1/3 에서 0.0029 보다 적게 움직였다"))

    print("\n[보조 지표 1] 걸음마다의 c")
    print("  모델 학습 방식 | " + " | ".join(f"{k:,}" for k in STEPS) + " | 최솟값 (걸음)")
    low = {}
    for m in "AB":
        for way in WAY:
            h = H[(m, way)]
            i = int(np.argmin(h["c"]))
            low[(m, way)] = (float(h["c"][i]), int(h["step"][i]))
            print(f"  {m} {WAY[way]} | " + " | ".join(f"{at(h, k):.4f}" for k in STEPS) + f" | {h['c'][i]:.4f} ({h['step'][i]:,})")
        print(f"  {m} 차이 (고정 안 함 - 고정함) | " + " | ".join(f"{at(H[(m, 'free')], k) - at(H[(m, 'fixed')], k):+.4f}" for k in STEPS))
    print("\n[보조 지표 2] 마지막 모델의 값")
    print("  모델 학습 방식 | E_c (%) | 센서 손실 / 잡음 분산 | 파동장 상대 오차 | 초기 변위 오차")
    for m in "AB":
        for way, r in (("fixed", s4[(m, 0)]), ("free", new[m])):
            print(f"  {m} {WAY[way]} | {float(r['E_c']):.2f} | {float(r['data_misfit_ratio']):.3f} | {float(r['relative_L2_error']):.3f} | {float(r['initial_displacement_error']):.3f}")
        rng = lambda k: (lambda v: f"{min(v):.3f} ~ {max(v):.3f}")([float(s4[(m, s)][k]) for s in range(5)])
        print(f"  {m} 고정한 seed 0 ~ 4 의 범위 | {rng('E_c')} | {rng('data_misfit_ratio')} | {rng('relative_L2_error')} | {rng('initial_displacement_error')}")
    print("\n[보조 지표 3] 센서 손실이 잡음 분산의 2배 (2e-4) 아래로 처음 내려간 걸음 (10걸음마다의 기록)")
    for m in "AB":
        f = {way: next((int(k) for k, d in zip(H[(m, way)]["step"], H[(m, way)]["data"]) if d < 2 * NOISE_VAR), None) for way in WAY}
        print(f"  {m}: 고정함 {f['fixed']:,}걸음, 고정 안 함 {f['free']:,}걸음")

    print("\n[예상의 확인]")
    a, b = low[("A", "free")], low[("B", "free")]
    ok = {m: low[(m, "free")][0] < low[(m, "fixed")][0] for m in "AB"}
    print(f"  N1 (고정하지 않으면 최솟값이 더 작다): A {a[0]:.4f} < {low[('A', 'fixed')][0]:.4f} {'맞음' if ok['A'] else '맞지 않음'}, B {b[0]:.4f} < {low[('B', 'fixed')][0]:.4f} {'맞음' if ok['B'] else '맞지 않음'}")
    print(f"  N2 (그 최솟값은 0.1 보다 크다): A {'맞음' if a[0] > NEAR_ZERO else '맞지 않음'}, B {'맞음' if b[0] > NEAR_ZERO else '맞지 않음'}"
          + (" -> c 가 0 까지 가지 않았다" if min(a[0], b[0]) > NEAR_ZERO else " -> 메모의 말이 이 조건에서 확인되었다"))
    d = {m: abs(at(H[(m, "free")], 5000) - at(H[(m, "fixed")], 5000)) for m in "AB"}
    print(f"  N3 (5,000걸음의 차이는 B 가 더 크다): A {d['A']:.4f}, B {d['B']:.4f} -> {'맞음' if d['B'] > d['A'] else '맞지 않음'}")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s4, new, H = data()
    COL, INK, INK2, GRID, GRAY = {"A": "#257de0", "B": "#f47230"}, "#191919", "#666666", "#e6e6e6", "#8c8c8c"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True)
    for ax, m in zip(axs, "AB"):
        for way, col, z in (("fixed", GRAY, 2), ("free", COL[m], 3)):
            h = H[(m, way)]
            ax.plot(h["step"], h["c"], color=col, lw=2, zorder=z)
            i = int(np.argmin(h["c"]))
            ax.plot(h["step"][i], h["c"][i], "o", ms=8, color=col, mec="white", mew=1.4, zorder=5)
        i = int(np.argmin(H[(m, "free")]["c"]))
        ax.annotate(f"lowest {H[(m, 'free')]['c'][i]:.3f} at step {H[(m, 'free')]['step'][i]:,}", (H[(m, "free")]["step"][i], H[(m, "free")]["c"][i]), xytext=(0, -15),
                    textcoords="offset points", ha="center", va="center", fontsize=9, color=INK)
        ax.annotate("c frozen at 1.3 for the first 2,000 steps", (11, 1.3), xytext=(0, 8), textcoords="offset points", fontsize=9.5, color=INK)
        k = int(np.argmin(np.abs(H[(m, "free")]["step"] - 150)))
        ax.annotate("c trained from\nthe first step", (150, H[(m, "free")]["c"][k]), xytext=(12, 4), textcoords="offset points", fontsize=9.5, color=INK, va="center")
        ax.axhline(C_TRUE, color=INK, lw=1, ls=(0, (5, 3)), zorder=1)
        ax.annotate("true c = 0.8", (10, C_TRUE), xytext=(2, 5), textcoords="offset points", fontsize=9, color=INK2)
        e = [float(s4[(m, 0)]["c_raw"]), float(new[m]["c_raw"])]
        ax.set_title(f"Model {m} ({'v0 known' if m == 'A' else 'v0 unknown'}): final c {e[0]:.4f} (frozen first), {e[1]:.4f} (free)", fontsize=10.5, loc="left", color=INK, pad=8)
        ax.set_xscale("log")
        ax.set_xlim(10, 16500)
        ax.set_xticks([10, 100, 1000, 2000, 5000, 15000], ["10", "100", "1,000", "2,000", "5,000", "15,000"])
        ax.minorticks_off()
        ax.set_xlabel("Adam step (log scale)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0.6, 1.37)
    axs[0].set_ylabel("estimated wave speed c")
    fig.suptitle("Effect of freezing c at the start (one layout with 16 sensors, one training seed)", fontsize=11.5, color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=150, facecolor="white")
    print("그림", os.path.relpath(FIG, HERE))


if __name__ == "__main__":
    {"--export": export, "--fig": figure}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
