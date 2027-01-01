# 5단계(배치 유형) 묶음 검토. 묶음 하나 = 학습 seed 하나 (새 실행 180회). 학습은 하지 않는다 (CPU, 몇 초).
#   python stage5_bundle_review.py --export --seed K   로컬 결과 폴더의 results.csv 에서 5단계의 실행만 골라 (새 실행은 학습 seed 가 K 이하인 것만.
#                                                      2027-01-01 에 더함: 다음 묶음이 도는 동안에도 끝난 묶음만 옮긴다)
#                                                      ../results/stage5/stage5_runs_1daae0a005.csv 로 쓴다 (무작위 배치는 4단계의 실행).
#                                                      이미 있던 행이 그대로인지도 본다
#   python stage5_bundle_review.py --seed K            seed K 의 검토. > stage5_type_sK_review_out.txt
#   python stage5_bundle_review.py --seed K --fig      그림 ../figures/stage5/stage5_type_sK_Ec.png (matplotlib 필요)
#   python stage5_bundle_review.py --seed K --export-c-log
#                                                      로컬 학습 기록(npz)에서 c (Adam 1걸음과 500걸음마다)를 꺼내
#                                                      ../results/stage5/stage5_type_sK_c_log500_1daae0a005.csv 로 쓴다 (4단계의 c 경로 파일과 같은 모양)
#   --runs 파일                                        다른 결과 파일로 (코드 시험용. [7], [8] 은 건너뛴다)
# 서술만 한다. 예측 T1 ~ T8 은 seed 5개가 모두 끝난 뒤 stage5_predictions.py 로 한 번 판정한다 (5단계_예측과판정.md 4장).
# 학습 seed 가 K 이하인 행만 읽는다. 그래서 뒤의 묶음이 더해져도 앞 묶음의 출력은 그대로다.
# [0] ~ [6] 과 그림은 5단계의 첫 실행이 끝나기 전에 적었다 (2026-12-28, 커밋 2176831). [7], [8] 과 --export-c-log 는 2026-12-29 에 더했다.
# [9] 는 seed 1 의 묶음이 끝난 뒤 2026-12-31 에 더했다 (seed 1 부터 나온다). 볼 물음은 seed 1 의 첫 실행이 끝나기 전에 검토 문서에 적어 두었다 (커밋 7bef95d).
# [7] 의 "오래 걸린 실행"과, 다시 돈 실행이 다를 때 그 크기는 2027-01-01 에 더했다 (seed 2 에서 처음으로 다른 줄이 나왔다).
import csv, datetime, glob, os, re, sys
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
LOCAL = r"C:\PINNS\pinn_ic_layout"                      # --export 에서만 읽는다
HASH = "1daae0a005"
OUT = os.path.join(RES, "stage5", f"stage5_runs_{HASH}.csv")
N, MODELS = (8, 12, 24), "AB"
KINDS = ("uniform", "random", "clustered", "boundary")
NEW = ("uniform", "clustered", "boundary")
KO = dict(uniform="균등", random="무작위", clustered="군집", boundary="경계")
C_TRUE, MOVING = 0.8, 0.0029
FIXED = ("config_hash", "gpu_name", "torch_version", "budget", "epochs_adam", "c_warmup", "lbfgs_chunks", "n_f", "lr_end", "noise", "data_seed", "c_param")


def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def wanted(r):
    return r["layout_type"] in KINDS and r["sensor_count"] in map(str, N) and r["budget"] == "full_lr1e-4" and r["config_hash"] == HASH


def export():
    k = int(opt("--seed", 4))
    with open(os.path.join(LOCAL, "results.csv"), newline="") as f:              # 노트북이 이 컴퓨터의 기본 문자표로 쓴다
        rd = csv.DictReader(f)
        rows, cols = [r for r in rd if wanted(r) and (r["layout_type"] == "random" or int(r["training_seed"]) <= k)], rd.fieldnames
    old = load(OUT) if os.path.exists(OUT) else []
    if old != rows[:len(old)]:
        raise SystemExit("이미 있던 행이 달라졌습니다. 쓰지 않고 멈춥니다.")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    twice = [k for k, v in Counter(r["experiment_id"] for r in rows).items() if v > 1]
    print(f"5단계의 실행 {len(rows)}행 (학습 seed {k} 까지, 앞에 있던 {len(old)}행은 그대로) -> {os.path.relpath(OUT, HERE)}. 같은 실행이 두 번 있는 것 {len(twice)}개")


SEED = int(opt("--seed", 0))


def read():
    rows = [r for r in load(opt("--runs", OUT)) if wanted(r) and int(r["training_seed"]) <= SEED]
    return {(r["layout_key"], int(r["training_seed"]), r["model"]): r for r in rows}, rows


STEPS = [1] + list(range(500, 15001, 500))
CLOG = os.path.join(RES, "stage5", f"stage5_type_s{SEED}_c_log500_{HASH}.csv")


def export_c_log():
    R, _ = read()
    n_rows, L, gap = 0, log_runs(), []
    with open(CLOG, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["sensor_count", "layout_key", "model", "training_seed", "budget", "adam_steps"] + [f"c{s}" for s in STEPS])
        for n in N:
            for k in NEW:
                for j in range(10):
                    for m in MODELS:
                        r = R[(f"{k}{n}_L{j}", SEED, m)]
                        h = np.load(os.path.join(LOCAL, "histories", f"{r['experiment_id']}__{HASH}.npz"))
                        w.writerow([n, r["layout_key"], m, SEED, r["budget"], int(h["adam_steps"])] + [repr(float(h["c"][s - 1])) for s in STEPS])
                        n_rows += 1
                        # 로그의 "Adam s" 줄의 c 는 기록의 c[s] (0 부터 셈) 다. 위에서 쓴 c500 은 500걸음을 마친 값, 곧 c[499] 다
                        gap += [abs(float(v.split("| c ")[1]) - float(h["c"][s])) for t in L.get(r["experiment_id"], []) if t[2] for s, v in t[1].items()]
    print(f"{n_rows}줄을 썼습니다: {os.path.relpath(CLOG, HERE)}")
    print(f"로그의 c 와 학습 기록(npz)의 c: 견준 곳 {len(gap)}곳, 가장 큰 차이 {max(gap):.1e} (로그는 소수 넷째 자리까지)")


def log_runs():
    """프로세스 로그에서 이 seed 의 실행마다 [로그 이름, {Adam 걸음: 그 줄의 손실과 c}, 끝까지 돌았는지] 의 목록."""
    out = {}
    for path in sorted(glob.glob(os.path.join(RES, "stage5", "local_logs", "run_*_w?of2.log"))):
        cur = None
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                h = re.match(r"===== S5-\w+\s*\| (\S+) =====", line)
                a = re.match(r"\s+Adam\s+(\d+)/\d+ \| (.*?\| c [+-]\S+) \|", line)
                if h:
                    cur = h.group(1) if f"_s{SEED}_" in h.group(1) else None
                    if cur:
                        out.setdefault(cur, []).append([os.path.basename(path), {}, False])
                elif cur and a:
                    out[cur][-1][1][int(a.group(1))] = a.group(2)
                elif cur and line.startswith("  -> c_raw"):
                    out[cur][-1][2] = True
    return out


def num(r, k):
    return float(r[k]) if r is not None and r[k] not in ("", "nan") else float("nan")


def col(R, kind, n, m, k, seed=None):
    return np.array([num(R.get((f"{kind}{n}_L{j}", SEED if seed is None else seed, m)), k) for j in range(10)])


def geo(v):
    return float(np.exp(np.nanmean(np.log(v))))


def mid(v, f=".2f"):
    return f"{np.nanmedian(v):{f}} [{np.nanmin(v):{f}}, {np.nanmax(v):{f}}]"


def main():
    R, rows = read()
    keys = [(f"{k}{n}_L{j}", SEED, m) for k in NEW for n in N for j in range(10) for m in MODELS]
    mine = [R[k] for k in keys if k in R]
    print(f"5단계 묶음 검토: 학습 seed {SEED}, 센서 8, 12, 24개, 유형 4 (무작위 배치는 4단계의 실행). 서술만 한다")
    print("\n[0] 실행")
    print(f"  새 실행 {len(mine)}/{len(keys)}개. 상태 {dict(Counter(r['convergence_status'] for r in mine))}, 표시 {dict(Counter(r['flags'] or '없음' for r in mine))}")
    for r in mine:
        if r["convergence_status"] != "ok":
            print(f"    ok 아님: {r['experiment_id']} {r['convergence_status']} {r['error_message'][:100]}")
    miss = [k for k in keys if k not in R]
    if miss:
        print(f"    아직 없는 실행 {len(miss)}개. 예: {miss[:3]}")
    rand = [R[(f"random{n}_L{j}", SEED, m)] for n in N for j in range(10) for m in MODELS]
    print(f"  무작위 배치의 실행 {len(rand)}/60개, 상태 {dict(Counter(r['convergence_status'] for r in rand))}")
    print("  설정과 환경이 하나인지: " + ", ".join(f"{k} {'/'.join(sorted({r[k] for r in mine + rand}))}" for k in FIXED))
    H = {r["layout_key"]: r["layout_hash"] for r in load(os.path.join(RES, "math", "stage5_layout_math.csv"))}
    print(f"  배치 해시가 정보 지표를 계산한 배치와 다른 실행 {sum(H[r['layout_key']] != r['layout_hash'] for r in mine + rand)}개")
    t = sorted(datetime.datetime.fromisoformat(r["timestamp"]) for r in mine)
    if len(t) > 1:
        gaps = [(b - a).total_seconds() / 60 for a, b in zip(t, t[1:])]
        run = np.array([num(r, "wall_time") for r in mine]) / 60
        rest = sum(g for g in gaps if g > 40)                                    # 실행 하나가 약 12분이다. 40분 넘게 빈 곳은 멈춘 시간으로 본다
        hours = ((t[-1] - t[0]).total_seconds() / 60 - rest) / 60
        print(f"  끝난 때 {t[0]:%m-%d %H:%M} ~ {t[-1]:%m-%d %H:%M}, 40분 넘게 빈 곳 {sum(g > 40 for g in gaps)}번 ({rest / 60:.1f}시간), 한 시간에 {(len(t) - 1) / hours:.2f}회")
        print("  실행 하나의 시간 [분]: " + ", ".join(f"{m} {np.mean([x for x, r in zip(run, mine) if r['model'] == m]):.1f}" for m in MODELS))

    print("\n[1] 파속 오차 E_c (%). 배치 10개")
    print("  개수 유형   | A 중앙값 [최소, 최대] | B 중앙값 [최소, 최대] | 기하평균 A, B | 5%를 넘은 배치 A, B | c 가 아직 움직이는 실행 A, B | c 가 0.8 보다 작은 실행 A, B")
    for n in N:
        for k in KINDS:
            e = {m: col(R, k, n, m, "E_c") for m in MODELS}
            print(f"  {n:4d} {KO[k]:<4} | {mid(e['A'])} | {mid(e['B'])} | {geo(e['A']):.2f}, {geo(e['B']):.2f} | {int((e['A'] > 5).sum())}, {int((e['B'] > 5).sum())} | "
                  + ", ".join(str(int((np.abs(col(R, k, n, m, 'c_change_last_third')) > MOVING).sum())) for m in MODELS) + " | "
                  + ", ".join(str(int((col(R, k, n, m, 'c_raw') < C_TRUE).sum())) for m in MODELS))

    print("\n[2] 같은 배치에서 A 와 B")
    print("  개수 유형   | B 의 오차 / A 의 오차 (기하평균의 비) | A 의 오차가 더 작은 배치 (10개 중) | A - B 의 중앙값 (%p)")
    for n in N:
        for k in KINDS:
            a, b = (col(R, k, n, m, "E_c") for m in MODELS)
            print(f"  {n:4d} {KO[k]:<4} | {geo(b / a):.2f}배 | {int((a < b).sum())} | {np.nanmedian(a - b):+.2f}")

    print("\n[3] 유형 사이의 배율 (기하평균의 비, 이 seed 만). 구간과 판정은 seed 5개가 끝난 뒤에 낸다")
    for m in MODELS:
        for n in N:
            g = {k: geo(col(R, k, n, m, "E_c")) for k in KINDS}
            print(f"  {m} {n:2d}개: 군집/균등 {g['clustered'] / g['uniform']:.2f}, 경계/무작위 {g['boundary'] / g['random']:.2f}, 균등/무작위 {g['uniform'] / g['random']:.2f}, 군집/무작위 {g['clustered'] / g['random']:.2f}"
                  f" | 오차가 작은 유형부터 " + " < ".join(KO[k] for k in sorted(KINDS, key=g.get)))

    print("\n[4] 다른 값. 배치 10개의 중앙값 (A, B)")
    print("  개수 유형   | 파동장 상대 오차 | 초기 변위 오차 | B 의 초기 속도 (RMS, 정규화) | 센서 손실 / 잡음 분산 [최소, 최대]")
    for n in N:
        for k in KINDS:
            med = lambda q: ", ".join(f"{np.nanmedian(col(R, k, n, m, q)):.3f}" for m in MODELS)
            fit = np.concatenate([col(R, k, n, m, "data_misfit_ratio") for m in MODELS])
            print(f"  {n:4d} {KO[k]:<4} | {med('relative_L2_error')} | {med('initial_displacement_error')} | {np.nanmedian(col(R, k, n, 'B', 'initial_velocity_rms')):.3f} | [{np.nanmin(fit):.2f}, {np.nanmax(fit):.2f}]")

    odd = [r for r in mine if r["flags"]]
    print(f"\n[5] 노트북의 표시가 있는 새 실행 {len(odd)}개")
    for r in odd:
        print(f"  {r['layout_key']} {r['model']}: {r['flags']}, c {num(r, 'c_raw'):.4f}")

    if SEED:
        print(f"\n[6] 학습 seed 0 ~ {SEED}: E_c 의 기하평균 (배치 10개, seed 마다)과 c 가 0.8 의 어느 쪽인지")
        print("  개수 유형 모델 | " + " | ".join(f"seed {s}" for s in range(SEED + 1)) + " | 모든 seed 에서 같은 쪽인 배치")
        for n in N:
            for k in KINDS:
                for m in MODELS:
                    side = np.array([col(R, k, n, m, "c_raw", s) > C_TRUE for s in range(SEED + 1)])
                    print(f"  {n:4d} {KO[k]:<4} {m} | " + " | ".join(f"{geo(col(R, k, n, m, 'E_c', s)):.2f}" for s in range(SEED + 1)) + f" | {int((side.all(0) | (~side).all(0)).sum())}/10")

    if "--runs" in sys.argv:
        return
    print("\n[7] 같은 계산인지")
    S4 = {(r["experiment_id"], r["budget"]): r for r in load(os.path.join(RES, "stage4", f"stage4_runs_{HASH}.csv"))}

    def same(x, y):
        try:
            return x == y or float(x) == float(y)
        except ValueError:
            return False
    pairs = [(r, S4[(r["experiment_id"], r["budget"])]) for r in rand]
    print(f"  무작위 배치 {len(pairs)}개의 행이 4단계의 표와 같은지: 값이 다른 칸 {sum(not same(a[k], b[k]) for a, b in pairs for k in a if k in b)}개")
    L = log_runs()
    ids = {r["experiment_id"] for r in mine}
    tries = [(i, t) for i, v in L.items() for t in v]
    print(f"  로그에 있는 실행: 시작 {len(tries)}번, 끝까지 돈 것 {sum(t[2] for _, t in tries)}번, 도중에 멈춘 것 {sum(not t[2] for _, t in tries)}번. 결과 표에 있는데 로그에 없는 실행 {len(ids - set(L))}개")
    model = {r["experiment_id"]: r["model"] for r in mine}
    for i, v in L.items():
        full = [t for t in v if t[2]]
        for t in v:
            if not t[2] and full:
                both = sorted(set(t[1]) & set(full[0][1]))
                bad = [s for s in both if t[1][s] != full[0][1][s]]
                print(f"    {i.split('_nz')[0]} {model[i]}: {max(t[1], default=0)}걸음에서 멈춤 ({t[0][4:19]}). 다시 돈 실행과 겹치는 {len(both)}줄 가운데 손실과 c 가 다른 줄 {len(bad)}개")
                if bad:
                    val = lambda s, k: [float(re.search(rf"{k} ([+-]?[\d.]+(?:e[+-]\d+)?)", x[1][s]).group(1)) for x in (t, full[0])]
                    print(f"      다시 돈 것은 {full[0][0][4:19]}. 다른 걸음은 {bad[0]} ~ {bad[-1]}. 겹치는 줄에서 가장 큰 차이: c {max(abs(a - b) for a, b in (val(s, 'c') for s in both)):.4f}, "
                          + ", ".join(f"{w} {max(abs(a / b - 1) for a, b in (val(s, k) for s in both)) * 100:.2g}%" for k, w in (("Data", "센서 손실"), ("PDE", "방정식 손실"))))
    for name in sorted({t[0] for _, t in tries}):
        print(f"    {name}: 끝까지 돈 것 {sum(t[2] and t[0] == name for _, t in tries)}번, 도중에 멈춘 것 {sum(not t[2] and t[0] == name for _, t in tries)}번")
    med = {m: np.median([num(r, "wall_time") for r in mine if r["model"] == m]) for m in MODELS}
    slow = [r for r in mine if num(r, "wall_time") > 1.2 * med[r["model"]]]
    print(f"  같은 모델의 중앙값보다 1.2배 넘게 오래 걸린 실행 {len(slow)}개")
    for r in slow:
        print(f"    {r['layout_key']} {r['model']}: {num(r, 'wall_time') / 60:.1f}분 (중앙값 {med[r['model']] / 60:.1f}분), {r['timestamp'][5:16].replace('T', ' ')} 에 끝남")
    C = {(r["layout_key"], r["model"]): r for r in load(CLOG)}
    path = lambda r, s: float(C[(r["layout_key"], r["model"])][f"c{s}"])
    print(f"  c 경로 파일의 마지막 c 와 결과 표의 c: 가장 큰 차이 {max(abs(path(r, 15000) - num(r, 'c_raw')) for r in mine):.1e}")
    g = [r for p in sorted(glob.glob(os.path.join(RES, "stage5", "local_logs", f"gpu_type_s{SEED}.csv"))) for r in load(p)]
    if g:
        T = np.array([float(r["temp_C"]) for r in g if r["temp_C"]])
        print(f"  GPU 기록 {len(g)}줄: 온도 중앙값 {np.median(T):.0f}도, 가장 높을 때 {T.max():.0f}도")

    print("\n[8] 학습이 덜 끝난 몫. 마지막 3분의 1 (10,000 -> 15,000걸음) 동안의 c")
    print(f"  결과 표의 c_change_last_third 와 c 경로의 (c15000 - c10000): 가장 큰 차이 {max(abs(path(r, 15000) - path(r, 10000) - num(r, 'c_change_last_third')) for r in mine):.1e} (새 실행 {len(mine)}개)")
    print("  개수 유형   | 아직 움직이는 실행 A, B | 그중 0.8 쪽으로 가던 것 A, B | E_c 의 기하평균 [%] 10,000걸음 -> 15,000걸음 A | B")
    for n in N:
        for k in KINDS:
            c, d = ({m: col(R, k, n, m, q) for m in MODELS} for q in ("c_raw", "c_change_last_third"))
            mv = {m: np.abs(d[m]) > MOVING for m in MODELS}
            to = {m: mv[m] & (np.abs(c[m] - C_TRUE) < np.abs(c[m] - d[m] - C_TRUE)) for m in MODELS}
            ec = lambda x: np.abs(x - C_TRUE) / C_TRUE * 100
            print(f"  {n:4d} {KO[k]:<4} | " + ", ".join(str(int(mv[m].sum())) for m in MODELS) + " | " + ", ".join(str(int(to[m].sum())) for m in MODELS) + " | "
                  + " | ".join(f"{geo(ec(c[m] - d[m])):.2f} -> {geo(ec(c[m])):.2f}" for m in MODELS))

    if SEED:
        print(f"\n[9] 같은 배치를 학습 seed 0 ~ {SEED} 에서 견줌. 배치 번호 (0 ~ 9) 를 seed 0 부터 차례로 적고 / 로 나눔. '-' 는 없음")
        print("  개수 유형 모델 | E_c 의 중앙값 [%] | 5%를 넘은 배치 | 모든 seed 에서, 일부 seed 에서만 | c 가 아직 움직이는 배치 | 모든 seed 에서, 일부 seed 에서만")
        ids = lambda v: "".join(str(j) for j in np.flatnonzero(v)) or "-"
        share = lambda v: np.array([v.all(0).sum(), (v.any(0) & ~v.all(0)).sum()], int)
        total = np.zeros((2, 2), int)
        for n in N:
            for k in KINDS:
                for m in MODELS:
                    e = np.array([col(R, k, n, m, "E_c", s) for s in range(SEED + 1)])
                    big, mv = e > 5, np.abs([col(R, k, n, m, "c_change_last_third", s) for s in range(SEED + 1)]) > MOVING
                    total += np.array([share(big), share(mv)])
                    print(f"  {n:4d} {KO[k]:<4} {m} | " + ", ".join(f"{np.nanmedian(v):.2f}" for v in e) + " | "
                          + " | ".join(f"{' / '.join(ids(v) for v in q)} | {share(q)[0]}, {share(q)[1]}" for q in (big, mv)))
        print(f"  합 (배치 120개 x 모델 2 = 240칸): 5%를 넘은 것 모든 seed {total[0, 0]}, 일부 seed {total[0, 1]} | 움직이는 것 모든 seed {total[1, 0]}, 일부 seed {total[1, 1]}")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R, _ = read()
    COLOR, INK, INK2, GRID = {"A": "#257de0", "B": "#f47230"}, "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.8), sharey=True)
    for ax, n in zip(axs, N):
        for i, k in enumerate(KINDS):
            for m, dx in (("A", -0.17), ("B", 0.17)):
                e = col(R, k, n, m, "E_c")
                ax.plot(i + dx + np.linspace(-0.08, 0.08, 10), e, "o", ms=5.5, color=COLOR[m], alpha=0.75, mec="white", mew=0.6, zorder=3, label=f"Model {m} ({'v0 known' if m == 'A' else 'v0 unknown'})" if i == 0 else None)
                ax.plot([i + dx - 0.13, i + dx + 0.13], [geo(e)] * 2, color=INK, lw=2, zorder=4, label="geometric mean" if i == 0 and m == "B" else None)
        ax.set_yscale("log")
        ax.set_xticks(range(4), KINDS)
        ax.set_xlim(-0.5, 3.5)
        ax.set_title(f"{n} sensors", loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    ticks = [0.01, 0.1, 1, 10, 100]
    axs[0].set_yticks(ticks, [f"{t:g}" for t in ticks])
    axs[0].set_ylabel("wave speed error $E_c$ (%)")
    fig.suptitle(f"Error of the estimated wave speed by layout type (10 layouts each, training seed {SEED})", fontsize=11.5, color=INK, x=0.01, ha="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9.5, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    path = os.path.join(HERE, "..", "figures", "stage5", f"stage5_type_s{SEED}_Ec.png")
    if "--runs" in sys.argv:
        path = opt("--fig-out")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    print("그림", path if "--runs" in sys.argv else os.path.relpath(path, HERE))


if __name__ == "__main__":
    export() if "--export" in sys.argv else export_c_log() if "--export-c-log" in sys.argv else figure() if "--fig" in sys.argv else main()
