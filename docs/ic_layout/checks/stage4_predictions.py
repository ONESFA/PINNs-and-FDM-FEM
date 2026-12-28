# 사전 등록한 예측 P1 ~ P6 (4단계_배치수학지표.md 8장)을 4단계 본 실험의 결과로 확인한다.
# 계산의 세부는 4단계_종합.md 1장에 있는 그대로다. 1장은 아무것도 계산하기 전에 적어 커밋했다 (4f863c4, 2026-12-28).
# 실행 (CPU, 1분 안쪽. 학습은 하지 않는다. numpy 만 쓴다)
#   python stage4_predictions.py  > stage4_predictions_out.txt
#   python stage4_predictions.py --export   배치마다 seed 5개를 모은 표 ../results/stage4/stage4_layout_means_1daae0a005.csv 를 쓴다
#   python stage4_predictions.py --fig      그림 ../figures/stage4/stage4_predictions_p1_p4.png, stage4_predictions_p5_p6.png (matplotlib 필요)
# 입력 (저장소)
#   ../results/stage4/stage4_runs_1daae0a005.csv : 4단계 결과. S2 실행 1,100회만 쓴다 (독립 배치 600, nested 500). 빼는 실행은 없다
#   ../results/math/stage4_layout_math.csv : 배치의 정보 지표 (PINN 결과가 아니다)
# 설계: P1 은 nested 계열 10개, P2 ~ P6 은 독립 배치 60개로 판정한다. nested 로 본 P2 ~ P6 은 참고다. nested 의 36개는 독립 배치 random36_L0 ~ L9 의 실행이다.
# 부트스트랩: 개수마다 배치 10개를 되돌려 뽑는다 (A 와 B 는 같은 배치). nested 는 계열을 통째로 뽑는다. 10,000번, 백분위 95% 구간, numpy default_rng(20261228).
#   이 구간에는 학습 seed 다섯과 한 장뿐인 잡음장의 몫이 들어 있지 않다. 그래서 seed 마다의 값을 함께 낸다.
# CSV 는 csv 모듈과 float() 로 읽는다 (README "CSV를 읽는 방식").
import csv, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIGS = os.path.join(HERE, "..", "figures", "stage4")
HASH = "1daae0a005"
S2 = "full_lr1e-4"
N = [4, 8, 12, 16, 24, 36]
PAIRS = list(zip(N, N[1:]))
MODELS = "AB"
SEEDS = range(5)
ALPHAS = ("0.01", "0.0001")             # 주 지표, 보조 지표
FLAG_TOL = 0.0029                       # 예산 민감 표시 (2026-12-19 실행 전에 정함)
DRAWS, RNG = 10000, 20261228
TAU = np.round(np.arange(8, 24.005, 0.01), 2)
IND, NES = "독립 배치", "nested"


def load_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def head(text):
    print("\n" + "=" * 118 + f"\n{text}\n" + "=" * 118)


ALL = load_csv(os.path.join(RES, "stage4", f"stage4_runs_{HASH}.csv"))
RUNS = [r for r in ALL if r["budget"] == S2]
R = {(r["layout_key"], int(r["training_seed"]), r["model"]): r for r in RUNS}
INFO = {r["layout_key"]: r for r in load_csv(os.path.join(RES, "math", "stage4_layout_math.csv"))}


def key(design, n, j):
    """배치의 이름. nested 의 36개는 독립 배치와 같은 배치다"""
    return f"random{n}_L{j}" if design == IND or n == 36 else f"nested{n}_S{j}"


def grid(design, n, m, col):
    """(seed 5, 배치 10)"""
    return np.array([[float(R[(key(design, n, j), s, m)][col]) for j in range(10)] for s in SEEDS])


CELLS = [(n, m) for n in N for m in MODELS]
E = {d: {(n, m): grid(d, n, m, "E_c") for n, m in CELLS} for d in (IND, NES)}
C = {d: {(n, m): grid(d, n, m, "c_raw") for n, m in CELLS} for d in (IND, NES)}
W = {d: {(n, m): np.abs(grid(d, n, m, "c_change_last_third")) for n, m in CELLS} for d in (IND, NES)}
U = {d: {(n, m): grid(d, n, m, "relative_L2_error") for n, m in CELLS} for d in (IND, NES)}
U0 = {d: {(n, m): grid(d, n, m, "initial_displacement_error") for n, m in CELLS} for d in (IND, NES)}
I = {d: {(n, m, a): np.array([float(INFO[key(d, n, j)][f"I_{m}_{a}"]) for j in range(10)]) for n, m in CELLS for a in ALPHAS} for d in (IND, NES)}


def mean5(v):
    """배치마다 seed 5개의 평균. {칸: (10,)}"""
    return {k: x.mean(0) for k, x in v.items()}


def one(v, s):
    return {k: x[s] for k, x in v.items()}


# 다시 뽑은 배치 번호: (뽑기, 개수, 10)
DRAW = {IND: np.random.default_rng(RNG).integers(0, 10, size=(DRAWS, len(N), 10)),
        NES: np.repeat(np.random.default_rng(RNG).integers(0, 10, size=(DRAWS, 1, 10)), len(N), axis=1)}
WHOLE = np.broadcast_to(np.arange(10), (1, len(N), 10))


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def rng_text(x, p=2):
    lo, hi = ci(x)
    return f"[{lo:+.{p}f}, {hi:+.{p}f}]"


def t_tail(t, df):
    """P(T > t). 자유도 df 의 t 분포. 밀도를 수치로 적분한다"""
    k = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    x = np.linspace(0, t, 200001)
    y = k * (1 + x * x / df) ** (-(df + 1) / 2)
    return 0.5 - float(((y[1:] + y[:-1]) / 2).sum() * (x[1] - x[0]))


# ---------------------------------------------------------------- P2 의 맞춤
def hinge_space(x, tau):
    """개수 수준 6개의 평균만 있으면 된다 (수준마다 배치가 10개씩). 꺾인 직선의 세 열에 직교하는 공간의 기저 (꺾이는 곳마다 6 x 3)"""
    out = []
    for t in tau:
        X = np.column_stack([np.ones(len(x)), x, np.maximum(x - t, 0)])
        out.append(np.linalg.qr(X, mode="complete")[0][:, 3:])
    return np.array(out)


X_LIN, X_LOG = np.array(N, float), np.log2(np.array(N, float))
Q_LIN, Q_LOG = hinge_space(X_LIN, TAU), hinge_space(X_LOG, np.log2(TAU))


def breaks(level, Q):
    """level: (뽑기, 6) 수준 평균. 제곱합이 가장 작은 꺾이는 곳 (뽑기,)"""
    out = np.empty(len(level))
    for i in range(0, len(level), 500):
        r = np.einsum("bl,tlk->btk", level[i:i + 500], Q)
        out[i:i + 500] = TAU[(r ** 2).sum(-1).argmin(1)]
    return out


def levels(v, m, idx):
    """개수마다 log10(배치의 E_c) 의 평균 (뽑기, 6)"""
    return np.stack([np.log10(v[(n, m)])[idx[:, i]].mean(-1) for i, n in enumerate(N)], axis=1)


def coef(v, m, tau, x=X_LIN, knot=None):
    """배치 60개의 점에 그대로 맞춘 계수와 제곱합 (확인용으로도 쓴다)"""
    knot = tau if knot is None else knot
    xx = np.repeat(x, 10)
    y = np.concatenate([np.log10(v[(n, m)]) for n in N])
    X = np.column_stack([np.ones(60), xx, np.maximum(xx - knot, 0)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, float(((y - X @ b) ** 2).sum()), float(((y - y.mean()) ** 2).sum())


def share(tau):
    """꺾이는 곳이 든 자리의 비율 [%]"""
    f = lambda m: 100 * float(np.mean(m))
    return (f"8 에 붙음 {f(tau == 8):.1f}, (8, 12) {f((tau > 8) & (tau < 12)):.1f}, 12 {f(tau == 12):.1f}, (12, 16) {f((tau > 12) & (tau < 16)):.1f}, "
            f"16 {f(tau == 16):.1f}, (16, 24) {f((tau > 16) & (tau < 24)):.1f}, 24 에 붙음 {f(tau == 24):.1f}")


# ---------------------------------------------------------------- P5, P6 의 순위 상관
def ranks(x):
    """마지막 축에서 순위 (1부터, 같은 값은 평균 순위)"""
    return (x[..., None, :] < x[..., :, None]).sum(-1) + ((x[..., None, :] == x[..., :, None]).sum(-1) + 1) / 2


def corr(a, b):
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1))


def spearman(x, y):
    return float(corr(ranks(x), ranks(y)))


def pooled(info, v, cells, a, idx):
    """칸 안의 순위로 바꿔 합친 상관 (뽑기,). 다시 뽑은 배치로 순위를 새로 매긴다"""
    ra, rb = [], []
    for n, m in cells:
        k = idx[:, N.index(n)]
        ra.append(ranks(info[(n, m, a)][k]))
        rb.append(ranks(v[(n, m)][k]))
    return corr(np.concatenate(ra, 1), np.concatenate(rb, 1))


def verdict_rank(x):
    lo, hi = ci(x)
    return "맞음" if hi < 0 else "반대" if lo > 0 else "가를 수 없음"


CA, CB = [(n, "A") for n in N], [(n, "B") for n in N]


# ================================================================ 출력
def section0():
    head("[0] 자료")
    print(f"결과 {len(ALL)}행 가운데 S2 실행 {len(RUNS)}회: 독립 배치 {sum(r['design'] == 'independent' for r in RUNS)}, nested {sum(r['design'] == 'nested' for r in RUNS)}")
    print(f"상태 ok {sum(r['convergence_status'] == 'ok' for r in RUNS)}회, 오류 문장이 있는 실행 {sum(bool(r['error_message'].strip()) for r in RUNS)}회, 설정 해시 {sorted({r['config_hash'] for r in RUNS})}, 뺀 실행 0회")
    same = sum(r["layout_hash"] == INFO[r["layout_key"]]["layout_hash"] for r in RUNS)
    print(f"배치 해시가 정보 지표 표와 같은 실행: {same}/{len(RUNS)}")
    print(f"칸마다 (seed 5 x 배치 10)이 모두 찼는지: {all(x.shape == (5, 10) and np.isfinite(x).all() for d in E for x in E[d].values())}")
    print(f"부트스트랩 {DRAWS}번, default_rng({RNG}). 독립 배치는 개수마다 배치 10개, nested 는 계열 10개를 통째로")


def section1():
    head("[1] P1. nested 계열에서 개수를 늘려도 PINN 오차가 커지지 않는다")
    p8, p4 = t_tail(math.sqrt(2.5), 8), t_tail(math.sqrt(5), 4)
    print(f"변화가 없고 seed 의 흔들림만 있을 때 한 곳이 어긋날 확률: {100 * p8:.2f}% (100곳이면 {100 * p8:.1f}곳). 참고로 세는 짝 차이: {100 * p4:.2f}% ({100 * p4:.1f}곳)")
    rows = []
    for m in MODELS:
        for a, b in PAIRS:
            x, y = E[NES][(a, m)], E[NES][(b, m)]
            delta = y.mean(0) - x.mean(0)
            s = np.sqrt((x.var(0, ddof=1) + y.var(0, ddof=1)) / 2)
            d = y - x
            for j in range(10):
                rows.append(dict(m=m, a=a, b=b, j=j, delta=delta[j], s=s[j], up=int((d[:, j] > 0).sum()), pair=d[:, j].mean() > d[:, j].std(ddof=1)))
    print("\n모델, 개수: 계열 10개 가운데 평균이 커진 곳 / 어긋난 곳(Δ > s) / 참고(짝 차이의 평균 > 표준편차) | Δ 의 중앙값, 최소 ~ 최대 [%p]")
    for m in MODELS:
        for a, b in PAIRS:
            q = [r for r in rows if (r["m"], r["a"]) == (m, a)]
            v = [r["delta"] for r in q]
            print(f"  {m} {a:2d} -> {b:2d}개: {sum(x > 0 for x in v):2d} / {sum(r['delta'] > r['s'] for r in q):2d} / {sum(r['pair'] for r in q):2d} | {np.median(v):+7.2f}, {min(v):+7.2f} ~ {max(v):+6.2f}")
    bad = sorted((r for r in rows if r["delta"] > r["s"]), key=lambda r: -r["delta"] / r["s"])
    up = [r for r in rows if r["delta"] > 0]
    print(f"\n평균이 커진 곳 {len(up)}/100 (A {sum(r['m'] == 'A' for r in up)}, B {sum(r['m'] == 'B' for r in up)}), 크기의 중앙값 {np.median([r['delta'] for r in up]):.2f}, 최대 {max(r['delta'] for r in up):.2f}%p")
    print(f"어긋난 곳 {len(bad)}/100 (A {sum(r['m'] == 'A' for r in bad)}, B {sum(r['m'] == 'B' for r in bad)}) | 참고로 센 곳 {sum(r['pair'] for r in rows)}/100 | 둘 다인 곳 {sum(r['pair'] and r['delta'] > r['s'] for r in rows)}")
    k = len(bad)
    print(f"판정: {'맞음' if k == 0 else '대체로 맞음' if k <= 8 else '맞지 않음'}")
    print("\n어긋난 곳 (Δ/s 가 큰 차례)")
    print("  곳               |  Δ [%p] |  s [%p] |  Δ/s | 커진 seed | 짝 차이 | 평균 E_c 앞 -> 뒤 [%]  | 평균 c 앞 -> 뒤       | 뒤의 c < 0.8 | 파동장 오차가 준 seed, 초기 변위 | 뒤쪽 표시 있는 seed")
    for r in bad:
        m, a, b, j = r["m"], r["a"], r["b"], r["j"]
        g = lambda v, n: v[NES][(n, m)][:, j]
        print(f"  {m} S{j} {a:2d} -> {b:2d}개  | {r['delta']:+7.3f} | {r['s']:7.3f} | {r['delta'] / r['s']:4.2f} | {r['up']}/5       | {'예' if r['pair'] else '아니요':3s} | {g(E, a).mean():6.2f} -> {g(E, b).mean():6.2f}     "
              f"| {g(C, a).mean():.4f} -> {g(C, b).mean():.4f}   | {int((g(C, b) < 0.8).sum())}/5         | {int((g(U, b) < g(U, a)).sum())}/5, {int((g(U0, b) < g(U0, a)).sum())}/5                         | {int((g(W, b) > FLAG_TOL).sum())}/5")
    big = [r for r in bad if r["delta"] > 1]
    print(f"어긋난 곳 가운데 Δ > 1%p: {len(big)}곳, Δ > 0.5%p: {sum(r['delta'] > 0.5 for r in bad)}곳 | Δ 의 중앙값 {np.median([r['delta'] for r in bad]):.2f}, 최대 {max(r['delta'] for r in bad):.2f}%p")
    under = [r for r in bad if (C[NES][(r['b'], r['m'])][:, r['j']] < 0.8).all()]
    print(f"어긋난 곳 가운데 뒤쪽의 c 가 다섯 seed 모두 0.8 아래: {len(under)}/{len(bad)}")
    drop = [r for r in bad if C[NES][(r['b'], r['m'])][:, r['j']].mean() < C[NES][(r['a'], r['m'])][:, r['j']].mean()]
    print(f"어긋난 곳 가운데 평균 c 가 작아진 곳: {len(drop)}/{len(bad)}")
    above = sum(C[NES][(r['a'], r['m'])][:, r['j']].mean() > 0.8 for r in bad)
    print(f"어긋난 곳의 앞쪽 평균 c: 0.8 위 {above}곳, 0.8 아래 {len(bad) - above}곳")
    for nm, v in (("파동장", U), ("초기 변위", U0)):
        q = [(v[NES][(r['b'], r['m'])][:, r['j']].mean() < v[NES][(r['a'], r['m'])][:, r['j']].mean()) for r in bad]
        print(f"어긋난 곳 가운데 {nm} 오차의 seed 평균이 준 곳: {sum(q)}/{len(bad)}")
    # 같은 잣대를 파동장, 초기 변위 오차에 댄 값 (참고)
    for nm, v in (("파동장", U), ("초기 변위", U0)):
        cnt = 0
        for m in MODELS:
            for a, b in PAIRS:
                x, y = v[NES][(a, m)], v[NES][(b, m)]
                cnt += int((y.mean(0) - x.mean(0) > np.sqrt((x.var(0, ddof=1) + y.var(0, ddof=1)) / 2)).sum())
        print(f"참고: 같은 잣대를 {nm} 오차에 대면 어긋난 곳 {cnt}/100")
    # 이웃하지 않은 두 개수를 바로 견준 것 (10쌍 x 모델 2 x 계열 10 = 200곳)
    print("참고: 이웃하지 않은 개수 (같은 잣대)")
    far = 0
    for a, b in [(a, b) for i, a in enumerate(N) for b in N[i + 2:]]:
        t = []
        for m in MODELS:
            x, y = E[NES][(a, m)], E[NES][(b, m)]
            k = int((y.mean(0) - x.mean(0) > np.sqrt((x.var(0, ddof=1) + y.var(0, ddof=1)) / 2)).sum())
            far += k
            t.append(f"{m} 커진 계열 {int((y.mean(0) > x.mean(0)).sum())}, 어긋난 계열 {k} (Δ 중앙값 {np.median(y.mean(0) - x.mean(0)):+.2f}%p)")
        print(f"  {a:2d} -> {b}개: " + " | ".join(t))
    print(f"  모두 더해 어긋난 곳 {far}/200")
    print("참고: 정보로 본 표준오차(%, alpha 0.01)와 PINN 의 치우침 (nested 계열 10개의 중앙값. 치우침 = seed 5개 평균 c 의 부호 있는 오차)")
    for m in MODELS:
        t = []
        for n in N:
            se = np.median([float(INFO[key(NES, n, j)][f"SE_{m}_0.01_pct"]) for j in range(10)])
            bias = (C[NES][(n, m)].mean(0) - 0.8) / 0.8 * 100
            t.append(f"{n}개 {se:.3f} / {np.median(bias):+.2f} (크기 {abs(np.median(bias)) / se:.1f}배, 0 아래 {int((bias < 0).sum())}/10)")
        print(f"  {m}: 표준오차 / 치우침 " + ", ".join(t))
    return rows


def section2():
    head("[2] P2. B 의 변화점이 A 보다 크다 (꺾인 직선, log10 E_c)")
    out = {}
    for d in (IND, NES):
        v = mean5(E[d])
        print(f"\n--- {d}{' (판정에 쓴다)' if d == IND else ' (참고)'}")
        for scale, Q, x in (("n", Q_LIN, X_LIN), ("log2 n", Q_LOG, X_LOG)):
            t = {}
            for m in MODELS:
                lv = levels(v, m, WHOLE)
                tau = float(breaks(lv, Q)[0])
                knot = tau if scale == "n" else math.log2(tau)
                b, sse, tot = coef(v, m, tau, x, knot)
                # 60개의 점으로 바로 찾은 것과 같은지 (0.5 간격으로 확인)
                rough = min((coef(v, m, q, x, q if scale == "n" else math.log2(q))[1], q) for q in np.arange(8, 24.1, 0.5))[0]
                assert sse <= rough + 1e-9, (d, m, sse, rough)
                draws = breaks(levels(v, m, DRAW[d]), Q)
                t[m] = (tau, draws)
                if scale == "n":
                    print(f"  {m}: 수준 평균 log10 E_c = " + ", ".join(f"{z:+.3f}" for z in lv[0]) + f" | 기하평균 E_c [%] = " + ", ".join(f"{10 ** z:.2f}" for z in lv[0]))
                print(f"  {m} ({scale}): 꺾이는 곳 {tau:.2f}, 95% 구간 [{ci(draws)[0]:.2f}, {ci(draws)[1]:.2f}] | 앞 기울기 {b[1]:+.4f}, 뒤 기울기 {b[1] + b[2]:+.4f} ({'개수 1개당' if scale == 'n' else '개수가 두 배일 때'} log10) | 설명한 몫 {100 * (1 - sse / tot):.1f}%")
                print(f"      자리의 비율 [%]: {share(draws)}")
            D, dd = t["B"][0] - t["A"][0], t["B"][1] - t["A"][1]
            print(f"  D = tau_B - tau_A ({scale}): {D:+.2f}, 95% 구간 {rng_text(dd)} | D > 0 인 비율 {100 * np.mean(dd > 0):.1f}%, D = 0 {100 * np.mean(dd == 0):.1f}%, D < 0 {100 * np.mean(dd < 0):.1f}%")
            if d == IND and scale == "n":
                print(f"  판정: {'맞지 않음' if D <= 0 else '맞음' if ci(dd)[0] > 0 else '방향만 맞음'}")
            out[(d, scale)] = (t, D, dd)
        for m in MODELS:
            lv = levels(v, m, WHOLE)[0]
            dr = levels(v, m, DRAW[d])
            st = np.diff(lv)
            w = np.diff(dr, axis=1).argmin(1)
            print(f"  참고 {m}: 이웃한 개수 사이 log10 E_c 의 변화 " + ", ".join(f"{a}->{b} {z:+.3f}" for (a, b), z in zip(PAIRS, st)) + f" | 가장 크게 준 곳 {PAIRS[int(st.argmin())]} (다시 뽑으면 " + ", ".join(f"{p} {100 * np.mean(w == i):.1f}%" for i, p in enumerate(PAIRS) if (w == i).any()) + ")")
        print("  seed 마다 (꺾이는 곳 A, B, 차이): " + " | ".join("seed %d: %.2f, %.2f, %+.2f" % (s, *(q := [float(breaks(levels(one(E[d], s), m, WHOLE), Q_LIN)[0]) for m in MODELS]), q[1] - q[0]) for s in SEEDS))
        print("  seed 마다 (가장 크게 준 곳 A, B): " + " | ".join(f"seed {s}: " + ", ".join(str(PAIRS[int(np.diff(levels(one(E[d], s), m, WHOLE)[0]).argmin())]) for m in MODELS) for s in SEEDS))
    return out


def section3():
    head("[3] P3. A-B 차이가 중간 개수(8 ~ 16)에서 가장 크고 36개에서 가장 작다")
    out = {}
    for d in (IND, NES):
        v = mean5(E[d])
        D = np.stack([v[(n, "A")] - v[(n, "B")] for n in N])                       # (6, 10)
        md = np.median(D, axis=1)
        dr = np.stack([np.median(D[i][DRAW[d][:, i]], axis=1) for i in range(6)], axis=1)
        print(f"\n--- {d}{' (판정에 쓴다)' if d == IND else ' (참고)'}")
        for i, n in enumerate(N):
            print(f"  {n:2d}개: 중앙값 {md[i]:+7.3f}%p, 95% 구간 {rng_text(dr[:, i], 3)} | A 가 작은 배치 {int((D[i] < 0).sum())}/10 | 최소 ~ 최대 {D[i].min():+.2f} ~ {D[i].max():+.2f}")
        hi, lo = N[int(np.abs(md).argmax())], N[int(np.abs(md).argmin())]
        ga, na = hi in (8, 12, 16), lo == 36
        s1, s2 = np.abs(dr).argmax(1), np.abs(dr).argmin(1)
        print(f"  크기가 가장 큰 개수 {hi}, 가장 작은 개수 {lo} | (가) {ga}, (나) {na}")
        print("  다시 뽑으면 가장 큰 개수: " + ", ".join(f"{n}개 {100 * np.mean(s1 == i):.1f}%" for i, n in enumerate(N) if (s1 == i).any()) + " | 가장 작은 개수: " + ", ".join(f"{n}개 {100 * np.mean(s2 == i):.1f}%" for i, n in enumerate(N) if (s2 == i).any()))
        print(f"  (가)가 나온 비율 {100 * np.mean((s1 >= 1) & (s1 <= 3)):.1f}%, (나) {100 * np.mean(s2 == 5):.1f}%, 둘 다 {100 * np.mean((s1 >= 1) & (s1 <= 3) & (s2 == 5)):.1f}%")
        if d == IND:
            print(f"  판정: {'맞음' if ga and na else '일부만 맞음' if ga or na else '맞지 않음'}")
        for s in SEEDS:
            q = [float(np.median(E[d][(n, 'A')][s] - E[d][(n, 'B')][s])) for n in N]
            print(f"  seed {s}: " + ", ".join(f"{z:+.2f}" for z in q) + f" | 가장 큰 개수 {N[int(np.abs(q).argmax())]}, 가장 작은 개수 {N[int(np.abs(q).argmin())]}")
        L = np.stack([np.log10(v[(n, "A")]) - np.log10(v[(n, "B")]) for n in N])
        print("  참고: log10(A/B) 의 중앙값 " + ", ".join(f"{n}개 {z:+.3f} (A 가 B 의 {10 ** z:.2f}배)" for n, z in zip(N, np.median(L, axis=1))))
        out[d] = (D, md, dr)
    return out


def iqr(x):
    q = np.percentile(x, [25, 75], axis=-1)
    return q[1] - q[0]


def section4():
    head("[4] P4. 배치 간 퍼짐이 A 는 4 ~ 8개, B 는 8 ~ 16개에서 가장 크고 36개에서 가장 작다")
    out = {}
    for d in (IND, NES):
        v = mean5(E[d])
        print(f"\n--- {d}{' (판정에 쓴다)' if d == IND else ' (참고)'}")
        res, hit = {}, {}
        for m in MODELS:
            q = np.array([iqr(v[(n, m)]) for n in N])
            dr = np.stack([iqr(v[(n, m)][DRAW[d][:, i]]) for i, n in enumerate(N)], axis=1)
            lq = [iqr(np.log10(v[(n, m)])) for n in N]
            res[m] = (q, dr)
            print(f"  {m}: 사분위 범위 [%p] " + ", ".join(f"{n}개 {z:.2f} [{ci(dr[:, i])[0]:.2f}, {ci(dr[:, i])[1]:.2f}]" for i, (n, z) in enumerate(zip(N, q))))
            print(f"     가장 큰 개수 {N[int(q.argmax())]}, 가장 작은 개수 {N[int(q.argmin())]} | 다시 뽑으면 가장 큰 개수: " + ", ".join(f"{n}개 {100 * np.mean(dr.argmax(1) == i):.1f}%" for i, n in enumerate(N) if (dr.argmax(1) == i).any())
                  + " | 가장 작은 개수: " + ", ".join(f"{n}개 {100 * np.mean(dr.argmin(1) == i):.1f}%" for i, n in enumerate(N) if (dr.argmin(1) == i).any()))
            print(f"     참고: log10 E_c 의 사분위 범위 " + ", ".join(f"{n}개 {z:.3f}" for n, z in zip(N, lq)) + f" | 가장 큰 개수 {N[int(np.argmax(lq))]}, 가장 작은 개수 {N[int(np.argmin(lq))]}")
            ok_hi = (0, 1) if m == "A" else (1, 2, 3)
            hit[m] = (int(q.argmax()) in ok_hi, int(q.argmin()) == 5, np.isin(dr.argmax(1), ok_hi), dr.argmin(1) == 5)
        four = [hit["A"][0], hit["B"][0], hit["A"][1], hit["B"][1]]
        print(f"  (가) A 가장 큼 {four[0]}, (나) B 가장 큼 {four[1]}, (다) A 가장 작음 {four[2]}, (라) B 가장 작음 {four[3]}")
        p = [hit["A"][2], hit["B"][2], hit["A"][3], hit["B"][3]]
        print("  다시 뽑았을 때 나온 비율: " + ", ".join(f"({k}) {100 * np.mean(z):.1f}%" for k, z in zip("가나다라", p)) + f", 넷 다 {100 * np.mean(p[0] & p[1] & p[2] & p[3]):.1f}%")
        if d == IND:
            print(f"  판정: {'맞음' if all(four) else '일부만 맞음' if any(four) else '맞지 않음'}")
        for s in SEEDS:
            t = []
            for m in MODELS:
                q = [float(iqr(E[d][(n, m)][s])) for n in N]
                t.append(f"{m} " + ", ".join(f"{z:.2f}" for z in q) + f" (가장 큰 {N[int(np.argmax(q))]}, 가장 작은 {N[int(np.argmin(q))]})")
            print(f"  seed {s}: " + " | ".join(t))
        out[d] = res
    return out


def section5():
    head("[5] P5. 같은 개수 안에서 정보가 작은 배치일수록 PINN 오차가 크다 (순위 상관 < 0)")
    out = {}
    for d in (IND, NES):
        v = mean5(E[d])
        print(f"\n--- {d}{' (판정에 쓴다)' if d == IND else ' (참고)'}")
        for a in ALPHAS:
            for m, cells in (("A", CA), ("B", CB)):
                each = [spearman(I[d][(n, m, a)], v[(n, m)]) for n in N]
                r = float(pooled(I[d], v, cells, a, WHOLE)[0])
                dr = pooled(I[d], v, cells, a, DRAW[d])
                tag = f" | 판정: {verdict_rank(dr)}" if d == IND and a == ALPHAS[0] else f" | 같은 기준이면: {verdict_rank(dr)}"
                print(f"  {m}, alpha {a}: 개수마다 " + ", ".join(f"{n}개 {z:+.2f}" for n, z in zip(N, each)) + f" | 합친 상관 {r:+.3f}, 95% 구간 {rng_text(dr, 3)}, 0보다 작은 비율 {100 * np.mean(dr < 0):.1f}%{tag}")
                print("      seed 마다의 E_c 로: " + ", ".join(f"seed {s} {float(pooled(I[d], one(E[d], s), cells, a, WHOLE)[0]):+.3f}" for s in SEEDS))
                out[(d, m, a)] = (each, r, dr)
    return out


def section6():
    head("[6] P6. 같은 개수, 같은 모델 안에서 정보가 작은 배치일수록 c 가 늦게까지 움직인다 (순위 상관 < 0)")
    print("c 의 움직임: 배치마다 |c_change_last_third| 의 seed 5개 평균")
    out = {}
    for d in (IND, NES):
        v = mean5(W[d])
        print(f"\n--- {d}{' (판정에 쓴다)' if d == IND else ' (참고)'}")
        if d == IND:
            for m in MODELS:
                print(f"  {m}: 움직임의 중앙값 (배치 10개) " + ", ".join(f"{n}개 {np.median(v[(n, m)]):.5f}" for n in N))
        for a in ALPHAS:
            for m in MODELS:
                each = [spearman(I[d][(n, m, a)], v[(n, m)]) for n in N]
                out[(d, m, a, "each")] = each
                print(f"  {m}, alpha {a}: 칸마다 " + ", ".join(f"{n}개 {z:+.2f}" for n, z in zip(N, each)))
            for nm, cells in (("12칸", CA + CB), ("A 6칸", CA), ("B 6칸", CB)):
                r = float(pooled(I[d], v, cells, a, WHOLE)[0])
                dr = pooled(I[d], v, cells, a, DRAW[d])
                tag = f" | 판정: {verdict_rank(dr)}" if d == IND and a == ALPHAS[0] and nm == "12칸" else f" | 같은 기준이면: {verdict_rank(dr)}"
                print(f"    {nm} 합친 상관 {r:+.3f}, 95% 구간 {rng_text(dr, 3)}, 0보다 작은 비율 {100 * np.mean(dr < 0):.1f}%{tag}")
                out[(d, nm, a)] = (r, dr)
            print("    seed 마다 (12칸): " + ", ".join(f"seed {s} {float(pooled(I[d], one(W[d], s), CA + CB, a, WHOLE)[0]):+.3f}" for s in SEEDS))
    return out


def section7():
    head("[7] 구간으로 판정한 넷(P2, P5 의 A 와 B, P6)을 함께 볼 때 (판정에 쓰지 않는다)")
    lo, hi = 100 * 0.05 / 8, 100 * (1 - 0.05 / 8)
    print(f"넷이 서로 독립이고 95% 구간이 제 몫을 할 때 네 구간이 모두 참값을 덮을 비율: {100 * 0.95 ** 4:.1f}%. 넷으로 나눈 구간은 98.75% (백분위 {lo:.3f} ~ {hi:.3f})")
    v, w = mean5(E[IND]), mean5(W[IND])
    dd = breaks(levels(v, "B", DRAW[IND]), Q_LIN) - breaks(levels(v, "A", DRAW[IND]), Q_LIN)
    for nm, x, p in (("P2 D", dd, 2), ("P5 A", pooled(I[IND], v, CA, "0.01", DRAW[IND]), 3), ("P5 B", pooled(I[IND], v, CB, "0.01", DRAW[IND]), 3), ("P6", pooled(I[IND], w, CA + CB, "0.01", DRAW[IND]), 3)):
        a, b = np.percentile(x, [lo, hi])
        print(f"  {nm}: 98.75% 구간 [{a:+.{p}f}, {b:+.{p}f}]")
    print("부트스트랩의 난수 seed 를 바꿔도 판정이 같은지 (10,000번씩. 판정은 seed 20261228 의 것만 쓴다)")
    for q in range(1, 6):
        idx = np.random.default_rng(q).integers(0, 10, size=(DRAWS, len(N), 10))
        dd = breaks(levels(v, "B", idx), Q_LIN) - breaks(levels(v, "A", idx), Q_LIN)
        a, b, c = pooled(I[IND], v, CA, "0.01", idx), pooled(I[IND], v, CB, "0.01", idx), pooled(I[IND], w, CA + CB, "0.01", idx)
        print(f"  seed {q}: P2 구간 {rng_text(dd)}, D <= 0 인 비율 {100 * np.mean(dd <= 0):.2f}% | P5 A {rng_text(a, 3)}, B {rng_text(b, 3)} | P6 {rng_text(c, 3)}")


def export():
    """배치마다 seed 5개를 모은 표 (독립 배치 60개, nested 의 4 ~ 24개 배치 50개. 모델마다 한 줄)"""
    path = os.path.join(RES, "stage4", f"stage4_layout_means_{HASH}.csv")
    cols = (["design", "sensor_count", "layout_key", "layout_hash", "model", "E_c_mean", "E_c_sd"] + [f"E_c_seed{s}" for s in SEEDS]
            + ["c_raw_mean", "c_raw_min", "c_raw_max", "abs_c_change_last_third_mean", "budget_flag_runs", "relative_L2_error_mean", "initial_displacement_error_mean",
               "I_0.01", "I_0.0001", "SE_0.01_pct", "SE_0.0001_pct"])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        k = 0
        for d, tag in ((IND, "independent"), (NES, "nested")):
            for n in N if d == IND else N[:-1]:
                for j in range(10):
                    for m in MODELS:
                        e, c, x = E[d][(n, m)][:, j], C[d][(n, m)][:, j], W[d][(n, m)][:, j]
                        i = INFO[key(d, n, j)]
                        w.writerow([tag, n, key(d, n, j), i["layout_hash"], m, *map(float, (e.mean(), e.std(ddof=1), *e, c.mean(), c.min(), c.max(), x.mean())), int((x > FLAG_TOL).sum()),
                                    float(U[d][(n, m)][:, j].mean()), float(U0[d][(n, m)][:, j].mean()), i[f"I_{m}_0.01"], i[f"I_{m}_0.0001"], i[f"SE_{m}_0.01_pct"], i[f"SE_{m}_0.0001_pct"]])
                        k += 1
    print(os.path.normpath(path), k, "줄")


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL, INK, INK2, GRID, GRAY = {"A": "#257de0", "B": "#f47230"}, "#191919", "#666666", "#e6e6e6", "#a8a8a8"
    NAME = {"A": "Model A (v0 = 0 known)", "B": "Model B (v0 unknown)"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})
    title = lambda ax, s: ax.set_title(s, fontsize=10.5, loc="left", color=INK, pad=8)
    note = lambda ax, s, xy, **k: ax.annotate(s, xy, xycoords="axes fraction", fontsize=8.8, color=INK2, **k)

    fig, axs = plt.subplots(2, 2, figsize=(12.6, 9.6))
    # (a) P1
    ax, floor, shown = axs[0, 0], -4.0, 0
    for i, (a, b) in enumerate(PAIRS):
        for m, off in (("A", -0.17), ("B", 0.17)):
            x, y = E[NES][(a, m)], E[NES][(b, m)]
            z = (y.mean(0) - x.mean(0)) / np.sqrt((x.var(0, ddof=1) + y.var(0, ddof=1)) / 2)
            jit = np.linspace(-0.11, 0.11, 10)[np.argsort(np.argsort(z))]
            for zz, jj in zip(z, jit):
                low = zz < floor
                shown += low
                ax.plot(i + off + jj, max(zz, floor), "v" if low else "o", ms=6.5, mfc=COL[m] if zz > 1 else "white", mec=COL[m], mew=1.3, zorder=3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axhline(1, color=INK, lw=1.2, ls=(0, (5, 3)))
    ax.set_xticks(range(5), [f"{a} to {b}" for a, b in PAIRS])
    ax.set_xlabel("sensors before and after")
    ax.set_ylabel("change of the 5-seed mean error / SD between seeds")
    ax.set_ylim(floor - 0.4, 6.6)
    title(ax, "(a) P1, nested series: 13 of 100 places above the line (filled)")
    note(ax, f"above the dashed line: error grew by more than the seed SD\ntriangles: below {floor:.0f} ({shown} places)", (0.02, 0.985), va="top")
    # (b) P2
    ax, v = axs[0, 1], mean5(E[IND])
    for m, off in (("A", -0.35), ("B", 0.35)):
        for n in N:
            ax.plot(np.full(10, n + off), v[(n, m)], "o", ms=4.5, mfc="white", mec=COL[m], mew=1.0, alpha=0.75, zorder=2)
        lv = levels(v, m, WHOLE)
        tau = float(breaks(lv, Q_LIN)[0])
        b, *_ = coef(v, m, tau)
        g = np.array([4, tau, 36])
        ax.plot(g, 10 ** (b[0] + b[1] * g + b[2] * np.maximum(g - tau, 0)), "-", color=COL[m], lw=2.2, zorder=4)
        lo, hi = ci(breaks(levels(v, m, DRAW[IND]), Q_LIN))
        y = {"A": 0.028, "B": 0.0185}[m]
        ax.plot([lo, hi], [y, y], "-", color=COL[m], lw=2.2, solid_capstyle="butt")
        ax.plot(tau, y, "o", color=COL[m], ms=8, mec="white", mew=1.2, zorder=5)
        ax.annotate(f"{m}: bend at {tau:.2f}  [{lo:.2f}, {hi:.2f}]", (max(hi, 19) + 0.8, y), va="center", fontsize=9, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.013, 90)
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xticks(N)
    ax.set_xlabel("number of sensors")
    ax.set_ylabel("error of c, 5-seed mean per layout [%], log scale")
    title(ax, "(b) P2, independent layouts: broken-line fit")
    # (c) P3
    ax = axs[1, 0]
    for i, n in enumerate(N):
        d = v[(n, "A")] - v[(n, "B")]
        dr = np.median(d[DRAW[IND][:, i]], axis=1)
        lo, hi = ci(dr)
        ax.plot(i + np.linspace(-0.2, 0.2, 10)[np.argsort(np.argsort(d))], d, "o", ms=4.5, mfc="white", mec=GRAY, mew=1.0, zorder=2)
        ax.plot([i, i], [lo, hi], "-", color=INK, lw=2.2, solid_capstyle="butt", zorder=3)
        ax.plot(i, np.median(d), "D", color=INK, ms=8, mec="white", mew=1.2, zorder=4)
        ax.annotate(f"{np.median(d):.2f}", (i, np.median(d)), xytext=(11, 0), textcoords="offset points", va="center", fontsize=9, color=INK,
                    bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85), zorder=5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_yscale("symlog", linthresh=1, linscale=1.0)
    ax.set_yticks([-20, -10, -5, -2, -1, -0.5, 0, 0.5, 1], ["-20", "-10", "-5", "-2", "-1", "-0.5", "0", "0.5", "1"])
    ax.minorticks_off()
    ax.set_ylim(-32, 2)
    ax.set_xlim(-0.5, 5.6)
    ax.set_xticks(range(6), N)
    ax.set_xlabel("number of sensors")
    ax.set_ylabel("error of A minus error of B [%p]\n(linear within 1, log outside)")
    title(ax, "(c) P3, independent layouts: median and 95% interval")
    note(ax, "grey circles: the 10 layouts\nbelow 0: Model A has the smaller error", (0.98, 0.03), ha="right")
    # (d) P4
    ax = axs[1, 1]
    for m, off in (("A", -0.09), ("B", 0.09)):
        q = [iqr(v[(n, m)]) for n in N]
        x = np.arange(6) + off
        for i, n in enumerate(N):
            lo, hi = ci(iqr(v[(n, m)][DRAW[IND][:, i]]))
            ax.plot([x[i]] * 2, [lo, hi], "-", color=COL[m], lw=2.0, alpha=0.45, solid_capstyle="butt", zorder=2)
        ax.plot(x, q, "-o", color=COL[m], lw=2.0, ms=8, mec="white", mew=1.2, zorder=3)
        ax.annotate(f"{q[-1]:.2f}", (x[-1], q[-1]), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.annotate(f"{q[1]:.2f}", (x[1], q[1]), xytext=(-9 if m == "A" else 9, 8), textcoords="offset points", ha="right" if m == "A" else "left", va="center", fontsize=9, color=INK)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlim(-0.5, 5.6)
    ax.set_xticks(range(6), N)
    ax.set_xlabel("number of sensors")
    ax.set_ylabel("interquartile range of 10 layouts [%p], log scale")
    title(ax, "(d) P4, independent layouts: spread between layouts")
    for ax in axs.flat:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    hs = [plt.Line2D([], [], marker="o", ls="-", lw=2, color=COL[m], ms=8, mec="white", label=NAME[m]) for m in MODELS]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.52, 0.028), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("Stage 4: pre-registered predictions P1 to P4 (5-seed means, 95% intervals from resampling the 10 layouts)", fontsize=11.5, y=0.975, color=INK)
    fig.text(0.5, 0.012, "Intervals do not include the variation between training seeds or the single noise field.", ha="center", fontsize=8.8, color=INK2)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.915, bottom=0.115, hspace=0.31, wspace=0.2)
    out = os.path.join(FIGS, "stage4_predictions_p1_p4.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(os.path.normpath(out))

    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.9), sharex=True)
    for ax, V, lab in ((axs[0], v, "(a) P5: information and error of c"), (axs[1], mean5(W[IND]), "(b) P6: information and late movement of c")):
        for i, n in enumerate(N):
            for m, off in (("A", -0.13), ("B", 0.13)):
                ax.plot(spearman(I[IND][(n, m, "0.01")], V[(n, m)]), i + off, "o", color=COL[m], ms=8, mec="white", mew=1.2, zorder=3)
        ax.axhline(5.6, color=GRID, lw=1.2)
        rows = [("A, 6 counts", CA, COL["A"]), ("B, 6 counts", CB, COL["B"])] + ([("verdict: all 12 cells", CA + CB, INK)] if ax is axs[1] else [])
        lab_y = [f"{n} sensors" for n in N]
        for k, (nm, cells, col) in enumerate(rows):
            y = 6.2 + k * 0.85
            r, dr = float(pooled(I[IND], V, cells, "0.01", WHOLE)[0]), pooled(I[IND], V, cells, "0.01", DRAW[IND])
            lo, hi = ci(dr)
            ax.plot([lo, hi], [y, y], "-", color=col, lw=2.4, solid_capstyle="butt", zorder=2)
            ax.plot(r, y, "D", color=col, ms=9, mec="white", mew=1.2, zorder=3)
            ax.annotate(f"{r:+.2f}  [{lo:+.2f}, {hi:+.2f}]", (0.40, y), va="center", fontsize=9.2, color=INK)
            lab_y.append(nm)
        ax.set_yticks(list(range(6)) + [6.2 + k * 0.85 for k in range(len(rows))], lab_y)
        ax.set_ylim(8.5, -0.6)
        ax.set_xlim(-1.02, 1.02)
        ax.axvline(0, color=INK2, lw=0.9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("rank correlation (negative: less information, larger value)")
        title(ax, lab)
    axs[0].annotate("pooled: ranks within each count,\n95% interval from resampling layouts", (-0.98, 8.1), va="center", fontsize=8.8, color=INK2)
    hs = [plt.Line2D([], [], marker="o", ls="", color=COL[m], ms=8, mec="white", label=NAME[m]) for m in MODELS]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.52, 0.035), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("Stage 4: pre-registered predictions P5 and P6, independent layouts (10 per count, information I with alpha = 0.01)", fontsize=11.5, y=0.975, color=INK)
    fig.text(0.5, 0.012, "Correlation is not causation. Each dot is one count and one model (10 layouts).", ha="center", fontsize=8.8, color=INK2)
    fig.subplots_adjust(left=0.115, right=0.98, top=0.86, bottom=0.20, wspace=0.27)
    out = os.path.join(FIGS, "stage4_predictions_p5_p6.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(os.path.normpath(out))


def main():
    if "--export" in sys.argv:
        return export()
    if "--fig" in sys.argv:
        return figures()
    section0()
    section1()
    section2()
    section3()
    section4()
    section5()
    section6()
    section7()


if __name__ == "__main__":
    main()
