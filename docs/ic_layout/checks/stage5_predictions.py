# 5단계(배치 유형)의 예측 T1 ~ T8 을 판정한다. 예측과 방법은 5단계_예측과판정.md 에 결과를 보기 전에 적은 그대로다.
#   python stage5_predictions.py > stage5_predictions_out.txt      (CPU, 1분 안쪽. 학습은 하지 않는다)
#   python stage5_predictions.py --runs 파일                        다른 결과 파일로 (코드 시험용)
# 입력: ../results/stage5/stage5_runs_1daae0a005.csv  5단계의 실행 1,200회 (무작위 배치 300회는 4단계의 실행)
#       ../results/math/stage5_layout_math.csv        배치의 정보 지표 (PINN 결과가 아니다)
# 값: 배치마다 학습 seed 5개의 평균 E_c 를 log10 으로 바꾼 y. 단위는 배치다 (유형마다 10개).
# 구간: 두 유형의 y 평균의 차이에 대한 Welch t 95% 구간. 세 개수를 합칠 때는 차이 셋의 단순 평균과 그 표준오차를 쓴다.
#       배치 부트스트랩(유형마다 10개를 되돌려 뽑음, 10,000번)은 참고로 함께 낸다. 학습 seed 와 잡음장의 몫은 두 구간에 없다.
import csv, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
N, MODELS, SEEDS = (8, 12, 24), "AB", range(5)
KINDS = ("uniform", "random", "clustered", "boundary")
KO = dict(uniform="균등", random="무작위", clustered="군집", boundary="경계")
DRAWS, FLAG_TOL = 10000, 0.0029
rng = np.random.default_rng(20261228)


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def head(text):
    print("\n" + "=" * 110 + f"\n{text}\n" + "=" * 110)


path = sys.argv[sys.argv.index("--runs") + 1] if "--runs" in sys.argv else os.path.join(RES, "stage5", "stage5_runs_1daae0a005.csv")
R = {(r["layout_key"], int(r["training_seed"]), r["model"]): r for r in load(path) if r["budget"] == "full_lr1e-4" and r["config_hash"] == "1daae0a005"}
INFO = {r["layout_key"]: r for r in load(os.path.join(RES, "math", "stage5_layout_math.csv"))}


def grid(kind, n, m, col):
    """(seed 5, 배치 10). 없는 실행이 있으면 멈춘다. 실패한 실행의 값은 nan 이다"""
    f = lambda r: float(r[col]) if r[col] not in ("", "nan") else float("nan")
    return np.array([[f(R[(f"{kind}{n}_L{j}", s, m)]) for j in range(10)] for s in SEEDS])


CELLS = [(k, n, m) for k in KINDS for n in N for m in MODELS]
E = {c: grid(*c, "E_c") for c in CELLS}
F = {c: grid(*c, "relative_L2_error") for c in CELLS}
Y = {c: np.log10(np.nanmean(v, 0)) for c, v in E.items()}                    # 배치마다 seed 평균 (실패한 실행은 빼지 않고 수를 따로 적는다)
YF = {c: np.log10(np.nanmean(v, 0)) for c, v in F.items()}
RATIO = {(k, n): Y[(k, n, "B")] - Y[(k, n, "A")] for k in KINDS for n in N}   # 배치마다 log10 (B 의 오차 / A 의 오차)


def linear(terms):
    """terms: (계수, 배치 10개의 값) 의 목록 (묶음마다 한 번씩). 평균들의 선형 결합, Welch t 95% 구간, 양쪽 p"""
    d = sum(c * x.mean() for c, x in terms)
    v = np.array([c * c * x.var(ddof=1) / len(x) for c, x in terms])
    df = np.array([len(x) - 1 for _, x in terms])
    se, nu = np.sqrt(v.sum()), v.sum() ** 2 / (v ** 2 / df).sum()
    w = stats.t.ppf(0.975, nu) * se
    return d, d - w, d + w, 2 * stats.t.sf(abs(d) / se, nu)


def contrast(pairs):
    """pairs: (x, y) 의 목록 (개수마다 하나). 차이 x - y 의 평균과 구간"""
    return linear([(s / len(pairs), q) for p in pairs for s, q in zip((1, -1), p)])


def boot(pairs):
    b = np.mean([x[rng.integers(0, len(x), (DRAWS, len(x)))].mean(1) - y[rng.integers(0, len(y), (DRAWS, len(y)))].mean(1) for x, y in pairs], 0)
    return np.percentile(b, [2.5, 97.5])


def ratio(d):
    return f"{10 ** d:.2f}배"


def span(lo, hi):
    return f"[{10 ** lo:.2f}, {10 ** hi:.2f}]"


def verdict(d, lo, hi, sign):
    """sign: 예측한 방향 (+1 이면 비가 1 보다 큼)"""
    if d * sign <= 0:
        return "반대" if (hi < 0 if sign > 0 else lo > 0) else "맞지 않음"
    return "맞음" if (lo > 0 if sign > 0 else hi < 0) else "방향만 맞음"


def report(name, values, k1, k2, sign, seed_values):
    """values[(유형, 개수)] = 배치 10개의 log10 값. k1 / k2 의 비를 본다"""
    pairs = [(values[(k1, n)], values[(k2, n)]) for n in N]
    d, lo, hi, p = contrast(pairs)
    b = boot(pairs)
    print(f"{name}: {KO[k1]} / {KO[k2]}, 세 개수를 합친 비 {ratio(d)} {span(lo, hi)}, 부트스트랩 {span(*b)}")
    for n, pr in zip(N, pairs):
        d1, l1, h1, _ = contrast([pr])
        more = int((pr[0][:, None] > pr[1][None, :]).sum())
        print(f"    {n:2d}개: {ratio(d1)} {span(l1, h1)}, {KO[k1]}의 값이 더 큰 배치 쌍 {more}/100")
    print("    학습 seed 마다: " + ", ".join(ratio(np.mean([np.nanmean(seed_values[(k1, n)][s]) - np.nanmean(seed_values[(k2, n)][s]) for n in N])) for s in SEEDS))
    print(f"  -> 판정: {verdict(d, lo, hi, sign)}")


def ranks(a):
    return stats.rankdata(a, axis=-1)


def pooled_rank_corr(xs, ys):
    """개수 안의 순위로 바꿔 합친 상관. xs, ys: 개수마다 (..., 배치 40) 배열"""
    c = lambda v: np.concatenate([ranks(a) - (a.shape[-1] + 1) / 2 for a in v], -1)
    x, y = c(xs), c(ys)
    return (x * y).sum(-1) / np.sqrt((x * x).sum(-1) * (y * y).sum(-1))


head("0. 자료")
bad = [k for k, r in R.items() if r["convergence_status"] != "ok" and INFO.get(k[0])]
used = [(f"{k}{n}_L{j}", s, m) for k, n, m in CELLS for j in range(10) for s in SEEDS]
print(f"실행 {len(used):,}회 (유형 4 x 개수 3 x 배치 10 x seed 5 x 모델 2). 상태가 ok 가 아닌 실행 {len([b for b in bad if b in set(used)])}회, c 가 없는 실행 {sum(int(np.isnan(v).sum()) for v in E.values())}회")
print("환경: " + ", ".join(sorted({f"{R[u]['gpu_name']} / torch {R[u]['torch_version']}" for u in used})))
print("\n개수 유형   | E_c 의 기하평균 [최소, 최대] (%): A | B | 5%를 넘은 배치 A, B | 마지막 1/3 에서 c 가 0.0029 넘게 움직인 실행 (50회 중) A, B | c 가 0.8 보다 작은 배치 A, B")
for n in N:
    for k in KINDS:
        g = lambda m: f"{10 ** Y[(k, n, m)].mean():.2f} [{10 ** Y[(k, n, m)].min():.2f}, {10 ** Y[(k, n, m)].max():.2f}]"
        mv = [int((np.abs(grid(k, n, m, 'c_change_last_third')) > FLAG_TOL).sum()) for m in MODELS]
        low = [int((np.nanmean(grid(k, n, m, 'c_raw'), 0) < 0.8).sum()) for m in MODELS]
        print(f"{n:4d} {KO[k]:<4} | {g('A')} | {g('B')} | {', '.join(str(int((Y[(k, n, m)] > np.log10(5)).sum())) for m in MODELS)} | {mv[0]}, {mv[1]} | {low[0]}, {low[1]}")

head("1. T1 ~ T4: 유형 사이의 파속 오차")
for m, name, sign in (("A", "T1 (A, 군집이 균등보다 오차가 크다)", 1), ("B", "T2 (B, 군집이 균등보다 오차가 작다)", -1)):
    report(name, {(k, n): Y[(k, n, m)] for k in KINDS for n in N}, "clustered", "uniform", sign, {(k, n): np.log10(E[(k, n, m)]) for k in KINDS for n in N})
report("T3 (B 의 오차 / A 의 오차의 비가 군집에서 균등보다 작다)", RATIO, "clustered", "uniform", -1,
       {(k, n): np.log10(E[(k, n, "B")]) - np.log10(E[(k, n, "A")]) for k in KINDS for n in N})
x, y = Y[("boundary", 24, "A")], Y[("random", 24, "A")]
d, lo, hi, _ = contrast([(x, y)])
print(f"T4 (A, 24개, 경계가 무작위보다 오차가 작다): 경계 / 무작위 {ratio(d)} {span(lo, hi)}, 부트스트랩 {span(*boot([(x, y)]))}, 경계의 값이 더 작은 배치 쌍 {int((x[:, None] < y[None, :]).sum())}/100")
print("    학습 seed 마다: " + ", ".join(ratio(np.nanmean(np.log10(E[('boundary', 24, 'A')][s])) - np.nanmean(np.log10(E[('random', 24, 'A')][s]))) for s in SEEDS))
print(f"  -> 판정: {verdict(d, lo, hi, -1)}")

head("2. T5: 정보 지표와 파속 오차 (같은 개수 안의 순위 상관, 개수마다 배치 40개, 세 개수를 합침)")
for m in MODELS:
    for al, tag in (("0.01", "주 지표"), ("0.0001", "보조 지표")):
        info = {(k, n): np.array([float(INFO[f"{k}{n}_L{j}"][f"I_{m}_{al}"]) for j in range(10)]) for k in KINDS for n in N}
        xs = [np.concatenate([info[(k, n)] for k in KINDS]) for n in N]
        ys = [np.concatenate([Y[(k, n, m)] for k in KINDS]) for n in N]
        rho = pooled_rank_corr(xs, ys)
        idx = {(k, n): rng.integers(0, 10, (DRAWS, 10)) for k in KINDS for n in N}
        b = pooled_rank_corr([np.concatenate([info[(k, n)][idx[(k, n)]] for k in KINDS], -1) for n in N],
                             [np.concatenate([Y[(k, n, m)][idx[(k, n)]] for k in KINDS], -1) for n in N])
        lo, hi = np.percentile(b, [2.5, 97.5])
        cell = [pooled_rank_corr([a], [c]) for a, c in zip(xs, ys)]
        inner = pooled_rank_corr([info[(k, n)] for n in N for k in KINDS], [Y[(k, n, m)] for n in N for k in KINDS])
        print(f"{m}, {tag} (alpha = {al}): 합친 상관 {rho:+.2f} [{lo:+.2f}, {hi:+.2f}] | 개수마다 " + ", ".join(f"{n}개 {c:+.2f}" for n, c in zip(N, cell))
              + f" | 참고: 유형 안에서만 매긴 순위로 {inner:+.2f}"
              + (f"  -> 판정: {'맞음' if hi < 0 else '반대' if lo > 0 else '가를 수 없음'}" if al == "0.01" else ""))
print("참고, 배치의 모양과 오차 (같은 방식의 상관): " + ", ".join(
    f"{m} {name} {pooled_rank_corr([np.array([float(INFO[f'{k}{n}_L{j}'][q]) for k in KINDS for j in range(10)]) for n in N], [np.concatenate([Y[(k, n, m)] for k in KINDS]) for n in N]):+.2f}"
    for m in MODELS for q, name in (("fill_dist", "가장 큰 빈 원"), ("nn_mean", "가장 가까운 센서까지 거리"), ("voronoi_cv", "몰림"))))

head("3. T6: B 의 가장 좋은 유형도 무작위 배치의 A 보다 오차가 큰가")
res = []
for n in N:
    best = min(KINDS, key=lambda k: Y[(k, n, "B")].mean())
    a, b, r = Y[("random", n, "A")], Y[(best, n, "B")], Y[("random", n, "B")]
    if best == "random":                                       # 같은 배치끼리 짝을 짓는다
        q = b - a
        w = stats.t.ppf(0.975, 9) * q.std(ddof=1) / np.sqrt(10)
        d, lo, hi = q.mean(), q.mean() - w, q.mean() + w
    else:
        d, lo, hi, _ = contrast([(b, a)])
    gap = r.mean() - a.mean()
    res.append((d, lo))
    print(f"  {n:2d}개: B 의 가장 좋은 유형 {KO[best]} {10 ** b.mean():.2f}%, 무작위의 A {10 ** a.mean():.2f}%, 비 {ratio(d)} {span(lo, hi)}. "
          f"무작위의 B {10 ** r.mean():.2f}% 와 A 사이의 차이 (log) 가운데 가장 좋은 유형이 메운 몫 {(r.mean() - b.mean()) / gap:.0%}")
print("  -> 판정: " + ("맞음" if all(lo > 0 for _, lo in res) else "방향만 맞음" if all(d > 0 for d, _ in res) else "맞지 않음")
      + "  (가장 좋은 유형을 결과에서 고르므로 비는 실제보다 작게 나오기 쉽다)")

head("4. T7: 파동장의 오차는 군집에서 가장 큰가")
hit = 0
for n in N:
    for m in MODELS:
        g = {k: 10 ** YF[(k, n, m)].mean() for k in KINDS}
        hit += max(g, key=g.get) == "clustered"
        print(f"  {n:2d}개 {m}: " + ", ".join(f"{KO[k]} {g[k]:.3f}" for k in KINDS) + f"  가장 큰 유형 {KO[max(g, key=g.get)]}")
for m in MODELS:
    d, lo, hi, _ = contrast([(YF[("clustered", n, m)], YF[("uniform", n, m)]) for n in N])
    print(f"  {m}: 군집 / 균등, 세 개수를 합친 비 {ratio(d)} {span(lo, hi)}")
print(f"  -> 판정: 여섯 칸 가운데 {hit}칸, {'맞음' if hit == 6 else '대체로 맞음' if hit >= 4 else '맞지 않음'}")

head("5. T8 (지시서의 가설): 24개에서는 배치 유형의 영향이 개수를 12개에서 24개로 늘린 영향보다 큰가")
for m in MODELS:
    t = contrast([(Y[("clustered", 24, m)], Y[("uniform", 24, m)])])
    c = linear([(s / 4, Y[(k, n, m)]) for n, s in ((12, 1), (24, -1)) for k in KINDS])
    own = {"clustered": 1, "uniform": -1}
    d, lo, hi, _ = linear([(own.get(k, 0) + 0.25, Y[(k, 24, m)]) for k in KINDS] + [(-0.25, Y[(k, 12, m)]) for k in KINDS])
    print(f"  {m}: 24개의 군집 / 균등 {ratio(t[0])} {span(*t[1:3])}, 12개 / 24개 (네 유형의 평균) {ratio(c[0])} {span(*c[1:3])}, 앞의 배율 / 뒤의 배율 {ratio(d)} {span(lo, hi)}"
          + (f"  -> 판정: {verdict(d, lo, hi, 1)}" if m == "A" else "  (판정하지 않음, 서술)"))
    q = linear([(1, Y[("clustered", 24, m)]), (-1, Y[("uniform", 24, m)]), (-1, Y[("clustered", 8, m)]), (1, Y[("uniform", 8, m)])])
    big = {n: max(Y[(k, n, m)].mean() for k in KINDS) - min(Y[(k, n, m)].mean() for k in KINDS) for n in N}
    print(f"     참고: 24개의 군집/균등 이 8개의 몇 배인지 {ratio(q[0])} {span(*q[1:3])}. 가장 나쁜 유형 / 가장 좋은 유형 " + ", ".join(f"{n}개 {ratio(big[n])}" for n in N))
print("참고: 이원분산분석 (배치 단위의 log10 값. 개수마다 퍼짐이 달라서 p 는 어림이다)")
for m in MODELS:
    for ns in (N, (12, 24)):
        a = np.array([[Y[(k, n, m)] for n in ns] for k in KINDS])                              # (유형, 개수, 배치)
        g, cell = a.mean(), a.mean(-1)
        ss = [a[0].size * ((cell.mean(1) - g) ** 2).sum(), a[:, 0].size * ((cell.mean(0) - g) ** 2).sum()]
        ss.append(10 * ((cell - g) ** 2).sum() - sum(ss))
        rest = ((a - cell[..., None]) ** 2).sum()
        dof, dr = (3, len(ns) - 1, 3 * (len(ns) - 1)), a.size - cell.size
        print(f"  {m} 센서 {', '.join(map(str, ns))}개: " + ", ".join(
            f"{name} {max(s, 0) / (sum(ss) + rest):.0%} (p {stats.f.sf(s / f / (rest / dr), f, dr):.3f})" for name, s, f in zip(("유형", "개수", "상호작용"), ss, dof)) + f", 같은 칸의 배치 사이 {rest / (sum(ss) + rest):.0%}")

head("6. 참고: 여섯 짝을 모두 견준 값 (서술. p 는 Welch t, 괄호 안은 여섯 짝 안에서 Holm 으로 고친 값)")
for m in MODELS:
    for n in N:
        out = []
        for i, k1 in enumerate(KINDS):
            for k2 in KINDS[i + 1:]:
                out.append((k1, k2) + contrast([(Y[(k1, n, m)], Y[(k2, n, m)])]))
        order = sorted(range(6), key=lambda i: out[i][5])
        adj, top = [0.0] * 6, 0.0
        for r, i in enumerate(order):
            top = max(top, min(1.0, out[i][5] * (6 - r)))
            adj[i] = top
        print(f"  {m} {n:2d}개: " + " | ".join(f"{KO[o[0]]}/{KO[o[1]]} {ratio(o[2])} {span(o[3], o[4])} p {o[5]:.3f} ({a:.3f})" for o, a in zip(out, adj)))
