"""Image-level calibration and the confirmation-only baseline (Array review, points 1 and 3).

Calibrators (what counts as an i.i.d. unit on the calibration fold; the fit fold always uses all its items):
  item     every calibration item, Clopper-Pearson fixed sequence (the item-level analysis)
  one      one uniformly drawn item per calibration image, Clopper-Pearson; certifies the IMAGE-weighted risk
  one_sz   an image with N items is kept with probability N / N_max and one of its items drawn, which is an i.i.d.
           sample from the ITEM-weighted distribution; certifies the item-weighted risk (differs from `one` on AMBER only)
  cluster  every item, image-level betting test of E[mean_j (W_j - alpha * emit_j)] >= 0; image-weighted risk
  cluster_sz  the same with image sums scaled by N_max; item-weighted risk
Arms: filter | confirm (the detector may confirm the model's answer at the gate, never change it) | ccrc.
Allocations: thirds, and fit/cal/test = 1/4, 1/2, 1/4 (the image-level calibrators have few units).
Usage: exp_unit.py main | sz | boot B RS.  Writes results_unit.json / results_unit_boot.json."""
import json, sys, time, functools, numpy as np, ccrc_rev as R
from multiprocessing import Pool
ALPHAS = (0.10, 0.15); QS = (0.05, 0.10, 0.25, 0.50)
ALLOC = {"thirds": None, "calhalf": (0.25, 0.50)}
CALS = ("item", "one", "cluster"); CALS_AMBER = CALS + ("one_sz", "cluster_sz")
ARMS = ("filter", "confirm", "ccrc")
ACC = ("k", "e", "k_acc", "e_acc", "k_rep", "e_rep", "n", "changed", "r2w", "w2r", "agree_right", "agree_wrong", "fp_corr", "fn_corr", "fp_tot", "fn_tot")
DEV = {n: ("POPE-3000 LLaVA" if n.startswith("AMBER") else "AMBER(d) LLaVA") for n in R.MAIN}
S = R.load_settings()
NMAX = {n: int(np.unique(S[n].img, return_counts=True)[1].max()) for n in R.MAIN}


def units(S_): return getattr(S_, "unit", S_.img)


def resample(S_, rng):
    """Image bootstrap as in ccrc_rev.resample_images, but each drawn copy is its own calibration UNIT, so a fold
    keeps the number of units a fresh sample would have. Copies share `img` and therefore always share a fold."""
    uniq, inv = np.unique(S_.img, return_inverse=True); draw = rng.integers(0, len(uniq), len(uniq))
    members = [np.flatnonzero(inv == u) for u in range(len(uniq))]
    T = R.take(S_, np.concatenate([members[u] for u in draw])); T.unit = np.repeat(np.arange(len(draw)), [len(members[u]) for u in draw])
    return T


def bet_reject(D, alpha, delta, n_bets=20):
    """Level-delta test of H: E[D] >= 0 for i.i.d. D <= 1 - alpha, i.e. of risk >= alpha. Under H each
    prod(1 - lam * D_i) is a nonnegative supermartingale started at 1, and so is their average (Ville)."""
    lam = np.linspace(0, 0.95 / (1 - alpha), n_bets + 1)[1:]
    return np.exp(np.cumsum(np.log1p(-np.outer(lam, D)), axis=1)).mean(0).max() >= 1 / delta


def calibrate(S_, s, cal, thr, alpha, region, kind, rng, nmax, delta=R.DELTA):
    """Index of the last policy certified by the fixed sequence, or None."""
    uniq, inv = np.unique(units(S_)[cal], return_inverse=True); cnt = np.bincount(inv)
    if kind == "item": return R.fst_region(S_, s, cal, thr, alpha, delta, region)
    if kind in ("one", "one_sz"):
        o = rng.permutation(len(cal)); _, first = np.unique(inv[o], return_index=True); pick = o[first]
        if kind == "one_sz": pick = pick[rng.random(len(uniq)) < cnt / nmax]
        return R.fst_region(S_, s, cal[pick], thr, alpha, delta, region)
    rep = np.zeros(len(cal), bool) if region is None else region.mask(cal, s)
    okr = S_.ok[cal] if region is None else region.answers(cal)[1]
    order = rng.permutation(len(uniq)); den = cnt if kind == "cluster" else np.full(len(uniq), nmax); best = None
    for j, t in enumerate(thr):
        acc = s[cal] >= t; em = acc | rep; w = np.where(acc, 1 - S_.ok[cal], 1 - okr) * em
        D = (np.bincount(inv, w - alpha * em, minlength=len(uniq)) / den)[order]
        if bet_reject(D, alpha, delta): best = j
        else: break
    return best


def one_run(run, alpha, kind, arm, q, nmax):
    S_, m = run.S, run.mode; ks = R.k_start(alpha, R.DELTA, m.e0); out = []
    for i, ((tr, cal, te), s, ref) in enumerate(zip(run.splits, run.scores, run.refs)):
        if s is None: continue
        rng = np.random.default_rng([i, 77])                     # same drawn items for every arm of a split
        n_unit = run.S.n // 3 if kind == "item" and m.alloc is None else len(cal) if kind == "item" else len(np.unique(units(S_)[cal]))
        if kind == "one_sz": n_unit *= len(tr) / len(np.unique(units(S_)[tr])) / nmax   # expected number of kept images, from the fit fold
        thr = np.quantile(ref, 1 - R._grid_lams(n_unit, ks, m.n_grid, m.c))
        rg = None if arm == "filter" or q is None else R.Region(S_, "confirm" if arm == "confirm" else "margin", q, tr, ref, m, None)
        j = calibrate(S_, s, cal, thr, alpha, rg, kind, rng, nmax)
        if j is None: out.append(dict(abort=True, cov=0., covi=0., risk=np.nan, riski=np.nan, **(dict.fromkeys(ACC, 0) | dict(n=len(te))))); continue
        r = R.evaluate(S_, s, te, thr[j], rg)
        acc = s[te] >= thr[j]; rep = ~acc & (np.zeros(len(te), bool) if rg is None else rg.mask(te, s)); em = acc | rep
        w = np.where(acc, 1 - S_.ok[te], 1 - (S_.ok[te] if rg is None else rg.answers(te)[1])) * em
        _, inv = np.unique(units(S_)[te], return_inverse=True); c = np.bincount(inv)
        ei, wi = (np.bincount(inv, em) / c).mean(), (np.bincount(inv, w) / c).mean()
        out.append(dict(abort=False, cov=r["k"] / r["n"], covi=float(ei), risk=r["e"] / r["k"] if r["k"] else np.nan,
                        riski=float(wi / ei) if ei else np.nan, **{k: r[k] for k in ACC}))
    return out


def summ(res, alpha):
    ok = [r for r in res if not r["abort"]]; f = lambda k: float(np.mean([r[k] for r in res]))
    g = lambda k: float(np.mean([r[k] for r in ok])) if ok else None
    x = lambda k: float(np.mean([r[k] > alpha + 1e-12 for r in ok])) if ok else None
    return dict(cov=f("cov"), covi=f("covi"), abort=f("abort"), risk=g("risk"), riski=g("riski"), exc=x("risk"), exci=x("riski"),
                cv=float(np.mean([R.cp_lower(r["e"], r["k"], .10) > alpha for r in ok])) if ok else None,
                changed=sum(r["changed"] for r in ok), rep=sum(r["k_rep"] for r in ok), n=sum(r["n"] for r in ok),
                acct={k: int(sum(r[k] for r in ok)) for k in ACC})


def gate(dev, alpha, kind, n_img, alloc, subs=20, reps=20, seed=11):
    """The size-matched external gate of ccrc_rev, run with the SAME calibrator and the target's number of images."""
    d = S[dev]; rng = np.random.default_rng(seed); uniq, inv = np.unique(d.img, return_inverse=True)
    cov = {q: [] for q in (None,) + QS}
    for _ in range(subs):
        keep = rng.permutation(len(uniq))[:n_img]
        run = R.Runner(R.take(d, np.flatnonzero(np.isin(inv, keep))), R.Mode(alloc=alloc), reps=reps, seed=int(rng.integers(1e9)))
        for q in cov: cov[q].append(np.mean([r["cov"] for r in one_run(run, alpha, kind, "filter" if q is None else "ccrc", q, NMAX[dev])]))
    return max(cov, key=lambda q: (np.mean(cov[q]), q is None))


def cals(name): return CALS_AMBER if name.startswith("AMBER") else CALS


def job_main(a_):
    name, al = a_; run = R.Runner(S[name], R.Mode(alloc=ALLOC[al])); out = {}
    for a in ALPHAS:
        for kind in cals(name):
            q = MAINQ[f"{name}|all|{a}"]["ext"]["q_ext"] if kind == "item" and al == "thirds" else gate(DEV[name], a, kind, S[name].n_img, ALLOC[al])
            res = {arm: one_run(run, a, kind, arm, q, NMAX[name]) for arm in ARMS}
            cell = {arm: summ(r, a) for arm, r in res.items()}; cell["q"] = q
            for k in ("cov", "covi"):
                c = {arm: np.array([r[k] for r in res[arm]]) * 100 for arm in ARMS}
                cell["gain_" + k] = {f"{x}-{y}": float((c[x] - c[y]).mean()) for x, y in (("ccrc", "filter"), ("confirm", "filter"), ("ccrc", "confirm"))}
            cell["n_cal_img"] = float(np.mean([len(np.unique(S[name].img[c])) for _, c, _ in run.splits]))
            out[f"{name}|{al}|{kind}|{a}"] = cell
    print(name, al, f"+{time.time()-T0:.0f}s", flush=True); return out


def job_boot(a_):
    name, al, lo, hi, RS = a_; rec = []
    for b in range(lo, hi):
        T = resample(S[name], np.random.default_rng([12345, b]))
        run = R.Runner(T, R.Mode(alloc=ALLOC[al]), reps=RS, seed=b)
        for a in ALPHAS:
            for kind in ("item", "one"):
                q = MAINU[f"{name}|{al}|{kind}|{a}"]["q"]
                z = {arm: one_run(run, a, kind, arm, q, NMAX[name]) for arm in ARMS}; c = {arm: np.mean([r["cov"] for r in z[arm]]) * 100 for arm in ARMS}
                c["ab"] = {arm: float(np.mean([r["abort"] for r in z[arm]])) for arm in ARMS}
                rec.append((f"{name}|{al}|{kind}|{a}", c))
    return rec


if __name__ == "__main__":
    T0 = time.time(); MAINQ = json.load(open("results_main.json")); CELLS = [(n, al) for n in R.MAIN for al in ALLOC]
    if sys.argv[1] == "sz":                                      # recompute the size-weighted calibrator only
        CALS_AMBER = ("one_sz",); D = json.load(open("results_unit.json"))
        with Pool(4) as p: parts = p.map(job_main, [c for c in CELLS if c[0].startswith("AMBER")], chunksize=1)
        for d in parts: D.update(d)
        json.dump(D, open("results_unit.json", "w"), indent=1)
    elif sys.argv[1] == "main":
        with Pool(4) as p: parts = p.map(job_main, CELLS, chunksize=1)
        json.dump({k: v for d in parts for k, v in d.items()}, open("results_unit.json", "w"), indent=1)
    else:
        B, RS = int(sys.argv[2]), int(sys.argv[3]); MAINU = json.load(open("results_unit.json"))
        jobs = [(n, "thirds", i, min(i + 10, B), RS) for n in R.MAIN for i in range(0, B, 10)]; np.random.default_rng(0).shuffle(jobs); acc = {}
        with Pool(4) as p:
            for i, rec in enumerate(p.imap_unordered(job_boot, jobs)):
                for k, c in rec: acc.setdefault(k, []).append(c)
                if i % 30 == 0: print(i, len(jobs), f"+{time.time()-T0:.0f}s", flush=True)
        out = {}
        for k, v in acc.items():
            out[k] = dict(B=len(v), RS=RS, abort={x: float(np.mean([c["ab"][x] for c in v])) for x in ARMS}, any_abort={x: float(np.mean([c["ab"][x] > 0 for c in v])) for x in ARMS})
            for x, y in (("ccrc", "filter"), ("confirm", "filter"), ("ccrc", "confirm")):
                g = np.array([c[x] - c[y] for c in v])
                out[k][f"{x}-{y}"] = dict(mean=float(g.mean()), lo=float(np.percentile(g, 2.5)), hi=float(np.percentile(g, 97.5)), pos=float((g > 0).mean()))
        json.dump(out, open("results_unit_boot.json", "w"), indent=1)
