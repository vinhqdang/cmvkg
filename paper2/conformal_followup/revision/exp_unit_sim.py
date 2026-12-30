"""Known-population audit of the image-level calibrators of exp_unit.py on the population of exp_validity.py:
n_img images of six items; `item` uses all items with the binomial bound, `one` one random item per image,
`cluster` all items with the betting test. Risk of the selected policy is computed on 100k items.
Writes results_unit_sim.json."""
import json, sys, itertools, numpy as np, ccrc_rev as R, exp_validity as V
from multiprocessing import Pool
from exp_unit import bet_reject

def cell(cfg):
    (mu, n_img, sigma, arm), trials, seed = cfg; alpha, q, K = 0.10, 0.25, V.K
    b0 = V.calibrate_b0(mu, np.random.default_rng(0)); rng = np.random.default_rng(seed)
    ref = V.gen(100_000, sigma, np.random.default_rng(999), b0=b0)
    out = {k: dict(exc=0, ab=0, cov=0.) for k in ("item", "one", "cluster")}
    ks = R.k_start(alpha, R.DELTA, 1)
    for _ in range(trials):
        fit = V.gen(V.NFIT, sigma, rng, b0=b0); cal = V.gen(n_img * K, sigma, rng, b0=b0)
        gv = np.quantile(fit["v"], 1 - q) if arm == "repair" else np.inf
        for kind in out:
            n_u = n_img * K if kind == "item" else n_img
            thr = np.quantile(fit["s"], 1 - np.linspace(min(.9, max(.05, 1.5 * ks / n_u)), 1., V.GRID)); j = None
            if kind == "cluster":
                for i, t in enumerate(thr):
                    a = cal["s"] >= t; em = a | (cal["v"] >= gv); w = np.where(a, 1 - cal["ok"], 1 - cal["okr"]) * em
                    if bet_reject((w - alpha * em).reshape(n_img, K).mean(1), alpha, R.DELTA): j = i
                    else: break
            else:
                p = np.arange(n_img * K) if kind == "item" else np.arange(n_img) * K + rng.integers(0, K, n_img)
                j = R.fst(cal["s"][p], cal["ok"][p], thr, alpha, R.DELTA, rep_cal=cal["v"][p] >= gv, okr_cal=cal["okr"][p])
            if j is None: out[kind]["ab"] += 1; continue
            a = ref["s"] >= thr[j]; em = a | (ref["v"] >= gv); k = em.sum()
            e = (np.where(a, 1 - ref["ok"], 1 - ref["okr"]) * em).sum()
            out[kind]["exc"] += e > alpha * k; out[kind]["cov"] += k / len(em)
    return f"{mu}|{n_img}|{sigma}|{arm}", {k: {m: v / trials for m, v in d.items()} for k, d in out.items()}

if __name__ == "__main__":
    T = int(sys.argv[1]); cf = list(itertools.product((.15, .25), (150, 450), (0., 1., 2.), ("filter", "repair")))
    with Pool(4) as p: r = dict(p.imap_unordered(cell, [(c, T, 500 + i) for i, c in enumerate(cf)]))
    json.dump(r, open("results_unit_sim.json", "w"), indent=1)
    for k in sorted(r): print(k, {a: tuple(round(x, 3) for x in b.values()) for a, b in r[k].items()})
