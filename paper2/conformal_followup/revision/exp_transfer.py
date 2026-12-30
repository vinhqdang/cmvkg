"""Transferring the score and then recalibrating on the target benchmark. The score model, the threshold grid and the gate come from
the source benchmark; the target supplies only the calibration and test folds. Calibration uses one question per image (the sample
Theorem 1 covers) and, for comparison, all questions pooled. Writes results_transfer.json."""
import json, numpy as np, ccrc_rev as R, exp_unit as U
from multiprocessing import Pool
MODE = R.Mode(); QI = json.load(open("results_main.json"))
JOBS = [(t, U.DEV[t], a, k) for t in ("AMBER(d) LLaVA", "POPE-3000 LLaVA", "POPE-adv LLaVA", "POPE-adv Qwen2-VL", "POPE-adv LLaVA+VCD") for a in U.ALPHAS for k in ("one", "item")]

class Moved:
    """A Runner whose score and reference scores are fixed on the source benchmark."""
    def __init__(self, dev, tgt, reps=R.REPS):
        X = dev.features("impute"); s = R.predict(R.fit_logistic(X, dev.ok), tgt.features("impute")); ref = np.empty(dev.n)
        uniq, inv = np.unique(dev.img, return_inverse=True); f = (np.random.default_rng(3).permutation(len(uniq)) % MODE.k_folds)[inv]
        for k in range(MODE.k_folds): ref[f == k] = R.predict(R.fit_logistic(X[f != k], dev.ok[f != k]), X[f == k])
        self.S, self.mode, self.splits = tgt, MODE, R.make_splits(tgt, reps, 0, "image"); self.scores, self.refs = [s] * reps, [ref] * reps

def job(j):
    tgt, src, a, kind = j; T, D = U.S[tgt], U.S[src]
    q = U.gate(src, a, "one", T.n_img, None) if kind == "one" else QI[f"{tgt}|all|{a}"]["ext"]["q_ext"]
    gv = np.inf if q is None else np.quantile(D.m[D.m >= 0], 1 - q); old = R.Region.__init__
    def init(self, *z): old(self, *z); self.gv = gv                       # the gate VALUE is read off the source benchmark
    R.Region.__init__ = init; run = Moved(D, T); out = dict(q=q, src=src)
    for arm in U.ARMS: out[arm] = U.summ(U.one_run(run, a, kind, arm, q, U.NMAX[tgt]), a)
    R.Region.__init__ = old; return f"{tgt}|{kind}|{a}", out

if __name__ == "__main__":
    with Pool(4) as p: out = dict(p.map(job, JOBS, chunksize=1))
    json.dump(out, open("results_transfer.json", "w"), indent=1)
    for k, v in out.items(): print(k, "q", v["q"], " ".join(f"{x}: {v[x]['cov']*100:.1f} ({v[x]['abort']*100:.0f}) exc {(v[x]['exc'] or 0)*(1-v[x]['abort']):.3f} img {(v[x]['exci'] or 0)*(1-v[x]['abort']):.3f}" for x in U.ARMS))
