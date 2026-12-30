"""Sensitivity to the two photographs that AMBER contains twice (exp_overlap.py: AMBER_859 = AMBER_979, AMBER_903 = AMBER_956).
Every analysis merges each pair (ccrc_rev.AMBER_DUP). Here the original identifiers are kept, so that a duplicated photograph can
fall into two folds: the gate selection and the comparison are rerun, item-level and one question per image, thirds of the images.
Writes results_origid.json."""
import os; os.environ["CCRC_MERGE"] = "0"
import json, exp_unit as U, ccrc_rev as R
from multiprocessing import Pool

def job(a_):
    name, a, kind = a_; q = U.gate(U.DEV[name], a, "one", U.S[name].n_img, None) if kind == "one" else R.external_gate_matched(U.S[U.DEV[name]], a, U.S[name].n // 3)
    run = R.Runner(U.S[name], R.Mode()); return f"{name}|{kind}|{a}", dict(q=q, **{x: U.summ(U.one_run(run, a, kind, x, q, U.NMAX[name]), a) for x in U.ARMS})

if __name__ == "__main__":
    assert U.S["AMBER(d) LLaVA"].n_img == 957
    with Pool(4) as p: out = dict(p.map(job, [(n, a, k) for n in R.MAIN for a in U.ALPHAS for k in ("item", "one")], chunksize=1))
    json.dump(out, open("results_origid.json", "w"), indent=1); M = json.load(open("results_unit.json"))
    for k, v in out.items():
        n, kind, a = k.split("|"); m = M[f"{n}|thirds|{kind}|{a}"]
        print(k, "q", m["q"], v["q"], " ".join(f"{x}:{m[x]['cov']*100:.1f}->{v[x]['cov']*100:.1f}" for x in U.ARMS))
