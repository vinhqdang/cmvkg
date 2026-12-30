"""Large COCO study (one question per image). Plan fixed in make_coco_large.py: the external gate is the candidate with the
highest mean coverage on the 3000 development images; it is applied unchanged to the 3000 evaluation images.
Usage: exp_large.py main | boot B RS.  Reads ../coco_large_{llava,qwen}.jsonl; writes results_large.json / results_large_boot.json."""
import json, os, sys, time, numpy as np, ccrc_rev as R, exp_unit as U
from multiprocessing import Pool
Q = (0.05, 0.10, 0.25, 0.50); AL = (0.10, 0.15); ARMS = U.ARMS
load = lambda f: [json.loads(l) for l in open(os.path.join(R.ROOT, f))]
def settings():
    L = load("coco_large_llava.jsonl"); W = load("coco_large_qwen.jsonl"); owl = [r["owl"] for r in L]; out = {}
    plan = json.load(open("coco_large_questions.json"))["rows"]
    for name, X in (("LLaVA", L), ("Qwen2-VL", W)):
        assert [[r["img"], r["obj"], r["gold"]] for r in X] == plan
        p = [r["p"] for r in X]; S = R.Setting(name, p, [int(v >= .5) for v in p], [r["gold"] for r in X], owl, [str(r["img"]) for r in X], [r["obj"] for r in X])
        out[name] = (R.take(S, np.arange(3000)), R.take(S, np.arange(3000, 6000)))
    return out
def arms(S, a, q, reps, seed):
    run = R.Runner(S, R.Mode(), reps=reps, seed=seed); return {x: U.one_run(run, a, "one", x, q, 1) for x in ARMS}
def main_job(j):
    name, a = j; dev, ev = D[name]; run = R.Runner(dev, R.Mode(), reps=400, seed=1)
    dc = {str(q): float(np.mean([r["cov"] for r in U.one_run(run, a, "one", "filter" if q is None else "ccrc", q, 1)])) for q in (None,) + Q}
    q = max((None,) + Q, key=lambda k: (dc[str(k)], k is None)); res = arms(ev, a, q, 400, 0)
    c = {x: U.summ(r, a) for x, r in res.items()}; v = {x: 100 * np.array([r["cov"] for r in res[x]]) for x in ARMS}
    c.update(q=q, dev_cov=dc, mu=float(1 - ev.ok.mean()), det_err=float(1 - ev.okr.mean()), gain={f"{x}-{y}": float((v[x] - v[y]).mean()) for x, y in PAIRS})
    c["sensitivity"] = {str(g): {x: U.summ(r, a) for x, r in arms(ev, a, g, 400, 0).items()} for g in Q}
    return f"{name}|{a}", c
PAIRS = (("ccrc", "filter"), ("confirm", "filter"), ("ccrc", "confirm"))
def boot_job(j):
    name, b, RS = j; T = U.resample(D[name][1], np.random.default_rng([777, b])); out = []
    for a in AL:
        r = arms(T, a, M[f"{name}|{a}"]["q"], RS, b); m = {x: 100 * np.mean([z["cov"] for z in r[x]]) for x in ARMS}
        out.append((f"{name}|{a}", {f"{x}-{y}": float(m[x] - m[y]) for x, y in PAIRS} | {f"rel:{x}-{y}": float(100 * (m[x] - m[y]) / (100 - m[y])) if m[y] < 100 else 0. for x, y in PAIRS} | {"ab_" + x: float(np.mean([z["abort"] for z in r[x]])) for x in ARMS}))
    return out
def bootsum(v, RS):
    """Percentile intervals over bootstrap datasets; share of all splits, and of datasets with any split, that abort."""
    P = [f"{x}-{y}" for x, y in PAIRS] + [f"rel:{x}-{y}" for x, y in PAIRS];   # rel: relative reduction of abstention, in %
    r = {d: dict(lo=float(np.percentile([g[d] for g in v], 2.5)), hi=float(np.percentile([g[d] for g in v], 97.5)), mean=float(np.mean([g[d] for g in v]))) for d in P}
    return r | dict(B=len(v), RS=RS, abort={x: float(np.mean([g["ab_" + x] for g in v])) for x in ARMS}, any_abort={x: float(np.mean([g["ab_" + x] > 0 for g in v])) for x in ARMS})
if __name__ == "__main__":
    D = settings()
    if sys.argv[1] == "main":
        with Pool(4) as p: res = dict(p.map(main_job, [(n, a) for n in D for a in AL]))
        json.dump(res, open("results_large.json", "w"), indent=1)
        for k, c in res.items():
            print(k, "mu %.3f det %.3f q %s" % (c["mu"], c["det_err"], c["q"]), {x: (round(100 * c[x]["cov"], 1), round(100 * c[x]["abort"], 1), round(c[x]["risk"] or 0, 3), c[x]["exc"]) for x in ARMS}, {x: round(y, 2) for x, y in c["gain"].items()})
    else:
        M = json.load(open("results_large.json")); B, RS = int(sys.argv[2]), int(sys.argv[3]); acc = {}
        with Pool(4) as p:
            for o in p.imap_unordered(boot_job, [(n, b, RS) for n in D for b in range(B)], chunksize=4):
                for k, g in o: acc.setdefault(k, []).append(g)
        res = {k: bootsum(v, RS) for k, v in acc.items()}
        json.dump(res, open("results_large_boot.json", "w"), indent=1); print(json.dumps(res))
