"""Newer models on the large COCO study; plan in ../colab_exp20_newer_models.py, protocol identical to exp_large.py.
Usage: exp_newer.py main | boot B RS.  Reads ../coco_large_{ov25,qwen35,qwen38}.jsonl (those that are complete) and the
OWLv2 scores in ../coco_large_llava.jsonl; writes results_newer.json / results_newer_boot.json."""
import json, os, sys, numpy as np, ccrc_rev as R, exp_large as E
from multiprocessing import Pool
E.AL = (0.05, 0.10); FILES = {"LLaVA-OV-2.5": "ov25", "Qwen3.5-9B": "qwen35", "Qwen3.8-27B": "qwen38"}
def settings():
    plan = json.load(open("coco_large_questions.json"))["rows"]; owl = [r["owl"] for r in E.load("coco_large_llava.jsonl")]; out = {}
    for name, k in FILES.items():
        if not os.path.exists(os.path.join(R.ROOT, f"coco_large_{k}.jsonl")): continue
        X = E.load(f"coco_large_{k}.jsonl"); assert [[r["img"], r["obj"], r["gold"]] for r in X] == plan
        p = [r["p"] for r in X]; S = R.Setting(name, p, [int(v >= .5) for v in p], [r["gold"] for r in X], owl, [str(r["img"]) for r in X], [r["obj"] for r in X])
        out[name] = (R.take(S, np.arange(3000)), R.take(S, np.arange(3000, 6000)))
    return out
if __name__ == "__main__":
    E.D = settings()
    if sys.argv[1] == "main":
        with Pool(4) as p: res = dict(p.map(E.main_job, [(n, a) for n in E.D for a in E.AL]))
        json.dump(res, open("results_newer.json", "w"), indent=1)
        for k, c in res.items():
            print(k, "mu %.3f det %.3f q %s" % (c["mu"], c["det_err"], c["q"]), {x: (round(100 * c[x]["cov"], 1), round(100 * c[x]["abort"], 1), round(c[x]["risk"] or 0, 3), c[x]["exc"]) for x in E.ARMS}, {x: round(y, 2) for x, y in c["gain"].items()})
    else:
        E.M = json.load(open("results_newer.json")); B, RS = int(sys.argv[2]), int(sys.argv[3]); acc = {}
        with Pool(4) as p:
            for o in p.imap_unordered(E.boot_job, [(n, b, RS) for n in E.D for b in range(B)], chunksize=4):
                for k, g in o: acc.setdefault(k, []).append(g)
        res = {k: E.bootsum(v, RS) for k, v in acc.items()}
        json.dump(res, open("results_newer_boot.json", "w"), indent=1); print(json.dumps(res))
