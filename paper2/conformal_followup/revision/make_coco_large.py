"""Question set of the large COCO study: one yes/no object question per image, so questions are i.i.d. units.

Images: COCO val2014 images with at least three annotated object categories, excluding the 500 images of POPE.
Question: a fair coin decides present/absent. Present: uniform over the annotated categories. Absent: uniform over the
three absent categories that co-occur most often (over val2014) with the annotated ones, as in POPE's adversarial split.
A random permutation (seed 20261229) gives 3000 development images (external gate only) and 3000 evaluation images.

Analysis fixed before any model output was seen:
  * calibrator `one`, thirds, 400 splits, alpha in {0.10, 0.15}, delta = 0.10, same score and policies as the paper;
  * candidate gates {none, 0.05, 0.10, 0.25, 0.50}; the gate is the candidate with the highest mean coverage on the
    development images (ties go to filtering) and is applied unchanged to the evaluation images;
  * reported whatever the outcome: coverage, abort, risk, exceedance, CCRC-filter, CCRC-confirm, 300 x 20 bootstrap.
Usage: make_coco_large.py instances_val2014.json"""
import json, sys, numpy as np
d = json.load(open(sys.argv[1])); names = {c["id"]: c["name"] for c in d["categories"]}; cid = sorted(names); ix = {c: i for i, c in enumerate(cid)}
ids = np.array(sorted(i["id"] for i in d["images"])); row = {i: k for k, i in enumerate(ids)}; P = np.zeros((len(ids), len(cid)), bool)
for a in d["annotations"]: P[row[a["image_id"]], ix[a["category_id"]]] = True
co = P.astype(int).T @ P.astype(int); np.fill_diagonal(co, 0)
import ccrc_rev as R
pope = {int(str(x).split("_")[-1]) for x in np.unique(R.load_settings()["POPE-3000 LLaVA"].img)}; assert len(pope) == 500 and pope <= set(ids.tolist())
ok = [k for k in range(len(ids)) if P[k].sum() >= 3 and int(ids[k]) not in pope]; rng = np.random.default_rng(20261229)
rows = []
for k in rng.permutation(ok)[:6000]:
    pres = np.flatnonzero(P[k]); gold = int(rng.random() < .5)
    if gold: o = rng.choice(pres)
    else: sc = np.where(P[k], -1, co[pres].sum(0)); o = rng.choice(np.argsort(-sc, kind="stable")[:3])
    rows.append([int(ids[k]), names[cid[o]], gold])
json.dump(dict(eligible=len(ok), seed=20261229, n_dev=3000, rows=rows), open("coco_large_questions.json", "w"), separators=(",", ":"))
print("eligible", len(ok), "present", np.mean([r[2] for r in rows]), rows[:3], len({r[0] for r in rows}))
