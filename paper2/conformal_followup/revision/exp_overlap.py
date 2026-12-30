"""Photograph overlap between POPE (adversarial split, 500 images) and AMBER (957 used / 1004 total).

Images: POPE = COCO val2014 (fetched from images.cocodataset.org by `image_source`);
        AMBER = the HF archive stzhao/amber AMBER.zip, or a directory of AMBER_*.jpg (--amber-dir).
        The reported run used --amber-dir with the images of the public copy ferrophile/AMBER (same 1004 images, same queries).
        AMBER's own provenance (arXiv 2311.07397, Appendix A.1.1): MS-COCO 2014 *test* set and Unsplash.

Per image: exact file sha256; decoded-pixel sha256 (256x256 RGB); 64-bit pHash and dHash of the image and
its horizontal mirror; 64x64 grayscale thumbnail (mirror too) for Pearson verification.
Cross pairs: min Hamming over {orig,mirror}x{orig,mirror}; candidates pHash<=10 or dHash<=10; top-20 per hash
verified by max Pearson over the same four orientations. A pair is "shared" iff pixel hash matches, or it is a
candidate AND Pearson >= 0.95 (threshold fixed before running). Positive control: 100 POPE images re-encoded
(50% resize + JPEG q60) and cropped (2.5% off each edge); recall = share of transforms whose own original is a
candidate under the same rule. Within-set duplicates are reported for POPE and AMBER.

Usage: python3 -I exp_overlap.py WORK_DIR [--amber-dir DIR | --amber-zip ZIP]
Output: revision/results_overlap.json (if AMBER cannot be read, cross-set fields are null and `status` says why).
"""
import json, os, io, sys, glob, hashlib, zipfile, urllib.request, pickle, argparse
import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
HAM_T, CORR_T, CTRL_N, TOPK = 10, 0.95, 100, 20
AMBER_URL = "https://huggingface.co/datasets/stzhao/amber/resolve/main/AMBER.zip"

ap = argparse.ArgumentParser()
ap.add_argument("work"); ap.add_argument("--amber-dir"); ap.add_argument("--amber-zip")
A = ap.parse_args()
os.makedirs(A.work, exist_ok=True)
J = lambda f: json.load(open(os.path.join(ROOT, f)))

# ---- image sets (ids as recorded by attach_image_ids.py) ----
ids = json.load(open(os.path.join(HERE, "image_ids.json")))
POPE_USED = sorted(set(ids["raw_scores.json"]) | set(J("exp16_pope_ext.json")["image_source"]))
AMBER_USED = sorted(set(ids["exp12_amber_all.json"]) | set(J("exp17_amber_ext.json")["image"]))
assert len(POPE_USED) == 500 and len(AMBER_USED) == 957, (len(POPE_USED), len(AMBER_USED))

def log(*a): print(*a, flush=True)

def fetch_pope(name):
    p = os.path.join(A.work, "pope_img", name + ".jpg")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        urllib.request.urlretrieve(f"http://images.cocodataset.org/val2014/{name}.jpg", p)
    return open(p, "rb").read()

# ---- AMBER byte source: directory, zip, or HF archive ----
def amber_source():
    if A.amber_dir:
        return {os.path.basename(p): (lambda p=p: open(p, "rb").read()) for p in glob.glob(os.path.join(A.amber_dir, "**", "*.jpg"), recursive=True)}, None
    zp = A.amber_zip or os.path.join(A.work, "amber_zip", "AMBER.zip")
    if not os.path.exists(zp):
        os.makedirs(os.path.dirname(zp), exist_ok=True)
        try:
            urllib.request.urlretrieve(AMBER_URL, zp)
        except Exception as e:
            return None, f"AMBER archive not downloadable: {AMBER_URL}: {e}"
    try:
        z = zipfile.ZipFile(zp)
    except zipfile.BadZipFile:
        return None, f"AMBER archive at {zp} is not a zip (host returned an error page)"
    names = {os.path.basename(n): n for n in z.namelist() if n.lower().endswith(".jpg")}
    return {k: (lambda n=n: z.read(n)) for k, n in names.items()}, None

# ---- features ----
def decode(src):
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    im.draft("RGB", (512, 512))          # cheap DCT down-scaling for very large JPEGs (same path for all)
    return im.convert("RGB")

def zn(x):
    x = x - x.mean(); n = np.linalg.norm(x)
    return x / n if n > 0 else x

def feats(raw_bytes, im=None):
    rgb = im if im is not None else decode(raw_bytes)
    out = {"file": hashlib.sha256(raw_bytes).hexdigest() if raw_bytes is not None else None,
           "pix": hashlib.sha256(np.asarray(rgb.resize((256, 256), Image.BILINEAR)).tobytes()).hexdigest()}
    ph, dh, th = [], [], []
    for v in (rgb, rgb.transpose(Image.FLIP_LEFT_RIGHT)):
        g = v.convert("L")
        d = dctn(np.asarray(g.resize((32, 32), Image.BILINEAR), float), type=2, norm="ortho")[:8, :8]
        ph.append((d > np.median(d)).ravel())
        s = np.asarray(g.resize((9, 8), Image.BILINEAR), float)
        dh.append((s[:, 1:] > s[:, :-1]).ravel())
        th.append(zn(np.asarray(g.resize((64, 64), Image.BILINEAR), float).ravel()))
    out.update(ph=np.array(ph), dh=np.array(dh), th=np.array(th, np.float32))
    return out

CACHE = os.path.join(A.work, "feats.pkl")
F = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
def get(key, fn):
    if key not in F:
        F[key] = fn()
    return F[key]

# ---- POPE ----
log("[pope] features")
for n in POPE_USED:
    get("POPE/" + n, lambda n=n: feats(fetch_pope(n)))

# ---- AMBER ----
amb_src, amb_err = amber_source()
AMBER_ALL = sorted(amb_src) if amb_src else []
if amb_src:
    log(f"[amber] {len(AMBER_ALL)} jpgs available; hashing")
    for n in AMBER_ALL:
        get("AMBER/" + n, lambda n=n: feats(amb_src[n]()))
pickle.dump(F, open(CACHE, "wb"))

def stack(prefix, names):
    ks = [prefix + n for n in names]
    return names, np.stack([F[k]["ph"] for k in ks]), np.stack([F[k]["dh"] for k in ks]), \
        np.stack([F[k]["th"] for k in ks]), [F[k]["pix"] for k in ks], [F[k]["file"] for k in ks]

def ham_min(X, Y):
    best = None
    for i in range(2):
        for j in range(2):
            h = (X[:, None, i, :] != Y[None, :, j, :]).sum(-1)
            best = h if best is None else np.minimum(best, h)
    return best

def corr_max(X, Y):
    return np.max([X[:, i, :] @ Y[:, j, :].T for i in range(2) for j in range(2)], axis=0)

def pair_corr(a, b):
    return max(float(F[a]["th"][i] @ F[b]["th"][j]) for i in range(2) for j in range(2))

def pair_ham(a, b, key):
    return min(int((F[a][key][i] != F[b][key][j]).sum()) for i in range(2) for j in range(2))

R = {"thresholds": {"hamming_candidate": HAM_T, "pearson_verify": CORR_T, "top_k": TOPK},
     "sets": {"POPE_adversarial_used": len(POPE_USED), "AMBER_used_957": len(AMBER_USED)},
     "amber_source_status": amb_err or ("ok" if amb_src else "no AMBER images supplied")}

# within-set duplicates (POPE always; AMBER when available)
def within(prefix, names):
    names, P, D, T, pix, fil = stack(prefix, names)
    hp = ham_min(P, P); hd = ham_min(D, D); np.fill_diagonal(hp, 99); np.fill_diagonal(hd, 99)
    iu = np.triu_indices(len(names), 1)
    cand = np.where((hp[iu] <= HAM_T) | (hd[iu] <= HAM_T))[0]
    pixd = sum(1 for i, j in zip(*iu) if pix[i] == pix[j])
    fild = sum(1 for i, j in zip(*iu) if fil[i] == fil[j])
    cc = corr_max(T, T)
    out = {"n": len(names), "pixel_sha_dup_pairs": int(pixd), "file_sha_dup_pairs": int(fild),
           "min_pHash": int(hp[iu].min()), "min_dHash": int(hd[iu].min()),
           "candidate_pairs": int(len(cand)), "candidate_pairs_verified_r>=0.95": int(sum(cc[iu][cand] >= CORR_T)),
           "max_pearson_nonidentical_pairs": float(np.max(cc[iu]))}
    return out

R["within_POPE"] = within("POPE/", POPE_USED)
if amb_src:
    R["within_AMBER_all"] = within("AMBER/", AMBER_ALL)
    R["within_AMBER_used957"] = within("AMBER/", [n for n in AMBER_USED if n in amb_src])

# ---- cross-set POPE x AMBER ----
if amb_src:
    pn, P, D, T, ppix, pfil = stack("POPE/", POPE_USED)
    an, Q, E, U, apix, afil = stack("AMBER/", AMBER_ALL)
    used_mask = np.array([n in set(AMBER_USED) for n in an])
    hp, hd, cc = ham_min(P, Q), ham_min(D, E), corr_max(T, U)
    hmin = np.minimum(hp, hd)
    pix_eq = np.array([[ppix[i] == apix[j] for j in range(len(an))] for i in range(len(pn))])
    fil_eq = np.array([[pfil[i] == afil[j] for j in range(len(an))] for i in range(len(pn))])
    cand = (hp <= HAM_T) | (hd <= HAM_T)
    shared = pix_eq | (cand & (cc >= CORR_T))

    def cross_block(m):
        sub = np.ix_(np.arange(len(pn)), np.where(m)[0])
        return {"pairs": int(hp[sub].size), "min_pHash": int(hp[sub].min()), "min_dHash": int(hd[sub].min()),
                "pHash_le10": int((hp[sub] <= HAM_T).sum()), "dHash_le10": int((hd[sub] <= HAM_T).sum()),
                "either_le10": int(cand[sub].sum()), "pixel_sha_matches": int(pix_eq[sub].sum()),
                "file_sha_matches": int(fil_eq[sub].sum()), "candidates_verified_r>=0.95": int((cand & (cc >= CORR_T))[sub].sum()),
                "shared_pairs": int(shared[sub].sum()),
                "median_min_hamming": float(np.median(hmin[sub])), "p1_min_hamming": float(np.percentile(hmin[sub], 1))}
    R["cross_POPE_x_AMBER_used957"] = cross_block(used_mask)
    R["cross_POPE_x_AMBER_all"] = cross_block(np.ones(len(an), bool))

    def top(M, key, k=TOPK):
        o = np.argsort(M, axis=None)[:k]
        rows = []
        for f in o:
            i, j = np.unravel_index(f, M.shape)
            a, b = pn[i], an[j]
            rows.append({"POPE": a, "AMBER": b, "pHash": int(hp[i, j]), "dHash": int(hd[i, j]),
                         "pearson": round(float(cc[i, j]), 4), "pixel_match": bool(pix_eq[i, j]),
                         "amber_in_used957": bool(used_mask[j]), "ranked_by": key})
        return rows
    R["closest_pairs"] = {"pHash": top(hp, "pHash"), "dHash": top(hd, "dHash")}
    shared_ids = [{"POPE": pn[i], "AMBER": an[j], "pixel_match": bool(pix_eq[i, j]), "pearson": round(float(cc[i, j]), 4),
                   "pHash": int(hp[i, j]), "dHash": int(hd[i, j])} for i, j in zip(*np.where(shared))]
    R["shared_images"] = shared_ids

    # contact sheet of the 10 closest pairs by min(pHash,dHash), pearson as tie-break
    order = sorted(zip(*np.where(np.ones_like(hmin, bool))), key=lambda ij: (hmin[ij], -cc[ij]))[:10]
    tile, pad = 260, 24
    sheet = Image.new("RGB", (2 * tile + 40, len(order) * (tile + pad)), "white")
    dr = ImageDraw.Draw(sheet)
    for r, (i, j) in enumerate(order):
        y = r * (tile + pad)
        for c, src in enumerate([decode(fetch_pope(pn[i][:]) ), decode(amb_src[an[j]]())]):
            sheet.paste(src.resize((tile, tile)), (c * (tile + 40), y + pad))
        dr.text((4, y + 4), f"{r+1}  POPE {pn[i]} | AMBER {an[j]}  pH={hp[i,j]} dH={hd[i,j]} r={cc[i,j]:.3f}", fill="black")
    sheet.save(os.path.join(A.work, "contact_sheet_closest10.png"))
    log("[cross] contact sheet", os.path.join(A.work, "contact_sheet_closest10.png"))
else:
    R["cross_POPE_x_AMBER_used957"] = None; R["cross_POPE_x_AMBER_all"] = None
    R["closest_pairs"] = None; R["shared_images"] = None

# ---- positive control: POPE originals, re-encoded and cropped ----
rng = np.random.default_rng(0)
ctrl_names = [POPE_USED[i] for i in sorted(rng.choice(len(POPE_USED), CTRL_N, replace=False))]
pn, P, D, _, _, _ = stack("POPE/", POPE_USED)
pidx = {n: i for i, n in enumerate(pn)}
ctrl = {"reencode_50pct_jpeg_q60": [], "crop_2.5pct_each_edge": []}
for n in ctrl_names:
    im = decode(fetch_pope(n)); w, h = im.size
    rs = im.resize((w // 2, h // 2), Image.BILINEAR); buf = io.BytesIO(); rs.save(buf, "JPEG", quality=60)
    cx, cy = round(0.025 * w), round(0.025 * h)
    variants = {"reencode_50pct_jpeg_q60": feats(buf.getvalue()),
                "crop_2.5pct_each_edge": feats(None, im.crop((cx, cy, w - cx, h - cy)))}
    own = pidx[n]
    for k, v in variants.items():
        ph = np.array(v["ph"]); dh = np.array(v["dh"])
        hp_own = min(int((ph[i] != P[own, j]).sum()) for i in range(2) for j in range(2))
        hd_own = min(int((dh[i] != D[own, j]).sum()) for i in range(2) for j in range(2))
        hp_all = ham_min(ph[None], P)[0]; hd_all = ham_min(dh[None], D)[0]
        other = (np.minimum(hp_all, hd_all) <= HAM_T); other[own] = False
        ctrl[k].append({"name": n, "pHash": hp_own, "dHash": hd_own,
                        "recovered": bool(min(hp_own, hd_own) <= HAM_T),
                        "pearson": round(float(max(float(v["th"][i] @ F["POPE/" + n]["th"][j]) for i in range(2) for j in range(2))), 4),
                        "other_POPE_candidates": int(other.sum())})
R["control"] = {k: {"n": len(v), "recall_pHash_or_dHash_le10": sum(r["recovered"] for r in v) / len(v),
                    "recall_pHash_le10": sum(r["pHash"] <= HAM_T for r in v) / len(v),
                    "recall_dHash_le10": sum(r["dHash"] <= HAM_T for r in v) / len(v),
                    "median_min_distance": float(np.median([min(r["pHash"], r["dHash"]) for r in v])),
                    "max_min_distance": int(max(min(r["pHash"], r["dHash"]) for r in v)),
                    "false_candidates_vs_other_POPE": int(sum(r["other_POPE_candidates"] for r in v)),
                    "pearson_median": float(np.median([r["pearson"] for r in v]))} for k, v in ctrl.items()}
R["control_rows"] = {k: v for k, v in ctrl.items()}

out = os.path.join(HERE, "results_overlap.json")
json.dump(R, open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
log("wrote", out)
