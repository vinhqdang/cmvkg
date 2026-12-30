"""Tables, forest figure and caption statistics added for the Array revision, built from results_unit*.json,
results_transfer.json, results_origid.json and exp14_monotonicity.json. Writes ../manuscript_array/."""
import json, os, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(H, "..", "manuscript_array"); L = lambda f: json.load(open(os.path.join(H, f)))
U, B, B0, S = L("results_unit.json"), L("results_unit_boot.json"), L("results_bootstrap.json"), L("results_unit_sim.json")
NAMES = ["POPE-1500 LLaVA", "POPE-3000 LLaVA", "POPE-adv LLaVA", "POPE-adv Qwen2-VL", "POPE-adv LLaVA+VCD", "AMBER(d) LLaVA"]
short = lambda n: n.replace(" L", ", L").replace(" Q", ", Q")
sg = lambda x: f"{x:+.1f}".replace("-0.0", "+0.0").replace("-", "$-$")
def ab(x):
    """Abort rate in per cent; a rate that is not exactly 0 or 100 is never printed as 0 or 100."""
    r = f"{x*100:.0f}"; return "$<$1" if r == "0" and x > 0 else "$>$99" if r == "100" and x < 1 else r
cv = lambda c: f"{c['cov']*100:.1f} ({ab(c['abort'])})"
ue = lambda c: f"{(c['exc'] or 0)*(1-c['abort']):.2f}"          # exceedance with aborts counted as compliant
AL = ("0.1", "0.15")
def ci(k, d): b = B[k][d]; return f"[{sg(b['lo'])}, {sg(b['hi'])}]"
def tab(name, cols, head, rows):
    if rows[-1] == "\\addlinespace": rows = rows[:-1]
    open(os.path.join(M, "tables", name + ".tex"), "w").write(f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
def body(f):
    r = []
    for n in NAMES:
        for a in AL: r.append(f"{short(n) if a == '0.1' else ''} & {float(a):.2f} & " + f(n, a) + "\\\\")
        r.append("\\addlinespace")
    return r

def f(n, a):
    k = f"{n}|thirds|one|{a}"; c = U[k]; q = c["q"]
    return (f"{c['n_cal_img']:.0f} & {'none' if q is None else q} & {cv(c['filter'])} & {cv(c['confirm'])} & {cv(c['ccrc'])} & {sg(c['gain_cov']['ccrc-filter'])} {ci(k,'ccrc-filter')} & "
            f"{ue(c['filter'])} / {ue(c['ccrc'])}")
tab("unit_main", "lcrccccccc"[:9], "Setting & $\\alpha$ & units & $q$ & Filter & Confirm only & CCRC & CCRC $-$ filter [95\\% CI] & exceedance", body(f))

def f(n, a):
    out = []
    for kind in ("item", "one"):
        k = f"{n}|thirds|{kind}|{a}"; c = U[k]; g = c["gain_cov"]; x = c["ccrc"]
        out += [str(c["q"]) if c["q"] is not None else "none", sg(g["confirm-filter"]), f"{sg(g['ccrc-confirm'])} {ci(k,'ccrc-confirm')}", f"{100*x['changed']/x['n']:.2f}" if x["n"] else "--"]
    return " & ".join(out)
tab("confirm", "lccccccccc", " & & \\multicolumn{4}{c}{All questions (item-level)} & \\multicolumn{4}{c}{One question per image}\\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n"
    "Setting & $\\alpha$ & $q$ & confirm $-$ filter & CCRC $-$ confirm [95\\% CI] & changed & $q$ & confirm $-$ filter & CCRC $-$ confirm [95\\% CI] & changed", body(f))

def f(n, a):
    out = []
    for al in ("thirds", "calhalf"):
        for kind in ("one", "cluster"):
            c = U[f"{n}|{al}|{kind}|{a}"]; out.append(f"{cv(c['filter'])} & {cv(c['ccrc'])} & {sg(c['gain_cov']['ccrc-filter'])}")
    return " & ".join(out)
tab("unit_power", "lc" + "ccc" * 4, " & & \\multicolumn{6}{c}{One third of the images calibrate} & \\multicolumn{6}{c}{One half of the images calibrate}\\\\\n\\cmidrule(lr){3-8}\\cmidrule(lr){9-14}\n"
    " & & \\multicolumn{3}{c}{one question} & \\multicolumn{3}{c}{all, image-level test} & \\multicolumn{3}{c}{one question} & \\multicolumn{3}{c}{all, image-level test}\\\\\n"
    "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\\cmidrule(lr){12-14}\nSetting & $\\alpha$" + " & Filter & CCRC & gain" * 4, body(f))

rows = []; n = "AMBER(d) LLaVA"
for kind, lab in (("item", "all questions, item-level (theorem does not apply)"), ("one", "one uniform question per image"), ("cluster", "all questions, image-level test"), ("one_sz", "one question, image kept w.p.\\ $N/N_{\\max}$")):
    for a in AL:
        c = U[f"{n}|thirds|{kind}|{a}"]; r = f"{lab if a == '0.1' else ''} & {dict(item='question', one='image', cluster='image', one_sz='question')[kind] if a == '0.1' else ''} & {float(a):.2f}"
        for arm in ("filter", "ccrc"):
            x = c[arm]; r += f" & {ab(x['abort'])} & {x['cov']*100:.1f} / {x['covi']*100:.1f} & {x['risk']*100:.1f} / {x['riski']*100:.1f} & {x['exc']*(1-x['abort']):.2f} / {x['exci']*(1-x['abort']):.2f}"
        rows.append(r + "\\\\")
    rows.append("\\addlinespace")
tab("amber_weight", "llc" + "cccc" * 2, " & & & \\multicolumn{4}{c}{Filter} & \\multicolumn{4}{c}{CCRC}\\\\\n\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\nCalibration & target weighting & $\\alpha$" + " & ab & coverage & risk & exceedance" * 2, rows)

rows = []; icc = {"0.0": "0", "1.0": "0.08", "2.0": "0.26"}
for mu in ("0.15", "0.25"):
    for nc in ("150", "450"):
        for s in ("0.0", "1.0", "2.0"):
            r = f"{mu} & {nc} & {icc[s]}"
            for arm in ("filter", "repair"):
                for k in ("item", "one", "cluster"):
                    x = S[f"{mu}|{nc}|{s}|{arm}"][k]; r += f" & {x['exc']:.3f} ({x['cov']*100:.0f})"
            rows.append(r + "\\\\")
        rows.append("\\addlinespace")
tab("unit_sim", "ccc" + "ccc" * 2, " & & & \\multicolumn{3}{c}{Filter} & \\multicolumn{3}{c}{Repair, $q=0.25$}\\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n$\\mu$ & images & ICC" + " & all, binomial & one & all, image-level" * 2, rows)

# ---- large COCO study (one question per image), and newer models once their results exist
def large(R, BB, names, al, name):
    """Two stacked panels: coverage and gains; then risk, exceedance and changed answers."""
    A, C = [], []
    for n, lab in names:
        for i, a in enumerate(al):
            c, b = R[f"{n}|{a}"], BB[f"{n}|{a}"]; g = lambda d: f"{sg(c['gain'][d])} [{sg(b[d]['lo'])}, {sg(b[d]['hi'])}]"; x = c["ccrc"]; h = f"{lab if i == 0 else ''} & {float(a):.2f} & "; V = ("filter", "confirm", "ccrc")
            A.append(h + " & ".join(cv(c[y]) for y in V) + f" & {g('ccrc-filter')} & {g('confirm-filter')} & {g('ccrc-confirm')}\\\\")
            C.append(h + " & ".join(f"{100*c[y]['risk']:.2f}" for y in V) + " & " + " & ".join(f"{(c[y]['exc'] or 0)*(1-c[y]['abort']):.3f}" for y in V) + f" & {100*x['changed']/x['n']:.1f} & " + (f"{100*c['mu']:.1f}" if i == 0 else "") + "\\\\")
        A.append("\\addlinespace"); C.append("\\addlinespace")
    p = lambda cols, head, r: f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\\\\\n\\midrule\n" + "\n".join(r[:-1]) + "\n\\bottomrule\n\\end{tabular}"
    open(os.path.join(M, "tables", name + ".tex"), "w").write("\\begin{tabular}{@{}c@{}}\n" + p("lccccccc", "Model & $\\alpha$ & Filter & Confirm only & CCRC & CCRC $-$ filter & confirm $-$ filter & CCRC $-$ confirm", A) + "\\\\\n\\noalign{\\vskip 1em}\n"
        + p("lccccccccc", " & & \\multicolumn{3}{c}{mean test risk (\\%)} & \\multicolumn{3}{c}{exceedance} & changed & base\\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nModel & $\\alpha$ & Filter & Confirm & CCRC & Filter & Confirm & CCRC & (\\%) & error (\\%)", C) + "\n\\end{tabular}\n")
G, GB = L("results_large.json"), L("results_large_boot.json"); LN = (("LLaVA", "LLaVA-1.5-7B"), ("Qwen2-VL", "Qwen2-VL-2B"))
large(G, GB, LN, AL, "large")
if os.path.exists(os.path.join(H, "results_newer_boot.json")):
    X, XB = L("results_newer.json"), L("results_newer_boot.json"); large(X, XB, [(n, n) for n in dict.fromkeys(k.split("|")[0] for k in X)], ("0.05", "0.1"), "newer")
def rel(c, x, y): return 100 * (c[x]["cov"] - c[y]["cov"]) / (1 - c[y]["cov"])   # relative reduction of abstention, %
def four():
    """The four models at alpha = 0.10: coverage and gains; then abstention and its relative reduction."""
    P1, P2 = [], []
    for c, b, lab in [(G[f"{n}|0.1"], GB[f"{n}|0.1"], lab) for n, lab in LN] + [(X[f"{n}|0.1"], XB[f"{n}|0.1"], lab) for n, lab in (("LLaVA-OV-2.5", "LLaVA-OneVision-2.5-9B"), ("Qwen3.8-27B", "Qwen3.8-27B"))]:
        V = ("filter", "confirm", "ccrc"); ab = lambda d: f"{sg(c['gain'][d])} [{sg(b[d]['lo'])}, {sg(b[d]['hi'])}]"; rl = lambda x, y: f"{rel(c, x, y):.0f} [{b[f'rel:{x}-{y}']['lo']:.0f}, {b[f'rel:{x}-{y}']['hi']:.0f}]"
        P1.append(f"{lab} & {100*c['mu']:.1f} & " + " & ".join(f"{100*c[y]['cov']:.1f}" for y in V) + f" & {ab('ccrc-filter')} & {ab('ccrc-confirm')}\\\\")
        P2.append(f"{lab} & " + " & ".join(f"{100*(1-c[y]['cov']):.1f}" for y in V) + f" & {rl('ccrc', 'filter')} & {rl('ccrc', 'confirm')}\\\\")
    p = lambda cols, head, r: f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\\\\\n\\midrule\n" + "\n".join(r[:2]) + "\n\\addlinespace\n" + "\n".join(r[2:]) + "\n\\bottomrule\n\\end{tabular}"
    open(os.path.join(M, "tables", "four.tex"), "w").write("\\begin{tabular}{@{}c@{}}\n" + p("lcccccc", " & base & \\multicolumn{3}{c}{coverage (\\%)} & \\multicolumn{2}{c}{gain in coverage (points)}\\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\nModel & error (\\%) & Filter & Confirm only & CCRC & CCRC $-$ filter & CCRC $-$ confirm", P1)
        + "\\\\\n\\noalign{\\vskip 1em}\n" + p("lccccc", " & \\multicolumn{3}{c}{abstention (\\%)} & \\multicolumn{2}{c}{fewer abstentions with CCRC (\\%)}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\nModel & Filter & Confirm only & CCRC & than filter & than confirm only", P2) + "\n\\end{tabular}\n")
if os.path.exists(os.path.join(H, "results_newer_boot.json")): four()
rows = []
for n, lab in LN:
    for a in AL:
        c = G[f"{n}|{a}"]; z = c["sensitivity"]
        rows.append(f"{lab if a == '0.1' else ''} & {float(a):.2f} & " + " & ".join(f"{100*c['dev_cov'][k]:.1f}" for k in ("None", "0.05", "0.1", "0.25", "0.5")) + f" & {100*c['filter']['cov']:.1f} & " + " & ".join(f"{100*z[k]['ccrc']['cov']:.1f}" for k in ("0.05", "0.1", "0.25", "0.5")) + "\\\\")
tab("large_gate", "lc" + "c" * 10, " & & \\multicolumn{5}{c}{development images} & \\multicolumn{5}{c}{evaluation images}\\\\\n\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}\nModel & $\\alpha$" + " & filter & $q{=}0.05$ & $0.10$ & $0.25$ & $0.50$" * 2, rows)

# ---- COCO: what the substitutions do, averages per 1000 test items over the certifying splits
rows = []
for n, lab in LN:
    for a in AL:
        A = G[f"{n}|{a}"]["ccrc"]["acct"]; r = lambda k: f"{1000*A[k]/A['n']:.1f}"
        rows.append(f"{lab if a == '0.1' else ''} & {float(a):.2f} & {r('k_acc')} & {r('k_rep')} & {r('agree_right')} & {r('agree_wrong')} & {r('w2r')} & {r('r2w')} & {1000*(A['w2r']-A['r2w'])/A['n']:.1f} & {100*A['w2r']/A['changed']:.0f} & {r('fp_corr')} / {r('fp_tot')} & {r('fn_corr')} / {r('fn_tot')}\\\\")
tab("large_acct", "lc" + "c" * 10, " & & & & \\multicolumn{2}{c}{answer unchanged} & \\multicolumn{2}{c}{answer changed} & net & changes & FP errors & FN errors\\\\\n\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
    "Model & $\\alpha$ & accepted & repaired & correct & incorrect & wrong$\\to$right & right$\\to$wrong & corrected & right (\\%) & corrected / all & corrected / all", rows)

# ---- transfer of the score, and the original AMBER identifiers
X, O = L("results_transfer.json"), L("results_origid.json"); DS = {"AMBER(d) LLaVA": "AMBER", "POPE-3000 LLaVA": "POPE-3000"}
qf = lambda v: 'none' if v['q'] is None else v['q']
def transfer(targets, name):
    rows = []
    for t in targets:
        for a in AL:
            v, w = X[f"{t}|one|{a}"], X[f"{t}|item|{a}"]; ind = U[f"{t}|thirds|one|{a}"]["ccrc"]
            rows.append(f"{DS[v['src']] + ' $\\to$ ' + short(t) if a == '0.1' else ''} & {float(a):.2f} & {qf(v)} & {qf(w)} & {cv(v['filter'])} & {cv(v['confirm'])} & {cv(v['ccrc'])} & {v['ccrc']['exci']*(1-v['ccrc']['abort']) if v['ccrc']['abort'] < 1 else 0:.2f} & {cv(ind)} & {cv(w['filter'])} & {cv(w['ccrc'])}\\\\")
        rows.append("\\addlinespace")
    tab(name, "lccc" + "c" * 7, " & & & & \\multicolumn{4}{c}{one question per image} & in-domain & \\multicolumn{2}{c}{all questions pooled}\\\\\n\\cmidrule(lr){5-8}\\cmidrule(lr){10-11}\nSource $\\to$ target & $\\alpha$ & $q_{\\mathrm{one}}$ & $q_{\\mathrm{pooled}}$ & Filter & Confirm only & CCRC & exceedance & CCRC & Filter & CCRC", rows)
transfer(("AMBER(d) LLaVA", "POPE-3000 LLaVA"), "transfer"); transfer(("POPE-adv LLaVA", "POPE-adv Qwen2-VL", "POPE-adv LLaVA+VCD"), "transfer_small")
def f(n, a):
    out = []
    for kind in ("one", "item"):
        o, m = O[f"{n}|{kind}|{a}"], U[f"{n}|thirds|{kind}|{a}"]
        out += [f"{'none' if c['q'] is None else c['q']} & {cv(c['filter'])} & {cv(c['ccrc'])} & {sg(100*(c['ccrc']['cov']-c['filter']['cov']))}" for c in (m, o)]
    return " & ".join(out)
tab("origid", "lc" + "cccc" * 4, " & & \\multicolumn{8}{c}{one question per image} & \\multicolumn{8}{c}{all questions, item-level}\\\\\n\\cmidrule(lr){3-10}\\cmidrule(lr){11-18}\n & " + " & \\multicolumn{4}{c}{merged (primary)} & \\multicolumn{4}{c}{original identifiers}" * 2
    + "\\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-14}\\cmidrule(lr){15-18}\nSetting & $\\alpha$" + " & $q$ & Filter & CCRC & gain" * 4, body(f))

W_ = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
def unit_text(paper):
    """Which bootstrap intervals of the one-question gain lie above zero, in words, so that the text cannot go stale."""
    up = [(n, a) for n in NAMES for a in AL if B[f"{n}|thirds|one|{a}"]["ccrc-filter"]["lo"] > 0.05]; d = {}
    for n, a in up: d.setdefault(short(n), []).append(f"{float(a):.2f}")
    return f"The bootstrap interval of the gain lies above zero in {W_[len(up)]} of the twelve combinations (" + "; ".join(f"{n}" + (" at both targets" if len(v) == 2 else f" at $\\alpha={v[0]}$") for n, v in d.items()) + ")" + ("." if paper else "; both AMBER intervals include zero.")

# ---- forest: theorem-matched calibration and item-level calibration
C = {"one": "#0072B2", "item": "#999999"}; fig, ax = plt.subplots(figsize=(7.2, 6.4)); y = 0; yt, yl = [], []
for n, lab in LN:
    for a in AL:
        b = GB[f"{n}|{a}"]["ccrc-filter"]; ax.plot([b["lo"], b["hi"]], [y] * 2, color=C["one"], lw=2, solid_capstyle="butt"); ax.plot(G[f"{n}|{a}"]["gain"]["ccrc-filter"], y, "o", color=C["one"], ms=4.5)
        yt.append(y); yl.append(f"COCO-3000, {lab.rsplit('-', 1)[0]}  $\\alpha$={float(a):.2f}"); y -= 1
    y -= 0.35
ax.axhline(y + 0.67, color="#bbbbbb", lw=0.6, ls="--")
for n in NAMES:
    for a in AL:
        for kind, off in (("one", 0.17), ("item", -0.17)):
            k = f"{n}|thirds|{kind}|{a}"; b = B[k]["ccrc-filter"] if kind == "one" else dict(zip(("mean", "lo", "hi"), B0[f"{n}|{a}"]["ext"]["gain"]))
            ax.plot([b["lo"], b["hi"]], [y + off] * 2, color=C[kind], lw=2, solid_capstyle="butt"); ax.plot(U[k]["gain_cov"]["ccrc-filter"], y + off, "o", color=C[kind], ms=4.5)
        yt.append(y); yl.append(f"{short(n)}  $\\alpha$={float(a):.2f}"); y -= 1
    y -= 0.35
ax.axvline(0, color="k", lw=0.8); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5); ax.set_xlabel("coverage gain of CCRC over filtering (points); bar = 95% image-bootstrap interval", fontsize=8.5)
ax.plot([], [], "o-", color=C["one"], label="one question per calibration image"); ax.plot([], [], "o-", color=C["item"], label="all questions, item-level")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(M, "fig_forest.png"), dpi=200)

# ---- caption experiment
d = json.load(open(os.path.join(H, "..", "exp14_monotonicity.json"))); g = lambda k: np.array([x[k] for x in d], float)
ho, hr, to, tr = g("n_hallu_orig"), g("n_hallu_rep"), g("n_truth_orig"), g("n_truth_rep"); net = hr - (ho + 1)
o = {"net": stats.ttest_1samp(net, 0), "ci": stats.t.interval(.95, 120, net.mean(), net.std(ddof=1) / 11)}
print("full caption", (ho + 1).mean(), hr.mean(), net.mean(), net.std(ddof=1) / 11, o["ci"], o["net"].pvalue, stats.wilcoxon(net).pvalue, [(net < 0).sum(), (net == 0).sum(), (net > 0).sum()])
ok = (ho + to > 0) & (hr + tr > 0); po, pr_ = ho[ok] / (ho + to)[ok], hr[ok] / (hr + tr)[ok]
print("per pair", ok.sum(), po.mean(), pr_.mean(), (pr_ - po).mean(), stats.ttest_rel(pr_, po).pvalue)
rng = np.random.default_rng(0); I = rng.integers(0, 121, (10000, 121)); pool = lambda i: hr[i].sum(-1) / (hr + tr)[i].sum(-1) - ho[i].sum(-1) / (ho + to)[i].sum(-1)
print("pooled", ho.sum() / (ho + to).sum(), hr.sum() / (hr + tr).sum(), pool(np.arange(121)), np.percentile(pool(I), [2.5, 97.5]))

# ---- caption figure: full caption and continuation
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.1)); sem = lambda v: v.std(ddof=1) / len(v) ** .5
for i, (lab, col) in enumerate((("flagged mention kept", "#999999"), ("flagged mention repaired", "#0072B2"))):
    vals = (ho + 1, ho) if i == 0 else (hr, hr); xs = np.arange(2) + (i - .5) * .34
    axs[0].bar(xs, [v_.mean() for v_ in vals], .32, yerr=[sem(v_) for v_ in vals], capsize=3, color=col, label=lab)
    for x_, v_ in zip(xs, vals): axs[0].text(x_, v_.mean() + sem(v_) + .05, f"{v_.mean():.2f}", ha="center", fontsize=8)
axs[0].set_xticks([0, 1]); axs[0].set_xticklabels(["full caption", "continuation only"]); axs[0].set_ylabel("false mentions per caption"); axs[0].set_ylim(0, 3.0); axs[0].legend(frameon=False, fontsize=7.5); axs[0].set_title("A", loc="left", fontsize=10)
ks = np.arange(min(net.min(), (hr - ho).min()), (hr - ho).max() + 1)
for off, v_, lab, col in ((-.2, net, f"full caption, mean {net.mean():+.2f}", "#0072B2"), (.2, hr - ho, f"continuation, mean {(hr - ho).mean():+.2f}", "#E69F00")):
    axs[1].bar(ks + off, [(v_ == k_).sum() for k_ in ks], .38, color=col, label=lab.replace("-", "\u2212"))
axs[1].axvline(0, color="k", lw=.6, ls=":"); axs[1].set_xticks(ks); axs[1].set_xlabel("change after repair (repaired minus original)"); axs[1].set_ylabel("captions"); axs[1].set_ylim(0, 68); axs[1].legend(frameon=False, fontsize=7.5); axs[1].set_title("B", loc="left", fontsize=10)
for ax_ in axs: ax_.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(M, "fig_monotonicity.png"), dpi=200)
