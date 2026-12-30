"""Fills section, table and figure numbers, and the primary-analysis table, into submission_array/template/response-template.tex from the compiled manuscript."""
import re, json, os
H = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(H, "..", "manuscript_array")
AUX = re.findall(r"newlabel\{([^}]*)\}\{\{([^}]*)\}\{([^}]*)\}", "".join(open(os.path.join(M, f)).read() for f in os.listdir(M) if f.endswith(".aux")))
lab, page = {k: v for k, v, _ in AUX}, {k: p for k, _, p in AUX}
MAP = dict(MAIN="sec:main", TMAIN="tab:main", TSIM="tab:unitsim", TITEM="tab:item", CLUST="sec:clusters", TAMBER="tab:amberweight", VALID="sec:validity", PROTO="sec:protocol", TTRANS="tab:transfer", TRANS="sec:transfer",
           TCONF="tab:confirm", TLARGE="tab:large", TACCT="tab:largeacct", TFOUR="tab:four", TARMS="tab:arms", TMONO="tab:monotone", ORIGID="app:origid", TORIGID="tab:origid")
PAGE = dict(PMAIN="sec:main", PCLUST="par:onequestion", PAUD="par:audits", POVER="par:overlap", PTAMBER="tab:amberweight", PVALID="par:ltt", PDISC="par:grouped", PTRANS="sec:transfer", PTFOUR="tab:four", PTTRANS="tab:transfer", PREL="par:shift", PTACCT="tab:largeacct", PTMONO="tab:monotone")
page |= {"tab:amberweight": "32", "tab:monotone": "41"}   # the journal system breaks these two pages differently; its PDF is the one the reviewer reads
import make_tables_array as T
rows = [f"{T.short(n)} & {float(a):.2f} & {c['n_cal_img']:.0f} & {T.cv(c['filter'])} & {T.cv(c['confirm'])} & {T.cv(c['ccrc'])} & {T.sg(c['gain_cov']['ccrc-filter'])} {T.ci(k,'ccrc-filter')}\\\\" for n in T.NAMES for a in T.AL for k in [f"{n}|thirds|one|{a}"] for c in [T.U[k]]]
tab = "\\begin{tabular}{lcrcccc}\\toprule\nSetting & $\\alpha$ & units & Filter & Confirm only & CCRC & CCRC $-$ filter [95\\% CI]\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}"
lr = [(lab_, a, T.G[f"{n}|{a}"], T.GB[f"{n}|{a}"]) for n, lab_ in T.LN for a in T.AL]; cg = lambda c, b, d: f"{T.sg(c['gain'][d])} [{T.sg(b[d]['lo'])}, {T.sg(b[d]['hi'])}]"
ltab = "\\begin{tabular}{lcccccc}\\toprule\nModel & $\\alpha$ & Filter & Confirm only & CCRC & CCRC $-$ filter [95\\% CI] & CCRC $-$ confirm [95\\% CI]\\\\\\midrule\n" + "\n".join(f"{m} & {float(a):.2f} & {T.cv(c['filter'])} & {T.cv(c['confirm'])} & {T.cv(c['ccrc'])} & {cg(c, b, 'ccrc-filter')} & {cg(c, b, 'ccrc-confirm')}\\\\" for m, a, c, b in lr) + "\n\\bottomrule\\end{tabular}"
bib = dict(re.findall(r"bibcite\{([^}]*)\}\{\{(\d+)\}", open(os.path.join(M, "main.aux")).read()))
lab = {k: v.replace("Appendix ~", "Appendix~") for k, v in lab.items()}
F = dict(BIBA=bib["angelopoulos2021ltt"], BIBB=bib["lee2026hierarchical"], BIBC=bib["liu2025dte"], BIBD=bib["xiao2026drew"]) | {k: lab[v] for k, v in MAP.items()} | {k: page[v] for k, v in PAGE.items()} | {"TABLE": tab, "LTABLE": ltab, "POOLR": "$+0.013$, 95\\% interval $[-0.036,+0.062]$",
     "SUBL": cg(lr[0][2], lr[0][3], "ccrc-confirm"), "SUBQ": cg(lr[2][2], lr[2][3], "ccrc-confirm"), "CITEXT": T.unit_text(False)}
p = os.path.join(H, "..", "..", "submission_array"); s = open(os.path.join(p, "template", "response-template.tex")).read()
s = re.sub(r"@([A-Z]+)@", lambda m: F[m[1]], s); assert "@" not in s.replace("@{", "")
open(os.path.join(p, "Dang_CCRC_ARRAY-D-26-08345_response-to-reviewers.tex"), "w").write(s)

# plain-text replies for the peer-review platform, one block per reviewer comment, taken from the same source
t = s[s.index(r"\section*{Comment 1"):s.index(r"\section*{Corrections of our own")]
table = "\n".join(f"{T.short(n)}, alpha={float(a):.2f}: filter {T.cv(c['filter'])}, confirm only {T.cv(c['confirm'])}, CCRC {T.cv(c['ccrc'])}, CCRC minus filter {T.sg(c['gain_cov']['ccrc-filter'])} {T.ci(k,'ccrc-filter')}"
                  for n in T.NAMES for a in T.AL for k in [f"{n}|thirds|one|{a}"] for c in [T.U[k]])
ltable = "\n".join(f"{m}, alpha={float(a):.2f}: filter {T.cv(c['filter'])}, confirm only {T.cv(c['confirm'])}, CCRC {T.cv(c['ccrc'])}, CCRC minus filter {cg(c, b, 'ccrc-filter')}, CCRC minus confirm {cg(c, b, 'ccrc-confirm')}" for m, a, c, b in lr)
tabs = iter((table, ltable)); t = re.sub(r"\\begin\{center\}.*?\\end\{center\}", lambda m: next(tabs), t, flags=re.S)
t = re.sub(r"\\section\*\{(Comment \d): ([^}]*)\}", lambda m: "=" * 70 + f"\n{m[1].upper()}: {m[2]}\n" + "=" * 70, t)
t = re.sub(r"\\rc\{(.*)\}", r"> \1", t)
t = re.sub(r"\\(?:textbf|emph)\{([^{}]*)\}", r"\1", t); t = re.sub(r"\\(begin|end)\{itemize\}(\\setlength\\itemsep\{[^}]*\})?", "", t).replace(r"\item ", "- ")
for a, b in ((r"\ldots", "..."), ("$<$", "<"), ("$>$", ">"), (r"\alpha", "alpha"), (r"\%", "%"), ("~", " "), ("$-$", "-"), ("``", '"'), ("''", '"'), ("--", "-"), (r"[\ldots]", "[...]"), ("10^{-13}", "1e-13"), ("{,}", ","), ("$", "")): t = t.replace(a, b)
HEAD = """Dear Reviewer,

Thank you for the careful reading of our manuscript and for the constructive comments. We have revised the paper to address all four points. In summary:

- The main evaluation now calibrates on one randomly selected question per image, so that it matches the theorem, and we added a larger COCO study with 1,000 calibration images per split.
- We checked POPE and AMBER for shared images and found none. The transfer experiment is now described as transferring the score and then recalibrating on the target benchmark.
- A new confirmation-only baseline separates confirmation from correction.
- The caption experiment now reports the net change over the full caption, and we corrected our earlier statement.

Our detailed replies follow. Each comment is quoted after the sign ">". Section, table and page numbers refer to the revised manuscript.
"""
TAIL = """
""" + "=" * 70 + """

While revising, we also found that for 58 of the 3,000 POPE questions the detector had been queried with a stray letter of the article "an". We recomputed these scores and reran every analysis. The secondary ablations were moved to the appendix.

Thank you again for your time and for these comments, which made the claims more precise and the paper more accurate. We hope that the revised manuscript addresses your concerns.

Kind regards,
The authors
"""
t = HEAD + "\n" + re.sub(r"\n{3,}", "\n\n", t).strip() + "\n" + TAIL; assert "\\" not in t and "@" not in t, re.findall(r".{20}\\.{20}", t)
open(os.path.join(p, "Dang_CCRC_ARRAY-D-26-08345_replies-to-paste.txt"), "w").write(t)
