"""Writes the manuscript as one self-contained .tex file (sections, tables and bibliography inlined) plus its PNG figures, all in one flat folder."""
import re, os, sys, shutil
H = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(H, "..", "manuscript_array"); out = sys.argv[1]
def rd(f): return open(os.path.join(M, f), encoding="utf-8").read()
def inline(s):
    s = re.sub(r"(?m)^[ \t]*%.*\n", "", s)   # whole-line comments
    return re.sub(r"\\input\{([^}]*)\}", lambda m: inline(rd(m[1] if m[1].endswith(".tex") else m[1] + ".tex")), s)
s = inline(rd("main.tex")); s = re.sub(r"\\bibliographystyle\{[^}]*\}\s*", "", s)
s, n = re.subn(r"\\bibliography\{[^}]*\}", lambda m: rd("main.bbl"), s); assert n == 1
assert not re.search(r"\\(input|include|bibliography)\{", s)
os.makedirs(out, exist_ok=True); open(os.path.join(out, "manuscript.tex"), "w", encoding="utf-8").write(s)
for f in sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", s))):
    assert "/" not in f and f.endswith(".png"), f; shutil.copy(os.path.join(M, f), out)
