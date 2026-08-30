"""Build a pandoc-friendly single-file LaTeX document from the thesis source.

Pandoc's LaTeX reader does not follow \\include, and trips over the formatting
preamble (titlesec / tocloft / fancyhdr / listings config). So: take the body
only, inline the includes, strip comments, and prepend a minimal preamble that
defines just the macros the body actually uses.
"""
import re
import pathlib

root = pathlib.Path(r"d:\Research in Gen AI\EXP_06\thesis\latex")
out = root / "main_flat.tex"

main = (root / "main.tex").read_text(encoding="utf-8")

# --- body only -------------------------------------------------------------
body = main.split(r"\begin{document}", 1)[1].rsplit(r"\end{document}", 1)[0]


def inline(m):
    p = root / (m.group(1) + ".tex")
    if not p.exists():
        return ""
    return "\n" + p.read_text(encoding="utf-8") + "\n"


for _ in range(3):
    body = re.sub(r"\\include\{([^}]*)\}", inline, body)

# --- strip comments (keep escaped \%) --------------------------------------
body = re.sub(r"(?<!\\)%.*", "", body)

# --- drop commands that only matter for the PDF layout ---------------------
# B matches a balanced {...} group one level deep, so \renewcommand{\thechapter}
# {\Alph{chapter}} is consumed whole rather than leaving an orphan brace.
B = r"\{(?:[^{}]|\{[^{}]*\})*\}"
for pat in [
    rf"\\pagestyle{B}", rf"\\thispagestyle{B}",
    rf"\\pagenumbering{B}", rf"\\setcounter\{{page\}}{B}",
    rf"\\renewcommand\{{\\(?:contentsname|listfigurename|listtablename|thechapter)\}}{B}",
    rf"\\markboth{B}{B}",
    rf"\\addcontentsline{B}{B}{B}",
    rf"\\vspace\*?{B}", r"\\vfill", r"\\clearpage", r"\\newpage",
    rf"\\setlength{B}{B}",
    r"\\footnotesize", r"\\small\b", r"\\centering",
]:
    body = re.sub(pat, "", body)

# titlesec redefinition inside the appendix file spans several lines
body = re.sub(r"\\titleformat\{[^}]*\}.*?\{\\Large\\MakeUppercase\}", "",
              body, flags=re.S)

# --- tables: tabularx -> tabular, normalise column specs -------------------
# Pandoc silently DROPS any table whose column spec contains a type it does not
# know (Y from tabularx, and the L/C shorthands defined in the real preamble).
# Every such spec must be reduced to plain l/c/r or the table vanishes.


def _grab_group(s, i):
    """Return (contents, index_after) for the {...} starting at s[i] == '{'."""
    assert s[i] == "{"
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced group")


def _norm_spec(spec):
    """Map a LaTeX column spec onto plain l/c/r columns."""
    cols, k = [], 0
    while k < len(spec):
        ch = spec[k]
        if ch in "lcr":
            cols.append(ch); k += 1
        elif ch in "pmbLC":                     # p{..}, L{..}, C{..}
            k += 1
            if k < len(spec) and spec[k] == "{":
                _, k = _grab_group(spec, k)
            cols.append("l")
        elif ch == "Y":                          # tabularx stretch column
            cols.append("l"); k += 1
        elif ch == ">" or ch == "<" or ch == "@" or ch == "!":
            k += 1
            if k < len(spec) and spec[k] == "{":
                _, k = _grab_group(spec, k)
        elif ch == "|":
            k += 1
        else:
            k += 1
    return "".join(cols) or "l"


def _rewrite_tables(s):
    outp, k = [], 0
    while True:
        m = re.compile(r"\\begin\{(tabularx|tabular|longtable)\}").search(s, k)
        if not m:
            outp.append(s[k:]); break
        env = m.group(1)
        outp.append(s[k:m.start()])
        j = m.end()
        if env == "tabularx":                    # skip the width argument
            while j < len(s) and s[j] != "{":
                j += 1
            _, j = _grab_group(s, j)
        while j < len(s) and s[j] not in "{[":
            j += 1
        if j < len(s) and s[j] == "[":           # longtable's optional arg
            while j < len(s) and s[j] != "]":
                j += 1
            j += 1
            while j < len(s) and s[j] != "{":
                j += 1
        spec, j = _grab_group(s, j)
        newenv = "tabular" if env == "tabularx" else env
        outp.append("\\begin{" + newenv + "}{" + _norm_spec(spec) + "}")
        k = j
    return "".join(outp)


body = _rewrite_tables(body)
body = body.replace(r"\end{tabularx}", r"\end{tabular}")

# --- maths pandoc cannot map to Word equations ------------------------------
# \Bigl / \bigr etc. are sizing hints only; removing them leaves the delimiter
# intact and lets pandoc emit a real Word equation instead of raw TeX.
body = re.sub(r"\\[Bb]ig[glr]?(?![a-zA-Z])", "", body)
body = body.replace(r"\qquad", r"\quad")

# --- minimal preamble ------------------------------------------------------
pre = r"""\documentclass[12pt,a4paper]{report}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{multirow}
\usepackage{enumitem}
\usepackage{listings}
\newcommand{\agd}{AGD}
\newcommand{\etal}{\textit{et al.}}
\newcommand{\code}[1]{\texttt{#1}}
\newcommand{\figureneeded}[3]{%
  \begin{quote}\textbf{[FIGURE TO BE INSERTED: #2]}\\
  \textit{Generation prompt:} #3\\
  \texttt{figures/\detokenize{#1}}\end{quote}}
\title{Adversarial Geometric Distillation Based Mitigating Hallucinations in 3D Model Generation}
\author{N D G S Dissasekara \\ 215519C}
\date{2026}
\begin{document}
"""

out.write_text(pre + body + "\n\\end{document}\n", encoding="utf-8")
txt = out.read_text(encoding="utf-8")
print(f"wrote {out.name}: {len(txt.splitlines())} lines")
print("includes remaining :", len(re.findall(r"\\include\{", txt)))
print("tabularx remaining :", txt.count("tabularx"))
print("Bigl/Bigr left     :", len(re.findall(r"\\[Bb]ig[glr]?(?![a-zA-Z])", txt)))
orphans = [i for i, l in enumerate(txt.splitlines(), 1) if l.strip() == "}"]
print("orphan braces      :", orphans[:5] or "none")
