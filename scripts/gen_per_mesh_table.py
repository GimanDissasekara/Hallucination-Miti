"""Emit the per-mesh LaTeX tables of Appendix~\\ref{app:per-mesh}.

Reads the long-format results file written by ``gt_recovery_benchmark.py``
(one row per mesh per condition) and pivots it into three portrait longtables,
grouped by metric family so that no table exceeds the narrow text block imposed
by the 1.6in binding margin.

    .venv\\Scripts\\python.exe scripts\\gen_per_mesh_table.py

Writes ``thesis/latex/chapters/_gen_per_mesh_tables.tex``, which the appendix
pulls in with ``\\input``. That file is committed, so the thesis compiles from a
clean checkout without re-running the benchmark; re-run this script whenever the
benchmark is repeated.
"""

from __future__ import annotations

import csv
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CSV = _ROOT / "docs" / "reports" / "eval" / "gt_recovery.csv"
_OUT = _ROOT / "thesis" / "latex" / "chapters" / "_gen_per_mesh_tables.tex"

# Column order is deliberately ablation-ascending: null condition, prior method,
# the contributed method stripped to its bare re-extraction, then the full stage.
STAGES = ["corrupted", "repair_surface", "voxel_plain", "repair_voxel"]
HEADS = ["Corr.", "Surf.", "MC", "Full"]


def _label(name: str) -> str:
    """``sofa/sofa_0681`` -> ``Sofa 0681``, with LaTeX-safe class names."""
    ident = name.split("/")[-1]
    cls, _, num = ident.rpartition("_")
    return f"{cls.replace('_', ' ').capitalize()} {num}"


def _fmt(value: str, places: int) -> str:
    if value == "":
        return "--"
    x = float(value)
    if places == 0:
        return f"{int(round(x))}"
    # Genus is half-integral on non-watertight input, so keep a decimal only
    # when one is actually carried.
    if places < 0:
        return f"{int(round(x))}" if abs(x - round(x)) < 1e-9 else f"{x:.1f}"
    return f"{x:.{places}f}"


def _load() -> tuple[list[str], dict[tuple[str, str], dict[str, str]], dict[str, str]]:
    rows = list(csv.DictReader(_CSV.open(encoding="utf-8")))
    meshes: list[str] = []
    for r in rows:
        if r["mesh"] not in meshes:
            meshes.append(r["mesh"])
    cells = {(r["mesh"], r["stage"]): r for r in rows}
    faces = {r["mesh"]: r["gt_faces"] for r in rows}
    return meshes, cells, faces


def _table(meshes, cells, faces, *, label, caption, metrics) -> str:
    """One longtable: rows are meshes, columns are (metric x condition)."""
    ncols = len(metrics) * len(STAGES)
    spec = "|l|r|" + "|".join(["c" * len(STAGES)] * len(metrics)) + "|"
    # Group header spanning each metric's four conditions.
    group = " & ".join(
        rf"\multicolumn{{{len(STAGES)}}}{{c|}}{{\textbf{{{m[1]}}}}}" for m in metrics
    )
    sub = " & ".join(HEADS * len(metrics))

    head = [
        rf"\begin{{longtable}}{{{spec}}}",
        rf"\caption{{{caption}}}\label{{{label}}}\\",
        r"\noalign{\hrule height 1.5pt}",
        rf"\textbf{{Mesh}} & \textbf{{Faces}} & {group} \\",
        rf"\cline{{3-{ncols + 2}}}",
        rf" & & {sub} \\",
        r"\hline",
        r"\endfirsthead",
        rf"\multicolumn{{{ncols + 2}}}{{l}}{{\footnotesize\textit{{"
        rf"Table~\ref{{{label}}} continued from previous page}}}} \\",
        r"\noalign{\hrule height 1.5pt}",
        rf"\textbf{{Mesh}} & \textbf{{Faces}} & {group} \\",
        rf"\cline{{3-{ncols + 2}}}",
        rf" & & {sub} \\",
        r"\hline",
        r"\endhead",
        # The closing rule only. A \multicolumn footnote spanning the full text
        # width here would exceed the table's natural width, and longtable
        # settles the excess on the final column, visibly stretching it. The
        # legend is therefore emitted once as body text ahead of the tables.
        r"\noalign{\hrule height 1.5pt}",
        r"\endlastfoot",
    ]

    body = []
    for m in meshes:
        cols = [_label(m), faces[m]]
        for key, _hdr, places in metrics:
            for s in STAGES:
                cols.append(_fmt(cells[(m, s)].get(key, ""), places))
        body.append(" & ".join(cols) + r" \\")
        body.append(r"\hline")

    return "\n".join(head + body + [r"\end{longtable}", ""])


def main() -> None:
    meshes, cells, faces = _load()
    # Prose here is de-hyphenated to match the chapters (see the thesis-wide
    # pass); LaTeX identifiers such as tab:per-mesh-distance keep their hyphens.
    legend = (
        r"Throughout Tables~\ref{tab:per-mesh-distance}"
        r"--\ref{tab:per-mesh-topology} the four condition columns are "
        r"\textbf{Corr.}, the corrupted input; \textbf{Surf.}, surface local "
        r"repair; \textbf{MC}, marching cubes re extraction only, which is the "
        r"ablated control; and \textbf{Full}, volumetric repair with the "
        r"morphological closing, filtering and area ratio validation applied. "
        r"Watertightness is reported as $1$ for closed and $0$ for open."
    )

    parts = [
        "% !! GENERATED FILE -- do not edit by hand. !!",
        "% Produced by scripts/gen_per_mesh_table.py from",
        "% docs/reports/eval/gt_recovery.csv",
        "",
        legend,
        "",
        # \LTpre/\LTpost default to \bigskipamount; tightened here because three
        # tables run back to back. These are lengths, so the enclosing group
        # scopes them correctly. Note that \raggedbottom does NOT belong here:
        # report.cls already sets it for a oneside document, and a page-breaking
        # switch inside a group is resolved by the output routine after the
        # group has closed anyway.
        r"{\scriptsize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.1}",
        r"\setlength{\LTpre}{4pt}",
        r"\setlength{\LTpost}{4pt}",
        "",
        _table(
            meshes, cells, faces,
            label="tab:per-mesh-distance",
            caption="Per mesh distance to the ground truth solid, normalized units",
            metrics=[("cd", r"Chamfer $\downarrow$", 4),
                     ("hd95", r"HD95 $\downarrow$", 4)],
        ),
        _table(
            meshes, cells, faces,
            label="tab:per-mesh-normals",
            caption="Per mesh surface normal agreement with the ground truth solid",
            metrics=[("ncs", r"Normal consistency $\uparrow$", 3),
                     ("angular_mean_deg", r"Mean angular error ($^\circ$) $\downarrow$", 1)],
        ),
        _table(
            meshes, cells, faces,
            label="tab:per-mesh-topology",
            caption="Per mesh topological outcome",
            metrics=[("components", r"Components $\downarrow$", 0),
                     ("genus", r"$\lvert$genus$\rvert$ $\downarrow$", -1),
                     ("watertight", r"Watertight $\uparrow$", 0)],
        ),
        "}",
    ]

    _OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {_OUT}  ({len(meshes)} meshes x {len(STAGES)} conditions)")


if __name__ == "__main__":
    main()
