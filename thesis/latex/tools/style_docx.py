"""Apply the CM 4900 formatting rules to the pandoc-generated DOCX.

  * Times New Roman 12 pt, 1.5 line spacing on body text
  * Margins: left 1.6 in, top/bottom/right 1.0 in
  * Page number centred in the footer
  * Visible grid on every table (easier to edit; restyle later if wanted)
"""
import pathlib
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

path = pathlib.Path(r"d:\Research in Gen AI\EXP_06\thesis\latex\AGD_Thesis.docx")
doc = Document(str(path))

# ---- base styles ----------------------------------------------------------
for name in ("Normal", "Body Text", "First Paragraph", "Block Text",
             "Table Caption", "Image Caption", "Compact"):
    try:
        st = doc.styles[name]
    except KeyError:
        continue
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), "Times New Roman")
    pf = st.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(6)

# Headings: Times New Roman, bold, graded sizes
for lvl, size in ((1, 16), (2, 14), (3, 12), (4, 12)):
    try:
        st = doc.styles[f"Heading {lvl}"]
    except KeyError:
        continue
    st.font.name = "Times New Roman"
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = None
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), "Times New Roman")

# ---- page setup -----------------------------------------------------------
for sec in doc.sections:
    sec.left_margin = Inches(1.6)
    sec.right_margin = Inches(1.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)

# ---- centred page number in the footer ------------------------------------
def add_page_field(paragraph):
    run = paragraph.add_run()
    f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve")
    it.text = " PAGE "
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end")
    run._r.append(f1); run._r.append(it); run._r.append(f2)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)


for sec in doc.sections:
    footer = sec.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_field(p)

# ---- tables: visible grid, 10 pt, no stray spacing ------------------------
# Pandoc's template ships only a borderless "Table" style, so the borders are
# written directly into each table's properties instead.
def add_borders(table):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "808080")
        borders.append(el)
    tblPr.append(borders)


n = 0
for t in doc.tables:
    add_borders(t)
    n += 1
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    r.font.size = Pt(10)
                    r.font.name = "Times New Roman"

doc.save(str(path))
print(f"styled {path.name}")
print(f"  tables gridded : {n}")
print(f"  sections       : {len(doc.sections)}")
print(f"  margins        : left 1.6in, others 1.0in")
