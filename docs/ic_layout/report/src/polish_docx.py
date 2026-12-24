"""pandoc 이 만든 docx 의 표를 읽기 좋게 다듬는다 (글자 크기, 줄 간격, 가로줄, 쪽 나눔). 내용은 바꾸지 않는다.

사용: python3 polish_docx.py 파일.docx   (python-docx 필요)
"""
import re
import sys

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt


def el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn("w:" + k), str(v))
    return e


def style(doc, name, base, size, before, after, line, bold=False):
    s = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    s.base_style = doc.styles[base]
    s.font.size, s.font.bold = Pt(size), bold
    f = s.paragraph_format
    f.space_before, f.space_after, f.line_spacing = Pt(before), Pt(after), line
    return s


path = sys.argv[1]
doc = Document(path)
style(doc, "Table Text", "Normal", 9.5, 1.5, 1.5, 1.15)
style(doc, "Table Head", "Normal", 9.5, 1.5, 1.5, 1.15, bold=True)
for t in doc.tables:
    pr = t._tbl.tblPr
    for old in pr.findall(qn("w:tblBorders")) + pr.findall(qn("w:tblCellMar")):
        pr.remove(old)
    b = el("w:tblBorders")
    for side, size, color in (("top", 8, "1F3864"), ("bottom", 8, "1F3864"), ("insideH", 4, "D0D5DD")):
        b.append(el("w:" + side, val="single", sz=size, space=0, color=color))
    mar = el("w:tblCellMar")
    for side in ("left", "right"):
        mar.append(el("w:" + side, w=85, type="dxa"))
    look = pr.find(qn("w:tblLook"))
    for x in (b, mar):
        look.addprevious(x) if look is not None else pr.append(x)
    for i, row in enumerate(t.rows):
        trpr = row._tr.get_or_add_trPr()
        if trpr.find(qn("w:cantSplit")) is None:
            trpr.insert(0, el("w:cantSplit"))
        for cell in row.cells:
            for p in cell.paragraphs:
                p.style = doc.styles["Table Head" if i == 0 else "Table Text"]
                if i == 0 or (len(t.rows) <= 11 and i < len(t.rows) - 1):   # 짧은 표는 한 쪽에 모은다
                    p.paragraph_format.keep_with_next = True
                for r in p.runs:
                    if r.style is not None and r.style.name == "Verbatim Char":
                        r.font.size = Pt(8.5)
    nxt = t._tbl.getnext()                       # 표와 다음 문단 사이를 띄운다
    if nxt is not None and nxt.tag == qn("w:p"):
        ppr = nxt.get_or_add_pPr()
        sp = ppr.find(qn("w:spacing"))
        if sp is None:
            sp = el("w:spacing")
            ppr.append(sp)
            order = [qn("w:" + k) for k in ("ind", "contextualSpacing", "jc", "outlineLvl", "rPr")]
            for later in [c for c in ppr if c.tag in order]:
                ppr.remove(later)
                ppr.append(later)
        sp.set(qn("w:before"), "200")
for p in doc.paragraphs:                          # 참고문헌: 긴 주소 때문에 낱말 사이가 벌어지지 않게 왼쪽으로 맞춘다
    if re.match(r"\[\d+\] ", p.text):
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
doc.save(path)
print(f"표 {len(doc.tables)}개를 다듬음")
