"""Builds the CS464 FINAL report (PDF, Word, LaTeX) from final_report/content.py."""
import re
import sys
from pathlib import Path

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.lib.utils import ImageReader

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
sys.path.insert(0, str(HERE))
from content import AUTHORS, C, DATE, REFS, TITLE  # noqa: E402

def short_caption(cap):
    """First part of a caption, for the lists of figures and tables."""
    return re.split(r"\. | \(|: ", cap)[0].rstrip(".")


# ---------------------------------------------------------------- LaTeX output
def tex_escape(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}
    s = "".join(rep.get(ch, ch) for ch in s)
    s = s.replace("p\\_k²", "$p_k^2$")
    s = s.replace("°C", r"\textdegree{}C").replace("Σ", r"$\sum$").replace("²", r"$^2$").replace("−", r"$-$")
    s = s.replace("p\\_k", r"$p_k$")
    s = (s.replace("±", r"$\pm$").replace("→", r"$\rightarrow$").replace("√16", r"$\sqrt{16}$")
         .replace("µ", r"\textmu{}").replace("×", r"$\times$")).replace("–", "--").replace("CO2", r"CO\textsubscript{2}")
    return s


def tex_inline(s):
    out, pos = [], 0
    for m in re.finditer(r"`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*", s):
        out.append(tex_escape(s[pos:m.start()]))
        if m.group(1) is not None:
            code = m.group(1)
            out.append(r"\url{%s}" % code if code.startswith("http") else r"\texttt{%s}" % tex_escape(code))
        elif m.group(2) is not None:
            out.append(r"\textbf{%s}" % tex_escape(m.group(2)))
        else:
            out.append(r"\textit{%s}" % tex_escape(m.group(3)))
        pos = m.end()
    out.append(tex_escape(s[pos:]))
    return "".join(out).replace('"', "''")


def build_tex():
    L = [r"\documentclass[12pt,a4paper]{article}",
         r"\usepackage[utf8]{inputenc}", r"\usepackage[T1]{fontenc}", r"\usepackage{textcomp}",
         r"\usepackage{graphicx}", r"\usepackage{booktabs}", r"\usepackage{tabularx}", r"\usepackage{float}",
         r"\usepackage[margin=1in]{geometry}", r"\usepackage{url}", r"\usepackage{hyperref}",
         r"\hypersetup{hidelinks}", r"\graphicspath{{figures/}}", "",
         r"\title{" + r" \\ ".join(TITLE) + "}",
         r"\author{" + r" \\ ".join(f"{n} {i}" for n, i in AUTHORS) + "}",
         r"\date{" + DATE + "}", "", r"\begin{document}", r"\maketitle", r"\thispagestyle{empty}",
         r"\begin{center}\includegraphics[width=0.6\textwidth]{bilkent_logo.png}\end{center}",
         r"\newpage", r"\setcounter{page}{1}", r"\tableofcontents", r"\newpage", r"\listoffigures", r"\listoftables", r"\newpage", ""]
    for item in C:
        kind = item[0]
        if kind == "h1":
            L += [r"\section{%s}" % tex_inline(item[1])]
        elif kind == "h2":
            L += [r"\subsection{%s}" % tex_inline(item[1])]
        elif kind == "p":
            L += [tex_inline(item[1]), ""]
        elif kind in ("ul", "ol"):
            env = "itemize" if kind == "ul" else "enumerate"
            L += [r"\begin{%s}" % env] + [r"  \item " + tex_inline(x) for x in item[1]] + [r"\end{%s}" % env, ""]
        elif kind == "table":
            _, cap, head, rows, kw = item
            align = kw.get("align", "l" * len(head))
            spec = align.replace("X", "X")
            tabenv = "tabularx" if "X" in align else "tabular"
            widtharg = r"{\textwidth}" if "X" in align else ""
            bold = set(kw.get("bold_rows", []))
            L += [r"\begin{table}[H]", r"\centering", r"\begin{%s}%s{%s}" % (tabenv, widtharg, spec), r"\toprule",
                  " & ".join(r"\textbf{%s}" % tex_inline(h) for h in head) + r" \\", r"\midrule"]
            for r_i, row in enumerate(rows):
                if kw.get("midrule_before") == r_i:
                    L.append(r"\midrule")
                cells = [tex_inline(c) for c in row]
                if r_i in bold:
                    cells = [r"\textbf{%s}" % c if c else c for c in cells]
                L.append(" & ".join(cells) + r" \\")
            L += [r"\bottomrule", r"\end{%s}" % tabenv, r"\caption[%s]{%s}" % (tex_inline(short_caption(cap)), tex_inline(cap)), r"\end{table}", ""]
        elif kind == "fig":
            _, f, cap, w = item
            L += [r"\begin{figure}[H]", r"\centering", r"\includegraphics[width=%.2f\textwidth]{%s}" % (w, f),
                  r"\caption[%s]{%s}" % (tex_inline(short_caption(cap)), tex_inline(cap)), r"\end{figure}", ""]
    L += [r"\begin{thebibliography}{9}"]
    L += [r"\bibitem{r%d} %s" % (i + 1, tex_inline(r)) for i, r in enumerate(REFS)]
    L += [r"\end{thebibliography}", r"\end{document}", ""]
    (HERE / "main.tex").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- PDF output
FONT_DIR = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Serif", str(FONT_DIR / "times.ttf")))
pdfmetrics.registerFont(TTFont("Serif-Bold", str(FONT_DIR / "timesbd.ttf")))
pdfmetrics.registerFont(TTFont("Serif-Italic", str(FONT_DIR / "timesi.ttf")))
pdfmetrics.registerFont(TTFont("Serif-BoldItalic", str(FONT_DIR / "timesbi.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONT_DIR / "consola.ttf")))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                              boldItalic="Serif-BoldItalic")

BODY = ParagraphStyle("body", fontName="Serif", fontSize=12, leading=15, alignment=TA_JUSTIFY, spaceAfter=4)
BODY_IND = ParagraphStyle("bodyind", parent=BODY, firstLineIndent=18)
H1 = ParagraphStyle("h1", fontName="Serif-Bold", fontSize=17, leading=21, spaceBefore=16, spaceAfter=8)
H2 = ParagraphStyle("h2", fontName="Serif-Bold", fontSize=14, leading=18, spaceBefore=12, spaceAfter=6)
CAP = ParagraphStyle("cap", parent=BODY, alignment=TA_CENTER, spaceBefore=4, spaceAfter=12)
CELL = ParagraphStyle("cell", fontName="Serif", fontSize=11, leading=13)
CELL_B = ParagraphStyle("cellb", parent=CELL, fontName="Serif-Bold")
REF = ParagraphStyle("ref", parent=BODY, fontSize=12, leftIndent=26, firstLineIndent=-26, alignment=0, spaceAfter=6)


def rl_inline(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"`([^`]+)`", r'<font name="Mono" size="11">\1</font>', s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    s = s.replace("CO2", "CO<sub>2</sub>").replace("p_k²", "p<sub>k</sub><super>2</super>")
    s = s.replace("p_k", "p<sub>k</sub>")
    return s


class CaptionList(TableOfContents):
    """List of figures or tables: collects only its own kind of entry."""

    def __init__(self, kind, **kw):
        super().__init__(**kw)
        self.kind = kind

    def notify(self, kind, stuff):
        if kind == self.kind:
            self.addEntry(*stuff)


def caption(label, n, cap):
    p = Paragraph(f"{label} {n}: {rl_inline(cap)}", CAP)
    p._cap = (label, f"{n}&nbsp;&nbsp;&nbsp;{rl_inline(short_caption(cap))}")
    return p


class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=2.6 * cm, rightMargin=2.6 * cm, topMargin=2.5 * cm,
                         bottomMargin=2.5 * cm, title="CS464 Final Report - Group 20",
                         author="CS464 Group 20")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=self._footer)])

    @staticmethod
    def _footer(canvas, doc):
        n = canvas.getPageNumber() - 1
        if n >= 1:
            canvas.setFont("Serif", 12)
            canvas.drawCentredString(A4[0] / 2, 1.5 * cm, str(n))

    def afterFlowable(self, f):
        for g in (f._content if isinstance(f, KeepTogether) else [f]):
            if isinstance(g, Paragraph) and getattr(g, "_toc", None) is not None:
                level, text = g._toc
                key = f"h{id(g)}"
                self.canv.bookmarkPage(key)
                self.notify("TOCEntry", (level, text, self.page - 1, key))
            if isinstance(g, Paragraph) and getattr(g, "_cap", None) is not None:
                label, text = g._cap
                key = f"c{id(g)}"
                self.canv.bookmarkPage(key)
                self.notify(label, (0, text, self.page - 1, key))


def build_pdf():
    out = HERE / "20_Final_Report.pdf"
    doc = Doc(out)
    s = []
    # title page
    s.append(Spacer(1, 2.2 * cm))
    for t in TITLE:
        s.append(Paragraph(t, ParagraphStyle("t", fontName="Serif", fontSize=20, leading=25, alignment=TA_CENTER)))
    s.append(Spacer(1, 14))
    for n, i in AUTHORS:
        s.append(Paragraph(f"{n} {i}", ParagraphStyle("a", fontName="Serif", fontSize=12, leading=15,
                                                      alignment=TA_CENTER)))
    s.append(Spacer(1, 10))
    s.append(Paragraph(DATE, ParagraphStyle("d", fontName="Serif", fontSize=12, alignment=TA_CENTER)))
    s.append(Spacer(1, 1.2 * cm))
    s.append(Image(str(FIG / "bilkent_logo.png"), width=11 * cm, height=11 * cm))
    s.append(PageBreak())
    # contents
    s.append(Paragraph("Table of Contents", ParagraphStyle("ct", fontName="Serif-Bold", fontSize=20, leading=24,
                                                  spaceAfter=14)))
    toc = TableOfContents(dotsMinLevel=1)
    toc.levelStyles = [
        ParagraphStyle("t0", fontName="Serif-Bold", fontSize=12, leading=15, leftIndent=18, firstLineIndent=-18,
                       spaceBefore=8),
        ParagraphStyle("t1", fontName="Serif", fontSize=12, leading=15, leftIndent=46, firstLineIndent=-28),
    ]
    s.append(toc)
    s.append(PageBreak())
    for label, title in (("Figure", "List of Figures"), ("Table", "List of Tables")):
        s.append(Paragraph(title, ParagraphStyle("ct2", fontName="Serif-Bold", fontSize=17, leading=21, spaceBefore=18,
                                                 spaceAfter=8)))
        lst = CaptionList(label, dotsMinLevel=0)
        lst.levelStyles = [ParagraphStyle("t2", fontName="Serif", fontSize=12, leading=17, leftIndent=28,
                                          firstLineIndent=-28, rightIndent=24)]
        s.append(lst)
    s.append(PageBreak())

    sec = sub = tab = fg = 0
    after_heading = True
    pending = []
    for item in C:
        kind = item[0]
        start = len(s)
        if kind in ("h1", "h2"):
            if kind == "h1":
                sec, sub = sec + 1, 0
                num, style, lvl = f"{sec}", H1, 0
            else:
                sub += 1
                num, style, lvl = f"{sec}.{sub}", H2, 1
            text = rl_inline(item[1])
            para = Paragraph(f"{num}&nbsp;&nbsp;&nbsp;&nbsp;{text}", style)
            para._toc = (lvl, f"{num}&nbsp;&nbsp;&nbsp;{text}")
            pending.append(para)
            after_heading = True
            continue
        elif kind == "p":
            para = Paragraph(rl_inline(item[1]), BODY if after_heading else BODY_IND)
            after_heading = False
            if item[1].rstrip().endswith(":"):
                pending.append(para)
                continue
            s.append(para)
        elif kind in ("ul", "ol"):
            items = [ListItem(Paragraph(rl_inline(x), BODY), leftIndent=24) for x in item[1]]
            # first item separate, so an introducing sentence stays with it and the rest can break across pages
            for part, first in ((items[:1], 1), (items[1:], 2)):
                s.append(ListFlowable(part, bulletType="bullet" if kind == "ul" else "1",
                                  start="•" if kind == "ul" else first, bulletFontName="Serif", bulletFontSize=12,
                                  leftIndent=24, bulletDedent=14, spaceBefore=2 if first == 1 else 0,
                                  spaceAfter=0 if first == 1 else 6))
            after_heading = False
        elif kind == "table":
            _, cap, head, rows, kw = item
            tab += 1
            align = kw.get("align", "l" * len(head))
            bold = set(kw.get("bold_rows", []))
            data = [[Paragraph(f"<b>{rl_inline(h)}</b>", CELL) for h in head]]
            for r_i, row in enumerate(rows):
                st = CELL_B if r_i in bold else CELL
                data.append([Paragraph(rl_inline(c), st) for c in row])
            if kw.get("widths"):
                widths = [w * cm for w in kw["widths"]]
            elif "X" in align:
                fixed = 3.2 * cm
                widths = [fixed if a != "X" else None for a in align]
                rest = doc.width - fixed * align.count("l")
                widths = [w if w else rest for w in widths]
            else:
                widths = None
            t = Table(data, colWidths=widths, hAlign="CENTER")
            ts = [("LINEABOVE", (0, 0), (-1, 0), 1.1, "black"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, "black"),
                  ("LINEBELOW", (0, -1), (-1, -1), 1.1, "black"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                  ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                  ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
            if kw.get("midrule_before") is not None:
                ts.append(("LINEABOVE", (0, kw["midrule_before"] + 1), (-1, kw["midrule_before"] + 1), 0.6, "black"))
            for c_i, a in enumerate(align):
                if a == "r":
                    for r_i in range(len(data)):
                        data[r_i][c_i].style = ParagraphStyle("r", parent=data[r_i][c_i].style, alignment=2)
                elif a == "c":
                    for r_i in range(len(data)):
                        data[r_i][c_i].style = ParagraphStyle("c", parent=data[r_i][c_i].style, alignment=1)
            t.setStyle(TableStyle(ts))
            s.append(KeepTogether([Spacer(1, 6), t, caption("Table", tab, cap)]))
            after_heading = False
        elif kind == "fig":
            _, f, cap, w = item
            fg += 1
            path = FIG / f
            iw, ih = ImageReader(str(path)).getSize()
            width = doc.width * w
            height = width * ih / iw
            if height > doc.height * 0.62:
                height = doc.height * 0.62
                width = height * iw / ih
            s.append(KeepTogether([Spacer(1, 6), Image(str(path), width=width, height=height),
                                   caption("Figure", fg, cap)]))
            after_heading = False
        if pending and len(s) > start:
            first = s.pop(start)
            s.insert(start, KeepTogether(pending + (first._content if isinstance(first, KeepTogether) else [first])))
            pending = []

    s.append(PageBreak())
    refs_h = Paragraph("References", H1)
    refs_h._toc = (0, "References")
    s.append(refs_h)
    for i, r in enumerate(REFS):
        s.append(Paragraph(f"[{i + 1}]&nbsp;&nbsp;{rl_inline(r)}", REF))
    doc.multiBuild(s)
    return out


# ---------------------------------------------------------------- Word output
def build_docx():
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.style import WD_STYLE_TYPE
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    out = HERE / "20_Final_Report.docx"
    d = Document()
    sec0 = d.sections[0]
    sec0.page_height, sec0.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin"):
        setattr(sec0, side, Cm(2.6))
    sec0.top_margin = sec0.bottom_margin = Cm(2.5)
    sec0.different_first_page_header_footer = True

    normal = d.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.15
    for name, size in (("Heading 1", 17), ("Heading 2", 14)):
        st = d.styles[name]
        st.font.name, st.font.size, st.font.bold = "Times New Roman", Pt(size), True
        st.font.color.rgb = None
        st.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
        rf = st.element.rPr.rFonts
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
        rf.set(qn("w:ascii"), "Times New Roman")
        rf.set(qn("w:hAnsi"), "Times New Roman")
        st.paragraph_format.space_before = Pt(16 if size == 17 else 12)
        st.paragraph_format.space_after = Pt(8 if size == 17 else 6)
        st.paragraph_format.keep_with_next = True

    def add_runs(par, text, size=None, bold=False):
        for m in re.finditer(r"`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*|([^`*]+|\*)", text):
            code, b, i, plain = m.groups()
            t = code or b or i or plain
            parts = re.split(r"(CO2|p_k²|p_k)", t)
            for part in parts:
                if not part:
                    continue
                if part == "CO2":
                    r = par.add_run("CO"); r2 = par.add_run("2"); r2.font.subscript = True
                    runs = [r, r2]
                elif part in ("p_k²", "p_k"):
                    r = par.add_run("p"); r2 = par.add_run("k"); r2.font.subscript = True
                    runs = [r, r2]
                    if part == "p_k²":
                        r3 = par.add_run("2"); r3.font.superscript = True; runs.append(r3)
                else:
                    runs = [par.add_run(part)]
                for r in runs:
                    r.bold = bool(b) or bold
                    r.italic = bool(i)
                    if code:
                        r.font.name = "Consolas"; r.font.size = Pt(11)
                    elif size:
                        r.font.size = Pt(size)

    for nm in ("Figure Caption", "Table Caption"):
        st = d.styles.add_style(nm, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = normal

    def caption(text):
        c = d.add_paragraph(style=text.split()[0] + " Caption")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_after = Pt(12)
        add_runs(c, text)

    def border(cell, edge, sz):
        tcPr = cell._tc.get_or_add_tcPr()
        b = tcPr.find(qn("w:tcBorders"))
        if b is None:
            b = OxmlElement("w:tcBorders"); tcPr.append(b)
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "000000")
        b.append(e)

    def field(par, instr):
        r = par.add_run()
        f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
        f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
        t = OxmlElement("w:t"); t.text = "Right-click and choose Update Field to show the contents."
        f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
        for el in (f1, it, f2, t, f3):
            r._r.append(el)

    # title page
    for _ in range(4):
        d.add_paragraph()
    for t in TITLE:
        p_ = d.add_paragraph(); p_.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_.paragraph_format.space_after = Pt(2)
        add_runs(p_, t, size=20)
    d.add_paragraph()
    for n, i in AUTHORS:
        p_ = d.add_paragraph(f"{n} {i}"); p_.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_.paragraph_format.space_after = Pt(0)
    p_ = d.add_paragraph(); p_.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_.paragraph_format.space_before = Pt(10)
    p_.add_run(DATE)
    p_ = d.add_paragraph(); p_.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_.paragraph_format.space_before = Pt(24)
    p_.add_run().add_picture(str(FIG / "bilkent_logo.png"), width=Cm(10.5))

    # contents (new section so page numbering starts at 1)
    sec = d.add_section(WD_SECTION.NEW_PAGE)
    sec.different_first_page_header_footer = False
    pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1")
    cols = sec._sectPr.find(qn("w:cols"))
    if cols is not None:
        cols.addprevious(pg)
    else:
        sec._sectPr.append(pg)
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sec.footer.is_linked_to_previous = False
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run()
    for kind, txt in (("begin", None), ("instr", "PAGE"), ("end", None)):
        if kind == "instr":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
        else:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        r._r.append(el)
    ct = d.add_paragraph(); add_runs(ct, "**Table of Contents**", size=20)
    field(d.add_paragraph(), r'TOC \o "1-2" \h \z \u')
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    for nm in ("Figure", "Table"):
        ct = d.add_paragraph(); add_runs(ct, f"**List of {nm}s**", size=17)
        field(d.add_paragraph(), rf'TOC \h \z \t "{nm} Caption,1"')
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    sec_n = sub = tab = fg = 0
    after_heading = True
    for item in C:
        kind = item[0]
        if kind == "h1":
            sec_n, sub = sec_n + 1, 0
            h = d.add_heading(level=1); add_runs(h, f"{sec_n}   {item[1]}")
            after_heading = True
        elif kind == "h2":
            sub += 1
            h = d.add_heading(level=2); add_runs(h, f"{sec_n}.{sub}   {item[1]}")
            after_heading = True
        elif kind == "p":
            par = d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if not after_heading:
                par.paragraph_format.first_line_indent = Cm(0.6)
            if item[1].rstrip().endswith(":"):
                par.paragraph_format.keep_with_next = True
            add_runs(par, item[1])
            after_heading = False
        elif kind in ("ul", "ol"):
            for x in item[1]:
                par = d.add_paragraph(style="List Bullet" if kind == "ul" else "List Number")
                par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_runs(par, x)
            after_heading = False
        elif kind == "table":
            _, cap, head, rows, kw = item
            tab += 1
            align = kw.get("align", "l" * len(head))
            bold = set(kw.get("bold_rows", []))
            t = d.add_table(rows=1 + len(rows), cols=len(head))
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            widths = kw.get("widths")
            allrows = [head] + rows
            for r_i, row in enumerate(allrows):
                for c_i, val in enumerate(row):
                    cell = t.cell(r_i, c_i)
                    if widths:
                        cell.width = Cm(widths[c_i])
                    par = cell.paragraphs[0]
                    par.paragraph_format.space_after = Pt(1)
                    par.alignment = {"r": WD_ALIGN_PARAGRAPH.RIGHT, "c": WD_ALIGN_PARAGRAPH.CENTER}.get(
                        align[c_i], WD_ALIGN_PARAGRAPH.LEFT)
                    add_runs(par, val, size=11, bold=(r_i == 0 or (r_i - 1) in bold))
                    if r_i == 0:
                        border(cell, "top", 12); border(cell, "bottom", 6)
                    if r_i == len(allrows) - 1:
                        border(cell, "bottom", 12)
                    if kw.get("midrule_before") is not None and r_i - 1 == kw["midrule_before"]:
                        border(cell, "top", 6)
                    if r_i < len(allrows) - 1:
                        par.paragraph_format.keep_with_next = True
            caption(f"Table {tab}: {cap}")
            after_heading = False
        elif kind == "fig":
            _, f, cap, w = item
            fg += 1
            par = d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.keep_with_next = True
            iw, ih = ImageReader(str(FIG / f)).getSize()
            width_cm = 15.8 * w
            if width_cm * ih / iw > 15.5:
                width_cm = 15.5 * iw / ih
            par.add_run().add_picture(str(FIG / f), width=Cm(width_cm))
            caption(f"Figure {fg}: {cap}")
            after_heading = False

    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    h = d.add_heading(level=1); add_runs(h, "References")
    for i, ref in enumerate(REFS):
        par = d.add_paragraph()
        par.paragraph_format.left_indent = Cm(0.9)
        par.paragraph_format.first_line_indent = Cm(-0.9)
        add_runs(par, f"[{i + 1}]  {ref}")

    # ask Word to refresh the contents field when the file is opened
    st_el = d.settings.element
    zoom = st_el.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true")
    after = ["hdrShapeDefaults", "footnotePr", "endnotePr", "compat", "docVars", "rsids", "mathPr",
             "attachedSchema", "themeFontLang", "clrSchemeMapping", "doNotIncludeSubdocsInStats",
             "doNotAutoCompressPictures", "forceUpgrade", "captions", "readModeInkLockDown", "smartTagType",
             "schemaLibrary", "shapeDefaults", "doNotEmbedSmartTags", "decimalSymbol", "listSeparator"]
    anchor = next((c for c in st_el if c.tag.split("}")[1] in after), None)
    if anchor is not None:
        anchor.addprevious(upd)
    else:
        st_el.append(upd)
    d.save(str(out))
    return out


if __name__ == "__main__":
    build_tex()
    print("wrote", build_pdf())
    print("wrote", build_docx())
