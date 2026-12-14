"""Tiny 16:9 slide renderer on top of ReportLab (no PowerPoint/LibreOffice on this machine)."""
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

W, H = 960, 540
FD = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Sans", str(FD / "arial.ttf")))
pdfmetrics.registerFont(TTFont("Sans-B", str(FD / "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("Sans-I", str(FD / "ariali.ttf")))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-B")

NAVY = HexColor("#1F3A5F")
ACCENT = HexColor("#C44E52")
GREY = HexColor("#555555")
LIGHT = HexColor("#EEF2F7")


class Deck:
    def __init__(self, path, title):
        self.c = canvas.Canvas(str(path), pagesize=(W, H))
        self.c.setTitle(title)
        self.n = 0

    def _para(self, text, x, y_top, w, size=20, color=None, leading=None, bold=False):
        st = ParagraphStyle("p", fontName="Sans-B" if bold else "Sans", fontSize=size,
                            leading=leading or size * 1.3, textColor=color or HexColor("#111111"))
        p = Paragraph(text, st)
        _, h = p.wrap(w, 1000)
        p.drawOn(self.c, x, y_top - h)
        return h

    def bullets(self, items, x, y_top, w, size=20, gap=10):
        y = y_top
        for it in items:
            sub = it.startswith("  ")
            it = it.strip()
            bx = x + (28 if sub else 0)
            s = size - 3 if sub else size
            self.c.setFillColor(ACCENT if not sub else GREY)
            self.c.circle(bx + 5, y - s * 0.62, 3.2 if not sub else 2.4, fill=1, stroke=0)
            h = self._para(it, bx + 18, y, w - (bx - x) - 18, size=s)
            y -= h + gap
        return y

    def image(self, path, x, y_top, w=None, h=None):
        iw, ih = ImageReader(str(path)).getSize()
        if w and h:
            s = min(w / iw, h / ih)
        elif w:
            s = w / iw
        else:
            s = h / ih
        dw, dh = iw * s, ih * s
        ox = x + ((w - dw) / 2 if w else 0)
        self.c.drawImage(str(path), ox, y_top - dh, dw, dh, mask="auto")
        return dh

    def slide(self, title, speaker=None, section=None):
        if self.n:
            self.c.showPage()
        self.n += 1
        c = self.c
        c.setFillColor(HexColor("#FFFFFF")); c.rect(0, 0, W, H, fill=1, stroke=0)
        c.setFillColor(NAVY); c.rect(0, H - 70, W, 70, fill=1, stroke=0)
        c.setFillColor(HexColor("#FFFFFF")); c.setFont("Sans-B", 28); c.drawString(40, H - 47, title)
        c.setFillColor(GREY); c.setFont("Sans", 11)
        foot = "CS464 Group 20 · Robust Room Occupancy Estimation"
        c.drawString(40, 18, foot)
        c.drawRightString(W - 40, 18, f"{self.n}")
        if speaker:
            c.setFillColor(LIGHT); c.roundRect(W - 230, H - 62, 200, 26, 6, fill=1, stroke=0)
            c.setFillColor(NAVY); c.setFont("Sans", 12); c.drawCentredString(W - 130, H - 54, speaker)
        return c

    def title_slide(self, title, subtitle, names, date):
        self.n += 1
        c = self.c
        c.setFillColor(NAVY); c.rect(0, 0, W, H, fill=1, stroke=0)
        c.setFillColor(HexColor("#FFFFFF"))
        c.setFont("Sans-B", 38); c.drawCentredString(W / 2, 330, title)
        c.setFont("Sans", 22); c.drawCentredString(W / 2, 285, subtitle)
        c.setFont("Sans", 16)
        for i, n in enumerate(names):
            c.drawCentredString(W / 2, 215 - i * 24, n)
        c.setFont("Sans-I", 14); c.drawCentredString(W / 2, 60, date)

    def box(self, text, x, y_top, w, size=18, fill=LIGHT, color=NAVY):
        st = ParagraphStyle("b", fontName="Sans", fontSize=size, leading=size * 1.3, textColor=color)
        p = Paragraph(text, st)
        _, h = p.wrap(w - 24, 1000)
        self.c.setFillColor(fill); self.c.roundRect(x, y_top - h - 20, w, h + 20, 8, fill=1, stroke=0)
        p.drawOn(self.c, x + 12, y_top - h - 10)
        return h + 20

    def save(self):
        self.c.showPage()
        self.c.save()
