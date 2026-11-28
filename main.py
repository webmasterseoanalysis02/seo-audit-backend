"""
GoogleSEOAudit backend
-----------------------
A small FastAPI service that does the things a browser bookmarklet
structurally cannot: trace a full redirect chain across any domain,
and (once you add your own API keys) fetch real backlink and traffic data.

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000

Then open http://127.0.0.1:8000/docs for interactive API docs (free, from FastAPI).
"""

import os
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="GoogleSEOAudit Backend",
    description="Redirect tracing, backlinks, and traffic data for the GoogleSEOAudit tool.",
    version="0.1.0",
)

# --- CORS ---------------------------------------------------------------
# The bookmarklet runs on whatever site the user is auditing, so its
# origin is different every time. Restrict this in production to just
# the origins you actually trust calling this API from (e.g. your own
# install page's domain), rather than "*".
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this before going live publicly
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _allow_private_network(request, call_next):
    # Lets a bookmarklet running on a public https site reach a server on localhost
    # (Chrome's Private Network Access / Local Network Access preflight).
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


# =========================================================================
# 1. REDIRECT CHAIN — fully working, no API key required
# =========================================================================
# This is the thing the bookmarklet cannot do: fetch's `redirect: 'manual'`
# always returns an opaque response with no readable status or Location
# header, in every browser, for every origin. A server has no such
# restriction — `requests`/`httpx` can read every hop directly.

class RedirectHop(BaseModel):
    url: str
    status_code: Optional[int] = None
    location: Optional[str] = None
    error: Optional[str] = None


class RedirectChainResponse(BaseModel):
    input_url: str
    hops: list[RedirectHop]
    final_url: str
    final_status: Optional[int] = None
    redirect_count: int


MAX_HOPS = 15


@app.get("/api/redirects", response_model=RedirectChainResponse)
def trace_redirects(url: str = Query(..., description="URL to trace, including scheme")):
    """
    Follows a URL through every redirect hop and reports the real
    status code and Location header at each step — including hops
    that cross domains, protocols, or www/non-www, none of which a
    browser will expose to JavaScript.
    """
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "URL must start with http:// or https://")

    hops: list[RedirectHop] = []
    current = url

    with httpx.Client(follow_redirects=False, timeout=10.0) as client:
        for _ in range(MAX_HOPS):
            try:
                resp = client.get(current, headers={"User-Agent": "GoogleSEOAudit-Bot/1.0"})
            except httpx.RequestError as exc:
                hops.append(RedirectHop(url=current, error=str(exc)))
                break

            if 300 <= resp.status_code < 400 and "location" in resp.headers:
                location = str(httpx.URL(resp.headers["location"], base=current))
                hops.append(RedirectHop(url=current, status_code=resp.status_code, location=location))
                current = location
                continue

            hops.append(RedirectHop(url=current, status_code=resp.status_code))
            break
        else:
            hops.append(RedirectHop(url=current, error=f"Stopped after {MAX_HOPS} hops (possible loop)"))

    redirect_count = sum(1 for h in hops if h.location)
    final = hops[-1]

    return RedirectChainResponse(
        input_url=url,
        hops=hops,
        final_url=final.url,
        final_status=final.status_code,
        redirect_count=redirect_count,
    )


@app.get("/api/redirects/variants")
def trace_all_variants(domain: str = Query(..., description="Bare domain, e.g. example.com")):
    """
    Runs trace_redirects() against all 4 http/https/www variants —
    the exact check the bookmarklet has to ask an external tool for,
    now done properly with real status codes for every hop.
    """
    bare = domain.replace("http://", "").replace("https://", "").strip("/")
    bare = re.sub(r"^www\.", "", bare, flags=re.IGNORECASE)
    variants = [
        f"http://{bare}/",
        f"https://{bare}/",
        f"http://www.{bare}/",
        f"https://www.{bare}/",
    ]
    return {v: trace_redirects(v) for v in variants}


# =========================================================================
# 2. BACKLINKS — stubbed, needs your own DataForSEO (or similar) credentials
# =========================================================================
# DataForSEO is the most cost-effective dedicated backlinks API and has a
# real free trial credit. Sign up at dataforseo.com, then set these as
# environment variables — NEVER hardcode them in this file or commit them:
#
#   DATAFORSEO_LOGIN=your_login
#   DATAFORSEO_PASSWORD=your_password
#
# Docs: https://docs.dataforseo.com/v3/backlinks/summary/live/

DATAFORSEO_LOGIN = os.environ.get("DATAFORSEO_LOGIN")
DATAFORSEO_PASSWORD = os.environ.get("DATAFORSEO_PASSWORD")


@app.get("/api/backlinks")
async def get_backlinks(domain: str = Query(..., description="Bare domain, e.g. example.com")):
    if not (DATAFORSEO_LOGIN and DATAFORSEO_PASSWORD):
        raise HTTPException(
            501,
            "Backlinks endpoint is not configured. Set DATAFORSEO_LOGIN and "
            "DATAFORSEO_PASSWORD as environment variables (see comments in main.py) "
            "to enable this endpoint.",
        )

    payload = [{"target": domain, "limit": 100}]
    async with httpx.AsyncClient(auth=(DATAFORSEO_LOGIN, DATAFORSEO_PASSWORD), timeout=20.0) as client:
        resp = await client.post(
            "https://api.dataforseo.com/v3/backlinks/summary/live",
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()


# =========================================================================
# 4. PDF CLIENT REPORT — fully working, no API key required
# =========================================================================
# Takes the issues the bookmarklet already found (Issue/Warning/Opportunity,
# exactly the vocabulary it already uses internally) and renders a clean,
# client-ready PDF with the same severity colors as the tool itself.

from io import BytesIO
from datetime import datetime, timezone

from fastapi.responses import Response
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle


class IssueItem(BaseModel):
    name: str
    type: str  # "Issue" | "Warning" | "Opportunity"
    priority: str  # "High" | "Medium" | "Low"
    count: int = 1


class FindingItem(BaseModel):
    name: str
    type: str  # "Issue" | "Warning" | "Opportunity" | "Good"
    detail: str = ""


class ReportRequest(BaseModel):
    url: str
    domain: str
    logo_url: str = ""
    summary: dict[str, str] = {}
    seo_score: int = 0
    seo_rating: str = ""
    ai_score: int = 0
    issues: list[IssueItem] = []
    schema_findings: list[FindingItem] = []
    ai_findings: list[FindingItem] = []
    performance_findings: list[FindingItem] = []
    tech_stack: list[str] = []
    tech_stack_icons: list[dict] = []
    keywords_top: list[dict] = []
    keywords_seed: str = ""
    social_og: dict[str, str] = {}
    social_twitter: dict[str, str] = {}
    tags_found: list[dict] = []
    redirect_summary: dict = {}


_SEVERITY_COLOR = {
    "Issue": colors.HexColor("#B23A2E"),
    "Warning": colors.HexColor("#B8720A"),
    "Opportunity": colors.HexColor("#1F6F54"),
    "Good": colors.HexColor("#1F6F54"),
}
_SEVERITY_BG = {
    "Issue": colors.HexColor("#FBEAE7"),
    "Warning": colors.HexColor("#FCEFDC"),
    "Opportunity": colors.HexColor("#E7F5EE"),
    "Good": colors.HexColor("#E7F5EE"),
}
_SEVERITY_ORDER = {"Issue": 0, "Warning": 1, "Opportunity": 2, "Good": 3}


from reportlab.graphics.shapes import Drawing, Circle, String, Wedge
from reportlab.graphics import renderPDF
from reportlab.platypus import BaseDocTemplate, CondPageBreak, Flowable, Frame, Image, KeepTogether, PageTemplate, Spacer
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.utils import ImageReader
from xml.sax.saxutils import escape as _esc


def _score_color(score: int):
    if score >= 85:
        return colors.HexColor("#1F8A5B")
    if score >= 60:
        return colors.HexColor("#D98A0B")
    return colors.HexColor("#C4382B")


class ScoreDonut(Flowable):
    """A circular score gauge: colored arc showing score/100, number in the middle."""

    def __init__(self, score: int, label: str, size: int = 34 * mm):
        Flowable.__init__(self)
        self.score = max(0, min(100, int(score)))
        self.label = label
        self.size = size

    def wrap(self, availWidth, availHeight):
        return (self.size, self.size + 7 * mm)

    def draw(self):
        c = self.canv
        r = self.size / 2.0
        cx, cy = r, (self.size / 2.0) + 7 * mm
        ring = 3.6 * mm
        color = _score_color(self.score)

        # track
        c.setStrokeColor(colors.HexColor("#E8EBE8"))
        c.setLineWidth(ring)
        c.circle(cx, cy, r - ring / 2, stroke=1, fill=0)

        # progress arc (starts at top, clockwise)
        if self.score > 0:
            c.setStrokeColor(color)
            c.setLineWidth(ring)
            c.setLineCap(1)
            extent = -360.0 * self.score / 100.0
            p = c.beginPath()
            p.arc(cx - (r - ring / 2), cy - (r - ring / 2),
                  cx + (r - ring / 2), cy + (r - ring / 2),
                  90, extent)
            c.drawPath(p, stroke=1, fill=0)

        # score number
        c.setFillColor(color)
        c.setFont("Helvetica-Bold", 19)
        c.drawCentredString(cx, cy - 4, str(self.score))

        # "/100"
        c.setFillColor(colors.HexColor("#8A938C"))
        c.setFont("Helvetica", 7)
        c.drawCentredString(cx, cy - 13, "/100")

        # label under the donut
        c.setFillColor(colors.HexColor("#5B6660"))
        c.setFont("Helvetica-Bold", 7.5)
        c.drawCentredString(cx, 1.5 * mm, self.label.upper())


def _stat_bar(counts: dict, styles) -> Table:
    """Colored count bar: Issues / Warnings / Opportunities."""
    cell = ParagraphStyle("statcell", parent=styles["Normal"], alignment=1, textColor=colors.white, leading=11)
    data = [[
        Paragraph(f"<font size=15><b>{counts.get('Issue', 0)}</b></font><br/><font size=7>ISSUES</font>", cell),
        Paragraph(f"<font size=15><b>{counts.get('Warning', 0)}</b></font><br/><font size=7>WARNINGS</font>", cell),
        Paragraph(f"<font size=15><b>{counts.get('Opportunity', 0)}</b></font><br/><font size=7>OPPORTUNITIES</font>", cell),
    ]]
    tbl = Table(data, colWidths=[54 * mm, 54 * mm, 54 * mm], rowHeights=[15 * mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#C4382B")),
        ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#D98A0B")),
        ("BACKGROUND", (2, 0), (2, 0), colors.HexColor("#1F8A5B")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return tbl


def _pill(text: str, color) -> Table:
    """A small rounded-looking colored badge."""
    style = ParagraphStyle(f"pill{text}", fontName="Helvetica-Bold", fontSize=6.8,
                           textColor=colors.white, alignment=1, leading=8)
    tbl = Table([[Paragraph(text.upper(), style)]], colWidths=[26 * mm], rowHeights=[5.6 * mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return tbl


def ke_(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "\u2026"


def _fetch_image_bytes(url: str, timeout: float = 4.0) -> Optional[bytes]:
    """Best-effort image download. Never raises — a missing logo must not break the report."""
    if not url:
        return None
    try:
        resp = httpx.get(url, timeout=timeout, follow_redirects=True)
        if resp.status_code == 200 and resp.content:
            return resp.content
    except Exception:
        pass
    return None


def _image_flowable(img_bytes: Optional[bytes], max_w, max_h):
    """Scale an image to fit within max_w x max_h, preserving aspect ratio."""
    if not img_bytes:
        return None
    try:
        iw, ih = ImageReader(BytesIO(img_bytes)).getSize()
        scale = min(max_w / iw, max_h / ih)
        return Image(BytesIO(img_bytes), width=iw * scale, height=ih * scale)
    except Exception:
        return None


def _header_block(title_flowables: list, logo_flowable, total_width=162 * mm, logo_width=28 * mm) -> Table:
    """Title block on the left, website logo (if available) pinned top-right."""
    right = logo_flowable if logo_flowable is not None else Spacer(1, 1)
    tbl = Table([[title_flowables, right]], colWidths=[total_width - logo_width, logo_width])
    tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return tbl


def _health_label(score: int):
    if score >= 90:
        return "Excellent", colors.HexColor("#1F8A5B")
    if score >= 75:
        return "Good", colors.HexColor("#4C9A2A")
    if score >= 50:
        return "Needs work", colors.HexColor("#D98A0B")
    return "Poor", colors.HexColor("#C4382B")


_GAUGE_STOPS = [(0.0, (196, 56, 43)), (0.35, (232, 137, 43)), (0.65, (230, 194, 46)), (1.0, (31, 138, 91))]


def _lerp_color(stops, t):
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        if t <= p1:
            f = 0 if p1 == p0 else (t - p0) / (p1 - p0)
            return colors.Color(*[(c0[k] + (c1[k] - c0[k]) * f) / 255.0 for k in range(3)])
    return colors.Color(*[v / 255.0 for v in stops[-1][1]])


_INK = colors.HexColor("#151A16")
_MUTED = colors.HexColor("#5B6660")
_CARD_BG = colors.HexColor("#F7F8F7")


class Card(Flowable):
    """Rounded dashboard card with an accented title (and optional subtitle); subclasses implement draw_body()."""

    def __init__(self, width, height, title="", subtitle=""):
        Flowable.__init__(self)
        self.cw = width
        self.ch = height
        self.title = title
        self.subtitle = subtitle

    def wrap(self, availWidth, availHeight):
        return (self.cw, self.ch)

    def draw(self):
        c = self.canv
        c.setFillColor(colors.white)
        c.setStrokeColor(colors.HexColor("#DDE3DE"))
        c.setLineWidth(0.7)
        c.roundRect(0, 0, self.cw, self.ch, 3 * mm, fill=1, stroke=1)
        if self.title:
            c.setFillColor(colors.HexColor("#1F6F54"))
            c.roundRect(4 * mm, self.ch - 9.2 * mm, 1.4 * mm, 5.2 * mm, 0.7 * mm, stroke=0, fill=1)
            c.setFillColor(_INK)
            c.setFont("Helvetica-Bold", 10)
            c.drawString(7.4 * mm, self.ch - 8 * mm, self.title)
            if self.subtitle:
                c.setFillColor(_MUTED)
                c.setFont("Helvetica", 6.8)
                c.drawString(7.4 * mm, self.ch - 11.6 * mm, self.subtitle)
        self.draw_body(c)

    def draw_body(self, c):
        pass


class HealthCard(Card):
    """Semicircle health gauge (red -> green) with a knob at the score, like Ahrefs' Health Score."""

    def __init__(self, width, height, score, subtitle):
        Card.__init__(self, width, height, "Health score")
        self.score = max(0, min(100, int(score)))
        self.footnote = subtitle

    def draw_body(self, c):
        import math
        cx = self.cw / 2.0
        R, r, cy = 27 * mm, 18.5 * mm, 21 * mm
        n = 90
        step = 180.0 / n
        for i in range(n):
            c.setFillColor(_lerp_color(_GAUGE_STOPS, (i + 0.5) / n))
            c.wedge(cx - R, cy - R, cx + R, cy + R, 180 - (i + 1) * step, step + 0.8, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.circle(cx, cy, r, stroke=0, fill=1)
        a = math.radians(180 - self.score / 100.0 * 180)
        rm = (R + r) / 2.0
        c.setFillColor(colors.white)
        c.setStrokeColor(_INK)
        c.setLineWidth(1.2)
        c.circle(cx + rm * math.cos(a), cy + rm * math.sin(a), 2.2 * mm, stroke=1, fill=1)
        label, col = _health_label(self.score)
        c.setFillColor(_INK)
        c.setFont("Helvetica-Bold", 28)
        c.drawCentredString(cx, cy + 1.5 * mm, str(self.score))
        c.setFillColor(colors.HexColor("#8A938C"))
        c.setFont("Helvetica", 7)
        c.drawCentredString(cx, cy - 3.5 * mm, "/100")
        c.setFont("Helvetica", 6.5)
        c.drawCentredString(cx - rm, cy - 4 * mm, "0")
        c.drawCentredString(cx + rm, cy - 4 * mm, "100")
        c.setFillColor(col)
        c.roundRect(cx - 14 * mm, 8 * mm, 28 * mm, 6 * mm, 3 * mm, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 8)
        c.drawCentredString(cx, 9.9 * mm, label)
        c.setFillColor(_MUTED)
        c.setFont("Helvetica", 6.8)
        c.drawCentredString(cx, 3.2 * mm, self.footnote)


class IssuesDistCard(Card):
    """Horizontal bars for Issues / Warnings / Opportunities, like Ahrefs' Issues distribution."""

    def __init__(self, width, height, counts, pages):
        Card.__init__(self, width, height, "Issues distribution", "All findings by severity")
        self.counts = counts
        self.pages = pages

    def draw_body(self, c):
        rows = [("Issues", self.counts.get("Issue", 0), colors.HexColor("#C4382B")),
                ("Warnings", self.counts.get("Warning", 0), colors.HexColor("#D98A0B")),
                ("Opportunities", self.counts.get("Opportunity", 0), colors.HexColor("#1F8A5B"))]
        mx = max(max(v for _, v, _ in rows), 1)
        x_bar = 30 * mm
        bar_w = self.cw - x_bar - 13 * mm
        y = self.ch - 20 * mm
        for label, v, col in rows:
            c.setFillColor(_INK)
            c.setFont("Helvetica", 8.5)
            c.drawString(4 * mm, y + 1.3 * mm, label)
            c.setFillColor(colors.HexColor("#E8EBE8"))
            c.roundRect(x_bar, y, bar_w, 4.6 * mm, 2.3 * mm, stroke=0, fill=1)
            if v > 0:
                c.setFillColor(col)
                c.roundRect(x_bar, y, max(bar_w * v / mx, 4.6 * mm), 4.6 * mm, 2.3 * mm, stroke=0, fill=1)
            c.setFillColor(_INK)
            c.setFont("Helvetica-Bold", 9)
            c.drawRightString(self.cw - 4 * mm, y + 1.3 * mm, str(v))
            y -= 11 * mm
        total = sum(v for _, v, _ in rows)
        c.setFillColor(_MUTED)
        c.setFont("Helvetica", 6.8)
        c.drawString(4 * mm, 3.2 * mm, f"{total} issue instances across {self.pages} pages")


class DonutCard(Card):
    """Donut chart with a legend, like Ahrefs' URL distribution cards."""

    def __init__(self, width, height, title, segments, center_value, center_label, subtitle=""):
        Card.__init__(self, width, height, title, subtitle)
        self.segments = segments
        self.center_value = center_value
        self.center_label = center_label

    def draw_body(self, c):
        cx, cy = 22 * mm, (self.ch - 10 * mm) / 2.0
        R, r = 15 * mm, 9.5 * mm
        total = sum(v for _, v, _ in self.segments)
        if total <= 0:
            c.setFillColor(colors.HexColor("#E8EBE8"))
            c.circle(cx, cy, R, stroke=0, fill=1)
        else:
            start = 90.0
            for _, v, col in self.segments:
                if v <= 0:
                    continue
                ext = 360.0 * v / total
                c.setFillColor(col)
                c.setStrokeColor(colors.white)
                c.setLineWidth(0.8)
                c.wedge(cx - R, cy - R, cx + R, cy + R, start, ext, stroke=1, fill=1)
                start += ext
        c.setFillColor(colors.white)
        c.circle(cx, cy, r, stroke=0, fill=1)
        c.setFillColor(_INK)
        c.setFont("Helvetica-Bold", 14)
        c.drawCentredString(cx, cy - 1 * mm, str(self.center_value))
        c.setFillColor(_MUTED)
        c.setFont("Helvetica", 6.3)
        c.drawCentredString(cx, cy - 5 * mm, self.center_label)
        y = cy + (len(self.segments) * 7 * mm) / 2.0 - 4 * mm
        for label, v, col in self.segments:
            c.setFillColor(col)
            c.roundRect(41 * mm, y, 2.6 * mm, 2.6 * mm, 0.5 * mm, stroke=0, fill=1)
            c.setFillColor(_INK)
            c.setFont("Helvetica", 8)
            c.drawString(45 * mm, y + 0.3 * mm, label)
            c.setFont("Helvetica-Bold", 8.5)
            c.drawRightString(self.cw - 4 * mm, y + 0.3 * mm, str(v))
            y -= 7 * mm


def _draw_screen(c, data, x, y, w, h, radius):
    """Draw a screenshot clipped to a rounded rect; grey placeholder if unavailable."""
    c.saveState()
    p = c.beginPath()
    p.roundRect(x, y, w, h, radius)
    c.clipPath(p, stroke=0, fill=0)
    drawn = False
    if data:
        try:
            c.drawImage(ImageReader(BytesIO(data)), x, y, w, h, preserveAspectRatio=False)
            drawn = True
        except Exception:
            drawn = False
    if not drawn:
        c.setFillColor(colors.HexColor("#E8EBE8"))
        c.rect(x, y, w, h, stroke=0, fill=1)
        c.setFillColor(_MUTED)
        c.setFont("Helvetica", 6.5)
        c.drawCentredString(x + w / 2.0, y + h / 2.0, "Preview unavailable")
    c.restoreState()


class DeviceShowcase(Flowable):
    """Homepage shown on a desktop (iMac-style), tablet (iPad-style) and phone (iPhone-style) frame."""

    def __init__(self, shots, width=162 * mm, height=80 * mm):
        Flowable.__init__(self)
        self.shots = shots
        self.cw = width
        self.ch = height
        self.hAlign = "CENTER"

    def wrap(self, availWidth, availHeight):
        return (self.cw, self.ch)

    def _label(self, c, cx, name, spec):
        c.setFillColor(_INK)
        c.setFont("Helvetica-Bold", 7.5)
        c.drawCentredString(cx, 7 * mm, name)
        c.setFillColor(_MUTED)
        c.setFont("Helvetica", 6.5)
        c.drawCentredString(cx, 3.6 * mm, spec)

    def draw(self):
        c = self.canv
        c.setFillColor(_CARD_BG)
        c.setStrokeColor(colors.HexColor("#E1E5E1"))
        c.setLineWidth(0.6)
        c.roundRect(0, 0, self.cw, self.ch, 3 * mm, fill=1, stroke=1)
        c.setFillColor(_INK)
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(4 * mm, self.ch - 7 * mm, "Homepage preview across devices")
        y0 = 12 * mm

        # --- desktop (iMac-style) ---
        dx, dw, bez, chin = 7 * mm, 70 * mm, 2.2 * mm, 8 * mm
        sw = dw - 2 * bez
        sh = sw / 1.6
        base_h, neck_h = 2 * mm, 6 * mm
        body_y = y0 + base_h + neck_h
        body_h = sh + bez + chin
        c.setFillColor(colors.HexColor("#D3D6DB"))
        c.roundRect(dx + dw * 0.30, y0, dw * 0.40, base_h, 1 * mm, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#C4C8CE"))
        neck = c.beginPath()
        neck.moveTo(dx + dw * 0.44, y0 + base_h)
        neck.lineTo(dx + dw * 0.56, y0 + base_h)
        neck.lineTo(dx + dw * 0.53, body_y)
        neck.lineTo(dx + dw * 0.47, body_y)
        neck.close()
        c.drawPath(neck, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#E7E9EC"))
        c.setStrokeColor(colors.HexColor("#C6CAD0"))
        c.setLineWidth(0.6)
        c.roundRect(dx, body_y, dw, body_h, 2.2 * mm, stroke=1, fill=1)
        _draw_screen(c, self.shots.get("desktop"), dx + bez, body_y + chin, sw, sh, 0.8 * mm)
        self._label(c, dx + dw / 2.0, "Desktop", "iMac  |  1440 x 900")

        # --- tablet (iPad-style, portrait) ---
        tx, tw, tb = 86 * mm, 36 * mm, 2.4 * mm
        tsw = tw - 2 * tb
        tsh = tsw / 0.695
        th = tsh + 2 * tb
        ty = y0 + 2 * mm
        c.setFillColor(colors.HexColor("#1B1C1E"))
        c.setStrokeColor(colors.HexColor("#4A4D52"))
        c.setLineWidth(0.8)
        c.roundRect(tx, ty, tw, th, 4 * mm, stroke=1, fill=1)
        _draw_screen(c, self.shots.get("tablet"), tx + tb, ty + tb, tsw, tsh, 1.8 * mm)
        c.setFillColor(colors.HexColor("#3A3C40"))
        c.circle(tx + tw / 2.0, ty + th - tb / 2.0, 0.5 * mm, stroke=0, fill=1)
        self._label(c, tx + tw / 2.0, "Tablet", "iPad  |  820 x 1180")

        # --- phone (iPhone-style) ---
        px, pw, pb = 132 * mm, 23 * mm, 1.5 * mm
        psw = pw - 2 * pb
        psh = psw / 0.462
        ph = psh + 2 * pb
        py = y0 + 2 * mm
        c.setFillColor(colors.HexColor("#2A2C2E"))
        c.rect(px - 0.5 * mm, py + ph * 0.66, 0.5 * mm, 5 * mm, stroke=0, fill=1)
        c.rect(px + pw, py + ph * 0.56, 0.5 * mm, 7 * mm, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#1B1C1E"))
        c.setStrokeColor(colors.HexColor("#4A4D52"))
        c.setLineWidth(0.8)
        c.roundRect(px, py, pw, ph, 4.4 * mm, stroke=1, fill=1)
        _draw_screen(c, self.shots.get("mobile"), px + pb, py + pb, psw, psh, 3.2 * mm)
        c.setFillColor(colors.black)
        c.roundRect(px + pw / 2.0 - 3.2 * mm, py + ph - pb - 3.3 * mm, 6.4 * mm, 1.9 * mm, 0.95 * mm, stroke=0, fill=1)
        self._label(c, px + pw / 2.0, "Mobile", "iPhone  |  390 x 844")


# ---------- screenshots: Microlink (real device emulation) first, WordPress mShots as fallback ----------
_MICROLINK_KEY = os.environ.get("MICROLINK_API_KEY")
_MSHOTS = "https://s0.wp.com/mshots/v1/"
# viewport (vpw x vph), mShots output size (w x h, same aspect ratio), mobile emulation, pixel density
_DEVICES = {
    "desktop": {"vpw": 1440, "vph": 900, "w": 1280, "h": 800, "mobile": False, "dsf": 1},
    "tablet": {"vpw": 820, "vph": 1180, "w": 560, "h": 806, "mobile": True, "dsf": 2},
    "mobile": {"vpw": 390, "vph": 844, "w": 360, "h": 779, "mobile": True, "dsf": 2},
}


def _try_microlink(url: str, spec: dict, trace: list) -> Optional[bytes]:
    endpoint = "https://pro.microlink.io" if _MICROLINK_KEY else "https://api.microlink.io"
    headers = {"x-api-key": _MICROLINK_KEY} if _MICROLINK_KEY else {}
    params = {
        "url": url, "screenshot": "true", "meta": "false", "embed": "screenshot.url",
        "screenshot.type": "jpeg",
        "viewport.width": spec["vpw"], "viewport.height": spec["vph"],
        "viewport.deviceScaleFactor": spec["dsf"],
        "viewport.isMobile": "true" if spec["mobile"] else "false",
        "viewport.hasTouch": "true" if spec["mobile"] else "false",
    }
    t0 = time.time()
    try:
        r = httpx.get(endpoint, params=params, headers=headers, timeout=35.0, follow_redirects=True)
        ctype = (r.headers.get("content-type") or "").lower()
        entry = {"provider": "microlink", "status": r.status_code, "content_type": ctype,
                 "bytes": len(r.content), "seconds": round(time.time() - t0, 1)}
        if not ctype.startswith("image/"):
            entry["body"] = r.text[:160]
        trace.append(entry)
        if r.status_code == 200 and ctype.startswith("image/") and len(r.content) > 5000:
            return r.content
    except Exception as exc:
        trace.append({"provider": "microlink", "error": str(exc)[:160], "seconds": round(time.time() - t0, 1)})
    return None


def _try_mshots(url: str, spec: dict, trace: list, budget_s: float = 25.0) -> Optional[bytes]:
    target = f"{_MSHOTS}{quote(url, safe='')}?w={spec['w']}&h={spec['h']}&vpw={spec['vpw']}&vph={spec['vph']}"
    deadline = time.time() + budget_s
    attempts, last = 0, {}
    while time.time() < deadline:
        attempts += 1
        try:
            r = httpx.get(target, timeout=12.0, follow_redirects=True)
            ctype = (r.headers.get("content-type") or "").lower()
            placeholder = ("/mshots/v1/default" in str(r.url)) or ctype.endswith("gif")
            last = {"provider": "mshots", "status": r.status_code, "content_type": ctype,
                    "bytes": len(r.content), "placeholder": placeholder, "attempts": attempts}
            if r.status_code == 200 and ctype.startswith("image/") and not placeholder and len(r.content) > 5000:
                trace.append(last)
                return r.content
        except Exception as exc:
            last = {"provider": "mshots", "error": str(exc)[:160], "attempts": attempts}
        time.sleep(3.5)
    trace.append(last or {"provider": "mshots", "error": "no attempt made"})
    return None


def _fetch_screenshot(url: str, spec: dict, trace: list) -> Optional[bytes]:
    return _try_microlink(url, spec, trace) or _try_mshots(url, spec, trace)


def _capture_screenshots(url: str):
    """Fetch desktop/tablet/mobile screenshots in parallel. Never raises. Returns (images, trace)."""
    out, trace = {}, []
    try:
        with ThreadPoolExecutor(3) as ex:
            futs = {}
            for name, spec in _DEVICES.items():
                t: list = []
                futs[name] = (ex.submit(_fetch_screenshot, url, spec, t), t)
            for name, (fut, t) in futs.items():
                data = fut.result()
                for e in t:
                    e["device"] = name
                trace.extend(t)
                if data:
                    out[name] = data
    except Exception:
        traceback.print_exc()
    for e in trace:
        print("screenshot:", e)  # visible in the Render logs
    return out, trace


def _shot_reason(trace: list) -> str:
    seen = {}
    for e in trace:
        p = e.get("provider", "?")
        if "error" in e:
            seen[p] = f"{p}: {e['error'][:40]}"
        elif e.get("placeholder"):
            seen[p] = f"{p}: still generating"
        else:
            seen[p] = f"{p}: HTTP {e.get('status')}"
    return "; ".join(seen.values())


class HBar(Flowable):
    """A rounded percentage bar, used for site-wide pattern visualization."""

    def __init__(self, pct: float, color, width=78 * mm, height=4.6 * mm):
        Flowable.__init__(self)
        self.pct = max(0, min(100, pct))
        self.barcolor = color
        self.width = width
        self.height = height

    def wrap(self, availWidth, availHeight):
        return (self.width, self.height)

    def draw(self):
        c = self.canv
        c.setFillColor(colors.HexColor("#E8EBE8"))
        c.roundRect(0, 0, self.width, self.height, self.height / 2.0, fill=1, stroke=0)
        if self.pct > 0:
            fill_w = max(self.width * self.pct / 100.0, self.height)
            c.setFillColor(self.barcolor)
            c.roundRect(0, 0, fill_w, self.height, self.height / 2.0, fill=1, stroke=0)


class CWVGauge(Flowable):
    """A zone-shaded gauge (green/amber/red) with a marker at the actual value —
    same visual language as Google PageSpeed Insights' own Core Web Vitals gauges."""

    def __init__(self, value, good_max, poor_min, scale_max, width=62 * mm, height=4.6 * mm):
        Flowable.__init__(self)
        self.value = value
        self.good_max = good_max
        self.poor_min = poor_min
        self.scale_max = scale_max
        self.width = width
        self.height = height

    def wrap(self, availWidth, availHeight):
        return (self.width, self.height + 3 * mm)

    def draw(self):
        c = self.canv
        y = 3 * mm
        good_w = self.width * (self.good_max / self.scale_max)
        poor_start_w = self.width * (self.poor_min / self.scale_max)
        c.setFillColor(colors.HexColor("#1F8A5B"))
        c.roundRect(0, y, good_w, self.height, 1.1 * mm, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#D98A0B"))
        c.rect(good_w, y, max(poor_start_w - good_w, 0), self.height, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#C4382B"))
        c.roundRect(poor_start_w, y, max(self.width - poor_start_w, 0), self.height, 1.1 * mm, fill=1, stroke=0)
        pos = min(self.width, self.width * (min(self.value, self.scale_max) / self.scale_max))
        c.setFillColor(colors.HexColor("#151A16"))
        c.circle(pos, y + self.height / 2.0, 1.7 * mm, fill=1, stroke=0)


# Metric name -> (good_max, poor_min, scale_max) for the CWV gauge zones,
# matching the same thresholds the bookmarklet itself uses to classify good/needs/poor.
_CWV_SCALES = {
    "Largest Contentful Paint (LCP)": (2.5, 4.0, 8.0),
    "Cumulative Layout Shift (CLS)": (0.1, 0.25, 0.5),
    "Time to First Byte (TTFB)": (800, 1800, 3000),
    "Full Page Load": (2.5, 4.0, 8.0),
}


def _cwv_row(name: str, detail: str, styles, cell_name):
    """Builds a gauge row for a Core Web Vitals finding, parsing the numeric value
    back out of its detail string. Falls back to a plain finding row if the metric
    isn't recognized or the value can't be parsed."""
    scales = _CWV_SCALES.get(name)
    match = re.search(r"[\d.]+", detail) if scales else None
    if not (scales and match):
        return None
    value = float(match.group(0))
    good_max, poor_min, scale_max = scales
    unit = "ms" if "TTFB" in name else ("s" if "LCP" in name or "Load" in name else "")
    name_p = Paragraph(f"<b>{name}</b>", cell_name)
    value_p = Paragraph(f"<font size=9>{value}{unit}</font>", cell_name)
    row = Table([[name_p, CWVGauge(value, good_max, poor_min, scale_max), value_p]],
                colWidths=[52 * mm, 66 * mm, 16 * mm])
    row.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E8EBE8")),
    ]))
    return row


_BRAND = colors.HexColor("#1F6F54")
_SOFT = colors.HexColor("#F3F7F5")
_LINE = colors.HexColor("#E1E5E1")
_GREEN = colors.HexColor("#1F8A5B")
_AMBER = colors.HexColor("#D98A0B")
_RED = colors.HexColor("#C4382B")
_GRAY = colors.HexColor("#B5BCB7")
CONTENT_W = 162 * mm

_SECTION_INTROS = {
    "Page summary": ("The page's core metadata exactly as search engines and social platforms read it: title, meta description, canonical URL and robots directive.",
                     "These fields decide how the page appears in Google results and whether it may be indexed at all. Errors here cost clicks and rankings directly."),
    "On-page findings": ("Automated checks of the page's HTML, headings, images, links and security headers.",
                         "Each finding is ranked Issue (fix first), Warning (fix soon) or Opportunity (improvement). Clearing the issues removes the most ranking and usability risk."),
    "Top content keyword phrases": ("The 2-6 word phrases that appear most prominently in the title, headings and description.",
                                    "Search engines infer a page's topic from these phrases. If the phrases you want to rank for are missing or buried, the page is unlikely to match those searches."),
    "Schema.org markup": ("Structured data (JSON-LD) that labels the page's entities - organisation, products, FAQs - in a machine-readable way.",
                          "It makes the page eligible for rich results in Google and helps AI answer engines understand and cite it. Missing recommended fields reduce that eligibility."),
    "Social tags (Open Graph / Twitter)": ("Tags that control the title, description and image shown when the page is shared on social platforms and messaging apps.",
                                           "A good share preview lifts click-through from social and chat; missing tags produce random or blank previews."),
    "Google tags found": ("Google Analytics, Tag Manager, Ads and Search Console verification IDs detected in the page source.",
                          "They show whether traffic and conversions are measured and whether the site is verified in Search Console. Without tracking, decisions are made blind."),
    "Performance (Core Web Vitals)": ("Real load measurements from the browser: LCP (main content load), CLS (layout shift), TTFB (server response) and full page load.",
                                      "Core Web Vitals are a Google ranking signal and strongly affect bounce rate and conversions, especially on mobile."),
    "Redirects (www / https variants)": ("How the four address variants (http/https, with and without www) resolve.",
                                         "Every variant should redirect to one canonical address. Splits dilute link equity and create duplicate content."),
    "AI crawler & answer-engine readiness": ("Whether AI crawlers and answer engines (ChatGPT, Claude, Perplexity, Gemini) can access, read and cite the page: robots rules, llms.txt, JavaScript dependence and schema.",
                                             "More discovery now happens inside AI answers. Pages AI systems cannot read or trust are not cited (GEO / AEO)."),
    "Detected technologies": ("The CMS, frameworks, analytics, libraries and services identified from the page source and server headers.",
                              "Knowing the stack shows which fixes are one-click plugin settings and which need development, and exposes outdated or risky components."),
}
_PART_INTROS = {
    "SEO REPORT": ("Traditional search optimisation: metadata, content, structure, social sharing and performance.",
                   "These factors decide how well the page ranks and how it looks in classic Google results."),
    "AI-SEO REPORT  (GEO / AEO)": ("Generative and answer-engine optimisation: how visible and citable the page is to AI assistants and AI search.",
                                  "Brands that AI systems can read and trust get mentioned in generated answers; others are invisible there."),
}

_EXPLAIN_RULES = [
    (r"title.*missing", "The page has no <title> tag.", "The title is the strongest on-page ranking signal and the headline shown in search results.", "Add a unique 30-60 character title that leads with the main keyword and ends with the brand."),
    (r"title.*(over 60|too long)", "The title is longer than about 60 characters.", "Google truncates long titles with an ellipsis, cutting off keywords and the brand.", "Shorten to 50-60 characters and move the key phrase to the front."),
    (r"title.*(under|below|short)", "The title is shorter than 30 characters.", "A short title wastes space that could target secondary keywords and persuade the click.", "Expand to 40-60 characters with the primary keyword and a benefit."),
    (r"meta description.*missing", "The page has no meta description.", "Google writes its own snippet, often a poor one, which lowers click-through.", "Write a unique 120-155 character description with a call to action."),
    (r"meta description.*(over|too long)", "The meta description is longer than about 155 characters.", "Google cuts long descriptions mid-sentence, hiding your call to action.", "Trim to 120-155 characters."),
    (r"meta description.*(under|below|short)", "The meta description is very short.", "A thin snippet gives searchers little reason to click.", "Expand to 120-155 characters."),
    (r"h1.*missing", "The page has no H1 heading.", "The H1 states the page's main topic for users and search engines and is a key accessibility landmark.", "Add exactly one H1 containing the primary keyword."),
    (r"h1.*multiple", "The page has more than one H1.", "Several H1s dilute the main-topic signal and blur the document outline.", "Keep one H1 and change the others to H2 or H3."),
    (r"h2", "A heading-structure problem with H2 tags.", "Clear sub-headings help readers scan and tell search engines how the content is organised.", "Use descriptive, unique H2 sub-headings."),
    (r"non-sequential", "Heading levels skip (for example H2 straight to H4).", "It breaks the logical outline used by screen readers and crawlers.", "Use headings in order without skipping levels."),
    (r"canonical.*missing", "The page does not declare a canonical URL.", "Without it, duplicate URLs (tracking parameters, www/non-www) can split ranking signals.", "Add a self-referencing rel=canonical to every indexable page."),
    (r"viewport", "The page has no viewport meta tag.", "Google indexes the mobile version first; without it pages render zoomed-out on phones and fail mobile checks.", "Add <meta name=viewport content=\"width=device-width, initial-scale=1\">."),
    (r"alt text", "Images are missing alt text.", "Alt text is how search engines and screen readers understand images; without it you lose image-search traffic and fail accessibility checks.", "Add concise, descriptive alt text to every meaningful image; leave it empty only for purely decorative ones."),
    (r"over 100 kb", "Image files larger than 100 KB.", "Heavy images are the most common cause of slow Largest Contentful Paint.", "Compress and serve WebP/AVIF at the displayed size."),
    (r"missing size", "Images have no width/height attributes.", "The browser cannot reserve space, which causes layout shift (CLS) as images load.", "Add width and height attributes that match the image's aspect ratio."),
    (r"missing title attribute", "Images have no title attribute.", "Minor: not a ranking factor, but it adds a helpful tooltip.", "Add where it genuinely helps the visitor."),
    (r"structured data", "The page has no JSON-LD structured data.", "Schema enables rich results and helps AI systems understand who and what the page is about.", "Add Organization/LocalBusiness, Product, Article or FAQPage schema as appropriate and test it in Google's Rich Results Test."),
    (r"https", "The page is not served over HTTPS.", "HTTPS is a ranking signal and browsers warn visitors about HTTP pages.", "Install a certificate and 301-redirect all HTTP URLs to HTTPS."),
    (r"x-frame-options", "The X-Frame-Options header is not set.", "Without it, other sites can embed yours in a frame (clickjacking).", "Add X-Frame-Options: SAMEORIGIN (or a CSP frame-ancestors rule) at the server or CDN."),
    (r"referrer-policy", "The Referrer-Policy header is not set.", "Browsers may leak full page URLs to third parties.", "Add Referrer-Policy: strict-origin-when-cross-origin."),
    (r"strict-transport", "The Strict-Transport-Security header is not set.", "Visitors can be downgraded to insecure HTTP on their first request.", "Add Strict-Transport-Security: max-age=31536000; includeSubDomains."),
    (r"content-security", "No Content-Security-Policy header is set.", "A CSP limits what scripts can run and is the main defence against script injection.", "Start with a report-only CSP, then enforce it."),
    (r"noindex|blocked by robots|x-robots", "The page tells search engines not to index or crawl it.", "A noindexed or blocked page cannot appear in search results.", "Remove the noindex/block if the page should rank."),
    (r"broken internal", "Internal links point to URLs that return errors.", "Broken links waste crawl budget and frustrate visitors.", "Fix or 301-redirect each 4xx/5xx URL."),
    (r"anchor text", "Internal links have no anchor text.", "Anchor text tells search engines what the linked page is about.", "Use short, descriptive link text instead of images-only or empty links."),
    (r"readab|content.*(short|thin|low)", "The page content is thin or hard to read.", "Helpful, readable content is what satisfies searchers and earns rankings.", "Expand and simplify the copy: shorter sentences, clear headings, real answers."),
    (r"not reflected in title", "The page's main keywords are missing from the title.", "A title that does not match the content weakens relevance for the target searches.", "Work the primary keyword phrase into the title."),
    (r"open graph", "Open Graph tags are missing or incomplete.", "Shared links show a blank or random preview, reducing clicks from social and chat apps.", "Add og:title, og:description, og:image and og:url."),
    (r"twitter", "Twitter/X card tags are missing.", "Links shared on X show a plain preview.", "Add twitter:card, twitter:title and twitter:image."),
    (r"analytics", "No Google Analytics or Tag Manager tag was detected.", "Without analytics you cannot measure traffic, conversions or the impact of SEO work.", "Install GA4 (or GTM) and verify it in Search Console."),
    (r"robots\.txt", "No robots.txt file was found.", "It tells crawlers what to skip and where the sitemap is.", "Create /robots.txt with a Sitemap: line."),
    (r"sitemap", "The XML sitemap is not declared in robots.txt.", "Declaring it helps crawlers discover every page quickly.", "Add a Sitemap: line to robots.txt."),
]
_GENERIC_EXPLAIN = {
    "Issue": ("A problem that is likely to hurt rankings or usability.", "Issues are the most damaging findings.", "Review the affected pages and correct this item first."),
    "Warning": ("A weakness worth fixing soon.", "Warnings add up and can limit performance.", "Review the affected pages and correct this item."),
    "Opportunity": ("An improvement that can lift performance.", "Opportunities are low-risk wins once issues are cleared.", "Apply the improvement where it makes sense."),
}


def _explain(name: str, ftype: str):
    low = (name or "").lower()
    for pat, what, why, fix in _EXPLAIN_RULES:
        if re.search(pat, low):
            return what, why, fix
    return _GENERIC_EXPLAIN.get(ftype, _GENERIC_EXPLAIN["Opportunity"])


def _callout(what: str, why: str) -> Table:
    st = ParagraphStyle("callout", fontName="Helvetica", fontSize=8.4, leading=11.8, textColor=colors.HexColor("#2B3430"))
    body = Paragraph(f"<b>What it is.</b> {_esc(what)}<br/><b>Why it matters.</b> {_esc(why)}", st)
    t = Table([[body]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), _SOFT), ("LINEBEFORE", (0, 0), (0, -1), 3, _BRAND),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


def _add_intro(story, title: str):
    info = _SECTION_INTROS.get(title)
    if info:
        story.append(_callout(*info))
        story.append(Spacer(1, 3 * mm))


class SectionHeader(Flowable):
    """Numbered section header: green number chip, big title, subtitle and a hairline."""

    def __init__(self, number: str, title: str, subtitle: str = ""):
        Flowable.__init__(self)
        self.number, self.title, self.subtitle = number, title, subtitle
        self.bookmark_title = f"{number}  {title}"
        self.keepWithNext = 1

    def wrap(self, availWidth, availHeight):
        return (CONTENT_W, 18 * mm)

    def draw(self):
        c = self.canv
        c.setFillColor(_BRAND)
        c.roundRect(0, 4 * mm, 11 * mm, 11 * mm, 2.5 * mm, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 10.5)
        c.drawCentredString(5.5 * mm, 8 * mm, self.number)
        c.setFillColor(_INK)
        c.setFont("Helvetica-Bold", 15.5)
        c.drawString(15 * mm, 10 * mm, self.title)
        if self.subtitle:
            c.setFillColor(_MUTED)
            c.setFont("Helvetica", 8.5)
            c.drawString(15 * mm, 5 * mm, self.subtitle)
        c.setStrokeColor(_LINE)
        c.setLineWidth(0.8)
        c.line(0, 0.8 * mm, CONTENT_W, 0.8 * mm)


class DotLabel(Flowable):
    """A status dot with a short label, used in the matrix and detail tables."""

    def __init__(self, color, text="", width=14 * mm, size=7):
        Flowable.__init__(self)
        self.color, self.text, self.w, self.size = color, text, width, size

    def wrap(self, availWidth, availHeight):
        return (self.w, 4 * mm)

    def draw(self):
        c = self.canv
        c.setFillColor(self.color)
        c.circle(1.6 * mm, 2 * mm, 1.4 * mm, stroke=0, fill=1)
        if self.text:
            c.setFillColor(_INK)
            c.setFont("Helvetica", self.size)
            c.drawString(4.2 * mm, 1.3 * mm, self.text)


class StatTile(Flowable):
    def __init__(self, value, label, color=None, width=38 * mm, height=17 * mm):
        Flowable.__init__(self)
        self.value, self.label, self.color, self.w, self.h = str(value), label, color or _INK, width, height

    def wrap(self, availWidth, availHeight):
        return (self.w, self.h)

    def draw(self):
        c = self.canv
        c.setFillColor(_CARD_BG)
        c.setStrokeColor(colors.HexColor("#DDE3DE"))
        c.setLineWidth(0.6)
        c.roundRect(0, 0, self.w, self.h, 2.5 * mm, stroke=1, fill=1)
        c.setFillColor(self.color)
        c.roundRect(0, 2.5 * mm, 1.3 * mm, self.h - 5 * mm, 0.6 * mm, stroke=0, fill=1)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(4.5 * mm, self.h - 9.2 * mm, self.value)
        c.setFillColor(_MUTED)
        c.setFont("Helvetica", 7)
        c.drawString(4.5 * mm, 3.6 * mm, self.label)


def _tiles_row(tiles):
    cells, widths = [], []
    for i, t in enumerate(tiles):
        if i:
            cells.append("")
            widths.append(3.33 * mm)
        cells.append(t)
        widths.append(38 * mm)
    tbl = Table([cells], colWidths=widths)
    tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return tbl


def _section_divider(text: str, styles):
    """Part banner (e.g. SEO REPORT) with its explanation underneath."""
    st = ParagraphStyle("banner", fontName="Helvetica-Bold", fontSize=11.5, textColor=colors.white, leading=14)
    t = Table([[Paragraph(_esc(text), st)]], colWidths=[CONTENT_W], rowHeights=[9.5 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), _INK), ("LINEBEFORE", (0, 0), (0, -1), 4, _BRAND),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 11)]))
    parts = [t]
    info = _PART_INTROS.get(text)
    if info:
        parts += [Spacer(1, 2 * mm), _callout(*info)]
    return KeepTogether(parts)


# ---------- page template: hero band, running header, "Page x of y" footer, PDF bookmarks ----------
class NumberedCanvas(rl_canvas.Canvas):
    footer = ""

    def __init__(self, *args, **kwargs):
        rl_canvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total)
            rl_canvas.Canvas.showPage(self)
        rl_canvas.Canvas.save(self)

    def _draw_footer(self, total):
        w, _h = A4
        self.setStrokeColor(_LINE)
        self.setLineWidth(0.5)
        self.line(24 * mm, 13 * mm, w - 24 * mm, 13 * mm)
        self.setFont("Helvetica", 7.2)
        self.setFillColor(_MUTED)
        self.drawString(24 * mm, 9 * mm, self.footer)
        self.drawRightString(w - 24 * mm, 9 * mm, f"Page {self._pageNumber} of {total}")


class _ReportDoc(BaseDocTemplate):
    HERO_H = 44 * mm

    def __init__(self, buf, meta: dict):
        w, h = A4
        BaseDocTemplate.__init__(self, buf, pagesize=A4, title=meta.get("pdf_title", "SEO Audit Report"), author="GoogleSEOAudit")
        self.meta = meta
        fx, fw = 24 * mm, w - 48 * mm
        first = Frame(fx, 16 * mm, fw, h - 16 * mm - self.HERO_H - 8 * mm, id="first", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        later = Frame(fx, 16 * mm, fw, h - 16 * mm - 22 * mm, id="later", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([
            PageTemplate(id="first", frames=[first], onPage=self._on_first, autoNextPageTemplate="later"),
            PageTemplate(id="later", frames=[later], onPage=self._on_later),
        ])

    def _on_first(self, canv, doc):
        w, h = A4
        m = self.meta
        canv.saveState()
        canv.setFillColor(_INK)
        canv.rect(0, h - self.HERO_H, w, self.HERO_H, stroke=0, fill=1)
        canv.setFillColor(_BRAND)
        canv.rect(0, h - self.HERO_H, w, 1.6 * mm, stroke=0, fill=1)
        canv.setFillColor(colors.HexColor("#7BC79A"))
        canv.saveState()
        label = canv.beginText(24 * mm, h - 14 * mm)
        label.setFont("Helvetica-Bold", 8)
        label.setCharSpace(1.4)
        label.textOut(m.get("label", "SEO AUDIT REPORT"))
        canv.drawText(label)
        canv.restoreState()
        maxw = w - 48 * mm - 26 * mm - 8 * mm
        domain = m.get("domain", "")
        canv.setFillColor(colors.white)
        size = 22
        while size > 13 and stringWidth(domain, "Helvetica-Bold", size) > maxw:
            size -= 1
        canv.setFont("Helvetica-Bold", size)
        canv.drawString(24 * mm, h - 25 * mm, domain)
        canv.setFillColor(colors.HexColor("#B8C2BC"))
        canv.setFont("Helvetica", 8.8)
        sub_txt = m.get("subtitle", "")
        if stringWidth(sub_txt, "Helvetica", 8.8) > maxw:
            while sub_txt and stringWidth(sub_txt + "\u2026", "Helvetica", 8.8) > maxw:
                sub_txt = sub_txt[:-1]
            sub_txt += "\u2026"
        canv.drawString(24 * mm, h - 32.5 * mm, sub_txt)
        tile = 26 * mm
        tx, ty = w - 24 * mm - tile, h - self.HERO_H + (self.HERO_H - tile) / 2.0 + 0.8 * mm
        canv.setFillColor(colors.white)
        canv.roundRect(tx, ty, tile, tile, 3 * mm, stroke=0, fill=1)
        logo = m.get("logo")
        if logo:
            try:
                canv.drawImage(ImageReader(BytesIO(logo)), tx + 2.5 * mm, ty + 2.5 * mm, tile - 5 * mm, tile - 5 * mm, preserveAspectRatio=True, mask="auto")
            except Exception:
                pass
        canv.restoreState()

    def _on_later(self, canv, doc):
        w, h = A4
        canv.saveState()
        canv.setStrokeColor(_LINE)
        canv.setLineWidth(0.6)
        canv.line(24 * mm, h - 13 * mm, w - 24 * mm, h - 13 * mm)
        canv.setFont("Helvetica-Bold", 7.5)
        canv.setFillColor(_INK)
        canv.drawString(24 * mm, h - 10 * mm, self.meta.get("domain", ""))
        canv.setFont("Helvetica", 7.5)
        canv.setFillColor(_MUTED)
        canv.drawRightString(w - 24 * mm, h - 10 * mm, self.meta.get("label", ""))
        canv.restoreState()

    def afterFlowable(self, flowable):
        t = getattr(flowable, "bookmark_title", None)
        if t:
            key = f"bm{self.page}_{id(flowable)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(t, key, 0, 0)


def _render_doc(story, meta: dict) -> bytes:
    buf = BytesIO()
    doc = _ReportDoc(buf, meta)

    class _NC(NumberedCanvas):
        footer = meta.get("footer", "")

    doc.build(story, canvasmaker=_NC)
    buf.seek(0)
    return buf.read()


def _domain_of(u: str) -> str:
    try:
        from urllib.parse import urlparse
        return urlparse(u if "://" in u else "https://" + u).netloc or u
    except Exception:
        return u


def _path_of(url: str) -> str:
    from urllib.parse import urlparse
    p = urlparse(url)
    path = (p.path or "/") + (("?" + p.query) if p.query else "")
    return path if len(path) <= 58 else path[:55] + "\u2026"


# ---------- per-page evidence: states, matrix, detail cards ----------
def _title_state(t):
    if t is None:
        return (_GRAY, "n/a", "No data")
    n = len(t)
    if n == 0:
        return (_RED, "0", "Missing")
    if n > 60:
        return (_AMBER, str(n), "Too long")
    if n < 30:
        return (_AMBER, str(n), "Short")
    return (_GREEN, str(n), "Good")


def _desc_state(t):
    if t is None:
        return (_GRAY, "n/a", "No data")
    n = len(t)
    if n == 0:
        return (_AMBER, "0", "Missing")
    if n > 160:
        return (_AMBER, str(n), "Too long")
    if n < 70:
        return (_AMBER, str(n), "Short")
    return (_GREEN, str(n), "Good")


def _h1_state(h1):
    if h1 is None:
        return (_GRAY, "n/a", "No data")
    n = len(h1)
    if n == 0:
        return (_RED, "0", "Missing")
    if n > 1:
        return (_AMBER, str(n), "Multiple")
    return (_GREEN, "1", "Good")


def _index_state(d):
    if not d:
        return (_GRAY, "n/a", "No data")
    if "noindex" in (d.get("robots") or "").lower():
        return (_RED, "Noindex", "Noindex")
    return (_GREEN, "Index", "Indexable")


def _alt_state(images):
    if images is None:
        return (_GRAY, "n/a", 0, 0)
    total = len(images)
    missing = sum(1 for im in images if im.get("alt") in (None, ""))
    if total == 0:
        return (_GRAY, "0", 0, 0)
    if missing == 0:
        return (_GREEN, str(total), total, 0)
    return (_RED, f"{missing}/{total}", total, missing)


def _worst_color(findings):
    types = {f.type for f in findings}
    if "Issue" in types:
        return _RED
    if "Warning" in types:
        return _AMBER
    if "Opportunity" in types:
        return colors.HexColor("#7BC79A")
    return _GREEN


def _pages_matrix(pages, styles):
    hd = ParagraphStyle("mh", fontName="Helvetica-Bold", fontSize=7.4, textColor=_MUTED, leading=9)
    pc = ParagraphStyle("mp", fontName="Helvetica", fontSize=7.4, textColor=_INK, leading=9.2, wordWrap="CJK")
    rows = [[Paragraph("#", hd), Paragraph("PAGE", hd), Paragraph("TITLE", hd), Paragraph("META", hd), Paragraph("H1", hd), Paragraph("INDEX", hd), Paragraph("IMG ALT", hd), Paragraph("ISSUES", hd)]]
    for i, pg in enumerate(pages, 1):
        d = pg.data or {}
        has = bool(d) and not d.get("error")
        title = _title_state(d.get("title") if has else None)
        desc = _desc_state(d.get("description") if has else None)
        h1 = _h1_state(d.get("h1") if has else None)
        idx = _index_state(d if has else {})
        alt = _alt_state(d.get("images") if has else None)
        wc = _worst_color(pg.findings) if pg.ok else _GRAY
        label = _esc(_path_of(pg.url)) + ("" if pg.ok else " (not fetched)")
        rows.append([Paragraph(str(i), pc), Paragraph(label, pc),
                     DotLabel(title[0], title[1], 12 * mm), DotLabel(desc[0], desc[1], 12 * mm), DotLabel(h1[0], h1[1], 10 * mm),
                     DotLabel(idx[0], idx[1], 15 * mm), DotLabel(alt[0], alt[1], 15 * mm), DotLabel(wc, str(len(pg.findings)), 12 * mm)])
    tbl = Table(rows, colWidths=[8 * mm, 64 * mm, 14 * mm, 14 * mm, 12 * mm, 17 * mm, 17 * mm, 16 * mm], repeatRows=1)
    tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, 0), _SOFT),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, _LINE), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def _page_card(idx, pg, styles):
    d = pg.data or {}
    has = bool(d) and not d.get("error")
    kv = ParagraphStyle("kv", fontName="Helvetica", fontSize=8.2, leading=10.6, textColor=_INK, wordWrap="CJK")
    lab = ParagraphStyle("lab", fontName="Helvetica-Bold", fontSize=7.4, leading=10, textColor=_MUTED)
    muted = ParagraphStyle("kvm", fontName="Helvetica", fontSize=7.4, leading=10, textColor=_MUTED)
    urlst = ParagraphStyle("urlst", fontName="Helvetica-Bold", fontSize=8.6, leading=11, textColor=_INK, wordWrap="CJK")
    chip = ParagraphStyle("chip2", fontName="Helvetica-Bold", fontSize=10, textColor=colors.white, alignment=1)
    n_find = len(pg.findings)
    wc = _worst_color(pg.findings)
    head = Table([[Paragraph(f"{idx:02d}", chip), Paragraph(_esc(pg.url) + ("" if pg.ok else "  (could not be fetched)"), urlst),
                   Paragraph(f"<font color='{wc.hexval()}'><b>{n_find}</b></font> <font color='#5B6660'>finding(s)</font>", ParagraphStyle("hr", fontName="Helvetica", fontSize=8.4, alignment=2))]],
                 colWidths=[12 * mm, 120 * mm, 30 * mm])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), _BRAND), ("BACKGROUND", (1, 0), (-1, 0), _SOFT), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                              ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("LEFTPADDING", (1, 0), (1, 0), 9), ("RIGHTPADDING", (2, 0), (2, 0), 9)]))
    flow = [head]
    if has:
        title, desc = d.get("title") or "", d.get("description") or ""
        h1 = d.get("h1") or []
        canon = d.get("canonical") or ""
        robots = d.get("robots") or ""
        ts, ds, hs, ix = _title_state(title), _desc_state(desc), _h1_state(h1), _index_state(d)
        def same(a, b):
            return a.rstrip("/").lower() == b.rstrip("/").lower()
        if not canon:
            cs = (_AMBER, "Missing")
        elif same(canon, pg.url):
            cs = (_GREEN, "Self")
        else:
            cs = (_AMBER, "Elsewhere")
        words = d.get("words")
        content_state = (_GRAY, "n/a") if words is None else ((_AMBER, "Thin") if words < 300 else (_GREEN, "Good"))
        schema = d.get("schema") or []
        og = (_GREEN, "Good") if d.get("ogTitle") else (_AMBER, "Missing")
        def val(txt, extra=""):
            txt = txt if txt else "<font color='#8A938C'>Not set</font>"
            return Paragraph(f"{txt}{extra}", kv)
        rows = [
            ("Title", val(_esc(title), f" <font color='#8A938C'>({len(title)} characters)</font>" if title else ""), ts),
            ("Meta description", val(_esc(desc), f" <font color='#8A938C'>({len(desc)} characters)</font>" if desc else ""), ds),
            ("H1", val(_esc(" | ".join(h1)), f" <font color='#8A938C'>({len(h1)} H1 tags)</font>" if len(h1) > 1 else ""), hs),
            ("Canonical", val(_esc(canon)), (cs[0], "", cs[1])),
            ("Indexability", Paragraph(_esc(robots) if robots else "<font color='#8A938C'>No robots meta tag (default: index, follow)</font>", kv), ix),
            ("Language", val(_esc(d.get("lang") or "")), (_GREEN if d.get("lang") else _AMBER, "", "Good" if d.get("lang") else "Missing")),
            ("Content", Paragraph(f"{words if words is not None else 'n/a'} words &middot; {d.get('h2', 0)} H2 &middot; {d.get('h3', 0)} H3 &middot; {d.get('linksInt', 0)} internal / {d.get('linksExt', 0)} external links", kv), (content_state[0], "", content_state[1])),
            ("Structured data", val(_esc(", ".join(schema))), (_GREEN if schema else _AMBER, "", "Found" if schema else "None")),
            ("Open Graph", val(_esc(d.get("ogImage") or ("og:title present" if d.get("ogTitle") else ""))), (og[0], "", og[1])),
        ]
        tbl_rows = [[Paragraph(f"<b>{lbl}</b>", lab), v, DotLabel(st[0], st[2], 18 * mm, 7)] for lbl, v, st in rows]
        snap = Table(tbl_rows, colWidths=[28 * mm, 116 * mm, 18 * mm])
        snap.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, _LINE),
                                  ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (0, -1), 9)]))
        flow.append(snap)
    else:
        flow.append(Spacer(1, 2 * mm))
        flow.append(Paragraph("Detailed page data was not collected for this page. Re-run the audit with the latest bookmarklet.", muted))
    flow = [KeepTogether(flow)]

    # findings on this page
    if pg.findings:
        frows = [[_pill(f.type, _SEVERITY_COLOR.get(f.type, colors.grey)), Paragraph(_esc(f.name), kv)] for f in pg.findings]
        ft = Table(frows, colWidths=[28 * mm, 134 * mm])
        ft.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, _LINE),
                                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (0, -1), 9)]))
        flow += [Spacer(1, 2 * mm), ft]
    elif pg.ok:
        flow += [Spacer(1, 2 * mm), Paragraph("<font color='#1F8A5B'><b>No issues found on this page.</b></font>", kv)]

    # image table
    imgs = d.get("images") if has else None
    if imgs:
        total = d.get("imagesTotal", len(imgs))
        rows = [[Paragraph("#", lab), Paragraph("IMAGE URL", lab), Paragraph("ALT TEXT", lab), Paragraph("ALT", lab)]]
        small = ParagraphStyle("imgu", fontName="Helvetica", fontSize=6.7, leading=8.4, textColor=_INK, wordWrap="CJK")
        for i, im in enumerate(imgs, 1):
            alt = im.get("alt")
            missing = alt in (None, "")
            alt_txt = "<font color='#C4382B'>No alt attribute</font>" if alt is None else ("<font color='#C4382B'>(empty)</font>" if alt == "" else _esc(alt[:90]))
            rows.append([Paragraph(str(i), small), Paragraph(_esc(str(im.get("src", ""))[:230]), small), Paragraph(alt_txt, small),
                         DotLabel(_RED if missing else _GREEN, "Missing" if missing else "OK", 15 * mm, 6.8)])
        it = Table(rows, colWidths=[8 * mm, 94 * mm, 44 * mm, 16 * mm], repeatRows=1)
        it.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, 0), _SOFT), ("LINEBELOW", (0, 0), (-1, -1), 0.3, _LINE),
                                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4)]))
        note = f"Showing the first {len(imgs)} of {total} images." if total > len(imgs) else ""
        flow += [Spacer(1, 3 * mm), Paragraph(f"<b>Images ({total})</b>", ParagraphStyle("ih", fontName="Helvetica-Bold", fontSize=8.6, textColor=_INK, keepWithNext=1)), Spacer(1, 1.5 * mm), it]
        if note:
            flow.append(Paragraph(f"<font color='#8A938C'>{note}</font>", muted))
    elif has:
        flow += [Spacer(1, 2 * mm), Paragraph("<font color='#8A938C'>No images found on this page.</font>", muted)]
    return [CondPageBreak(80 * mm)] + flow + [Spacer(1, 8 * mm)]


def _priority_section(by_check, n, styles):
    cell = ParagraphStyle("pf", fontName="Helvetica", fontSize=8.4, leading=11.6, textColor=colors.HexColor("#2B3430"))
    nm = ParagraphStyle("pfn", fontName="Helvetica-Bold", fontSize=9.6, leading=12, textColor=_INK)
    weight = {"Issue": 3, "Warning": 2, "Opportunity": 1}
    ranked = sorted(by_check.items(), key=lambda kv: (-(weight.get(kv[1]["type"], 1) * kv[1]["count"]), kv[0]))
    out = []
    for rank, (name, info) in enumerate(ranked[:8], 1):
        color = _SEVERITY_COLOR.get(info["type"], colors.grey)
        what, why, fix = _explain(name, info["type"])
        pct = round(100 * info["count"] / n) if n else 0
        top = [Paragraph(f"<b>{rank}</b>", ParagraphStyle("rk", fontName="Helvetica-Bold", fontSize=11, textColor=color, alignment=1)),
               Paragraph(_esc(name), nm), _pill(info["type"], color), HBar(pct, color, width=40 * mm),
               Paragraph(f"<font size=8.5><b>{info['count']}</b> / {n} pages</font>", cell)]
        detail = Paragraph(f"<b>What it is.</b> {_esc(what)}<br/><b>Why it matters.</b> {_esc(why)}<br/><b>How to fix.</b> {_esc(fix)}", cell)
        card = Table([top, ["", detail, "", "", ""]], colWidths=[10 * mm, 56 * mm, 28 * mm, 44 * mm, 24 * mm])
        card.setStyle(TableStyle([("SPAN", (1, 1), (4, 1)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BOX", (0, 0), (-1, -1), 0.6, _LINE),
                                  ("LINEBEFORE", (0, 0), (0, -1), 3, color), ("TOPPADDING", (0, 0), (-1, 0), 7), ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
                                  ("TOPPADDING", (0, 1), (-1, 1), 2), ("BOTTOMPADDING", (0, 1), (-1, 1), 8), ("LEFTPADDING", (1, 1), (1, 1), 4)]))
        out += [KeepTogether([card]), Spacer(1, 3 * mm)]
    rest = ranked[8:]
    if rest:
        out += [Spacer(1, 2 * mm), Paragraph("<b>Other findings</b>", ParagraphStyle("of", fontName="Helvetica-Bold", fontSize=9.5, textColor=_INK, keepWithNext=1)), Spacer(1, 2 * mm)]
        rows = []
        for name, info in rest:
            color = _SEVERITY_COLOR.get(info["type"], colors.grey)
            rows.append([Paragraph(_esc(name), cell), _pill(info["type"], color), HBar(round(100 * info["count"] / n) if n else 0, color, width=40 * mm),
                         Paragraph(f"<font size=8.5>{info['count']}/{n}</font>", cell)])
        t = Table(rows, colWidths=[62 * mm, 28 * mm, 44 * mm, 28 * mm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, _LINE), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        out.append(t)
    return out


def _finding_table(items, styles, cell_name) -> Table:
    """items: objects with .name, .type, and either (.priority, .count) or .detail"""
    items_sorted = sorted(items, key=lambda x: _SEVERITY_ORDER.get(x.type, 4))
    rows = []
    for it in items_sorted:
        color = _SEVERITY_COLOR.get(it.type, colors.grey)
        sub = getattr(it, "detail", None)
        if sub is None:
            sub = f"{it.priority} priority &middot; {it.count} occurrence(s)"
        else:
            sub = _esc(sub)
        combined = Paragraph(f"<b>{_esc(it.name)}</b><br/><font size=8 color='#5B6660'>{sub}</font>", cell_name)
        rows.append([combined, _pill(it.type, color)])
    tbl = Table(rows, colWidths=[134 * mm, 28 * mm])
    style_cmds = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E8EBE8")),
        ("LEFTPADDING", (0, 0), (0, -1), 9),
        ("RIGHTPADDING", (1, 0), (1, -1), 4),
    ]
    for idx, it in enumerate(items_sorted):
        bar = _SEVERITY_COLOR.get(it.type)
        if bar:
            style_cmds.append(("LINEBEFORE", (0, idx), (0, idx), 2.5, bar))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _append_page_sections(story, req, styles, h2_style, cell_name, cell_meta):
    """Appends every per-page audit section (summary, findings, keywords, schema, social, tags,
    performance, redirects, AI-SEO, tech stack). Shared by the single-page and site reports."""
    # ---- SEO REPORT section ----
    story.append(Spacer(1, 7 * mm))
    story.append(CondPageBreak(45 * mm))
    story.append(_section_divider("SEO REPORT", styles))

    if req.summary:
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("Page summary", h2_style))
        _add_intro(story, "Page summary")
        sum_rows = [[Paragraph(f"<b>{k}</b>", cell_meta), Paragraph(_esc(v) if v else "&mdash;", cell_name)] for k, v in req.summary.items()]
        sum_table = Table(sum_rows, colWidths=[32 * mm, 130 * mm])
        sum_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E8EBE8")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F7F8F7")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(sum_table)

    if req.issues:
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("On-page findings", h2_style))
        _add_intro(story, "On-page findings")
        story.append(_finding_table(req.issues, styles, cell_name))

    if req.keywords_top:
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("Top content keyword phrases", h2_style))
        _add_intro(story, "Top content keyword phrases")
        if req.keywords_seed:
            story.append(Paragraph(f"<font size=8.5 color='#5B6660'>Suggested seed keyword: </font><b>{_esc(req.keywords_seed)}</b>", cell_name))
            story.append(Spacer(1, 3 * mm))
        kw_rows = []
        for kw in req.keywords_top[:10]:
            score = kw.get("score")
            count = kw.get("count")
            meta = f"{count} occurrence(s)" if count is not None else ""
            kw_rows.append([
                Paragraph(f"<b>{_esc(str(kw.get('phrase', '')))}</b><br/><font size=8 color='#5B6660'>{meta}</font>", cell_name),
                HBar(score if score is not None else 0, _score_color(score or 0), width=40 * mm),
                Paragraph(f"<font size=9>{score}/100</font>" if score is not None else "", cell_name),
            ])
        kw_tbl = Table(kw_rows, colWidths=[84 * mm, 44 * mm, 34 * mm])
        kw_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E8EBE8")),
            ("LEFTPADDING", (0, 0), (0, -1), 9),
        ]))
        story.append(kw_tbl)

    if req.schema_findings:
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("Schema.org markup", h2_style))
        _add_intro(story, "Schema.org markup")
        story.append(_finding_table(req.schema_findings, styles, cell_name))

    if req.social_og or req.social_twitter:
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("Social tags (Open Graph / Twitter)", h2_style))
        _add_intro(story, "Social tags (Open Graph / Twitter)")
        soc_rows = []
        for k, v in list((req.social_og or {}).items()) + list((req.social_twitter or {}).items()):
            soc_rows.append([Paragraph(f"<b>{_esc(str(k))}</b>", cell_meta), Paragraph(_esc(ke_(str(v), 90)), cell_name)])
        soc_tbl = Table(soc_rows, colWidths=[42 * mm, 120 * mm])
        soc_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E8EBE8")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F7F8F7")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(soc_tbl)

    if req.tags_found:
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("Google tags found", h2_style))
        _add_intro(story, "Google tags found")
        tag_rows = [[Paragraph(f"<b>{_esc(str(tg.get('label', '')))}</b>", cell_name),
                     Paragraph(f"<font face='Courier' size=8.5>{_esc(ke_(str(tg.get('code', '')), 70))}</font>", cell_name)]
                    for tg in req.tags_found]
        tag_tbl = Table(tag_rows, colWidths=[56 * mm, 106 * mm])
        tag_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E8EBE8")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (0, -1), 9),
        ]))
        story.append(tag_tbl)

    if req.performance_findings:
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("Performance (Core Web Vitals)", h2_style))
        _add_intro(story, "Performance (Core Web Vitals)")
        gauge_rows, plain_findings = [], []
        for it in req.performance_findings:
            row = _cwv_row(it.name, it.detail, styles, cell_name)
            (gauge_rows if row else plain_findings).append(row or it)
        for row in gauge_rows:
            story.append(row)
        if plain_findings:
            story.append(_finding_table(plain_findings, styles, cell_name))

    if req.redirect_summary:
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("Redirects (www / https variants)", h2_style))
        _add_intro(story, "Redirects (www / https variants)")
        rd_rows = []
        for label in ("HTTP", "HTTPS", "HTTP + WWW", "HTTPS + WWW"):
            info = req.redirect_summary.get(label)
            if info:
                rd_rows.append([Paragraph(f"<b>{label}</b>", cell_meta),
                                Paragraph(f"<font size=8.5>{_esc(ke_(str(info.get('status_text', 'Not checked')), 110))}</font>", cell_name)])
        if rd_rows:
            rd_tbl = Table(rd_rows, colWidths=[32 * mm, 130 * mm])
            rd_tbl.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E8EBE8")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F7F8F7")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]))
            story.append(rd_tbl)

    # ---- AI-SEO (GEO / AEO) REPORT section ----
    if req.ai_findings:
        story.append(Spacer(1, 7 * mm))
        story.append(CondPageBreak(45 * mm))
        story.append(_section_divider("AI-SEO REPORT  (GEO / AEO)", styles))
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("AI crawler & answer-engine readiness", h2_style))
        _add_intro(story, "AI crawler & answer-engine readiness")
        story.append(_finding_table(req.ai_findings, styles, cell_name))

    if req.tech_stack:
        story.append(CondPageBreak(60 * mm))
        story.append(Paragraph("Detected technologies", h2_style))
        _add_intro(story, "Detected technologies")
        chip_style = ParagraphStyle("chip", parent=styles["Normal"], fontSize=8.5, leading=11, textColor=colors.HexColor("#151A16"))
        icon_by_name = {ic.get("name"): ic.get("icon_url") for ic in (req.tech_stack_icons or [])}
        icons_used = [0]

        def _chip_cell(name):
            url = icon_by_name.get(name)
            if url and icons_used[0] < 12:
                icons_used[0] += 1
                icon = _image_flowable(_fetch_image_bytes(url, timeout=3.0), 4 * mm, 4 * mm)
                if icon:
                    inner = Table([[icon, Paragraph(_esc(name), chip_style)]], colWidths=[6 * mm, 46 * mm])
                    inner.setStyle(TableStyle([
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                    ]))
                    return inner
            return Paragraph(_esc(name), chip_style)

        rows, row = [], []
        for name in req.tech_stack:
            row.append(_chip_cell(name))
            if len(row) == 3:
                rows.append(row)
                row = []
        if row:
            while len(row) < 3:
                row.append(Paragraph("", chip_style))
            rows.append(row)
        chip_tbl = Table(rows, colWidths=[54 * mm, 54 * mm, 54 * mm])
        chip_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7F8F7")),
            ("GRID", (0, 0), (-1, -1), 2, colors.white),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(chip_tbl)



def _build_report_pdf(req: ReportRequest) -> bytes:
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=18 * mm, bottomMargin=16 * mm, leftMargin=18 * mm, rightMargin=18 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleX", parent=styles["Title"], alignment=TA_LEFT, fontSize=22, spaceAfter=1, textColor=colors.HexColor("#151A16"))
    sub_style = ParagraphStyle("SubX", parent=styles["Normal"], textColor=colors.HexColor("#5B6660"), fontSize=9.5, spaceAfter=4)
    h2_style = ParagraphStyle("H2X", parent=styles["Heading2"], fontSize=12, spaceBefore=14, spaceAfter=6, keepWithNext=1, textColor=colors.HexColor("#151A16"))
    cell_name = ParagraphStyle("CellName", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#151A16"), leading=12.5)
    cell_meta = ParagraphStyle("CellMeta", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#5B6660"), leading=11)

    logo_flow = _image_flowable(_fetch_image_bytes(req.logo_url), 26 * mm, 26 * mm)
    title_block = [
        Paragraph("SEO Audit Report", title_style),
        Paragraph(f"{_esc(req.url)}", sub_style),
        Paragraph(f"Generated {datetime.now(timezone.utc).strftime('%d %B %Y')}", sub_style),
    ]
    story = [
        _header_block(title_block, logo_flow),
        Spacer(1, 6 * mm),
    ]

    all_findings = list(req.issues) + list(req.schema_findings) + list(req.ai_findings) + list(req.performance_findings)
    counts = {"Issue": 0, "Warning": 0, "Opportunity": 0}
    for it in all_findings:
        if it.type in counts:
            counts[it.type] += 1

    # Scores row: two donuts + rating text
    rating_style = ParagraphStyle("rating", parent=styles["Normal"], fontSize=12, leading=16, textColor=colors.HexColor("#151A16"))
    rating_text = req.seo_rating or ""
    rating_para = Paragraph(
        f"<b>{rating_text}</b><br/><font size=9 color='#5B6660'>"
        f"{counts.get('Issue', 0)} issue(s), {counts.get('Warning', 0)} warning(s) and "
        f"{counts.get('Opportunity', 0)} opportunity(ies) found across this page.</font>",
        rating_style,
    )
    score_row = Table(
        [[ScoreDonut(req.seo_score, "SEO Score"), ScoreDonut(req.ai_score, "AI Readiness"), rating_para]],
        colWidths=[40 * mm, 40 * mm, 82 * mm],
    )
    score_row.setStyle(TableStyle([
        ("VALIGN", (0, 0), (1, 0), "TOP"),
        ("VALIGN", (2, 0), (2, 0), "MIDDLE"),
        ("ALIGN", (0, 0), (1, 0), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(score_row)
    story.append(Spacer(1, 4 * mm))
    story.append(_stat_bar(counts, styles))

    _append_page_sections(story, req, styles, h2_style, cell_name, cell_meta)

    doc.build(story)
    buf.seek(0)
    return buf.read()


@app.post("/api/report/pdf")
def generate_pdf_report(req: ReportRequest):
    try:
        pdf_bytes = _build_report_pdf(req)
    except Exception:
        traceback.print_exc()
        try:
            safe = req.model_copy(update={"logo_url": "", "tech_stack_icons": [], "keywords_top": [], "social_og": {}, "social_twitter": {}, "tags_found": [], "redirect_summary": {}})
            pdf_bytes = _build_report_pdf(safe)
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(500, f"Report generation failed: {exc}")
    filename = f"seo-audit-{req.domain}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


class SitePageFinding(BaseModel):
    name: str
    type: str
    count: int | None = None


class SitePageResult(BaseModel):
    url: str
    ok: bool = True
    rendered: bool | None = None
    data: dict = {}
    findings: list[SitePageFinding] = []


class SiteReportRequest(BaseModel):
    domain: str
    logo_url: str = ""
    include_screenshots: bool = True
    home: dict = {}
    pages: list[SitePageResult] = []


def _two_cards(left, right):
    t = Table([[left, "", right]], colWidths=[78 * mm, 6 * mm, 78 * mm])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def _std_styles():
    styles = getSampleStyleSheet()
    h2 = ParagraphStyle("H2M", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=15, spaceBefore=12, spaceAfter=5, keepWithNext=1, textColor=_INK)
    cell_name = ParagraphStyle("CellNameM", parent=styles["Normal"], fontSize=9.3, textColor=_INK, leading=12.4)
    cell_meta = ParagraphStyle("CellMetaM", parent=styles["Normal"], fontSize=8, textColor=_MUTED, leading=11)
    return styles, h2, cell_name, cell_meta


def _build_site_pdf(req: SiteReportRequest) -> bytes:
    styles, h2_style, cell_name, cell_meta = _std_styles()

    home_req = None
    if req.home:
        try:
            home_req = ReportRequest(**req.home)
        except Exception:
            traceback.print_exc()

    shots, shot_trace = {}, []
    if req.include_screenshots:
        shot_url = (req.home or {}).get("url") or f"https://{req.domain}/"
        shots, shot_trace = _capture_screenshots(shot_url)

    pages = list(req.pages)
    fetched = [p for p in pages if p.ok]
    n = len(fetched)
    counts = {"Issue": 0, "Warning": 0, "Opportunity": 0}
    by_check: dict[str, dict] = {}
    err = warn = opp = clean = 0
    rendered_n = raw_n = 0
    imgs_total = 0
    for pg in fetched:
        types = {f.type for f in pg.findings}
        if "Issue" in types:
            err += 1
        elif "Warning" in types:
            warn += 1
        elif "Opportunity" in types:
            opp += 1
        else:
            clean += 1
        if pg.rendered:
            rendered_n += 1
        else:
            raw_n += 1
        imgs_total += int((pg.data or {}).get("imagesTotal", 0) or 0)
        for f in pg.findings:
            if f.type in counts:
                counts[f.type] += 1
            by_check.setdefault(f.name, {"count": 0, "type": f.type})
            by_check[f.name]["count"] += 1
    failed_n = len(pages) - n
    health = round(100 * (n - err) / n) if n else 0
    date = datetime.now(timezone.utc).strftime("%d %B %Y")
    domain = req.domain

    meta = {"label": "FULL SITE SEO AUDIT", "domain": domain, "pdf_title": f"Full Site SEO Audit - {domain}",
            "subtitle": f"Generated {date}   |   {len(pages)} pages crawled",
            "logo": _fetch_image_bytes(req.logo_url), "footer": f"GoogleSEOAudit   |   {domain}   |   {date}"}

    story = [SectionHeader("01", "Executive summary", "Site health at a glance"), Spacer(1, 2 * mm),
             _callout("A scorecard of the whole crawl: overall health, how many findings of each severity there are, how every page scored and how the pages were read.",
                      "It shows in seconds whether problems are isolated to a few pages or systemic across the site, which decides where to start."),
             Spacer(1, 5 * mm)]
    story.append(_tiles_row([
        StatTile(len(pages), "Pages crawled"),
        StatTile(err, "Pages with errors", _RED if err else _GREEN),
        StatTile(sum(counts.values()), "Total findings", _AMBER),
        StatTile(imgs_total if imgs_total else "n/a", "Images found"),
    ]))
    story.append(Spacer(1, 6 * mm))
    story.append(_two_cards(
        HealthCard(78 * mm, 62 * mm, health, "% of crawled pages without errors"),
        IssuesDistCard(78 * mm, 62 * mm, counts, n),
    ))
    story.append(Spacer(1, 6 * mm))
    story.append(_two_cards(
        DonutCard(78 * mm, 50 * mm, "Pages by status", [
            ("With errors", err, _RED), ("With warnings", warn, _AMBER),
            ("Notices only", opp, colors.HexColor("#7BC79A")), ("Clean", clean, _GREEN),
        ], n, "pages", "How each crawled page scored"),
        DonutCard(78 * mm, 50 * mm, "Crawl method", [
            ("JS-rendered", rendered_n, _GREEN), ("Raw HTML", raw_n, _AMBER), ("Not fetched", failed_n, _RED),
        ], len(pages), "pages", "How each page was read"),
    ))
    story.append(Spacer(1, 6 * mm))
    story.append(DeviceShowcase(shots))
    story.append(Spacer(1, 1.5 * mm))
    note = "Google indexes the mobile version of every page first, so how the site looks on a phone directly affects rankings."
    if req.include_screenshots and not shots:
        note += f"  Previews unavailable ({_shot_reason(shot_trace) or 'no response'})."
    story.append(Paragraph(f"<font size=7.6 color='#8A938C'>{_esc(note)}</font>", cell_meta))

    story += [CondPageBreak(70 * mm), Spacer(1, 6 * mm), SectionHeader("02", "Priority fixes", "What to fix first, and how"), Spacer(1, 2 * mm),
              _callout("The most damaging findings, ranked by severity and by how many pages they affect, each with a plain-language explanation and the recommended fix.",
                       "Work top to bottom: the first few items remove the largest share of ranking, usability and crawl risk."), Spacer(1, 4 * mm)]
    if by_check:
        story += _priority_section(by_check, n, styles)
    else:
        story.append(Paragraph("<font color='#1F8A5B'><b>No findings across the crawled pages.</b></font>", cell_name))

    if pages:
        story += [CondPageBreak(70 * mm), Spacer(1, 6 * mm), SectionHeader("03", "Pages at a glance", "One row per crawled page"), Spacer(1, 2 * mm),
                  _callout("One row per page showing the status of its title, meta description, H1, indexability and image alt text, with the number of findings.",
                           "Patterns and outliers are obvious here. A column of red dots is a template-level problem you can fix once for many pages."), Spacer(1, 4 * mm),
                  _pages_matrix(pages, styles), Spacer(1, 2 * mm),
                  Paragraph("<font size=7.4 color='#5B6660'><font color='#1F8A5B'><b>Green</b></font> = good &nbsp; <font color='#D98A0B'><b>Amber</b></font> = needs attention &nbsp; <font color='#C4382B'><b>Red</b></font> = problem &nbsp; <font color='#8A938C'><b>Grey</b></font> = no data. Numbers are character counts, H1 counts, missing/total image alts and finding counts.</font>", cell_meta)]

    if home_req is not None:
        story += [CondPageBreak(70 * mm), Spacer(1, 6 * mm), SectionHeader("04", "Full audit of the starting page", "Every analysis tab, in depth"), Spacer(1, 2 * mm),
                  _callout("The complete deep-dive for the page the audit was launched from: metadata, keywords, schema, social tags, tracking tags, performance, redirects, AI readiness and technology.",
                           "Use it as the model page. The same checks apply to every other page on the site."), Spacer(1, 3 * mm),
                  Paragraph(f"<font size=8.5 color='#5B6660'>{_esc(home_req.url)}</font>", cell_name), Spacer(1, 3 * mm)]
        rating_para = Paragraph(f"<b>{_esc(home_req.seo_rating or '')}</b><br/><font size=9 color='#5B6660'>SEO score and AI readiness for this page.</font>",
                                ParagraphStyle("rating3", fontName="Helvetica", fontSize=12, leading=16, textColor=_INK))
        score_row = Table([[ScoreDonut(home_req.seo_score, "SEO Score"), ScoreDonut(home_req.ai_score, "AI Readiness"), rating_para]], colWidths=[40 * mm, 40 * mm, 82 * mm])
        score_row.setStyle(TableStyle([("VALIGN", (0, 0), (1, 0), "TOP"), ("VALIGN", (2, 0), (2, 0), "MIDDLE"), ("ALIGN", (0, 0), (1, 0), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(score_row)
        _append_page_sections(story, home_req, styles, h2_style, cell_name, cell_meta)

    if pages:
        story += [CondPageBreak(70 * mm), Spacer(1, 6 * mm), SectionHeader("05", "Page-by-page details", "The evidence behind every finding"), Spacer(1, 2 * mm),
                  _callout("For every crawled page: its current title, meta description, H1, canonical, indexability, content size and structured data, the findings on it, and a full list of its images with their alt text.",
                           "This is the raw evidence: what to rewrite, which pages are noindexed, and exactly which images lack alt text."), Spacer(1, 5 * mm)]
        for i, pg in enumerate(sorted(pages, key=lambda p: -len(p.findings)), 1):
            story += _page_card(i, pg, styles)

    return _render_doc(story, meta)


def _build_report_pdf(req: ReportRequest) -> bytes:
    styles, h2_style, cell_name, cell_meta = _std_styles()
    date = datetime.now(timezone.utc).strftime("%d %B %Y")
    domain = _domain_of(req.url or req.domain)
    all_findings = list(req.issues) + list(req.schema_findings) + list(req.ai_findings) + list(req.performance_findings)
    counts = {"Issue": 0, "Warning": 0, "Opportunity": 0}
    for it in all_findings:
        if it.type in counts:
            counts[it.type] += 1
    meta = {"label": "SEO AUDIT REPORT", "domain": domain, "pdf_title": f"SEO Audit Report - {domain}",
            "subtitle": f"{ke_(req.url, 70)}   |   Generated {date}",
            "logo": _fetch_image_bytes(req.logo_url), "footer": f"GoogleSEOAudit   |   {domain}   |   {date}"}
    rating_para = Paragraph(
        f"<b>{_esc(req.seo_rating or '')}</b><br/><font size=9 color='#5B6660'>{counts.get('Issue', 0)} issue(s), {counts.get('Warning', 0)} warning(s) and "
        f"{counts.get('Opportunity', 0)} opportunity(ies) found across this page.</font>",
        ParagraphStyle("rating", fontName="Helvetica", fontSize=12, leading=16, textColor=_INK))
    score_row = Table([[ScoreDonut(req.seo_score, "SEO Score"), ScoreDonut(req.ai_score, "AI Readiness"), rating_para]], colWidths=[40 * mm, 40 * mm, 82 * mm])
    score_row.setStyle(TableStyle([("VALIGN", (0, 0), (1, 0), "TOP"), ("VALIGN", (2, 0), (2, 0), "MIDDLE"), ("ALIGN", (0, 0), (1, 0), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story = [SectionHeader("01", "Page scorecard", "Overall SEO and AI readiness"), Spacer(1, 2 * mm),
             _callout("Two headline scores for this page: an on-page SEO score from the full set of checks, and an AI-readiness score for answer engines (ChatGPT, Claude, Perplexity, Gemini).",
                      "They give a quick read on where the page stands today and how much headroom there is."), Spacer(1, 4 * mm),
             score_row, Spacer(1, 3 * mm), _stat_bar(counts, styles), Spacer(1, 6 * mm),
             SectionHeader("02", "Full page audit", "Every analysis tab, in depth"), Spacer(1, 2 * mm)]
    _append_page_sections(story, req, styles, h2_style, cell_name, cell_meta)
    return _render_doc(story, meta)


@app.post("/api/report/site-pdf")
def generate_site_pdf_report(req: SiteReportRequest):
    try:
        pdf_bytes = _build_site_pdf(req)
    except Exception:
        traceback.print_exc()
        try:
            pdf_bytes = _build_site_pdf(req.model_copy(update={"logo_url": ""}))
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(500, f"Site report generation failed: {exc}")
    filename = f"site-audit-{req.domain}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# =========================================================================
# This is the one genuinely free, genuinely accurate traffic source that
# exists — because it's Google's own data. The catch: it only works for
# properties you (or your client) have verified in Search Console, via
# OAuth or a service account. It cannot report on a competitor's traffic —
# nothing legitimate can.
#
# Setup: https://developers.google.com/webmaster-tools/v1/how-tos/authorizing
# pip install google-api-python-client google-auth

@app.get("/api/traffic")
def get_traffic(site_url: str = Query(..., description="Verified property URL in Search Console")):
    raise HTTPException(
        501,
        "Not implemented yet. Real traffic data requires Google Search Console "
        "OAuth for a property you or your client has verified — see the comment "
        "above this function for the setup docs. This only works for owned/"
        "verified sites, not arbitrary competitor domains.",
    )


@app.get("/")
def root():
    return {
        "service": "GoogleSEOAudit backend",
        "endpoints": ["/api/redirects?url=", "/api/redirects/variants?domain=", "/api/backlinks?domain=", "/api/traffic?site_url="],
        "docs": "/docs",
    }


@app.get("/api/debug/screenshot")
def debug_screenshot(url: str = Query(..., description="Page URL, including https://"),
                     device: str = Query("mobile", description="desktop | tablet | mobile")):
    """Diagnostic: shows exactly what each screenshot service returned for a URL."""
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "URL must start with http:// or https://")
    spec = _DEVICES.get(device)
    if not spec:
        raise HTTPException(400, "device must be desktop, tablet or mobile")
    trace: list = []
    data = _fetch_screenshot(url, spec, trace)
    return {"ok": bool(data), "bytes": len(data) if data else 0,
            "microlink_key_configured": bool(_MICROLINK_KEY), "attempts": trace}
