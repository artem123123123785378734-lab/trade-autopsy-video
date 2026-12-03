"""Animated Educational Explainer (2D Infographic) renderer.

Ports the approved visual language into the online studio's Python/Skia
pipeline: dark teal grid, cream cards, red ribbon, flat vector icons, animated
cards, flow diagrams, charts, comparisons, checklists and word-synced captions.

The renderer consumes `scene["infographic"]` produced by
`studio.infographic_plan.py`. It is intentionally data-driven: adding a new
template means adding a draw method and a template name in the planner.
"""
from __future__ import annotations

import math
from pathlib import Path

import skia

from . import config, gfx
from .infographic_plan import (
    INFO_BEIGE,
    INFO_BG,
    INFO_BG_DEEP,
    INFO_CREAM,
    INFO_GRID,
    INFO_GREEN,
    INFO_INK,
    INFO_MUTED,
    INFO_RED,
    INFO_RED_DEEP,
)
from .render import Renderer

W, H = config.W, config.H


# ------------------------------------------------------------------ motion
def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _ease_out(x):
    x = _clamp(x)
    return 1 - (1 - x) ** 3


def _spring(x):
    x = _clamp(x)
    if x <= 0:
        return 0.0
    return 1 - math.exp(-7.0 * x) * math.cos(13.0 * x)


def _pop(c, t, start, dur=0.42):
    p = _spring((t - start) / max(0.05, dur))
    return max(0.0, p)


def _rotated(c, angle, cx, cy):
    c.save()
    c.translate(cx, cy)
    c.rotate(angle)
    c.translate(-cx, -cy)


def _icon(c, name, cx, cy, size, color=INFO_RED_DEEP, alpha=255):
    """Minimal flat vector icon set. All icons fit a 24x24 box."""
    s = size / 24.0
    p = gfx.stroke_paint(color, max(1.6, 2.0 * s), alpha)
    p.setStrokeCap(skia.Paint.kRound_Cap)
    p.setStrokeJoin(skia.Paint.kRound_Join)
    fill = gfx.fill_paint(color, alpha)
    x0, y0 = cx - size / 2, cy - size / 2
    name = (name or "target").lower()

    def line(x1, y1, x2, y2):
        c.drawLine(x0 + x1 * s, y0 + y1 * s, x0 + x2 * s, y0 + y2 * s, p)

    if name == "brain":
        c.drawCircle(x0 + 8 * s, y0 + 10 * s, 4.2 * s, p)
        c.drawCircle(x0 + 16 * s, y0 + 10 * s, 4.2 * s, p)
        c.drawCircle(x0 + 8 * s, y0 + 16 * s, 3.6 * s, p)
        c.drawCircle(x0 + 16 * s, y0 + 16 * s, 3.6 * s, p)
        line(12, 5, 12, 19)
    elif name == "coin":
        c.drawCircle(cx, cy, 8.5 * s, p)
        line(12, 8, 12, 16)
        c.drawArc(skia.Rect.MakeXYWH(x0 + 8 * s, y0 + 9 * s, 8 * s, 7 * s), 0, 180, False, p)
    elif name == "chart":
        line(4, 20, 20, 20)
        line(4, 20, 4, 5)
        line(8, 16, 8, 12)
        line(12, 16, 12, 8)
        line(16, 16, 16, 10)
    elif name == "clock":
        c.drawCircle(cx, cy, 9 * s, p)
        line(12, 7, 12, 12)
        line(12, 12, 16, 14)
    elif name == "drop":
        path = skia.Path()
        path.moveTo(x0 + 12 * s, y0 + 3 * s)
        path.cubicTo(x0 + 18 * s, y0 + 11 * s, x0 + 18 * s, y0 + 15 * s, x0 + 12 * s, y0 + 20 * s)
        path.cubicTo(x0 + 6 * s, y0 + 15 * s, x0 + 6 * s, y0 + 11 * s, x0 + 12 * s, y0 + 3 * s)
        c.drawPath(path, p)
    elif name == "bolt":
        path = skia.Path()
        path.moveTo(x0 + 13 * s, y0 + 3 * s)
        path.lineTo(x0 + 5 * s, y0 + 14 * s)
        path.lineTo(x0 + 11 * s, y0 + 14 * s)
        path.lineTo(x0 + 9 * s, y0 + 21 * s)
        path.lineTo(x0 + 19 * s, y0 + 9 * s)
        path.lineTo(x0 + 13 * s, y0 + 9 * s)
        path.close()
        c.drawPath(path, fill)
    elif name == "check":
        path = skia.Path()
        path.moveTo(x0 + 4 * s, y0 + 12 * s)
        path.lineTo(x0 + 9 * s, y0 + 17 * s)
        path.lineTo(x0 + 20 * s, y0 + 6 * s)
        c.drawPath(path, p)
    elif name == "close":
        line(6, 6, 18, 18)
        line(18, 6, 6, 18)
    elif name == "warning":
        path = skia.Path()
        path.moveTo(x0 + 12 * s, y0 + 3 * s)
        path.lineTo(x0 + 2 * s, y0 + 21 * s)
        path.lineTo(x0 + 22 * s, y0 + 21 * s)
        path.close()
        c.drawPath(path, p)
        line(12, 9, 12, 14)
        c.drawCircle(x0 + 12 * s, y0 + 17.5 * s, 1.2 * s, fill)
    elif name == "gear":
        c.drawCircle(cx, cy, 3.2 * s, p)
        c.drawCircle(cx, cy, 8.5 * s, p)
        for i in range(8):
            a = i * math.tau / 8
            line(12 + math.cos(a) * 8.5, 12 + math.sin(a) * 8.5,
                 12 + math.cos(a) * 11.5, 12 + math.sin(a) * 11.5)
    elif name == "bottle":
        line(10, 3, 14, 3)
        line(10, 3, 10, 7)
        line(14, 3, 14, 7)
        line(10, 7, 8, 10)
        line(14, 7, 16, 10)
        line(8, 10, 8, 21)
        line(16, 10, 16, 21)
        line(8, 21, 16, 21)
        line(8, 14, 16, 14)
    elif name == "people":
        c.drawCircle(x0 + 9 * s, y0 + 8 * s, 3.2 * s, p)
        c.drawCircle(x0 + 17 * s, y0 + 9 * s, 2.6 * s, p)
        c.drawArc(skia.Rect.MakeXYWH(x0 + 3 * s, y0 + 13 * s, 12 * s, 8 * s), 180, 180, False, p)
        c.drawArc(skia.Rect.MakeXYWH(x0 + 13 * s, y0 + 14 * s, 9 * s, 7 * s), 180, 180, False, p)
    elif name == "eye":
        path = skia.Path()
        path.moveTo(x0 + 2 * s, y0 + 12 * s)
        path.cubicTo(x0 + 7 * s, y0 + 5 * s, x0 + 17 * s, y0 + 5 * s, x0 + 22 * s, y0 + 12 * s)
        path.cubicTo(x0 + 17 * s, y0 + 19 * s, x0 + 7 * s, y0 + 19 * s, x0 + 2 * s, y0 + 12 * s)
        c.drawPath(path, p)
        c.drawCircle(cx, cy, 2.6 * s, p)
    elif name == "target":
        c.drawCircle(cx, cy, 9 * s, p)
        c.drawCircle(cx, cy, 5 * s, p)
        c.drawCircle(cx, cy, 1.4 * s, fill)
    elif name == "database":
        c.drawOval(skia.Rect.MakeXYWH(x0 + 4 * s, y0 + 3 * s, 16 * s, 6 * s), p)
        line(4, 6, 4, 19)
        line(20, 6, 20, 19)
        c.drawOval(skia.Rect.MakeXYWH(x0 + 4 * s, y0 + 12 * s, 16 * s, 6 * s), p)
    elif name == "chip":
        gfx.rrect(c, x0 + 6 * s, y0 + 6 * s, 12 * s, 12 * s, 2 * s,
                  fill=None, stroke=color, sw=max(1.6, 2 * s))
        for xx in (9, 15):
            line(xx, 2, xx, 6)
            line(xx, 18, xx, 22)
        for yy in (9, 15):
            line(2, yy, 6, yy)
            line(18, yy, 22, yy)
    elif name == "heart":
        path = skia.Path()
        path.moveTo(x0 + 12 * s, y0 + 20 * s)
        path.cubicTo(x0 + 3 * s, y0 + 13 * s, x0 + 4 * s, y0 + 5 * s, x0 + 9 * s, y0 + 6 * s)
        path.cubicTo(x0 + 11 * s, y0 + 6.5 * s, x0 + 12 * s, y0 + 8 * s, x0 + 12 * s, y0 + 9 * s)
        path.cubicTo(x0 + 12 * s, y0 + 8 * s, x0 + 13 * s, y0 + 6.5 * s, x0 + 15 * s, y0 + 6 * s)
        path.cubicTo(x0 + 20 * s, y0 + 5 * s, x0 + 21 * s, y0 + 13 * s, x0 + 12 * s, y0 + 20 * s)
        c.drawPath(path, p)
    elif name == "sleep":
        c.drawArc(skia.Rect.MakeXYWH(x0 + 3 * s, y0 + 3 * s, 12 * s, 12 * s), 40, 280, False, p)
        line(14, 7, 20, 7)
        line(17, 4, 20, 7)
        line(17, 10, 20, 7)
    elif name == "money":
        gfx.rrect(c, x0 + 3 * s, y0 + 6 * s, 18 * s, 12 * s, 2 * s, fill=None,
                  stroke=color, sw=max(1.6, 2 * s))
        c.drawCircle(cx, cy, 2.6 * s, p)
    elif name == "book":
        line(4, 4, 11, 4)
        line(4, 4, 4, 20)
        line(4, 20, 11, 20)
        line(11, 4, 11, 20)
        line(20, 4, 13, 4)
        line(20, 4, 20, 20)
        line(20, 20, 13, 20)
        line(13, 4, 13, 20)
    elif name == "arrow":
        line(4, 12, 20, 12)
        line(14, 6, 20, 12)
        line(14, 18, 20, 12)
    elif name == "globe":
        c.drawCircle(cx, cy, 9 * s, p)
        line(3, 12, 21, 12)
        c.drawOval(skia.Rect.MakeXYWH(x0 + 8 * s, y0 + 3 * s, 8 * s, 18 * s), p)
    elif name == "spark":
        for a in range(0, 360, 45):
            rad = math.radians(a)
            line(12 + math.cos(rad) * 5, 12 + math.sin(rad) * 5,
                 12 + math.cos(rad) * 11, 12 + math.sin(rad) * 11)
        c.drawCircle(cx, cy, 2.8 * s, p)
    elif name == "layers":
        line(12, 4, 21, 9)
        line(21, 9, 12, 14)
        line(12, 14, 3, 9)
        line(3, 9, 12, 4)
        line(3, 14, 12, 19)
        line(12, 19, 21, 14)
    elif name == "cycle":
        c.drawArc(skia.Rect.MakeXYWH(x0 + 3 * s, y0 + 3 * s, 18 * s, 18 * s), -40, 250, False, p)
        line(18, 3, 21, 7)
        line(21, 7, 17, 8)
        line(6, 21, 3, 17)
        line(3, 17, 7, 16)
    else:
        c.drawCircle(cx, cy, 7 * s, p)
        c.drawCircle(cx, cy, 2 * s, fill)


# ------------------------------------------------------------------ primitives
def _card(c, x, y, w, h, r=28, fill=INFO_CREAM, alpha=255, stroke=INFO_BEIGE, sw=2):
    gfx.rrect(c, x + 2, y + 12, w, h, r, fill=(0, 0, 0), alpha=int(alpha * 0.22))
    gfx.rrect(c, x, y, w, h, r, fill=fill, alpha=alpha, stroke=stroke, sw=sw)


def _txt(c, s, x, top, style="bold", size=32, color=INFO_INK, alpha=255, align="left", tracking=0.0):
    if not s or alpha <= 0:
        return 0.0
    return gfx.draw_text(c, s, x, top + size * 0.84, style, size, color, alpha,
                         align, tracking)


def _highlighted(c, line, highlight, x, top, style, size, base, accent, alpha=255):
    needle = (highlight or "").strip()
    if not needle:
        return _txt(c, line, x, top, style, size, base, alpha)
    idx = line.lower().find(needle.lower())
    if idx < 0:
        return _txt(c, line, x, top, style, size, base, alpha)
    left, mid, right = line[:idx], line[idx:idx + len(needle)], line[idx + len(needle):]
    cursor = x
    for part, color in ((left, base), (mid, accent), (right, base)):
        if part:
            _txt(c, part, cursor, top, style, size, color, alpha)
            cursor += gfx.text_w(part, style, size)
    return cursor - x


def _chip(c, text, x, y, fill=INFO_RED, color=INFO_CREAM, size=20):
    tw = gfx.text_w(text.upper(), "bold", size, 2.0)
    w = tw + 38
    gfx.rrect(c, x, y, w, 42, 9, fill=fill, alpha=255)
    gfx.dot(c, x + 16, y + 21, 4, color, 240)
    _txt(c, text.upper(), x + 28, y + 9, "bold", size, color, 245, tracking=2.0)
    return w


def _fitted_headline(text, max_w=940, max_lines=3, start=78, minimum=42):
    return gfx.fit_lines(text.upper(), "black", max_w, start, minimum, max_lines, -1.0)


def _accent(scene, palette_accent):
    value = str(scene.get("accent") or "red").lower()
    if value == "green":
        return INFO_GREEN
    if value == "cream":
        return INFO_BEIGE
    return INFO_RED


def _content(scene):
    return scene.get("infographic") or {}


# ------------------------------------------------------------------ captions
_KEY_WORDS = {
    "РИСК", "ДЕПОЗИТ", "ПРИБЫЛЬ", "УБЫТОК", "МОЗГ", "СОН", "САХАР", "ЦЕНА",
    "ИНФЛЯЦИЯ", "СТАВКА", "ИИ", "AI", "SMC", "P&L", "TRADE", "AUTOPSY",
}


def _is_key(word):
    raw = word.strip(".,!?;:—–-«»\"()")
    if not raw:
        return False
    if any(ch.isdigit() for ch in raw):
        return True
    if raw.upper() in _KEY_WORDS:
        return True
    return len(raw) >= 2 and raw.isupper() and raw.isalpha()


def _wrap_words(words, max_chars=30, max_words=4):
    lines, cur = [], []
    for word in words:
        text = " ".join([w.get("display") or w.get("w", "") for w in cur] + [
            word.get("display") or word.get("w", "")])
        if cur and (len(text) > max_chars or len(cur) >= max_words):
            lines.append(cur)
            cur = []
        cur.append(word)
    if cur:
        lines.append(cur)
    return lines


# ------------------------------------------------------------------ renderer
class InfographicRenderer(Renderer):
    def __init__(self, plan: dict, settings: dict, fast: bool = False):
        super().__init__(plan, settings, fast=fast)
        self.scenes = plan.get("scenes") or []
        self.starts = [float(s.get("start", 0)) for s in self.scenes]
        self.ends = [float(s.get("end", 0)) for s in self.scenes]
        self.duration = float(plan.get("duration", 0) or 0)
        self.brand = str(settings.get("brand") or "INFOGRAPHIC")[:40]
        self.article = str(plan.get("title") or "")[:60]

    # ---------------------------------------------------------- scene lookup
    def _index(self, t: float) -> int:
        idx = 0
        for i, start in enumerate(self.starts):
            if t >= start:
                idx = i
        return idx

    def _scene_time(self, idx: int, t: float) -> tuple[float, float]:
        scene = self.scenes[idx] if self.scenes else {}
        start = float(scene.get("start", 0))
        end = float(scene.get("end", start + 1))
        return max(0.0, t - start), max(0.6, end - start)

    # ---------------------------------------------------------- background
    def _grid(self, c, t: float):
        c.clear(gfx.col(INFO_BG))
        # soft radial glows
        for cx, cy, radius, color, alpha in (
            (880, 180, 520, INFO_RED, 18),
            (80, 1680, 600, INFO_GREEN, 20),
            (540, 900, 900, INFO_BG_DEEP, 130),
        ):
            p = skia.Paint(AntiAlias=True)
            p.setShader(skia.GradientShader.MakeRadial(
                skia.Point(cx, cy), radius,
                [gfx.col(color, alpha), gfx.col(INFO_BG, 0)],
                [0.0, 1.0],
            ))
            c.drawRect(skia.Rect.MakeWH(W, H), p)
        # technical grid
        step = 72
        off = int(t * 7) % step
        p = gfx.stroke_paint(INFO_GRID, 1, 26)
        y = -step + off
        while y < H:
            c.drawLine(0, y, W, y, p)
            y += step
        x = -off
        while x < W:
            c.drawLine(x, 0, x, H, p)
            x += step
        # static red ribbon on the right
        path = skia.Path()
        path.moveTo(980, -40)
        path.cubicTo(780, 260, 930, 520, 760, 760)
        path.cubicTo(610, 970, 880, 1180, 720, 1400)
        path.cubicTo(590, 1590, 760, 1780, 650, 1980)
        c.drawPath(path, gfx.stroke_paint((235, 86, 68), 26, 120))
        c.drawPath(path, gfx.stroke_paint(INFO_CREAM, 2, 90))

    def _transition(self, c, t: float, dur: float):
        # Red ribbon sweep into the scene.
        if t < 0.42:
            k = _ease_out(t / 0.42)
            dx = 1240 * (1 - k)
            alpha = int(210 * (1 - k))
            self._ribbon(c, dx, alpha)
        if t > dur - 0.34:
            k = _ease_out((t - (dur - 0.34)) / 0.34)
            dx = -1240 * k
            alpha = int(180 * k)
            self._ribbon(c, dx, alpha)

    def _ribbon(self, c, dx: float, alpha: int):
        c.save()
        c.translate(dx, 0)
        path = skia.Path()
        path.moveTo(900, -120)
        path.cubicTo(520, 260, 1120, 700, 720, 1040)
        path.cubicTo(430, 1300, 930, 1640, 520, 2040)
        c.drawPath(path, gfx.stroke_paint(INFO_RED, 150, max(0, min(255, alpha))))
        c.drawPath(path, gfx.stroke_paint(INFO_CREAM, 5, max(0, min(110, alpha // 2))))
        c.restore()

    # ---------------------------------------------------------- header
    def _header(self, c, scene, t: float, dur: float):
        info = _content(scene)
        kicker = str(info.get("kicker") or scene.get("kicker") or "РАЗБОР")
        headline = str(info.get("headline") or scene.get("title") or "")
        highlight = str(info.get("highlight") or "")
        subtitle = str(info.get("subtitle") or scene.get("accent") or "")
        accent = _accent(info, INFO_RED)
        appear = _ease_out(t / 0.35)
        title_in = _ease_out((t - 0.08) / 0.45)
        sub_in = _ease_out((t - 0.16) / 0.45)
        if appear > 0:
            c.save()
            c.translate(0, (1 - appear) * 14)
            _chip(c, kicker, 70, 108)
            c.restore()
        size, lines = _fitted_headline(headline)
        y = 178
        for line in lines[:3]:
            c.save()
            c.translate(0, (1 - title_in) * 24)
            _highlighted(c, line, highlight, 70, y, "black", size, INFO_CREAM, accent,
                         alpha=int(255 * title_in))
            c.restore()
            y += int(size * 1.02)
        if subtitle:
            c.save()
            c.translate(0, (1 - sub_in) * 12)
            gfx.draw_par(c, subtitle, 70, y + 22, 900, "semibold", 30, 1.25,
                         INFO_BEIGE, int(235 * sub_in))
            c.restore()
            y += 30 + (len(gfx.wrap_text(subtitle, 900, "semibold", 30)) - 1) * 38
        # red underline
        uw = int(240 * title_in)
        if uw > 2:
            gfx.rrect(c, 70, y + 22, uw, 7, 99, fill=accent, alpha=220)
        gfx.line(c, 70, y + 48, 1010, y + 48, INFO_GRID, 1, 100)

    # ---------------------------------------------------------- templates
    def _hook(self, c, scene, t, dur):
        info = _content(scene)
        stat = info.get("stat") or {}
        p = _pop(c, t, 0.05)
        cx, cy = 540, 790
        c.save()
        c.translate(0, (1 - p) * 70)
        _card(c, 130, 520, 820, 560, 30)
        # decorative shapes
        _rotated(c, 18 + math.sin(t * 0.7) * 4, 975, 570)
        gfx.rrect(c, 930, 520, 90, 90, 20, fill=INFO_RED, alpha=190)
        c.restore()
        gfx.dot(c, 965, 645, 24, INFO_GREEN, 220)
        _txt(c, "ФАКТ" + (f" · {stat.get('unit', '')}" if stat.get("unit") else ""),
             174, 554, "mono", 18, INFO_RED_DEEP, 235, tracking=2.4)
        _txt(c, f"{scene.get('index', 0) + 1:02d} / INFO", 906, 554, "mono", 18,
             INFO_INK, 120, align="right", tracking=1.6)
        # donut
        r = 190
        c.drawCircle(cx - 170, cy - 30, r, gfx.stroke_paint(INFO_INK, 26, 28))
        arc_rect = skia.Rect.MakeXYWH(cx - 170 - r, cy - 30 - r, r * 2, r * 2)
        sweep = -360 * (float(stat.get("percent", 64)) / 100.0) * _ease_out((t - 0.2) / 1.0)
        c.drawArc(arc_rect, -90, sweep, False, gfx.stroke_paint(INFO_RED, 26, 255))
        value = str(stat.get("value", "?"))
        vsize = 128 if len(value) <= 4 else 86
        _txt(c, value, cx - 170, cy - 30 - vsize * 0.48, "black", vsize, INFO_INK, 255,
             align="center")
        if stat.get("unit"):
            _txt(c, str(stat["unit"]), cx - 170, cy + 46, "mono", 22, INFO_RED_DEEP, 240,
                 align="center", tracking=3.0)
        cap = str(stat.get("caption") or info.get("subtitle") or "")
        gfx.draw_par(c, cap, 590, 700, 310, "bold", 34, 1.25, INFO_INK, 230)
        gfx.rrect(c, 590, 860, 150, 6, 99, fill=INFO_RED, alpha=255)
        _txt(c, "СМОТРИ ДО КОНЦА — БУДЕТ СИСТЕМА", 174, 1006, "mono", 16, INFO_INK, 120,
             tracking=2.0)

    def _definition(self, c, scene, t, dur):
        info = _content(scene)
        cards = info.get("cards") or []
        p = _pop(c, t, 0.05)
        c.save()
        c.translate(0, (1 - p) * 40)
        _card(c, 70, 520, 940, 270, 30)
        # icon block
        gfx.rrect(c, 108, 558, 150, 150, 34, fill=INFO_RED, alpha=255)
        _icon(c, cards[0].get("icon", "spark") if cards else "spark", 183, 633, 78, INFO_CREAM, 255)
        _txt(c, "ПРОСТЫМИ СЛОВАМИ", 288, 558, "mono", 18, INFO_RED_DEEP, 235, tracking=2.2)
        term = str(info.get("highlight") or "")
        tsize = gfx.fit_size(term.upper(), "black", 660, 48, 34, -1.0)
        _txt(c, term.upper(), 288, 594, "black", tsize, INFO_INK, 255, tracking=-1.0)
        gfx.draw_par(c, str(info.get("subtitle") or ""), 288, 664, 680, "semibold", 28,
                     1.28, INFO_INK, 190)
        c.restore()
        for i, card in enumerate(cards[:2]):
            q = _pop(c, t, 0.18 + i * 0.08)
            x = 70 + i * 490
            c.save()
            c.translate((1 - q) * (-1 if i == 0 else 1) * 50, 0)
            _card(c, x, 830, 450, 190, 24)
            _icon(c, card.get("icon", "target"), x + 40, 872, 34, INFO_RED_DEEP, int(255 * q))
            _txt(c, str(card.get("title", ""))[:28], x + 72, 850, "bold", 24, INFO_INK,
                 int(255 * q))
            gfx.draw_par(c, str(card.get("text", "")), x + 24, 902, 402, "regular", 21,
                         1.25, INFO_INK, int(170 * q))
            c.restore()

    def _flow(self, c, scene, t, dur):
        info = _content(scene)
        nodes = (info.get("flow") or [])[:5]
        if not nodes:
            nodes = [{"label": "ВХОД", "sublabel": "", "icon": "arrow"},
                     {"label": "ПРОЦЕСС", "sublabel": "", "icon": "gear"},
                     {"label": "РЕЗУЛЬТАТ", "sublabel": "", "icon": "check"}]
        gap = 158 if len(nodes) >= 5 else 188
        card_h = 124 if len(nodes) >= 5 else 148
        line_in = _ease_out((t - 0.12) / 1.1)
        gfx.line(c, 100, 550, 100, 550 + (gap * len(nodes) - 20) * line_in,
                 INFO_RED, 6, 220)
        for i, node in enumerate(nodes):
            p = _pop(c, t, 0.08 + i * 0.09)
            y = 520 + i * gap
            c.save()
            c.translate((1 - p) * 70, 0)
            # number circle
            c.drawCircle(100, y + 52, 26, gfx.fill_paint(INFO_RED, int(255 * p)))
            c.drawCircle(100, y + 52, 26, gfx.stroke_paint(INFO_BG, 4, int(255 * p)))
            _txt(c, f"{i + 1:02d}", 100, y + 41, "mono", 18, INFO_CREAM,
                 int(255 * p), align="center")
            _card(c, 158, y, 782, card_h, 24)
            gfx.rrect(c, 184, y + 18, 66, 66, 18, fill=(INFO_RED[0], INFO_RED[1], INFO_RED[2]),
                      alpha=26)
            _icon(c, node.get("icon", "target"), 217, y + 51, 38, INFO_RED_DEEP, int(255 * p))
            _txt(c, str(node.get("label", ""))[:28], 272, y + 20, "bold", 30 if len(nodes) < 5 else 28,
                 INFO_INK, int(255 * p))
            if node.get("sublabel"):
                _txt(c, str(node.get("sublabel", ""))[:52], 272, y + 60, "regular", 21,
                     INFO_INK, int(150 * p))
            _txt(c, f"{i + 1:02d}/{len(nodes):02d}", 906, y + 20, "mono", 16,
                 INFO_INK, int(90 * p), align="right")
            c.restore()

    def _cards(self, c, scene, t, dur):
        info = _content(scene)
        cards = (info.get("cards") or [])[:3]
        if not cards:
            return
        h = 222 if len(cards) == 3 else 270
        for i, card in enumerate(cards):
            p = _pop(c, t, 0.08 + i * 0.09)
            side = -1 if i % 2 == 0 else 1
            y = 520 + i * (h + 18)
            c.save()
            c.translate((1 - p) * 90 * side, 0)
            _card(c, 70, y, 940, h, 26)
            gfx.rrect(c, 96, y + (h - 86) / 2, 86, 86, 24, fill=INFO_RED, alpha=int(255 * p))
            _icon(c, card.get("icon", "target"), 139, y + h / 2, 46, INFO_CREAM, int(255 * p))
            _txt(c, str(card.get("title", ""))[:38], 206, y + 26, "bold", 31,
                 INFO_INK, int(255 * p))
            gfx.draw_par(c, str(card.get("text", "")), 206, y + 78, 600, "regular", 23,
                         1.25, INFO_INK, int(165 * p))
            if card.get("value"):
                _txt(c, str(card["value"]), 968, y + 34, "black", 52, INFO_RED_DEEP,
                     int(255 * p), align="right")
            c.restore()

    def _compare(self, c, scene, t, dur):
        info = _content(scene)
        compare = info.get("compare") or {}
        left = compare.get("left") or {"title": "ДО", "items": ["Было"], "tone": "bad"}
        right = compare.get("right") or {"title": "ПОСЛЕ", "items": ["Стало"], "tone": "good"}
        for i, side in enumerate((left, right)):
            p = _pop(c, t, 0.1 + i * 0.12)
            x = 70 + i * 490
            tone = str(side.get("tone", "bad"))
            color = INFO_GREEN if tone == "good" else INFO_RED
            c.save()
            c.translate(0, (1 - p) * 50)
            _card(c, x, 520, 450, 620, 26)
            gfx.rrect(c, x + 20, 544, 410, 62, 12, fill=color, alpha=255)
            _txt(c, str(side.get("title", ""))[:20], x + 225, 556, "black", 28,
                 INFO_CREAM, int(255 * p), align="center")
            for j, item in enumerate((side.get("items") or [])[:4]):
                q = _pop(c, t, 0.22 + i * 0.12 + j * 0.05)
                yy = 640 + j * 110
                c.drawCircle(x + 52, yy + 18, 17, gfx.fill_paint(color, int(30 * q)))
                _icon(c, "check" if tone == "good" else "close", x + 52, yy + 18, 20,
                      color, int(255 * q))
                gfx.draw_par(c, str(item), x + 82, yy, 330, "semibold", 24, 1.2,
                             INFO_INK, int(230 * q))
            c.restore()
        # VS badge
        q = _pop(c, t, 0.24)
        c.drawCircle(540, 820, 36, gfx.fill_paint(INFO_RED, int(255 * q)))
        c.drawCircle(540, 820, 36, gfx.stroke_paint(INFO_BG, 4, int(255 * q)))
        _txt(c, "VS", 540, 804, "black", 22, INFO_CREAM, int(255 * q), align="center")

    def _chart(self, c, scene, t, dur):
        info = _content(scene)
        bars = (info.get("bars") or [])[:5]
        if not bars:
            return
        maxv = float(info.get("maxBar") or max(b["value"] for b in bars) or 1)
        _card(c, 70, 520, 940, 760, 28)
        _txt(c, "СРАВНЕНИЕ В ЦИФРАХ", 106, 552, "mono", 18, INFO_RED_DEEP, 235, tracking=2.2)
        _txt(c, "%", 1008, 552, "mono", 18, INFO_INK, 120, align="right")
        chart_x, chart_y, chart_w, chart_h = 106, 650, 868, 470
        for tick in (0, 0.25, 0.5, 0.75, 1.0):
            yy = chart_y + chart_h * (1 - tick)
            gfx.line(c, chart_x, yy, chart_x + chart_w, yy, INFO_INK, 1, 26)
        gap = 22
        bw = (chart_w - gap * (len(bars) - 1)) / len(bars)
        for i, bar in enumerate(bars):
            p = _ease_out((t - 0.25 - i * 0.11) / 0.55)
            h = max(8, float(bar["value"]) / maxv * chart_h * p)
            x = chart_x + i * (bw + gap)
            color = INFO_RED if i % 2 == 0 else INFO_GREEN
            gfx.rrect(c, x, chart_y + chart_h - h, bw, h, 10, fill=color, alpha=255)
            _txt(c, str(bar.get("display", "")), x + bw / 2, chart_y + chart_h - h - 40,
                 "black", 28, INFO_INK, int(255 * p), align="center")
            _txt(c, str(bar.get("label", ""))[:18], x + bw / 2, chart_y + chart_h + 14,
                 "semibold", 19, INFO_INK, 170, align="center")
        gfx.line(c, 106, 1192, 1002, 1192, INFO_INK, 2, 24)
        gfx.draw_par(c, str(info.get("subtitle") or ""), 106, 1210, 868, "bold", 24,
                     1.2, INFO_RED_DEEP, 220)

    def _timeline(self, c, scene, t, dur):
        info = _content(scene)
        steps = (info.get("steps") or [])[:4]
        if not steps:
            return
        gap = 190
        line_in = _ease_out((t - 0.1) / 1.0)
        gfx.line(c, 140, 550, 140, 550 + gap * (len(steps) - 1) * line_in,
                 INFO_RED, 8, 235)
        for i, step in enumerate(steps):
            p = _pop(c, t, 0.12 + i * 0.12)
            y = 520 + i * gap
            c.save()
            c.translate((1 - p) * 60, 0)
            c.drawCircle(140, y + 58, 28, gfx.fill_paint(INFO_CREAM, int(255 * p)))
            c.drawCircle(140, y + 58, 28, gfx.stroke_paint(INFO_RED, 8, int(255 * p)))
            _txt(c, str(i + 1), 140, y + 42, "mono", 22, INFO_RED_DEEP,
                 int(255 * p), align="center")
            _card(c, 196, y, 744, 150, 24)
            _txt(c, str(step.get("label", ""))[:26], 224, y + 24, "black", 30,
                 INFO_INK, int(255 * p))
            gfx.draw_par(c, str(step.get("text", "")), 224, y + 74, 680, "regular", 22,
                         1.25, INFO_INK, int(165 * p))
            c.restore()

    def _cycle(self, c, scene, t, dur):
        info = _content(scene)
        nodes = (info.get("cycle") or [])[:4]
        if not nodes:
            return
        positions = [(90, 540), (550, 540), (550, 890), (90, 890)]
        ring = _ease_out((t - 0.1) / 1.1)
        c.drawCircle(540, 805, 300, gfx.stroke_paint(INFO_RED, 4, int(70 * ring)))
        q = _pop(c, t, 0.1)
        c.drawCircle(540, 805, 86, gfx.fill_paint(INFO_RED, int(255 * q)))
        _icon(c, "cycle", 540, 805, 86, INFO_CREAM, int(255 * q))
        for i, node in enumerate(nodes):
            p = _pop(c, t, 0.16 + i * 0.1)
            x, y = positions[i]
            c.save()
            c.translate(x + 190, y + 90)
            c.scale(0.88 + 0.12 * p, 0.88 + 0.12 * p)
            c.translate(-(x + 190), -(y + 90))
            _card(c, x, y, 380, 180, 24)
            gfx.rrect(c, x + 20, y + 20, 52, 52, 14, fill=(INFO_RED[0], INFO_RED[1], INFO_RED[2]),
                      alpha=26)
            _icon(c, node.get("icon", "cycle"), x + 46, y + 46, 30, INFO_RED_DEEP, int(255 * p))
            _txt(c, str(node.get("label", ""))[:22], x + 84, y + 22, "black", 22,
                 INFO_INK, int(255 * p))
            gfx.draw_par(c, str(node.get("sublabel", "")), x + 20, y + 88, 340,
                         "regular", 19, 1.2, INFO_INK, int(150 * p))
            c.restore()

    def _checklist(self, c, scene, t, dur):
        info = _content(scene)
        items = (info.get("checklist") or [])[:4]
        if not items:
            return
        _card(c, 70, 520, 940, 640, 28)
        _txt(c, "ПРОВЕРЬ СЕБЯ", 106, 552, "mono", 18, INFO_RED_DEEP, 235, tracking=2.2)
        _txt(c, f"{len(items)} ПУНКТА", 1006, 552, "black", 22, INFO_RED_DEEP, 230,
             align="right")
        for i, item in enumerate(items):
            p = _pop(c, t, 0.14 + i * 0.1)
            y = 620 + i * 112
            c.save()
            c.translate((1 - p) * 30, 0)
            gfx.rrect(c, 106, y, 868, 92, 18,
                      fill=(INFO_RED if i % 2 == 0 else INFO_GREEN), alpha=12)
            gfx.rrect(c, 106, y, 868, 92, 18, fill=None,
                      stroke=INFO_INK, sw=1)
            gfx.rrect(c, 126, y + 24, 42, 42, 12, fill=INFO_RED, alpha=int(255 * p))
            _icon(c, "check", 147, y + 45, 26, INFO_CREAM, int(255 * p))
            gfx.draw_par(c, str(item)[:60], 190, y + 24, 760, "semibold", 27,
                         1.2, INFO_INK, int(245 * p))
            c.restore()

    def _stat(self, c, scene, t, dur):
        info = _content(scene)
        stat = info.get("stat") or {}
        p = _pop(c, t, 0.08)
        c.save()
        c.translate(0, (1 - p) * 50)
        _card(c, 110, 540, 860, 620, 30)
        _txt(c, str(stat.get("unit") or "ГЛАВНАЯ ЦИФРА"), 146, 574, "mono", 18,
             INFO_RED_DEEP, 235, tracking=2.2)
        _txt(c, "FACT", 934, 574, "mono", 16, INFO_INK, 100, align="right")
        r = 160
        cx, cy = 300, 850
        c.drawCircle(cx, cy, r, gfx.stroke_paint(INFO_INK, 24, 26))
        rect = skia.Rect.MakeXYWH(cx - r, cy - r, r * 2, r * 2)
        sweep = -360 * (float(stat.get("percent", 68)) / 100.0) * _ease_out((t - 0.2) / 1.0)
        c.drawArc(rect, -90, sweep, False, gfx.stroke_paint(INFO_GREEN, 24, 255))
        value = str(stat.get("value", "×2"))
        vsize = 100 if len(value) <= 4 else 72
        _txt(c, value, cx, cy - vsize * 0.48, "black", vsize, INFO_INK, 255, align="center")
        gfx.draw_par(c, str(stat.get("caption") or info.get("subtitle") or ""),
                     540, 720, 380, "bold", 32, 1.25, INFO_INK, 235)
        gfx.rrect(c, 540, 900, 140, 7, 99, fill=INFO_RED, alpha=255)
        _txt(c, "ЦИФРА, КОТОРУЮ СТОИТ ЗАПОМНИТЬ", 146, 1110, "mono", 16,
             INFO_INK, 110, tracking=1.8)
        c.restore()

    def _quote(self, c, scene, t, dur):
        info = _content(scene)
        quote = info.get("quote") or {}
        p = _pop(c, t, 0.08)
        c.save()
        c.translate(0, (1 - p) * 60)
        _rotated(c, -1.4 + p * 1.4, 540, 820)
        _card(c, 100, 560, 880, 520, 30)
        _txt(c, "“", 132, 570, "black", 150, INFO_RED, 230)
        gfx.draw_par(c, str(quote.get("text") or info.get("headline") or ""),
                     140, 700, 800, "black", 48, 1.18, INFO_INK, 255, tracking=-0.6)
        gfx.line(c, 140, 980, 210, 980, INFO_RED, 3, 255)
        _txt(c, str(quote.get("author") or "ПРАВИЛО"), 226, 968, "mono", 18,
             INFO_RED_DEEP, 235, tracking=2.0)
        c.restore()

    def _summary(self, c, scene, t, dur):
        info = _content(scene)
        cards = (info.get("cards") or [])[:3]
        if not cards:
            cards = [
                {"icon": "target", "title": "Цель", "text": "Зачем это нужно"},
                {"icon": "gear", "title": "Механизм", "text": "Как работает"},
                {"icon": "eye", "title": "Контекст", "text": "Когда работает"},
            ]
        for i, card in enumerate(cards):
            p = _pop(c, t, 0.1 + i * 0.1)
            x = 70 + i * 320
            c.save()
            c.translate(0, (1 - p) * 60)
            _card(c, x, 520, 300, 330, 24)
            gfx.rrect(c, x + 114, 548, 72, 72, 20, fill=INFO_RED, alpha=int(255 * p))
            _icon(c, card.get("icon", "target"), x + 150, 584, 40, INFO_CREAM, int(255 * p))
            _txt(c, str(card.get("title", ""))[:18], x + 150, 640, "black", 25,
                 INFO_INK, int(255 * p), align="center")
            gfx.draw_par(c, str(card.get("text", "")), x + 24, 690, 252, "regular", 20,
                         1.25, INFO_INK, int(160 * p), align="center")
            c.restore()
        q = _pop(c, t, 0.4)
        c.save()
        c.translate(0, (1 - q) * 30)
        gfx.rrect(c, 70, 900, 940, 132, 26, fill=INFO_RED, alpha=int(255 * q))
        _txt(c, "ГОТОВО", 106, 920, "mono", 16, INFO_CREAM, int(200 * q), tracking=2.4)
        _txt(c, "СОХРАНИ РАЗБОР", 106, 950, "black", 36, INFO_CREAM, int(255 * q))
        _icon(c, "arrow", 960, 966, 52, INFO_CREAM, int(255 * q))
        c.restore()

    def _fallback(self, c, scene, t, dur):
        self._cards(c, scene, t, dur)

    # ---------------------------------------------------------- captions
    def _captions(self, c, t: float):
        phrase = None
        for p in self.phrases:
            t0, t1 = float(p.get("t0", 0)), float(p.get("t1", 0))
            if t0 - 0.02 <= t <= t1 + 0.12:
                phrase = p
                break
        if not phrase:
            return
        words = phrase.get("words") or []
        if not words:
            return
        a_in = _clamp((t - float(phrase["t0"])) / 0.12)
        a_out = _clamp((float(phrase["t1"]) + 0.12 - t) / 0.12)
        alpha = int(255 * min(a_in, a_out))
        if alpha < 8:
            return
        lines = _wrap_words(words, 30, 4)[:2]
        if not lines:
            return
        text_lines = [" ".join([w.get("display") or w.get("w", "") for w in line]) for line in lines]
        size = 40
        line_h = 50
        max_w = max(gfx.text_w(line, "bold", size, -0.6) for line in text_lines)
        plate_w = min(940, max_w + 52)
        plate_h = 42 + len(lines) * line_h + 18
        x = (W - plate_w) / 2
        y = 1500 - (1 - _ease_out(a_in)) * 16
        gfx.rrect(c, x, y, plate_w, plate_h, 22, fill=(4, 34, 38), alpha=int(alpha * 0.95),
                  stroke=INFO_RED, sw=2)
        _txt(c, "СУБТИТРЫ", x + 22, y + 12, "mono", 14, INFO_MUTED,
             int(alpha * 0.9), tracking=2.2)
        gfx.dot(c, x + 14, y + 22, 4, INFO_RED, int(alpha))
        active = -1
        for i, word in enumerate(words):
            wt = float(word.get("t", 0))
            wd = float(word.get("d", 0.2))
            if wt - 0.02 <= t <= wt + max(0.18, wd):
                active = i
                break
        positions = {id(word): i for i, word in enumerate(words)}
        for li, line in enumerate(lines):
            texts = [w.get("display") or w.get("w", "") for w in line]
            total = gfx.text_w(" ".join(texts), "bold", size, -0.6)
            cx = W / 2 - total / 2
            yy = y + 46 + li * line_h
            for word, text in zip(line, texts):
                gi = positions.get(id(word), 0)
                is_active = gi == active
                color = INFO_CREAM if is_active else (INFO_RED if _is_key(text) else INFO_CREAM)
                a = int(alpha * (1.0 if is_active else 0.86))
                ww = gfx.text_w(text, "bold", size, -0.6)
                if is_active:
                    gfx.rrect(c, cx - 6, yy - 5, ww + 12, 44, 8, fill=INFO_RED, alpha=a)
                    a = 255
                _txt(c, text, cx, yy, "bold", size, color, a, tracking=-0.6)
                cx += ww + gfx.text_w(" ", "bold", size, -0.6) + 4

    # ---------------------------------------------------------- HUD
    def _hud(self, c, t: float, idx: int):
        _txt(c, f"2D INFOGRAPHIC / {idx + 1:02d}", 70, 66, "mono", 15, INFO_MUTED, 210,
             tracking=3.0)
        _txt(c, f"{idx + 1:02d} / {len(self.scenes):02d}", 1010, 66, "mono", 15,
             INFO_MUTED, 210, align="right", tracking=2.0)
        _txt(c, f"{self.brand} · {self.article}", 70, 1838, "mono", 14, INFO_MUTED, 180,
             tracking=2.2)
        _txt(c, f"{int(_clamp(t / max(0.1, self.duration)) * 100)}%", 1010, 1838,
             "mono", 14, INFO_MUTED, 180, align="right")
        gfx.rrect(c, 70, 1870, 940, 3, 99, fill=(INFO_CREAM[0], INFO_CREAM[1], INFO_CREAM[2]),
                  alpha=30)
        gfx.rrect(c, 70, 1870, 940 * _clamp(t / max(0.1, self.duration)), 3, 99,
                  fill=INFO_CREAM, alpha=200)

    # ---------------------------------------------------------- main
    def render(self, t: float):
        if self._surface is None:
            self._surface = skia.Surface(self.out_w, self.out_h)
        c = self._surface.getCanvas()
        c.resetMatrix()
        if self.scale != 1.0:
            c.scale(self.scale, self.scale)
        self._grid(c, t)
        idx = self._index(t)
        scene = self.scenes[idx] if self.scenes else {}
        local, dur = self._scene_time(idx, t)
        self._transition(c, local, dur)
        # camera drift
        zoom = 1.015 + 0.04 * _clamp(local / max(0.1, dur))
        dx = math.sin(local * 0.22 + idx) * 7
        dy = math.cos(local * 0.19 + idx) * 5
        c.save()
        c.translate(W / 2, H * 0.52)
        c.scale(zoom, zoom)
        c.translate(-W / 2, -H * 0.52)
        c.translate(dx, dy)
        self._header(c, scene, local, dur)
        info = _content(scene)
        template = str(info.get("template") or scene.get("kind") or "cards")
        draw = {
            "hook": self._hook,
            "definition": self._definition,
            "flow": self._flow,
            "cards": self._cards,
            "compare": self._compare,
            "chart": self._chart,
            "timeline": self._timeline,
            "cycle": self._cycle,
            "checklist": self._checklist,
            "stat": self._stat,
            "quote": self._quote,
            "summary": self._summary,
        }.get(template, self._fallback)
        draw(c, scene, local, dur)
        c.restore()
        self._captions(c, t)
        self._hud(c, t, idx)
        return self._surface


# ------------------------------------------------------------------ public
def render_infographic_video(plan: dict, settings: dict, out_path: Path, audio_path: Path,
                             workdir: Path, progress=None, cancel=None,
                             scene_index: int | None = None,
                             reuse_clips: dict[int, Path] | None = None) -> dict:
    from . import render as render_mod
    fast = settings.get("quality") == "fast"
    render_mod.render_video(
        plan, settings, out_path, audio_path,
        progress=progress, cancel=cancel, fast=fast, renderer="infographic",
    )
    return {"video": str(out_path), "scene_clips": []}


def render_infographic_poster(plan: dict, settings: dict, workdir: Path, path: Path) -> None:
    try:
        renderer = InfographicRenderer(plan, settings)
        scenes = plan.get("scenes") or []
        if not scenes:
            return
        start = float(scenes[0].get("start", 0))
        duration = max(1.0, float(scenes[0].get("end", 1)) - start)
        renderer.preview(start + min(1.2, max(0.4, duration * 0.3)), path)
    except Exception:
        pass
