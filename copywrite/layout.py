"""Layout engine: split text into lines that fit, place generated line images on the page,
add human-like variation, and blend the ink into the paper."""

import random
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .config import LineSlot, PageConfig

WORD_SEP = " "

# Word/.docx typography -> plain characters the handwriting model has seen (it reads raw bytes,
# so a curly quote is 3 unknown bytes to it)
_PLAIN = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
          "…": "...", "•": "-", " ": " ", "\t": " ", "×": "x"}


def normalize_text(text: str) -> str:
    return "".join(_PLAIN.get(ch, ch) for ch in text)


def paragraphs(text: str) -> List[List[str]]:
    """Each non-empty input line is treated as a paragraph (keeps the user's own line breaks)."""
    out = []
    for raw in normalize_text(text).replace("\r\n", "\n").split("\n"):
        words = raw.split()
        out.append(words)  # empty list = blank line, preserved
    while out and not out[-1]:
        out.pop()
    return out


def plan_lines(paras: List[List[str]], chars_per_line: int, indent_chars: int, blank_between: bool) -> List[Tuple[str, bool]]:
    """Greedy word wrap by estimated character capacity.

    Returns (line_text, is_paragraph_start). Blank input lines become ("", False).
    """
    lines: List[Tuple[str, bool]] = []
    for pi, words in enumerate(paras):
        if not words:
            lines.append(("", False))
            continue
        cur, first = [], True
        cap = chars_per_line - indent_chars
        for w in words:
            candidate = len(WORD_SEP.join(cur + [w]))
            if cur and candidate > cap:
                lines.append((WORD_SEP.join(cur), first))
                cur, first, cap = [w], False, chars_per_line
            else:
                cur.append(w)
        if cur:
            lines.append((WORD_SEP.join(cur), first))
        if blank_between and pi < len(paras) - 1:
            lines.append(("", False))
    return lines


@dataclass
class NotebookLine:
    text: str
    indent: bool = False
    marker: str = ""
    heading: bool = False
    paragraph_end: bool = True


_NUMBERED = re.compile(r"^(\d{1,3}[.)]|\d{1,2}(?=\s+[A-Z]))\s+(\S.*)$")
_HEADING = re.compile(r"^#{1,6}\s+(\S.*)$")


def _numbered_heading(text: str) -> Tuple[str, str]:
    explicit = re.match(r"^\*\*(.+?)\*\*\s*:?[ \t]*(.*)$|^([^:!?]{1,80}):\s+(.*)$", text)
    if explicit:
        return (explicit[1], explicit[2]) if explicit[1] else (explicit[3], explicit[4])
    words = text.split()
    if len(words) > 2 and words[0][:1].isupper() and words[0] == words[1]:
        return words[0], " ".join(words[1:])
    for i in range(2, min(10, len(words))):
        word = words[i].strip("()")
        starts_sentence = word in {"A", "An", "The", "This", "These"} or word == words[0]
        prefix = [w.strip("()") for w in words[:i]]
        if starts_sentence and sum(w[:1].isupper() for w in prefix) >= len(prefix) * 0.6:
            return " ".join(words[:i]), " ".join(words[i:])
    if len(words) <= 9 and not text.endswith((".", "?", "!")) and sum(w[:1].isupper() for w in words) >= len(words) * 0.6:
        return text, ""
    return "", text


def plan_notebook_lines(text: str, capacity: int, indent_chars: int, blank_between: bool) -> List[NotebookLine]:
    """Preserve headings and put numbered list markers in a separate layout column."""
    blocks = [WORD_SEP.join(words) for words in paragraphs(text)]
    lines: List[NotebookLine] = []

    def add(content: str, marker: str = "", heading: bool = False, indent: bool = False):
        if not content:
            return
        wrapped = plan_lines([content.split()], capacity, indent_chars if indent else 0, False)
        for i, (line, first) in enumerate(wrapped):
            lines.append(NotebookLine(line, indent and first, marker if first else "", heading,
                                      i == len(wrapped) - 1))

    for i, block in enumerate(blocks):
        if not block:
            lines.append(NotebookLine(""))
            continue
        heading = _HEADING.match(block)
        numbered = _NUMBERED.match(block)
        title = (i == 0 and 0 < len(block.split()) <= 10 and not block.endswith((".", "?", "!"))
                 and any(_NUMBERED.match(item) for item in blocks[1:3]))
        if heading or (title and not numbered):
            add(heading[1] if heading else block, heading=True)
        elif numbered:
            label, body = _numbered_heading(numbered[2])
            if label:
                add(label, numbered[1], heading=True)
                add(body)
            else:
                add(body, numbered[1])
        else:
            add(block, indent=True)
        if blank_between and i + 1 < len(blocks) and blocks[i + 1]:
            lines.append(NotebookLine(""))
    return lines


def estimate_baseline(line: Image.Image) -> int:
    """Row of the writing baseline: bottom of the densest band of ink (ignores descenders)."""
    arr = 255 - np.array(line.convert("L"), dtype=np.float32)
    rows = arr.sum(axis=1)
    if rows.max() <= 0:
        return int(line.height * 0.72)
    rows = np.convolve(rows, np.ones(3) / 3, mode="same")
    dense = np.where(rows > rows.max() * 0.35)[0]
    return int(dense[-1]) if len(dense) else int(line.height * 0.72)


def trim_width(line: Image.Image, pad: int = 2) -> Image.Image:
    arr = np.array(line.convert("L"))
    cols = np.where((arr < 160).any(axis=0))[0]
    if len(cols) == 0:
        return line
    return line.crop((max(0, cols[0] - pad), 0, min(line.width, cols[-1] + pad + 1), line.height))


def line_width_on_page(line: Image.Image, cfg: PageConfig) -> float:
    return trim_width(line).width * cfg.mm(cfg.line_spacing_mm) * cfg.text_scale / line.height


def ink_alpha(line: Image.Image, pen_weight: float = 0.5) -> np.ndarray:
    """Line image -> ink coverage (0 = paper, 1 = full ink), with full-strength strokes.

    Emuru's VAE decoder draws strokes in dark grey, not black, with a faint haze around
    them, and thin grey strokes look washed out once scaled onto the page. So per line:
    the paper/haze level maps to 0, the strongest strokes (90th percentile of stroke
    pixels) map to 1. Lines that are already black barely change. `pen_weight` (0-2)
    then thickens strokes by up to ~1 px per side per unit at 64 px height, like a bolder pen.
    """
    a = 1.0 - np.asarray(line.convert("L"), dtype=np.float32) / 255.0
    strokes = a[a > 0.15]
    if strokes.size < 10:
        return np.clip(a, 0, 1)
    lo = max(0.10, float(np.median(a)) + 0.06)                # paper + haze
    hi = max(lo + 0.15, float(np.percentile(strokes, 90)))    # what counts as full ink
    a = np.clip((a - lo) / (hi - lo), 0, 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    w = max(0.0, pen_weight)
    while w > 0:  # each unit = one 3x3 dilation; fractions blend
        a = a + (cv2.dilate(a, kernel) - a) * min(1.0, w)
        w -= 1.0
    return a ** 0.8  # solid stroke cores, soft (anti-aliased) edges


def _rotate(a: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate an ink map around its centre, expanding the canvas so nothing is cut off."""
    h, w = a.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos) + 1, int(h * cos + w * sin) + 1
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(a, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)


def place_line(
    page_ink: np.ndarray,
    line: Image.Image,
    slot: LineSlot,
    cfg: PageConfig,
    rng: random.Random,
    indent_px: int = 0,
    baseline: Optional[int] = None,
    align_right: bool = False,
    underline: bool = False,
) -> float:
    """Scale, jitter and write one line into the page's ink-alpha buffer (max-combine).

    `baseline` is the row of the writing baseline in `line` (estimated if not given).
    Returns the uniform shrink factor for a line that still exceeds the slot.
    """
    j = 0.0 if align_right else cfg.jitter
    if baseline is None:
        baseline = estimate_baseline(line)
    line = trim_width(line)
    line_h_px = cfg.mm(cfg.line_spacing_mm) * cfg.text_scale
    scale = line_h_px / line.height * (1 + rng.gauss(0, 0.015 * j))
    new_w = max(1, int(line.width * scale))
    new_h = max(1, int(line.height * scale))

    avail = slot.x_end - (slot.x_start + indent_px)
    shrink = 1.0
    if new_w > avail:
        shrink = avail / new_w
        new_h = max(1, int(new_h * shrink))
        new_w = avail

    ink = ink_alpha(line, cfg.pen_weight)  # at the model's resolution, before any resizing
    interp = cv2.INTER_AREA if new_h < line.height else cv2.INTER_CUBIC
    ink = np.clip(cv2.resize(ink, (new_w, new_h), interpolation=interp), 0, 1)
    angle = rng.gauss(0, (0.18 if cfg.background in ("ruled", "photo") else 0.35) * j)
    if abs(angle) > 0.02:
        ink = _rotate(ink, angle)

    base = int(baseline * new_h / line.height) + (ink.shape[0] - new_h) // 2
    x = slot.x_start + indent_px + int(abs(rng.gauss(0, 3.0 * j)))
    if align_right:
        x = slot.x_end - ink.shape[1]
    y = slot.baseline_y - base - 2 + int(round(rng.gauss(0, 1.2 * j)))

    H, W = page_ink.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + ink.shape[1]), min(H, y + ink.shape[0])
    if x1 > x0 and y1 > y0:
        sub = ink[y0 - y: y1 - y, x0 - x: x1 - x]
        page_ink[y0:y1, x0:x1] = np.maximum(page_ink[y0:y1, x0:x1], sub)
        if underline:
            rows = np.where((ink > 0.35).any(axis=1))[0]
            if len(rows):
                underline_y = max(slot.baseline_y + cfg.mm(0.7), y + rows[-1] + cfg.mm(0.4))
                thickness = max(1, cfg.mm(0.25))
                area = page_ink[underline_y:underline_y + thickness, x0:x1]
                np.maximum(area, 0.72, out=area)
    return shrink


def composite(background: Image.Image, ink_alpha: np.ndarray, cfg: PageConfig) -> Image.Image:
    """Multiply-blend coloured ink onto the paper so paper texture/lighting shows through."""
    bg = np.asarray(background.convert("RGB"), dtype=np.float32) / 255.0
    ink_rgb = np.array(cfg.ink_color, dtype=np.float32) / 255.0
    a = (ink_alpha * cfg.ink_opacity)[..., None]
    # multiply: ink darkens paper proportionally; paper's own shading is preserved
    out = bg * (1 - a) + (bg * ink_rgb) * a
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8))
