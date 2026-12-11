"""End-to-end: text + style references + settings -> list of page images.

Stages:
  1. background   page template or photo, and the line slots to write on
  2. width model  how many characters fit on a line in this handwriting
  3. wrap         text -> lines
  4. write        LineWriter: pieces -> batched generation -> verification -> retries -> stitch
  5. layout       scale, align baselines to the rules, jitter, blend ink into the paper
"""

import dataclasses
import os
import random
import time
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image

from .background import prepare_background
from .backends import LineGenerator, style_px_per_char
from .config import LineSlot, PageConfig
from .layout import NotebookLine, composite, line_width_on_page, place_line, plan_notebook_lines, trim_width
from .preprocess import STYLE_HEIGHT, StyleRef
from .writer import LineWriter, WrittenLine, WriterConfig

CALIBRATION_TEXT = "the quick brown fox jumps over the lazy dog"

ProgressFn = Callable[[float, str], None]


def _noop(_p: float, _m: str) -> None:
    pass


def px_per_char(generator: LineGenerator, refs: List[StyleRef], seed: Optional[int]) -> float:
    """Width of this handwriting in px per character, at 64 px line height.

    A style-imitating model writes about as wide as the style sample, so we measure the sample
    itself (no model call, and it can't be fooled by a truncated calibration line). The font
    baseline ignores the style, so for it we measure one rendered sentence.
    """
    if getattr(generator, "verifiable", False):
        return float(np.median([style_px_per_char(r) for r in refs]))
    img = trim_width(generator.generate(CALIBRATION_TEXT, refs[0], seed))
    return img.width / len(CALIBRATION_TEXT)


def reflow_overflow(lines: List[tuple[NotebookLine, Optional[WrittenLine]]], cfg: PageConfig,
                    available: int, indent: int, capacity: int) -> int:
    """Use measured ink width to wrap again, retaining text order and paragraph boundaries."""
    count = 0
    for i in range(len(lines) - 1, -1, -1):
        plan, ink = lines[i]
        if ink is None or " " not in plan.text:
            continue
        fit = available - (indent if plan.indent else 0) - cfg.mm(1.5)
        width = line_width_on_page(ink.image, cfg)
        if width <= fit:
            continue
        words = plan.text.split()
        target = max(1, int(len(plan.text) * fit / width))
        head = [words[0]]
        for word in words[1:-1]:
            if len(" ".join(head + [word])) > target:
                break
            head.append(word)
        tail = " ".join(words[len(head):])
        lines[i] = (dataclasses.replace(plan, text=" ".join(head), paragraph_end=False), None)
        if not plan.paragraph_end and i + 1 < len(lines):
            following, _ = lines[i + 1]
            joined = f"{tail} {following.text}"
            if len(joined) <= capacity:
                lines[i + 1] = (dataclasses.replace(following, text=joined), None)
                count += 1
                continue
        lines.insert(i + 1, (NotebookLine(tail, heading=plan.heading, paragraph_end=plan.paragraph_end), None))
        count += 1
    return count


def generate_document(
    text: str,
    refs: List[StyleRef],
    generator: LineGenerator,
    cfg: PageConfig,
    background_photo: Optional[Image.Image] = None,
    progress: ProgressFn = _noop,
    ocr=None,
    quality: str = "fast",
    debug_dir: Optional[str] = None,
) -> Dict:
    """`ocr`: a HandwritingOCR used to check generated text (optional but recommended with emuru).
    `debug_dir`: if set, every intermediate image and a per-piece report are saved there."""
    if not refs:
        raise ValueError("Need at least one style reference.")
    if not text.strip():
        raise ValueError("No text to write.")
    if hasattr(generator, "last_error"):
        generator.last_error = None
    cfg = dataclasses.replace(cfg)  # don't mutate caller's settings
    rng = random.Random(cfg.seed)
    t0 = time.time()

    progress(0.01, "Preparing the page")
    background, layout = prepare_background(cfg, background_photo)
    if not layout.slots:
        raise ValueError("No writable lines on this page - check margins / line spacing.")

    ppc = px_per_char(generator, refs, cfg.seed)
    line_h_px = cfg.mm(cfg.line_spacing_mm) * cfg.text_scale
    ppc_page = ppc * line_h_px / STYLE_HEIGHT
    avail = layout.slots[0].x_end - layout.slots[0].x_start
    chars_per_line = max(8, int(avail / ppc_page * 0.92))
    indent_px = cfg.mm(cfg.paragraph_indent_mm)
    indent_chars = int(indent_px / ppc_page)
    planned = plan_notebook_lines(text, chars_per_line, indent_chars, cfg.blank_line_between_paragraphs)
    slot = layout.slots[0]
    marker_right = (layout.margin_rule_x if layout.margin_rule_x is not None else slot.x_start) - cfg.mm(2)
    marker_left = cfg.mm(2)
    if marker_right - marker_left < cfg.mm(6):
        planned = [dataclasses.replace(line, text=f"{line.marker} {line.text}", marker="")
                   if line.marker else line for line in planned]
    lines: List[tuple[NotebookLine, Optional[WrittenLine]]] = [(line, None) for line in planned]
    markers = {}
    stats = {"regenerated": 0, "split": 0, "model_calls": 0, "whole_lines": 0}
    writer_cfg = WriterConfig.for_quality(quality, batch_size=cfg.batch_size)
    rewrapped = 0

    for stage in range(3):
        indexes = [i for i, (line, img) in enumerate(lines) if line.text and img is None]
        labels = list(dict.fromkeys(line.marker for line, _ in lines if line.marker and line.marker not in markers))
        stage_dir = os.path.join(debug_dir, f"reflow_{stage}") if debug_dir and stage else debug_dir
        start, span = (0.03, 0.76) if not stage else (0.79 + 0.075 * (stage - 1), 0.075)
        writer = LineWriter(generator, refs, writer_cfg, ocr=ocr,
                            seed=(cfg.seed or 0) + 131071 * stage, debug_dir=stage_dir, jitter=cfg.jitter,
                            progress=lambda p, m: progress(start + span * p, m))
        written = writer.write([lines[i][0].text for i in indexes] + labels)
        for j, i in enumerate(indexes):
            lines[i] = (lines[i][0], written[j])
        markers.update({label: written[len(indexes) + j] for j, label in enumerate(labels)})
        for key in stats:
            stats[key] += getattr(writer.report, key)
        if writer.report.model_error:
            stats["model_error"] = writer.report.model_error
        if stage == 2:
            break
        changes = reflow_overflow(lines, cfg, avail, indent_px, chars_per_line)
        rewrapped += changes
        if not changes:
            break
    t_gen = time.time() - t0

    progress(0.95, "Laying out the pages")
    pages, ink = [], np.zeros((layout.height, layout.width), dtype=np.float32)
    slot_i = 0
    shrink_factors = []
    marker_cfg = dataclasses.replace(cfg, text_scale=cfg.text_scale * 0.82)
    review_lines = []
    rows_per_page = len(layout.slots)
    for i, (line, w) in enumerate(lines):
        next_body = None
        if line.heading and 0 < slot_i < rows_per_page:
            next_body = next((j for j in range(i + 1, min(len(lines), i + rows_per_page))
                              if lines[j][0].text and not lines[j][0].heading), None)
        keep_with_body = next_body is not None and slot_i + next_body - i >= rows_per_page
        if slot_i >= rows_per_page or keep_with_body:
            pages.append(composite(background, ink, cfg))
            ink = np.zeros_like(ink)
            slot_i = 0
        slot = layout.slots[slot_i]
        marker_image = markers.get(line.marker)
        if marker_image:
            marker_slot = LineSlot(slot.baseline_y, marker_left, marker_right)
            place_line(ink, marker_image.image, marker_slot, marker_cfg, rng,
                       baseline=marker_image.baseline, align_right=True)
        if w:
            shrink_factors.append(place_line(ink, w.image, slot, cfg, rng,
                                             indent_px if line.indent else 0, baseline=w.baseline,
                                             underline=line.heading))
            if w.unverified or (marker_image and marker_image.unverified):
                review_lines.append({"page": len(pages) + 1, "row": slot_i + 1,
                                     "text": f"{line.marker} {line.text}".strip()})
        slot_i += 1
    pages.append(composite(background, ink, cfg))

    if cfg.watermark:
        from .watermark import embed
        pages = [embed(p, cfg.watermark_text) for p in pages]

    if debug_dir:
        for k, p in enumerate(pages, 1):
            p.save(os.path.join(debug_dir, f"page_{k:02d}.png"))

    images = [w for _, w in lines if w is not None]
    output = images + list(markers.values())
    n_lines = len(images)
    progress(1.0, "Done")
    return {
        "pages": pages,
        "line_images": [w.image for w in images],
        "lines": [line.text for line, _ in lines],
        "stats": {
            "backend": generator.name,
            "quality": quality,
            "ocr_check": ocr is not None and getattr(generator, "verifiable", False),
            "n_lines": n_lines,
            "n_pages": len(pages),
            "chars_per_line": chars_per_line,
            **stats,
            "pieces": sum(w.pieces for w in output),
            "ocr_checked": sum(w.checked for w in output),
            "unverified": sum(w.unverified for w in output),
            "font_fallback": sum(w.font_fallback for w in output),
            "review_lines": review_lines,
            "lines_rewrapped": rewrapped,
            "generation_seconds": round(t_gen, 2),
            "seconds_per_line": round(t_gen / max(1, n_lines), 3),
            "lines_squeezed": 0,
            "lines_scaled_to_fit": sum(s < 0.999 for s in shrink_factors),
            "total_seconds": round(time.time() - t0, 2),
        },
    }
