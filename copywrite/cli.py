"""Command-line entry point (useful in Colab/Kaggle, for batch runs and for evaluation).

Example:
    python -m copywrite.cli --text samples/text/sample_notes.txt \
        --style samples/style/my_lines.jpg --style-text samples/style/my_lines.txt \
        --backend eruku --background ruled --out outputs/run1
"""

import argparse
import json

from PIL import Image

from .backends import AI_BACKENDS, BACKENDS, get_generator
from .config import INK_COLORS, PageConfig, hex_to_rgb
from .io_utils import read_text_file, save_pages
from .pipeline import generate_document
from .preprocess import prepare_style_refs


def main():
    ap = argparse.ArgumentParser(description="Generate handwritten notes in your handwriting.")
    ap.add_argument("--text", required=True, help=".txt / .md / .docx file with the content")
    ap.add_argument("--style", nargs="+", required=True, help="photo(s) of your handwriting")
    ap.add_argument("--style-text", default=None,
                    help="file (or literal string) with the transcription, one line per handwritten line. "
                         "If omitted, the lines are read automatically with handwriting OCR (TrOCR).")
    ap.add_argument("--backend", default="eruku", choices=BACKENDS)
    ap.add_argument("--background", default="ruled", choices=["ruled", "plain", "grid", "photo"])
    ap.add_argument("--background-photo", default=None)
    ap.add_argument("--ink", default="blue", help=f"{list(INK_COLORS)} or hex like #1a2b8c")
    ap.add_argument("--line-spacing-mm", type=float, default=8.0)
    ap.add_argument("--text-scale", type=float, default=1.15)
    ap.add_argument("--pen", type=float, default=0.5, help="pen thickness: 0 fine, 1 ballpoint, 2 gel pen")
    ap.add_argument("--jitter", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--watermark", action="store_true", help="embed an invisible watermark (optional)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--keep-ruling", action="store_true", help="don't remove notebook lines from style photo")
    ap.add_argument("--quality", default="fast", choices=["fast", "best"],
                    help="best = try whole lines with OCR, then retry difficult text in shorter pieces")
    ap.add_argument("--no-check", action="store_true", help="skip the OCR read-back check of generated text")
    ap.add_argument("--debug-dir", default=None, help="save every intermediate image + a per-piece report here")
    ap.add_argument("--out", default="outputs/run")
    args = ap.parse_args()

    style_text = None
    if args.style_text:
        try:
            style_text = read_text_file(args.style_text)
        except (FileNotFoundError, OSError):
            style_text = args.style_text

    refs = prepare_style_refs(args.style, style_text, remove_lines=not args.keep_ruling)
    if not style_text:
        print("OCR read the style lines as:")
        for r in refs:
            print("   ", r.text)
        print("If any line is wrong, save the corrected text to a file and pass it with --style-text.")
    ink = INK_COLORS.get(args.ink) or hex_to_rgb(args.ink)
    cfg = PageConfig(background=args.background, ink_color=ink, line_spacing_mm=args.line_spacing_mm,
                     text_scale=args.text_scale, pen_weight=args.pen, jitter=args.jitter, seed=args.seed,
                     watermark=args.watermark, batch_size=args.batch_size)
    photo = Image.open(args.background_photo) if args.background_photo else None

    def progress(p, msg):
        print(f"[{p * 100:5.1f}%] {msg}", flush=True)

    ocr = None
    if args.backend in AI_BACKENDS and not args.no_check:
        from .ocr import get_ocr

        ocr = get_ocr()
    result = generate_document(read_text_file(args.text, preserve_structure=True), refs, get_generator(args.backend),
                               cfg, photo, progress, ocr=ocr, quality=args.quality, debug_dir=args.debug_dir)
    files = save_pages(result["pages"], args.out, cfg.dpi)
    for i, r in enumerate(refs):
        r.image.save(f"{args.out}/style_ref_{i}.png")
    print(json.dumps({**result["stats"], **files}, indent=2))


if __name__ == "__main__":
    main()
