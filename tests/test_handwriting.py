import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from docx import Document
from PIL import Image, ImageDraw

from copywrite.background import prepare_background
from copywrite.backends import FontGenerator, LineGenerator, blank_line, get_generator
from copywrite.config import PageConfig
from copywrite.io_utils import read_text_file
from copywrite.layout import NotebookLine, estimate_baseline, plan_notebook_lines
from copywrite.pipeline import generate_document, reflow_overflow
from copywrite.preprocess import StyleRef
from copywrite.writer import LineWriter, Piece, WriterConfig, WrittenLine, stitch


def line_image(text, width=None, shade=5):
    image = Image.new("L", (width or len(text) * 10, 64), 255)
    draw = ImageDraw.Draw(image)
    for x in range(0, image.width, 5):
        draw.rectangle((x, 21, x + 2, 45), fill=shade)
    draw.line((0, 40, image.width - 1, 40), fill=shade)
    image.info["text"] = text
    return image


class ScriptedGenerator(LineGenerator):
    verifiable = True

    def __init__(self):
        self.calls = []

    def generate(self, text, style, seed=None):
        self.calls.append(text)
        return blank_line() if len(text) > 28 else line_image(text)


class ScriptedOCR:
    def read(self, images):
        return [SimpleNamespace(text=image.info.get("text", "")) for image in images]


class HandwritingTests(unittest.TestCase):
    def setUp(self):
        self.ref = StyleRef(line_image("reference text"), "reference text")

    def test_eruku_uses_published_inference_api(self):
        generator = get_generator("eruku", device="cpu")
        seen = {}

        def generate(**kwargs):
            seen.update(kwargs)
            return line_image(kwargs["gen_text"]).convert("RGB")

        generator.model = SimpleNamespace(generate_handwriting=generate)
        generator.torch = SimpleNamespace(inference_mode=nullcontext)
        image = generator.generate("Hello", self.ref)
        self.assertEqual((image.mode, image.height), ("L", 64))
        self.assertIs(seen["style_image"], self.ref.image)
        self.assertEqual(seen["style_text"], self.ref.text)
        self.assertEqual(seen["gen_text"], "Hello")

    def test_passing_candidate_survives_lower_scoring_failure(self):
        writer = LineWriter(ScriptedGenerator(), [self.ref])
        piece = Piece(0, "hello world", 0)
        writer._consider(piece, line_image(piece.text), "hello worle")
        self.assertTrue(piece.ok)
        writer._consider(piece, line_image(piece.text, width=210), piece.text)
        self.assertTrue(piece.ok)
        self.assertEqual(piece.image.width, 110)

    def test_digits_and_punctuation_are_verified(self):
        writer = LineWriter(ScriptedGenerator(), [self.ref], ocr=ScriptedOCR())
        for target, read in [("Room 101", "Room 102"), ("Wait?", "Wait!"), ("4.", "9."),
                             ("Use 2 cups of sugar and add a little milk.", "Use cups of sugar and add a little 2 milk."),
                             ("Add butter, eggs and flour.", "Add butter eggs, and flour.")]:
            with self.subTest(target=target):
                piece = Piece(0, target, 0)
                writer._consider(piece, line_image(target), read)
                self.assertFalse(piece.ok)
        self.assertEqual(writer._read([line_image("4.")], [Piece(0, "4.", 0)]), ["4."])

    def test_faint_candidates_are_retried(self):
        writer = LineWriter(ScriptedGenerator(), [self.ref])
        piece = Piece(0, "faint", 0)
        writer._consider(piece, line_image(piece.text, shade=205), piece.text)
        self.assertFalse(piece.ok)

    def test_best_tries_full_line_then_falls_back_to_pieces(self):
        generator = ScriptedGenerator()
        writer = LineWriter(generator, [self.ref], WriterConfig.for_quality("best"), ocr=ScriptedOCR())
        text = "One short phrase and another phrase"
        result = writer.write([text])
        self.assertEqual(generator.calls[0], text)
        self.assertTrue(all(len(call) <= 28 for call in generator.calls[1:]))
        self.assertEqual(writer.report.unverified, 0)
        self.assertGreater(result[0].image.width, 200)

    def test_best_retries_a_whole_line_when_ocr_reads_a_substitution(self):
        class SubstitutionGenerator(ScriptedGenerator):
            def generate(self, text, style, seed=None):
                self.calls.append(text)
                return line_image(text.replace("another", "anothar") if len(text) > 28 else text)

        generator = SubstitutionGenerator()
        writer = LineWriter(generator, [self.ref], WriterConfig.for_quality("best"), ocr=ScriptedOCR())
        text = "One short phrase and another phrase"
        writer.write([text])
        self.assertEqual(generator.calls[0], text)
        self.assertGreater(len(generator.calls), 1)
        self.assertEqual(writer.report.whole_lines, 0)

    def test_ruled_page_places_marker_left_of_rule_and_separates_heading(self):
        cfg = PageConfig(dpi=100, jitter=0)
        result = generate_document("# Notebook\n\n1. First item: Some prose follows.", [self.ref], FontGenerator(), cfg)
        self.assertIn("First item", result["lines"])
        self.assertIn("Some prose follows.", result["lines"])
        page = np.asarray(result["pages"][0])
        red_rule = cfg.mm(cfg.margin_left_mm) - cfg.mm(4)
        left = page[:, 4:red_rule - 3]
        self.assertTrue(np.any((left[:, :, 0] < 100) & (left[:, :, 1] < 130)))

    def test_implicit_section_headings_and_numbers(self):
        text = "Five kinds of flowers\n1 Daffodils Daffodils bloom early.\n2 Blue Flowers The rest bloom later."
        lines = plan_notebook_lines(text, 80, 4, False)
        self.assertEqual([(line.marker, line.text) for line in lines if line.heading],
                         [("", "Five kinds of flowers"), ("1", "Daffodils"), ("2", "Blue Flowers")])
        self.assertIn("Daffodils bloom early.", [line.text for line in lines])
        self.assertIn("The rest bloom later.", [line.text for line in lines])

    def test_reflow_preserves_words_and_keeps_marker_on_first_line(self):
        text = "One two three four"
        lines = [(NotebookLine(text, marker="1.", paragraph_end=False),
                  WrittenLine(line_image(text, width=500), 45)), (NotebookLine("five six"), None)]
        count = reflow_overflow(lines, PageConfig(), 400, 0, 45)
        self.assertEqual(count, 1)
        self.assertEqual(" ".join(plan.text for plan, _ in lines), text + " five six")
        self.assertEqual([plan.marker for plan, _ in lines], ["1.", ""])
        self.assertTrue(all(image is None for _, image in lines))

    def test_stitch_uses_individual_gaps_and_aligns_baselines(self):
        images = []
        for dy in (-4, 0, 4):
            im = Image.new("L", (22, 64), 255)
            ImageDraw.Draw(im).rectangle((1, 27 + dy, 20, 44 + dy), fill=15)
            images.append(im)
        joined = stitch(images, [10, 18], 44)
        self.assertEqual(joined.width, 96)
        for x in (4, 34, 72):
            self.assertEqual(estimate_baseline(joined.crop((x, 0, x + 20, 64))), 44)

    def test_docx_preserves_heading_and_decimal_list(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input.docx"
            doc = Document()
            doc.add_heading("Notes", level=1)
            doc.add_paragraph("First step", style="List Number")
            doc.add_paragraph("Second step", style="List Number")
            doc.save(path)
            self.assertEqual(read_text_file(path, preserve_structure=True), "# Notes\n1. First step\n2. Second step")
            self.assertEqual(read_text_file(path), "Notes\nFirst step\nSecond step")

    def test_heading_stays_with_body_across_a_blank_line(self):
        cfg = PageConfig(dpi=100, jitter=0)
        slots = prepare_background(cfg)[1].slots
        text = "Body line.\n" * (len(slots) - 1) + "# Last heading\n\nFirst sentence of its body."
        result = generate_document(text, [self.ref], FontGenerator(), cfg)
        self.assertEqual(len(result["pages"]), 2)
        last = slots[-1]
        page = np.asarray(result["pages"][0])
        band = page[last.baseline_y - cfg.mm(5):last.baseline_y + cfg.mm(2), last.x_start:last.x_end]
        self.assertFalse(np.any(band[:, :, 0] < 100))


if __name__ == "__main__":
    unittest.main()
