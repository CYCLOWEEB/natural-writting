"""Line generators. Each one turns (text, style reference) into a grayscale line image.

Contract for every backend:
    input : text for ONE line, a StyleRef
    output: PIL "L" image, height 64, white background, dark ink

- ErukuGenerator  : newer T5/VAE model with a learned stop token (WACV 2026).
- EmuruGenerator  : the original generative model (VAE + T5 Transformer, CVPR 2025). Needs ~3 GB
                    of weights; fast on a GPU (Colab/Kaggle T4), slow but possible on CPU.
- FontGenerator   : a handwriting *font* with random per-letter jitter. No AI. Used as the
                    baseline in evaluation (this is exactly what the problem statement says
                    is not good enough) and for developing the layout on a weak laptop.
"""

import glob
import os
import random
import threading
from contextlib import nullcontext
from typing import List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .preprocess import STYLE_HEIGHT, StyleRef

AI_BACKENDS = ("eruku", "emuru")
BACKENDS = (*AI_BACKENDS, "font")


def blank_line() -> Image.Image:
    return Image.new("L", (16, STYLE_HEIGHT), 255)


def style_px_per_char(style: StyleRef) -> float:
    """How many px (at 64 px height) this handwriting uses per character, from its ink extent."""
    cols = np.where((np.array(style.image.convert("L")) < 160).any(axis=0))[0]
    width = (cols[-1] - cols[0] + 1) if len(cols) else style.image.width
    return max(4.0, width / max(1, len(style.text)))


class LineGenerator:
    name = "base"
    verifiable = False  # True if the output imitates the style (so width/OCR checks make sense)

    def generate(self, text: str, style: StyleRef, seed: Optional[int] = None) -> Image.Image:
        raise NotImplementedError

    def generate_many(self, texts: List[str], style: StyleRef, seed: Optional[int] = None) -> List[Image.Image]:
        return [self.generate(t, style, None if seed is None else seed + i) for i, t in enumerate(texts)]


# --------------------------------------------------------------------------------------
# Generative models
# --------------------------------------------------------------------------------------
class ErukuGenerator(LineGenerator):
    """WACV 2026 model with an explicit learned end-of-generation token."""

    name = "eruku"
    MODEL_ID = "blowing-up-groundhogs/eruku"
    REVISION = "13f4f7501f0f1d7270da08fded134c57d3635705"
    verifiable = True
    batch_size = 1  # The released inference API generates a single line per call.

    def __init__(self, device: Optional[str] = None):
        self.device = device
        self.model = None
        self._lock = threading.Lock()
        self.last_error = None

    def load(self):
        with self._lock:
            if self.model is not None:
                return
            import torch
            from transformers import AutoModel

            self.torch = torch
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = AutoModel.from_pretrained(self.MODEL_ID, revision=self.REVISION,
                                             trust_remote_code=True, weights_only=True)
            self.model = model.to(self.device).eval()

    def generate(self, text: str, style: StyleRef, seed: Optional[int] = None) -> Image.Image:
        self.load()
        tokens = min(512, max(32, int(len(text) * style_px_per_char(style) / 8 * 2) + 24))
        with self._lock, self.torch.inference_mode():
            devices = []
            if self.device.startswith("cuda"):
                device_index = self.torch.device(self.device).index
                devices = [self.torch.cuda.current_device() if device_index is None else device_index]
            with self.torch.random.fork_rng(devices=devices) if seed is not None else nullcontext():
                if seed is not None:
                    self.torch.random.default_generator.manual_seed(seed)
                    for index in devices:
                        self.torch.cuda.default_generators[index].manual_seed(seed)
                try:
                    image = self.model.generate_handwriting(style_image=style.image, style_text=style.text,
                                                            gen_text=text, max_new_tokens=tokens)
                except RuntimeError as exc:
                    # An immediate stop can leave no latent columns for the release decoder.
                    if "0" not in str(exc) or "kernel size" not in str(exc).lower():
                        raise
                    self.last_error = "Eruku stopped before writing any ink."
                    return blank_line()
        return image.convert("L") if image.width >= 4 else blank_line()


class EmuruGenerator(LineGenerator):
    """Emuru writes by continuing the style image one 8-px latent column at a time, and stops
    when it has produced `stopping_after` columns that look like blank paper. The model's
    default (10 columns = 80 px) is about one wide word gap at 64 px height, so with loosely
    spaced handwriting it used to stop mid-line. We wait for 16 blank columns instead, and the
    LineWriter (writer.py) only asks for a few words at a time and checks every result."""

    name = "emuru"
    MODEL_ID = "blowing-up-groundhogs/emuru"
    STOPPING_AFTER = 16
    verifiable = True  # output imitates the style, so its width/text can be checked

    def __init__(self, device: Optional[str] = None):
        self.device = device
        self.model = None
        self._lock = threading.Lock()  # the app preloads in a background thread
        self._stop_kw = True           # pass stopping_after unless the model code rejects it
        self.last_error = None         # last swallowed model error, shown in the run report
        self.fast = os.environ.get("COPYWRITE_SLOW") != "1"  # cached decoding (_fast_generate)

    def load(self):
        with self._lock:
            if self.model is not None:
                return
            import torch
            from transformers import AutoModel

            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.torch = torch
            model = AutoModel.from_pretrained(self.MODEL_ID, trust_remote_code=True)
            self.model = model.to(self.device).eval()

    def _style_tensor(self, style: StyleRef):
        from torchvision.transforms import functional as F

        img = style.image.convert("RGB")
        if img.height != STYLE_HEIGHT:
            img = img.resize((img.width * STYLE_HEIGHT // img.height, STYLE_HEIGHT))
        # Emuru works in 8-px latent columns and returns the canvas from x = style width onwards.
        # A width that isn't a multiple of 8 makes the first returned column contain a sliver of
        # the style's last stroke (e.g. its final full stop), which showed up as a stray tick at
        # the start of every piece. Pad with white to a multiple of 8, plus a 16-px margin.
        width = -(-(img.width + 16) // 8) * 8
        if width != img.width:
            padded = Image.new("RGB", (width, STYLE_HEIGHT), (255, 255, 255))
            padded.paste(img, (0, 0))
            img = padded
        t = F.normalize(F.to_tensor(img), [0.5], [0.5])
        return t.to(self.device)

    @staticmethod
    def _max_tokens(texts: List[str], style: StyleRef) -> int:
        # 1 latent token = 8 px of width. Estimate width from the style's ink px-per-character.
        px_per_char = style_px_per_char(style)
        longest = max(len(t) for t in texts)
        est = int(longest * px_per_char / 8 * 1.7) + 12 + EmuruGenerator.STOPPING_AFTER
        return int(min(max(est, 32), 384))

    @staticmethod
    def _to_line(pil) -> Image.Image:
        try:
            img = pil.convert("L")
        except Exception:  # empty crop (model stopped immediately)
            return blank_line()
        if img.width < 4:
            return blank_line()
        if np.median(np.array(img)) < 128:  # dark background -> make it ink-on-white
            img = Image.fromarray(255 - np.array(img))
        return img

    def generate(self, text: str, style: StyleRef, seed: Optional[int] = None) -> Image.Image:
        return self.generate_many([text], style, seed)[0]

    def generate_many(self, texts: List[str], style: StyleRef, seed: Optional[int] = None) -> List[Image.Image]:
        self.load()
        if seed is not None:
            self.torch.manual_seed(seed)
        s = self._style_tensor(style)
        return self._batch(texts, style, s, self._max_tokens(texts, style))

    def _fast_generate(self, texts: List[str], style: StyleRef, s, max_new: int) -> List[Image.Image]:
        """Same algorithm as the model's own `_generate`, but much faster and batch-safe.

        The model's loop runs the whole T5 again for every 8-px column: it re-encodes the text
        and re-reads every earlier column, so a line costs (columns)^2. Here the text is encoded
        once and the decoder keeps a cache of the earlier columns (`past_key_values`), so each
        step only processes the one new column. We also pass the attention mask, so the padding
        that batching adds to shorter texts is ignored (the model's loop attends to it).
        Stopping rule and outputs are the same: stop once `STOPPING_AFTER` columns in a row look
        like blank paper."""
        torch, m = self.torch, self.model
        n = len(texts)
        tok = m.tokenizer([style.text + " " + t for t in texts], return_tensors="pt", padding=True)
        ids, att = tok.input_ids.to(self.device), tok.attention_mask.to(self.device)
        _, z, _ = m._img_encode(s.unsqueeze(0).expand(n, -1, -1, -1))  # one random VAE sample per item
        start = z.size(1)  # style columns; the style width is a multiple of 8 (_style_tensor)
        enc = m.T5.encoder(input_ids=ids, attention_mask=att, return_dict=True)
        pad = m.padding_token.view(1, 1, -1)
        thr, k = m.padding_token_threshold, self.STOPPING_AFTER
        canvas = [z]
        step_in = torch.cat([m.sos.weight.view(1, 1, -1).expand(n, -1, -1), m.vae_to_t5(z)], dim=1)
        past, stops = None, [-1] * n
        blank = torch.nn.functional.cosine_similarity(z, pad, dim=-1) > thr  # (n, columns so far)
        # a piece that runs on (repeats words, draws a row of ticks) would hold up the whole batch
        # until max_new: stop it at twice its expected width, which fails the width check anyway
        ppc = style_px_per_char(style)
        caps = [start + int(len(t) * ppc / 8 * 2.0) + k for t in texts]
        for _ in range(max_new):
            out = m.T5(encoder_outputs=enc, attention_mask=att, decoder_inputs_embeds=step_in,
                       past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
            new = m.t5_to_vae(out.logits[:, -1:])
            canvas.append(new)
            step_in = m.vae_to_t5(new)
            blank = torch.cat([blank, torch.nn.functional.cosine_similarity(new, pad, dim=-1) > thr], dim=1)
            if blank.size(1) >= k:
                run = blank[:, -k:].all(dim=1).tolist()
                for i in range(n):
                    if stops[i] < 0 and run[i]:
                        stops[i] = blank.size(1) - k
            for i in range(n):
                if stops[i] < 0 and blank.size(1) >= caps[i]:
                    stops[i] = blank.size(1)
            if all(x >= 0 for x in stops):
                break
        seq = torch.cat(canvas, dim=1)
        del past, enc
        # Decode only the new columns (plus a little of the style for context at the join), a few
        # items at a time: decoding whole canvases for a big batch is what runs a T4 out of memory.
        ctx = min(4, start)
        seq = seq[:, start - ctx:]
        outs = []
        for b in range(0, n, 4):
            imgs = torch.clamp(m.vae.decode(m.z_rearrange(seq[b:b + 4])).sample, -1, 1)
            imgs = ((imgs + 1) / 2).mean(dim=1).float().cpu().numpy()  # [-1, 1] RGB -> [0, 1] gray
            for j in range(imgs.shape[0]):
                i = b + j
                end = (stops[i] - start + ctx) * 8 if stops[i] >= 0 else imgs.shape[-1]
                col = imgs[j, :, ctx * 8:end]
                outs.append(Image.fromarray((col * 255).round().astype(np.uint8)) if col.shape[1] >= 4
                            else blank_line())
        return outs

    def _batch(self, texts, style, s, max_new) -> List[Image.Image]:
        """Generate a batch; on GPU out-of-memory split it in half, on any other model error
        fall back to one-by-one so a single bad item can't lose the whole batch."""
        if self.fast:
            try:
                with self.torch.inference_mode():
                    return self._fast_generate(texts, style, s, max_new)
            except self.torch.cuda.OutOfMemoryError as e:
                self.torch.cuda.empty_cache()
                self.last_error = repr(e)[:200]
                if len(texts) > 1:
                    h = len(texts) // 2
                    return self._batch(texts[:h], style, s, max_new) + self._batch(texts[h:], style, s, max_new)
                return [blank_line()]
            except Exception as e:  # e.g. a transformers version with another cache API: use the model's loop
                self.last_error = "fast generation off: " + repr(e)
                self.fast = False
        kw = {"max_new_tokens": max_new}
        if self._stop_kw:
            kw["stopping_after"] = self.STOPPING_AFTER
        try:
            with self.torch.inference_mode():
                outs = self.model.generate_batch(
                    style_texts=[style.text] * len(texts), gen_texts=texts,
                    style_imgs=self.torch.stack([s] * len(texts), dim=0),
                    lengths=[s.size(-1)] * len(texts), **kw)
            return [self._to_line(o) for o in outs]
        except TypeError as e:
            if self._stop_kw and "stopping_after" in str(e):  # older model code: use its default
                self._stop_kw = False
                return self._batch(texts, style, s, max_new)
            self.last_error = repr(e)
        except self.torch.cuda.OutOfMemoryError as e:
            self.torch.cuda.empty_cache()
            self.last_error = repr(e)
            if len(texts) == 1:
                return [blank_line()]
            h = len(texts) // 2
            return self._batch(texts[:h], style, s, max_new) + self._batch(texts[h:], style, s, max_new)
        except Exception as e:
            self.last_error = repr(e)
        if len(texts) > 1:  # one bad item shouldn't lose the whole batch
            return [self._batch([t], style, s, max_new)[0] for t in texts]
        try:
            with self.torch.inference_mode():
                out = self.model.generate(style_text=style.text, gen_text=texts[0], style_img=s, **kw)
            return [self._to_line(out)]
        except Exception as e:
            self.last_error = repr(e)
            return [blank_line()]


# --------------------------------------------------------------------------------------
# Font baseline (no AI)
# --------------------------------------------------------------------------------------
def find_font(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and os.path.exists(explicit):
        return explicit
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = sorted(glob.glob(os.path.join(here, "assets", "fonts", "*.ttf")))
    candidates += [
        "C:/Windows/Fonts/segoepr.ttf",   # Segoe Print (Windows)
        "C:/Windows/Fonts/segoesc.ttf",   # Segoe Script (Windows)
        "C:/Windows/Fonts/Inkfree.ttf",   # Ink Free (Windows)
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


class FontGenerator(LineGenerator):
    name = "font"

    def __init__(self, font_path: Optional[str] = None, jitter: float = 1.0):
        self.font_path = find_font(font_path)
        self.jitter = jitter
        self._fonts = {}

    def _font(self, size: int):
        if size not in self._fonts:
            self._fonts[size] = (
                ImageFont.truetype(self.font_path, size) if self.font_path else ImageFont.load_default()
            )
        return self._fonts[size]

    def generate(self, text: str, style: StyleRef, seed: Optional[int] = None) -> Image.Image:
        rng = random.Random(seed)
        j = self.jitter
        base_size = 38
        baseline = 46
        x = 6
        canvas = Image.new("L", (max(64, int(len(text) * base_size * 0.9) + 40), STYLE_HEIGHT), 255)
        for ch in text:
            size = max(10, int(base_size * (1 + rng.gauss(0, 0.04 * j))))
            font = self._font(size)
            if ch == " ":
                x += int(size * (0.33 + rng.uniform(-0.05, 0.08) * j))
                continue
            bbox = font.getbbox(ch)
            w = max(1, bbox[2] - bbox[0])
            glyph = Image.new("L", (w + 20, STYLE_HEIGHT + 20), 0)
            ascent = font.getmetrics()[0]
            ImageDraw.Draw(glyph).text((10 - bbox[0], 10 + baseline - ascent), ch, font=font, fill=255)
            glyph = glyph.rotate(rng.gauss(0, 3.0 * j), resample=Image.BICUBIC, center=(10 + w / 2, 10 + baseline))
            dy = int(round(rng.gauss(0, 0.8 * j)))
            if x + w + 20 >= canvas.width:
                break
            canvas.paste(0, (x - 10, -10 + dy), glyph)
            x += w + int(rng.gauss(1.0, 0.8 * j))
        return canvas.crop((0, 0, min(canvas.width, x + 8), STYLE_HEIGHT))


def get_generator(name: str, **kwargs) -> LineGenerator:
    name = name.lower()
    if name == "eruku":
        return ErukuGenerator(**kwargs)
    if name.startswith("emuru"):
        return EmuruGenerator(**kwargs)
    if name.startswith("font"):
        return FontGenerator(**kwargs)
    raise ValueError(f"Unknown backend '{name}'. Choose from {', '.join(BACKENDS)}.")
