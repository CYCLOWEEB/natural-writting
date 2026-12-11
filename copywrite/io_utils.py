"""Reading input documents and writing output pages."""

import os
import re
from collections import defaultdict
from typing import List

from PIL import Image


def _docx_text(document) -> str:
    """Retain headings and decimal list markers that Word stores outside paragraph text."""
    from docx.oxml.ns import qn
    from docx.opc.constants import RELATIONSHIP_TYPE as RT

    try:
        numbering = document.part.part_related_by(RT.NUMBERING).element
    except KeyError:
        numbering = None
    counters = defaultdict(dict)
    lines = []
    for paragraph in document.paragraphs:
        text = paragraph.text
        style = paragraph.style
        name = style.name if style else ""
        if text and (name == "Title" or name.startswith("Heading ")):
            lines.append(f"# {text}")
            continue
        props = paragraph._p.pPr
        style_props = style.element.pPr if style is not None else None
        direct = props.numPr if props is not None else None
        inherited = style_props.numPr if style_props is not None else None
        num_id = next((p.numId.val for p in (direct, inherited) if p is not None and p.numId is not None), 0)
        level = next((p.ilvl.val for p in (direct, inherited) if p is not None and p.ilvl is not None), 0)
        if num_id and text and numbering is not None:
            num = numbering.find(f"w:num[@w:numId='{num_id}']", numbering.nsmap)
            if num is not None:
                abstract_id = num.abstractNumId.val
                level_def = numbering.find(f"w:abstractNum[@w:abstractNumId='{abstract_id}']/w:lvl[@w:ilvl='{level}']",
                                           numbering.nsmap)
                override = num.find(f"w:lvlOverride[@w:ilvl='{level}']", numbering.nsmap)
                start = override.find(qn("w:startOverride")) if override is not None else None
                if override is not None:
                    override_level = override.find(qn("w:lvl"))
                    if override_level is not None:
                        level_def = override_level
                if level_def is not None:
                    fmt = level_def.find(qn("w:numFmt"))
                    if fmt is not None and fmt.get(qn("w:val")) == "decimal":
                        if start is None:
                            start = level_def.find(qn("w:start"))
                        first = int(start.get(qn("w:val"))) if start is not None else 1
                        values = counters[num_id]
                        for deeper in [key for key in values if key > level]:
                            del values[deeper]
                        values[level] = values.get(level, first - 1) + 1
                        if not re.match(r"^\d+[.)]\s", text):
                            pattern = level_def.find(qn("w:lvlText"))
                            mark = ")" if pattern is not None and pattern.get(qn("w:val"), "").endswith(")") else "."
                            text = f"{values[level]}{mark} {text}"
        lines.append(text)
    return "\n".join(lines)


def read_text_file(path: str, *, preserve_structure: bool = False) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        import docx  # python-docx

        document = docx.Document(path)
        if preserve_structure:
            return _docx_text(document)
        return "\n".join(p.text for p in document.paragraphs)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def save_pages(pages: List[Image.Image], out_dir: str, dpi: int = 150, stem: str = "notes") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    pngs = []
    for i, p in enumerate(pages, 1):
        path = os.path.join(out_dir, f"{stem}_page{i:02d}.png")
        p.save(path, dpi=(dpi, dpi))
        pngs.append(path)
    pdf = os.path.join(out_dir, f"{stem}.pdf")
    rgb = [p.convert("RGB") for p in pages]
    rgb[0].save(pdf, save_all=True, append_images=rgb[1:], resolution=float(dpi))
    return {"pngs": pngs, "pdf": pdf}
