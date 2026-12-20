# Legacy PDF report and slide rendering utilities.
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from fpdf.fonts import FontFace

from src.config import load
from src.log import get_logger

log = get_logger("pdf")
get_logger("fontTools.subset").setLevel(logging.WARNING)


def _text(document: FPDF, line_height: float, content: str) -> None:
    document.multi_cell(0, line_height, content, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


@dataclass(frozen=True)
class Section:
    heading: str
    paragraphs: Sequence[str] = ()
    bullets: Sequence[str] = ()
    table: Sequence[Sequence[str]] | None = None
    table_note: str = ""
    table_size: float = 6.5


@dataclass(frozen=True)
class Meta:
    title: str
    subtitle: str = ""
    footer: str = ""


def find_font(kind: str) -> Path:
    fonts = load("pipeline")["report"]["fonts"]
    for candidate in fonts[kind]:
        path = Path(candidate)
        if path.exists():
            return path
    raise FileNotFoundError(f"no usable TTF for {kind!r}; tried {fonts[kind]}")


class _Document(FPDF):
    def __init__(self, *, meta: Meta, orientation: str) -> None:
        super().__init__(orientation=orientation, format="A4")
        self.meta = meta
        self.set_margins(12, 12, 12)
        self.set_auto_page_break(auto=True, margin=10)

    def footer(self) -> None:
        self.set_y(-8)
        self.set_font("body", size=6.5)
        self.set_text_color(110, 110, 110)
        note = self.meta.footer or self.meta.subtitle
        self.cell(0, 4, f"{note}  |  page {self.page_no()}/{{nb}}", align="CENTER")
        self.set_text_color(0, 0, 0)


def _new_document(*, meta: Meta, orientation: str) -> _Document:
    document = _Document(meta=meta, orientation=orientation)
    document.add_font("body", "", str(find_font("regular")))
    document.add_font("body", "B", str(find_font("bold")))
    return document


def _title_block(document: _Document, meta: Meta) -> None:
    document.set_font("body", "B", 13)
    _text(document, 6.4, meta.title)
    if meta.subtitle:
        document.set_font("body", "", 8)
        document.set_text_color(90, 90, 90)
        _text(document, 4.4, meta.subtitle)
        document.set_text_color(0, 0, 0)
    document.ln(1.6)


def _write_section(document: _Document, section: Section, *, first: bool, body_size: float) -> None:
    document.set_font("body", "B", body_size + 2.0)
    _text(document, body_size * 1.45, section.heading)
    document.ln(0.6)

    document.set_font("body", "", body_size)
    for paragraph in section.paragraphs:
        _text(document, body_size * 1.32, paragraph)
        document.ln(0.8)

    for bullet in section.bullets:
        _text(document, body_size * 1.32, f"- {bullet}")
    if section.bullets:
        document.ln(0.8)

    if section.table is not None:
        _write_table(document, section)


def _write_table(document: _Document, section: Section) -> None:
    rows = [[str(cell) for cell in row] for row in section.table]
    columns = len(rows[0])
    heading = FontFace(emphasis="BOLD", size_pt=section.table_size)
    with document.table(
        line_height=section.table_size * 1.35,
        headings_style=heading,
        padding=1.0,
        text_align="LEFT",
        col_widths=(2.2, *([1.0] * (columns - 1))),
    ) as table:
        for row in rows:
            table.row(list(row))
    document.ln(1.0)
    if section.table_note:
        document.set_font("body", "", 6.2)
        document.set_text_color(90, 90, 90)
        _text(document, 3.2, section.table_note)
        document.set_text_color(0, 0, 0)
        document.ln(0.8)


def render_report(
    sections: Sequence[Section],
    *,
    meta: Meta,
    out_path: Path,
    max_pages: int | None = None,
    body_size: float = 7.6,
) -> dict[str, Any]:
    document = _new_document(meta=meta, orientation="portrait")
    document.add_page()
    _title_block(document, meta)
    for index, section in enumerate(sections):
        _write_section(document, section, first=index == 0, body_size=body_size)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    document.output(str(out_path))
    pages = document.pages_count
    log.info("report written to %s (%s pages)", out_path, pages)
    if max_pages and pages > max_pages:
        log.warning("report is %s pages, the report budget is %s", pages, max_pages)
    return {"path": str(out_path), "pages": pages, "over_budget": bool(max_pages and pages > max_pages)}


def render_slides(
    slides: Sequence[Section],
    *,
    meta: Meta,
    out_path: Path,
    max_slides: int | None = None,
) -> dict[str, Any]:
    if max_slides and len(slides) > max_slides:
        raise ValueError(f"{len(slides)} slides exceed the budget of {max_slides}")

    document = _new_document(meta=meta, orientation="landscape")
    for slide in slides:
        document.add_page()
        document.set_font("body", "B", 17)
        _text(document, 8.6, slide.heading)
        document.ln(2.2)
        document.set_font("body", "", 11.5)
        for paragraph in slide.paragraphs:
            _text(document, 6.0, paragraph)
            document.ln(0.8)
        for bullet in slide.bullets:
            _text(document, 6.0, f"- {bullet}")
        if slide.table is not None:
            document.ln(1.4)
            _write_table(document, slide)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    document.output(str(out_path))
    pages = document.pages_count
    log.info("slides written to %s (%s slides)", out_path, pages)
    return {"path": str(out_path), "pages": pages, "over_budget": False}


def notes_sections(notes_file: Path) -> list[Section]:
    if not notes_file.exists():
        log.info("no notes file at %s, report prose stays generated only", notes_file)
        return []
    sections: list[Section] = []
    heading = ""
    paragraphs: list[str] = []
    for line in notes_file.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text.startswith("#"):
            if heading:
                sections.append(Section(heading=heading, paragraphs=tuple(paragraphs)))
            heading = text.lstrip("#").strip()
            paragraphs = []
        elif text:
            paragraphs.append(text.lstrip("- ").strip())
    if heading:
        sections.append(Section(heading=heading, paragraphs=tuple(paragraphs)))
    log.info("loaded %s authored sections from %s", len(sections), notes_file)
    return sections
