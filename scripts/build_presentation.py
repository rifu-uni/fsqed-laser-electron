"""Build the Part II Spanish presentation matching Proyecto_QED_Campo_Fuerte v2.pptx.

Produces ``docs/Desarrollo_Proyecto_QED_Optica.pptx`` (9 slides, numbered 9-17,
~6 min 30 s) covering implementation, organization, optical design, 3D Debye
synthesis, QED coupling, and numerical verification—matching the flat visual
system of ``docs/Proyecto_QED_Campo_Fuerte v2.pptx`` with zero code/file
names, zero LightPipes mentions, and clean handoff to Part III (Slides 18-24).
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = REPO_ROOT / "images"
OUTPUT_PPTX = REPO_ROOT / "docs" / "Desarrollo_Proyecto_QED_Optica.pptx"
ORIGINAL_V1_PPTX = REPO_ROOT / "docs" / "Proyecto_QED_Campo_Fuerte.pptx"
ORIGINAL_V2_PPTX = REPO_ROOT / "docs" / "Proyecto_QED_Campo_Fuerte v2.pptx"

SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.500
MARGIN_X_IN = 0.55
CONTENT_W_IN = SLIDE_W_IN - 2 * MARGIN_X_IN
FIRST_SLIDE_NUM = 9

FONT_TITLE = "Cambria"
FONT_BODY = "Calibri"

NAVY = RGBColor(0x0E, 0x24, 0x42)
INK = RGBColor(0x14, 0x21, 0x3D)
ICE = RGBColor(0xEE, 0xF2, 0xF8)
SLATE_BAR = RGBColor(0xCB, 0xD5, 0xE1)
BORDER_SLATE = RGBColor(0xD4, 0xDC, 0xE8)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)
TEAL = RGBColor(0x0F, 0x8C, 0xAA)
STEEL = RGBColor(0x3B, 0x5B, 0xA5)
GOLD = RGBColor(0xA5, 0x8A, 0x4B)
MUTED = RGBColor(0x66, 0x75, 0x8F)
SUB_ICE = RGBColor(0xD6, 0xE0, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FOOTER_TEXT = "Olofsson y Gonoskov, Phys. Rev. A 106, 063512 (2022)"

REQUIRED_IMAGES = (
    "01_campo_focal_xz.png",
    "06_perfil_incidente_eq13.png",
    "paper_fig3_setup.png",
    "paper_fig4_fnumber.png",
    "paper_fig5_maps.png",
)

plt.rcParams["mathtext.fontset"] = "cm"

_SCRIPT_TOKEN_RE = re.compile(r"(_\{[^{}]+\}|\^\{[^{}]+\})")


@dataclass(frozen=True)
class TextRunSpec:
    """Single formatted run inside a paragraph (supports ``_{sub}`` / ``^{sup}``)."""

    text: str
    bold: bool = False
    italic: bool = False
    color: RGBColor | None = None
    size_pt: float | None = None
    font_name: str | None = None
    sub: bool = False
    sup: bool = False


def validate_inputs() -> None:
    """Fail fast if required assets are missing or output collides with sources."""
    resolved_out = OUTPUT_PPTX.resolve()
    if resolved_out in (ORIGINAL_V1_PPTX.resolve(), ORIGINAL_V2_PPTX.resolve()):
        raise ValueError("Refusing to overwrite reference presentation.")
    missing = [name for name in REQUIRED_IMAGES if not (IMAGES_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required figures in {IMAGES_DIR}: {missing}")


def fit_picture_box(
    image_path: Path, box_left_in: float, box_top_in: float, box_w_in: float, box_h_in: float
) -> tuple[float, float, float, float]:
    """Compute centered bounding rect inside box preserving image aspect ratio."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if box_w_in <= 0 or box_h_in <= 0:
        raise ValueError(f"Invalid picture box dimensions: {box_w_in}x{box_h_in}")

    with Image.open(image_path) as img:
        px_w, px_h = img.size
    if px_w <= 0 or px_h <= 0:
        raise ValueError(f"Invalid image dimensions for {image_path}: {px_w}x{px_h}")

    img_ratio = px_w / px_h
    box_ratio = box_w_in / box_h_in
    if img_ratio >= box_ratio:
        fit_w = box_w_in
        fit_h = box_w_in / img_ratio
    else:
        fit_h = box_h_in
        fit_w = box_h_in * img_ratio

    fit_left = box_left_in + (box_w_in - fit_w) / 2.0
    fit_top = box_top_in + (box_h_in - fit_h) / 2.0
    return fit_left, fit_top, fit_w, fit_h


def add_fitted_picture(
    slide, image_name: str, left_in: float, top_in: float, w_in: float, h_in: float
):
    """Insert an image cleanly scaled inside (left, top, w, h) with no distortion."""
    path = IMAGES_DIR / image_name
    f_left, f_top, f_w, f_h = fit_picture_box(path, left_in, top_in, w_in, h_in)
    return slide.shapes.add_picture(
        str(path), Inches(f_left), Inches(f_top), Inches(f_w), Inches(f_h)
    )


def add_latex_eq(
    slide,
    tex: str,
    left_in: float,
    top_in: float,
    max_w_in: float,
    max_h_in: float,
    *,
    color_hex: str = "#14213D",
    fontsize: float = 13.5,
    align: str = "center",
    dpi: int = 400,
):
    """Render a LaTeX math expression in Computer Modern as a crisp transparent PNG."""
    if not tex.strip():
        raise ValueError("LaTeX expression must not be empty.")
    if max_w_in <= 0 or max_h_in <= 0:
        raise ValueError(f"Invalid LaTeX box bounds: {max_w_in}x{max_h_in}")

    buf = io.BytesIO()
    fig = plt.figure(figsize=(10.0, 2.0), dpi=dpi)
    try:
        fig.patch.set_alpha(0.0)
        fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=fontsize, color=color_hex)
        fig.savefig(buf, format="png", dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0.02)
    finally:
        plt.close(fig)

    buf.seek(0)
    with Image.open(buf) as img:
        px_w, px_h = img.size
    if px_w <= 0 or px_h <= 0:
        raise ValueError(f"Invalid rendered LaTeX image size for: {tex}")

    nat_w = px_w / dpi
    nat_h = px_h / dpi
    scale = min(1.0, max_w_in / nat_w, max_h_in / nat_h)
    fit_w = nat_w * scale
    fit_h = nat_h * scale

    fit_left = left_in if align == "left" else left_in + (max_w_in - fit_w) / 2.0
    fit_top = top_in + (max_h_in - fit_h) / 2.0
    buf.seek(0)
    return slide.shapes.add_picture(buf, Inches(fit_left), Inches(fit_top), Inches(fit_w), Inches(fit_h))


def set_background(slide, color: RGBColor) -> None:
    """Set solid slide background fill color."""
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def disable_shadow(shape) -> None:
    """Remove theme shadow via effectRef idx=0 and empty spPr effectLst."""
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    for existing in spPr.findall(f"{{{a_ns}}}effectLst"):
        spPr.remove(existing)
    spPr.append(parse_xml(f'<a:effectLst {nsdecls("a")}/>'))
    style = shape._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}style")
    if style is not None:
        effect_ref = style.find(f"{{{a_ns}}}effectRef")
        if effect_ref is not None:
            effect_ref.set("idx", "0")


def set_shape_border(shape, color: RGBColor | None, width_pt: float = 1.0) -> None:
    """Apply solid border or remove line stroke cleanly."""
    if color is None:
        shape.line.fill.background()
        return
    shape.line.color.rgb = color
    shape.line.width = Pt(width_pt)


def add_rect(
    slide,
    left_in: float,
    top_in: float,
    w_in: float,
    h_in: float,
    fill_color: RGBColor,
    border_color: RGBColor | None = None,
    border_pt: float = 1.0,
    rounded: bool = False,
    corner_radius: float = 0.08,
):
    """Create a flat rectangle or rounded rectangle shape matching v2.pptx."""
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in)
    )
    if rounded and shape.adjustments:
        shape.adjustments[0] = corner_radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    set_shape_border(shape, border_color, border_pt)
    disable_shadow(shape)
    return shape


def _expand_script_tokens(spec: TextRunSpec) -> list[TextRunSpec]:
    """Split ``_{sub}`` and ``^{sup}`` markup into typographic TextRunSpec runs."""
    if spec.sub or spec.sup or ("_{" not in spec.text and "^{" not in spec.text):
        return [spec]

    parts = _SCRIPT_TOKEN_RE.split(spec.text)
    expanded: list[TextRunSpec] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("_{") and part.endswith("}"):
            expanded.append(
                TextRunSpec(
                    part[2:-1],
                    bold=spec.bold,
                    italic=spec.italic,
                    color=spec.color,
                    size_pt=spec.size_pt,
                    font_name=spec.font_name,
                    sub=True,
                )
            )
        elif part.startswith("^{") and part.endswith("}"):
            expanded.append(
                TextRunSpec(
                    part[2:-1],
                    bold=spec.bold,
                    italic=spec.italic,
                    color=spec.color,
                    size_pt=spec.size_pt,
                    font_name=spec.font_name,
                    sup=True,
                )
            )
        else:
            expanded.append(
                TextRunSpec(
                    part,
                    bold=spec.bold,
                    italic=spec.italic,
                    color=spec.color,
                    size_pt=spec.size_pt,
                    font_name=spec.font_name,
                )
            )
    return expanded


def populate_paragraph(
    paragraph,
    content: str | Sequence[TextRunSpec],
    *,
    font_name: str = FONT_BODY,
    size_pt: float = 13.0,
    color: RGBColor = INK,
    bold: bool = False,
    italic: bool = False,
) -> None:
    """Populate a paragraph from string or styled runs with OOXML sub/superscripts."""
    raw_specs = [TextRunSpec(content, italic=italic)] if isinstance(content, str) else list(content)
    runs: list[TextRunSpec] = []
    for spec in raw_specs:
        runs.extend(_expand_script_tokens(spec))

    for spec in runs:
        run = paragraph.add_run()
        run.text = spec.text
        run.font.name = spec.font_name or font_name
        run.font.size = Pt(spec.size_pt if spec.size_pt is not None else size_pt)
        run.font.color.rgb = spec.color if spec.color is not None else color
        run.font.bold = spec.bold if spec.bold else bold
        run.font.italic = spec.italic if spec.italic else italic
        if spec.sub:
            run._r.get_or_add_rPr().set("baseline", "-25000")
        elif spec.sup:
            run._r.get_or_add_rPr().set("baseline", "30000")


def add_textbox(
    slide,
    left_in: float,
    top_in: float,
    w_in: float,
    h_in: float,
    text: str | Sequence[TextRunSpec] = "",
    *,
    font_name: str = FONT_BODY,
    size_pt: float = 13.0,
    color: RGBColor = INK,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin_lr_in: float = 0.06,
    margin_tb_in: float = 0.04,
):
    """Add a single-paragraph formatted textbox with generous wrapping margins."""
    box = slide.shapes.add_textbox(
        Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in)
    )
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr_in)
    tf.margin_right = Inches(margin_lr_in)
    tf.margin_top = Inches(margin_tb_in)
    tf.margin_bottom = Inches(margin_tb_in)
    p = tf.paragraphs[0]
    p.alignment = align
    populate_paragraph(p, text, font_name=font_name, size_pt=size_pt, color=color, bold=bold, italic=italic)
    return box


def add_header(slide, title: str, subtitle: str | None = None) -> None:
    """Add clean title matching v2.pptx (Cambria Bold, no orange rule bar)."""
    set_background(slide, WHITE)
    add_textbox(
        slide,
        MARGIN_X_IN,
        0.34,
        CONTENT_W_IN,
        0.58,
        title,
        font_name=FONT_TITLE,
        size_pt=30.0,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    if subtitle:
        add_textbox(
            slide,
            MARGIN_X_IN,
            0.96,
            CONTENT_W_IN,
            0.34,
            subtitle,
            font_name=FONT_BODY,
            size_pt=14.0,
            color=INK,
            margin_lr_in=0.0,
            margin_tb_in=0.0,
        )


def add_footer(slide, slide_num: int) -> None:
    """Add bottom-left paper citation and single right-aligned slide number."""
    add_textbox(
        slide,
        MARGIN_X_IN,
        7.08,
        9.00,
        0.26,
        FOOTER_TEXT,
        font_name=FONT_BODY,
        size_pt=10.0,
        color=MUTED,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_textbox(
        slide,
        SLIDE_W_IN - MARGIN_X_IN - 0.80,
        7.08,
        0.80,
        0.26,
        str(slide_num),
        font_name=FONT_BODY,
        size_pt=10.0,
        color=MUTED,
        align=PP_ALIGN.RIGHT,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )


def set_speaker_notes(slide, notes: str) -> None:
    """Attach plain Spanish speaker notes (clean Unicode, no raw markup)."""
    tf = slide.notes_slide.notes_text_frame
    tf.text = notes.strip()


def add_accent_card(
    slide,
    left_in: float,
    top_in: float,
    w_in: float,
    h_in: float,
    heading: str,
    body_lines: Sequence[str | Sequence[TextRunSpec]],
    *,
    bg_color: RGBColor = ICE,
    accent_color: RGBColor | None = STEEL,
    accent_side: str = "left",
    heading_color: RGBColor = NAVY,
    body_color: RGBColor = INK,
    heading_pt: float = 14.0,
    body_pt: float = 12.2,
    space_after_pt: float = 5.0,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    border_color: RGBColor | None = None,
):
    """Add a flat rounded card with optional left or top bar and readable text."""
    add_rect(
        slide,
        left_in,
        top_in,
        w_in,
        h_in,
        bg_color,
        border_color=border_color,
        border_pt=0.75,
        rounded=True,
        corner_radius=0.05,
    )
    pad_left = 0.22
    pad_top = 0.16
    if accent_color is not None and accent_side == "left":
        add_rect(slide, left_in + 0.02, top_in + 0.12, 0.07, h_in - 0.24, accent_color)
        pad_left = 0.24
    elif accent_color is not None and accent_side == "top":
        add_rect(slide, left_in + 0.12, top_in + 0.02, w_in - 0.24, 0.06, accent_color)
        pad_top = 0.18

    tb = slide.shapes.add_textbox(
        Inches(left_in + pad_left),
        Inches(top_in + pad_top),
        Inches(w_in - pad_left - 0.18),
        Inches(h_in - pad_top - 0.14),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(space_after_pt)
    populate_paragraph(p0, heading, font_name=FONT_BODY, size_pt=heading_pt, color=heading_color, bold=True)

    for idx, line in enumerate(body_lines):
        p = tf.add_paragraph()
        if idx < len(body_lines) - 1:
            p.space_after = Pt(space_after_pt)
        populate_paragraph(p, line, font_name=FONT_BODY, size_pt=body_pt, color=body_color)
    return tb


def set_cell_borders(cell, border_hex: str = "64748B", width_emu: int = 9525) -> None:
    """Set thin clean XML borders around a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        existing = tcPr.find(f"{{{tcPr.nsmap['a']}}}{tag.split(':')[1]}") if hasattr(tcPr, "nsmap") else None
        if existing is not None:
            tcPr.remove(existing)
        ln = parse_xml(
            f'<{tag} {nsdecls("a")} w="{width_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill>'
            f'</{tag}>'
        )
        tcPr.append(ln)


def add_styled_table(
    slide,
    left_in: float,
    top_in: float,
    w_in: float,
    row_heights_in: Sequence[float],
    col_widths_in: Sequence[float],
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    header_pt: float = 13.0,
    body_pt: float = 12.2,
    alt_bg: RGBColor = RGBColor(0xC6, 0xD1, 0xDE),
    first_col_bold: bool = True,
    align_cols: Sequence[PP_ALIGN] | None = None,
):
    """Build a navy-header, zebra-striped table matching v2.pptx slide 14."""
    total_rows = 1 + len(rows)
    if len(row_heights_in) != total_rows:
        raise ValueError("row_heights_in length must equal 1 + len(rows)")
    if len(col_widths_in) != len(headers):
        raise ValueError("col_widths_in length must match headers")

    table_shape = slide.shapes.add_table(
        total_rows, len(headers), Inches(left_in), Inches(top_in), Inches(w_in), Inches(sum(row_heights_in))
    )
    table = table_shape.table
    for c_idx, cw in enumerate(col_widths_in):
        table.columns[c_idx].width = Inches(cw)
    for r_idx, rh in enumerate(row_heights_in):
        table.rows[r_idx].height = Inches(rh)

    all_rows = [list(headers)] + [list(r) for r in rows]
    for r_idx, row_vals in enumerate(all_rows):
        is_header = r_idx == 0
        bg = NAVY if is_header else (alt_bg if r_idx % 2 == 1 else WHITE)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.14)
            cell.margin_right = Inches(0.14)
            cell.margin_top = Inches(0.06)
            cell.margin_bottom = Inches(0.06)
            set_cell_borders(cell, "1B355B" if is_header else "64748B")

            p = cell.text_frame.paragraphs[0]
            p.alignment = align_cols[c_idx] if align_cols else PP_ALIGN.LEFT
            txt_color = WHITE if is_header else (NAVY if (first_col_bold and c_idx == 0) else INK)
            is_bold = is_header or (first_col_bold and c_idx == 0)
            pt = header_pt if is_header else body_pt
            populate_paragraph(p, val, font_name=FONT_BODY, size_pt=pt, color=txt_color, bold=is_bold)
    return table_shape


# ---------------------------------------------------------------------------
# Individual slides (Part II: slides 9-17 matching v2.pptx)
# ---------------------------------------------------------------------------


def build_slide_9_divider(prs: Presentation) -> None:
    """Slide 9 (matches v2 Slide 9): Pure deep-navy section divider."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, NAVY)

    add_textbox(
        slide,
        0.88,
        5.72,
        10.50,
        0.34,
        "Parte II · Implementación Computacional y Sistema Óptico",
        font_name=FONT_BODY,
        size_pt=15.0,
        color=AMBER,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_textbox(
        slide,
        0.88,
        6.10,
        11.20,
        0.64,
        "Desarrollo del Proyecto: Simulación End-to-End",
        font_name=FONT_TITLE,
        size_pt=32.0,
        color=WHITE,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_textbox(
        slide,
        SLIDE_W_IN - MARGIN_X_IN - 0.80,
        7.04,
        0.80,
        0.28,
        str(FIRST_SLIDE_NUM),
        font_name=FONT_BODY,
        size_pt=10.0,
        color=SUB_ICE,
        align=PP_ALIGN.RIGHT,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~20 s]
Ya vimos en la primera parte la física del artículo y el concepto bidipolar. Pasamos ahora a la Parte II: cómo diseñamos, organizamos e implementamos la simulación de extremo a extremo —del sistema óptico al acoplamiento QED— antes de ver los resultados en la Parte III.""",
    )


def build_slide_10_scope(prs: Presentation) -> None:
    """Slide 10 (matches v2 Slide 10): Scope, design, tools, and support groups."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "¿Qué implementamos? Planteamiento y alcance")

    rows = [
        (
            "Limitaciones",
            [
                TextRunSpec("Sin láser de petavatio ni acelerador de GeV disponibles en laboratorio, implementamos una simulación integral parametrizada para el régimen de 1 PW del artículo y para el láser Ti:Sapphire de la UNAL (13 kW)."),
            ],
        ),
        (
            "Arquitectura",
            [
                TextRunSpec("Simulación desacoplada en dos módulos independientes: (1) "),
                TextRunSpec("módulo óptico no paraxial", bold=True, color=NAVY),
                TextRunSpec(": conformación del haz, espejo parabólico y campo focal 3D; (2) "),
                TextRunSpec("módulo cuántico relativista", bold=True, color=NAVY),
                TextRunSpec(": trayectorias, emisión y cortes."),
            ],
        ),
        (
            "Enfoque óptico",
            [
                TextRunSpec("Evaluar un haz gaussiano realista con apodizador frente al perfil radial ideal bidipolar I^{p}(R), cuantificando pérdidas de transmisión y eficiencia focal κ_{eff}(f) en polarización lineal y circular."),
            ],
        ),
        (
            "Herramientas",
            [
                TextRunSpec("Cálculo vectorial en Python y NumPy para la reflexión parabólica y la integral de Debye en 3D; compilación JIT en Numba para acelerar las simulaciones Monte Carlo de partículas."),
            ],
        ),
        (
            "Grupos de apoyo",
            [
                TextRunSpec("Caracterización de parámetros del láser Ti:Sapphire (13 kW, 170 fs, 390–1040 nm) en diálogo con GOIC (Prof. Herbert Vinck) y GOA (Prof. Yobani Mejía) — UNAL."),
            ],
        ),
    ]

    y = 1.38
    row_h = 0.94
    gap_y = 0.16
    label_w = 2.50
    bar_x = MARGIN_X_IN + label_w - 0.10
    bar_w = CONTENT_W_IN - label_w + 0.10

    for label, runs in rows:
        bar = add_rect(
            slide, bar_x, y, bar_w, row_h, SLATE_BAR, border_color=None, rounded=True, corner_radius=0.14
        )
        tf_b = bar.text_frame
        tf_b.word_wrap = True
        tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf_b.margin_left = Inches(0.32)
        tf_b.margin_right = Inches(0.24)
        p_bar = tf_b.paragraphs[0]
        p_bar.alignment = PP_ALIGN.LEFT
        populate_paragraph(p_bar, runs, font_name=FONT_BODY, size_pt=13.5, color=INK)

        pill = add_rect(
            slide, MARGIN_X_IN, y, label_w, row_h, NAVY, border_color=None, rounded=True, corner_radius=0.16
        )
        tf_p = pill.text_frame
        tf_p.word_wrap = True
        tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
        p_pill = tf_p.paragraphs[0]
        p_pill.alignment = PP_ALIGN.CENTER
        populate_paragraph(p_pill, label, font_name=FONT_BODY, size_pt=14.5, color=WHITE, bold=True)

        y += row_h + gap_y

    add_footer(slide, 10)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~45 s]
Al no contar con un láser de petavatio ni electrones de GeV en laboratorio, construimos una simulación modular en dos capas independientes: un módulo de óptica vectorial no paraxial que cubre las Secciones III y IV del artículo (y el perfil ideal de la Ec. (13)), y un módulo cuántico relativista para la Sección V.
Trabajamos en Python vectorial con NumPy para la síntesis focal 3D y Numba para acelerar las trayectorias Monte Carlo, apoyándonos en los parámetros reales del láser Ti:Sapphire junto a los grupos GOIC y GOA de la UNAL.""",
    )


def build_slide_11_pipeline(prs: Presentation) -> None:
    """Slide 11: Reference physical setup (Fig. 3) + compact 6-stage simulation flow."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Esquema físico de referencia y flujo de simulación")

    hero_top = 1.04
    hero_h = 3.45
    add_rect(
        slide,
        MARGIN_X_IN,
        hero_top,
        CONTENT_W_IN,
        hero_h,
        WHITE,
        border_color=BORDER_SLATE,
        border_pt=0.85,
        rounded=True,
        corner_radius=0.04,
    )
    add_fitted_picture(
        slide,
        "paper_fig3_setup.png",
        MARGIN_X_IN + 0.08,
        hero_top + 0.06,
        CONTENT_W_IN - 0.16,
        hero_h - 0.12,
    )

    add_textbox(
        slide,
        MARGIN_X_IN,
        4.53,
        CONTENT_W_IN,
        0.30,
        "Esquema experimental de referencia (Olofsson & Gonoskov, 2022): pulso láser, espejo parabólico (f = 0.25), foco bidipolar y haz de electrones.",
        font_name=FONT_BODY,
        size_pt=11.5,
        color=MUTED,
        align=PP_ALIGN.CENTER,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    stages = [
        ("1. Láser", "Haz gaussiano\ncolimado\n(1 PW y UNAL)", ICE, NAVY, INK),
        ("2. Apodizador", "Suavizado radial\ny transmisión T", ICE, NAVY, INK),
        ("3. Espejo", "Paraboloide exacto\ncon f-number\nvariable", ICE, NAVY, INK),
        ("4. Debye 3D", "Síntesis vectorial\nde E_{c} y B_{c}\n(LP y CP)", ICE, NAVY, INK),
        ("5. Paquete focal", "Campo 3D en SI,\nfase alineada y\nflujo verificado", AMBER, NAVY, NAVY),
        ("6. Electrón + QED", "Integrador Vay,\nemisión LCFA y\ncortes de señal", TEAL, WHITE, WHITE),
    ]

    n_boxes = len(stages)
    arrow_w = 0.20
    gap = 0.05
    box_w = (CONTENT_W_IN - (n_boxes - 1) * (arrow_w + 2 * gap)) / n_boxes
    box_top = 4.92
    box_h = 1.62

    x = MARGIN_X_IN
    colision_x_start = 0.0
    colision_x_end = 0.0
    for idx, (title, body, bg, title_c, body_c) in enumerate(stages):
        if idx == 4:
            colision_x_start = x
        if idx == 5:
            colision_x_end = x + box_w
        card = add_rect(
            slide, x, box_top, box_w, box_h, bg, border_color=None, rounded=True, corner_radius=0.09
        )
        tf = card.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.08)
        tf.margin_right = Inches(0.08)

        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.space_after = Pt(5.0)
        populate_paragraph(p0, title, font_name=FONT_BODY, size_pt=12.6, color=title_c, bold=True)

        lines = body.split("\n")
        for li, ln in enumerate(lines):
            p = tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            p.space_after = Pt(2.0 if li < len(lines) - 1 else 0.0)
            populate_paragraph(p, ln, font_name=FONT_BODY, size_pt=11.4, color=body_c)

        if idx < n_boxes - 1:
            arr_x = x + box_w + gap
            arr_y = box_top + box_h / 2.0 - 0.13
            arr = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(arr_x), Inches(arr_y), Inches(arrow_w), Inches(0.26)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            set_shape_border(arr, None)
            disable_shadow(arr)

        x += box_w + arrow_w + 2 * gap

    add_textbox(
        slide,
        colision_x_start,
        6.58,
        colision_x_end - colision_x_start,
        0.30,
        "Colisión simulada",
        font_name=FONT_BODY,
        size_pt=13.0,
        color=STEEL,
        bold=True,
        align=PP_ALIGN.CENTER,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    add_footer(slide, 11)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~55 s]
La figura superior reproduce el montaje de la Fig. 3 del artículo (vista 3D a la izquierda y corte superior a la derecha). De arriba hacia abajo: el pulso láser con su distribución radial de intensidad entra sobre un espejo plano a 45 grados con un orificio central, se refleja hacia el espejo parabólico de f-number = 0.25 y converge hacia el foco formando la onda bidipolar (vectores E y B mostrados tanto en polarización lineal como en el recuadro de polarización circular). Por el orificio central viaja el haz de electrones hacia la región focal, generando fotones duros de alta energía que llegan al detector.
Abajo conectamos cada componente físico con las seis etapas de nuestra simulación: (1) parametrización del haz colimado, (2) apodizador radial con registro de transmisión, (3) reflexión parabólica exacta, (4) síntesis 3D de Debye para E_c y B_c, (5) el bloque ámbar del paquete focal validado en unidades SI y (6) el bloque turquesa de colisión simulada con el integrador de Vay, emisión LCFA y cortes de detección.""",
    )


def build_slide_12_objectives_conventions(prs: Presentation) -> None:
    """Slide 12 (matches v2 Slide 13): Objectives, scaling equation & physical conventions."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Objetivos técnicos, ecuación base y convenciones físicas")

    banner = add_rect(slide, MARGIN_X_IN, 1.12, CONTENT_W_IN, 1.12, NAVY, rounded=True, corner_radius=0.14)
    tf_b = banner.text_frame
    tf_b.word_wrap = True
    tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_b.margin_left = Inches(0.28)
    tf_b.margin_right = Inches(0.28)
    p0 = tf_b.paragraphs[0]
    p0.alignment = PP_ALIGN.LEFT
    p0.space_after = Pt(4.0)
    populate_paragraph(p0, "OBJETIVO DE IMPLEMENTACIÓN", font_name=FONT_BODY, size_pt=11.5, color=GOLD, bold=True)
    p1 = tf_b.add_paragraph()
    p1.alignment = PP_ALIGN.LEFT
    populate_paragraph(
        p1,
        "Construir una simulación vectorial fiel del enfoque bidipolar y acoplarla al transporte relativista y emisión LCFA bajo convenciones físicas unificadas.",
        font_name=FONT_BODY,
        size_pt=14.2,
        color=WHITE,
    )

    left_w = 5.65
    right_x = MARGIN_X_IN + left_w + 0.28
    right_w = CONTENT_W_IN - left_w - 0.28

    add_textbox(
        slide,
        MARGIN_X_IN,
        2.40,
        left_w,
        0.34,
        "Metas técnicas del diseño",
        font_name=FONT_TITLE,
        size_pt=17.0,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    objectives = [
        ("1", STEEL, "Parametrizar los láseres de referencia (1 PW, 5 ciclos = 13.34 fs) y de la UNAL (13 kW, 170 fs, 390–1040 nm)."),
        ("2", STEEL, "Conformar el haz apodizado y cuantificar su cercanía al perfil ideal bidipolar mediante métricas ponderadas por área."),
        ("3", GOLD, "Calcular el campo focal vectorial (LP y CP) incorporando pérdidas de transmisión en κ_{eff}."),
        ("4", STEEL, "Acoplar la malla electromagnética 3D al integrador de Vay y a tasas cuánticas LCFA con cortes de señal."),
        ("5", GOLD, "Garantizar conservación de energía, autoconsistencia analítica y reproducibilidad integral."),
    ]

    cy = 2.86
    for num, badge_c, txt in objectives:
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(MARGIN_X_IN), Inches(cy + 0.14), Inches(0.40), Inches(0.40))
        badge.fill.solid()
        badge.fill.fore_color.rgb = badge_c
        set_shape_border(badge, None)
        disable_shadow(badge)
        tf_n = badge.text_frame
        tf_n.vertical_anchor = MSO_ANCHOR.MIDDLE
        p_n = tf_n.paragraphs[0]
        p_n.alignment = PP_ALIGN.CENTER
        populate_paragraph(p_n, num, font_name=FONT_BODY, size_pt=12.5, color=WHITE, bold=True)

        add_textbox(
            slide,
            MARGIN_X_IN + 0.52,
            cy,
            left_w - 0.52,
            0.72,
            txt,
            font_name=FONT_BODY,
            size_pt=12.0,
            color=INK,
            valign=MSO_ANCHOR.MIDDLE,
            margin_lr_in=0.0,
            margin_tb_in=0.0,
        )
        cy += 0.78

    add_textbox(
        slide,
        right_x,
        2.40,
        right_w,
        0.34,
        "Contrato físico entre módulos",
        font_name=FONT_TITLE,
        size_pt=17.0,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    add_rect(
        slide,
        right_x,
        2.84,
        right_w,
        3.96,
        ICE,
        border_color=BORDER_SLATE,
        border_pt=0.75,
        rounded=True,
        corner_radius=0.05,
    )
    add_rect(slide, right_x + 0.02, 2.84 + 0.12, 0.07, 3.96 - 0.24, TEAL)
    card_lx = right_x + 0.24
    card_lw = right_w - 0.38

    add_textbox(
        slide,
        card_lx,
        2.96,
        card_lw,
        0.34,
        "Ecuación base y convenciones físicas",
        font_name=FONT_BODY,
        size_pt=14.5,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_textbox(
        slide,
        card_lx,
        3.32,
        card_lw,
        0.26,
        "• Escalamiento cuántico implementado:",
        font_name=FONT_BODY,
        size_pt=12.0,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_latex_eq(
        slide,
        r"$\chi_{\max} = \kappa \left(\frac{\varepsilon}{1\,\mathrm{GeV}}\right)\left(\frac{P}{1\,\mathrm{PW}}\right)^{1/2}\left(\frac{\lambda}{1\,\mu\mathrm{m}}\right)^{-1}$",
        card_lx,
        3.56,
        card_lw,
        0.54,
        color_hex="#14213D",
        fontsize=12.5,
        align="center",
    )
    add_textbox(
        slide,
        card_lx,
        4.14,
        card_lw,
        0.48,
        [
            TextRunSpec("• Choque frontal (SI): ", bold=True, color=NAVY),
            TextRunSpec("láser −ŷ, electrón +ŷ (E ∥ +ẑ, B ∥ −x̂ ⇒ fuerza E + v × B constructiva)."),
        ],
        font_name=FONT_BODY,
        size_pt=11.8,
        color=INK,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_textbox(
        slide,
        card_lx,
        4.68,
        card_lw,
        0.26,
        "• Fasor e^{+iωt} y envolvente gaussiana FWHM:",
        font_name=FONT_BODY,
        size_pt=11.8,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_latex_eq(
        slide,
        r"$\mathbf{B}_c = +\frac{i}{\omega}\,\nabla \times \mathbf{E}_c, \qquad \sigma_t = \frac{\tau_{\mathrm{FWHM}}}{\sqrt{4\ln 2}}$",
        card_lx,
        4.94,
        card_lw,
        0.52,
        color_hex="#14213D",
        fontsize=12.5,
        align="center",
    )
    add_textbox(
        slide,
        card_lx,
        5.52,
        card_lw,
        0.26,
        "• Geometría parabólica (f = 0.25 ⇒ θ_{max} = 90°):",
        font_name=FONT_BODY,
        size_pt=11.8,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_latex_eq(
        slide,
        r"$f = \frac{L}{2R_{\max}}, \qquad \theta_{\max} = 2\arctan\!\left(\frac{1}{4f}\right)$",
        card_lx,
        5.80,
        card_lw,
        0.52,
        color_hex="#14213D",
        fontsize=12.5,
        align="center",
    )

    add_footer(slide, 12)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~45 s]
La columna izquierda resume las cinco metas técnicas del proyecto, y la derecha consolida la ecuación de escalamiento cuántico de la Ec. (1) junto con las cuatro convenciones físicas del contrato: unidades SI estrictas, geometría de choque frontal donde E + v×B suma constructivamente, convención fasorial e^(+iωt) (conjugada respecto a Olofsson & Gonoskov) con ancho FWHM definido sobre la intensidad, y la relación parabólica donde f = 0.25 equivale a 90 grados.""",
    )


def build_slide_13_phases(prs: Presentation) -> None:
    """Slide 13 (matches v2 Slide 14): Development phases & deliverables."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Fases del desarrollo y entregables")

    add_styled_table(
        slide,
        MARGIN_X_IN,
        1.24,
        CONTENT_W_IN,
        [0.48, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
        [2.85, 5.75, 3.63],
        ["Fase", "Implementación física y numérica", "Entregable verificable"],
        [
            [
                "1. Parametrización",
                "Calibración de longitud de onda, potencia pico y duración FWHM para los escenarios de 1 PW y UNAL.",
                "Condiciones iniciales en unidades SI",
            ],
            [
                "2. Conformación del haz",
                "Modelado gaussiano apodizado y comparación ponderada por área (R dR) frente al perfil ideal bidipolar.",
                "Métricas de degradación y transmisión T",
            ],
            [
                "3. Síntesis focal 3D",
                "Mapeo parabólico exacto, reflexión vectorial e integral de Debye para polarización lineal y circular.",
                "Paquete de campos 3D (E_{c}, B_{c}) alineado",
            ],
            [
                "4. Barrido de enfoque",
                "Evaluación geométrica de κ_{eff}(f) entre f = 0.02 y f = 2.0 descontando las pérdidas del tren óptico.",
                "Curvas de eficiencia κ_{eff}(f) comparadas",
            ],
            [
                "5. Dinámica QED",
                "Propagación relativista de electrones, emisión estocástica LCFA y aplicación de cortes cinemáticos de señal.",
                "Cortes cinemáticos, σ, η y disparos 3σ",
            ],
            [
                "6. Validación integral",
                "Pruebas de autoconsistencia analítica, conservación de potencia en plano focal y verificación automatizada.",
                "Suite aprobada y flujo reproducible",
            ],
        ],
        header_pt=13.0,
        body_pt=12.0,
    )

    add_footer(slide, 13)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~40 s]
Organizamos el desarrollo en seis fases incrementales: parametrización inicial, conformación frente al perfil de la Ec. (13), síntesis focal 3D, barrido de enfoque en f-number equivalente a la Fig. 4, dinámica QED de la Sección V y validación integral del sistema.""",
    )


def build_slide_14_optical_system(prs: Presentation) -> None:
    """Slide 14 (matches v2 Slide 15 + radial profile plot): Beam shaping & parabolic mirror."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Sistema óptico: conformación del haz y espejo parabólico")

    add_rect(slide, MARGIN_X_IN, 1.08, CONTENT_W_IN, 0.88, SLATE_BAR, rounded=True, corner_radius=0.14)
    add_textbox(
        slide,
        MARGIN_X_IN + 0.24,
        1.14,
        7.55,
        0.76,
        [
            TextRunSpec("Objetivo óptico: ", bold=True, color=NAVY),
            TextRunSpec("aproximar el perfil radial ideal bidipolar (truncado en R < R_{max}) partiendo de un haz gaussiano colimado apodizado:"),
        ],
        font_name=FONT_BODY,
        size_pt=12.8,
        color=INK,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_latex_eq(
        slide,
        r"$I^p(R) \propto \left[\left(\frac{R}{2L}\right)^2 + 1\right]^{-4}$",
        MARGIN_X_IN + 7.95,
        1.13,
        4.10,
        0.78,
        color_hex="#0E2442",
        fontsize=14.0,
        align="center",
    )

    left_w = 5.65
    right_x = MARGIN_X_IN + left_w + 0.24
    right_w = CONTENT_W_IN - left_w - 0.24

    # Card 1: Incident amplitude + transmission
    add_rect(slide, MARGIN_X_IN, 2.08, left_w, 1.54, ICE, border_color=BORDER_SLATE, border_pt=0.75, rounded=True, corner_radius=0.05)
    add_rect(slide, MARGIN_X_IN + 0.02, 2.08 + 0.12, 0.07, 1.54 - 0.24, STEEL)
    c1_x = MARGIN_X_IN + 0.22
    c1_w = left_w - 0.36
    add_textbox(slide, c1_x, 2.16, c1_w, 0.28, "1. Amplitud incidente y transmisión", font_name=FONT_BODY, size_pt=13.0, color=NAVY, bold=True, margin_lr_in=0.0, margin_tb_in=0.0)
    add_latex_eq(slide, r"$E_{\mathrm{inc}}(r) = \exp\!\left[-(r/0.7)^2\right]\exp(-r^{16}), \quad r = \frac{R}{R_{\max}}$", c1_x, 2.46, c1_w, 0.48, color_hex="#14213D", fontsize=11.8, align="center")
    add_textbox(slide, c1_x, 2.98, c1_w, 0.56, "Apertura 98.31%, apodizador 98.20% ⇒ T_{total} = 96.54% (óptimo en f = 0.25).", font_name=FONT_BODY, size_pt=11.4, color=INK, valign=MSO_ANCHOR.MIDDLE, margin_lr_in=0.0, margin_tb_in=0.0)

    # Card 2: Area-weighted metrics
    add_rect(slide, MARGIN_X_IN, 3.74, left_w, 1.62, ICE, border_color=BORDER_SLATE, border_pt=0.75, rounded=True, corner_radius=0.05)
    add_rect(slide, MARGIN_X_IN + 0.02, 3.74 + 0.12, 0.07, 1.62 - 0.24, AMBER)
    add_textbox(slide, c1_x, 3.82, c1_w, 0.28, "2. Métricas ponderadas por área (2π R dR)", font_name=FONT_BODY, size_pt=13.0, color=NAVY, bold=True, margin_lr_in=0.0, margin_tb_in=0.0)
    add_latex_eq(slide, r"$\langle g \rangle = 2\int_0^1 g(r)\,r\,dr, \qquad \int_0^1 I(r)\,r\,dr = 1$", c1_x, 4.12, c1_w, 0.48, color_hex="#14213D", fontsize=12.0, align="center")
    add_textbox(slide, c1_x, 4.64, c1_w, 0.64, "Pico I^{p}(0)=1: RMSE = 0.0586 (r = 0.99978). Potencia unitaria: pico 8.46 vs. 6.86 (72% del error en r < 0.5, RMSE = 0.5451).", font_name=FONT_BODY, size_pt=11.3, color=INK, valign=MSO_ANCHOR.MIDDLE, margin_lr_in=0.0, margin_tb_in=0.0)

    # Card 3: Parabolic mirror reflection & Jacobian
    add_rect(slide, MARGIN_X_IN, 5.48, left_w, 1.40, NAVY, border_color=None, rounded=True, corner_radius=0.05)
    add_rect(slide, MARGIN_X_IN + 0.02, 5.48 + 0.12, 0.07, 1.40 - 0.24, TEAL)
    add_textbox(slide, c1_x, 5.56, c1_w, 0.26, "3. Mapeo y reflexión parabólica exacta (válido f < 0.25)", font_name=FONT_BODY, size_pt=12.6, color=AMBER, bold=True, margin_lr_in=0.0, margin_tb_in=0.0)
    add_latex_eq(slide, r"$r(\theta) = \frac{\tan(\theta/2)}{\tan(\theta_{\max}/2)}, \qquad \mathbf{N} \propto \hat{\mathbf{y}} - \mathbf{n}$", c1_x, 5.84, c1_w, 0.46, color_hex="#FFFFFF", fontsize=11.8, align="center")
    add_latex_eq(slide, r"$\mathbf{E}^p = \mathbf{E} - 2(\mathbf{E}\cdot\mathbf{N})\mathbf{N}, \qquad J(\theta) = \frac{2}{1+\cos\theta}$", c1_x, 6.32, c1_w, 0.48, color_hex="#FFFFFF", fontsize=11.8, align="center")

    add_rect(slide, right_x, 2.06, right_w, 4.82, WHITE, border_color=BORDER_SLATE, border_pt=0.85, rounded=True, corner_radius=0.04)
    add_fitted_picture(slide, "06_perfil_incidente_eq13.png", right_x + 0.08, 2.12, right_w - 0.16, 4.18)
    add_textbox(
        slide,
        right_x + 0.14,
        6.34,
        right_w - 0.28,
        0.48,
        "Curvas normalizadas al pico central (f = 0.25). El recuadro reporta ambas escalas de RMSE y la transmisión neta.",
        font_name=FONT_BODY,
        size_pt=11.4,
        color=MUTED,
        align=PP_ALIGN.CENTER,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    add_footer(slide, 14)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~55 s]
En la Sección IV (Ec. (13)) del artículo se demuestra que el campo bidipolar requiere un perfil incidente proporcional a [(R/2L)^2 + 1]^(-4). Para aproximarlo con un frente realista, usamos un haz gaussiano colimado con razón w_0/R_max = 0.7 y un apodizador super-gaussiano de orden m = 8, óptimo para f = 0.25. La transmisión de apertura es 98.31% y la del apodizador 98.20%, dejando 96.54% de transmisión neta.
Ponderando por el elemento de área circular 2π R dR, en escala pico I^p(0)=1 el RMSE vale 0.0586 con correlación 0.99978; al normalizar ambos perfiles a potencia total unitaria, el haz gaussiano más estrecho concentra pico 8.46 frente a 6.86 del perfil de la Ec. (13) (72% del error cuadrático en r < 0.5, RMSE = 0.5451).
Finalmente proyectamos el frente sobre el paraboloide mediante r(θ) = tan(θ/2)/tan(θ_max/2), reflexión especular exacta E^p = E - 2(E·N)N y el Jacobiano 2/(1 + cos θ), válido incluso para f < 0.25.""",
    )


def build_slide_15_debye_synthesis(prs: Presentation) -> None:
    """Slide 15: 3D Debye focal synthesis, LP/CP polarization, and expected Fig. 4 reference."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Síntesis focal 3D: Debye, polarización y referencia")

    top_y = 1.06
    top_h = 3.84
    left_box_w = 7.65
    right_box_x = MARGIN_X_IN + left_box_w + 0.20
    right_box_w = CONTENT_W_IN - left_box_w - 0.20

    add_rect(
        slide,
        MARGIN_X_IN,
        top_y,
        left_box_w,
        top_h,
        WHITE,
        border_color=BORDER_SLATE,
        border_pt=0.85,
        rounded=True,
        corner_radius=0.04,
    )
    add_fitted_picture(
        slide,
        "01_campo_focal_xz.png",
        MARGIN_X_IN + 0.10,
        top_y + 0.08,
        left_box_w - 0.20,
        3.20,
    )
    add_textbox(
        slide,
        MARGIN_X_IN + 0.14,
        top_y + 3.34,
        left_box_w - 0.28,
        0.42,
        "Campo focal 3D implementado (mapas |E|^{2} sin pérdidas en y = 0, f = 0.25)",
        font_name=FONT_BODY,
        size_pt=11.4,
        color=INK,
        bold=True,
        align=PP_ALIGN.CENTER,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    add_rect(
        slide,
        right_box_x,
        top_y,
        right_box_w,
        top_h,
        WHITE,
        border_color=BORDER_SLATE,
        border_pt=0.85,
        rounded=True,
        corner_radius=0.04,
    )
    add_fitted_picture(
        slide,
        "paper_fig4_fnumber.png",
        right_box_x + 0.10,
        top_y + 0.08,
        right_box_w - 0.20,
        3.14,
    )
    add_textbox(
        slide,
        right_box_x + 0.12,
        top_y + 3.28,
        right_box_w - 0.24,
        0.48,
        "Comportamiento esperado (Olofsson & Gonoskov, 2022): κ_{max} vs. f-number",
        font_name=FONT_BODY,
        size_pt=11.4,
        color=INK,
        bold=True,
        align=PP_ALIGN.CENTER,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    gap = 0.22
    cw = (CONTENT_W_IN - 2 * gap) / 3.0
    cy = 5.02
    ch = 1.88

    specs_15 = [
        (
            "1. Integral vectorial de Debye 3D",
            r"$\mathbf{E}_c(\mathbf{r}) \propto \iint_{\Omega} \mathbf{E}_{\mathrm{ff}}(\mathbf{n})\,e^{-ik\mathbf{n}\cdot\mathbf{r}}\,d\Omega, \;\; \mathbf{B}_{\mathrm{ff}} = \frac{\mathbf{n}\times\mathbf{E}_{\mathrm{ff}}}{c}$",
            "Acumulación simultánea de E_{c} y B_{c}; fase global alineada en t = 0.",
            ICE,
            STEEL,
            NAVY,
            INK,
            "#14213D",
        ),
        (
            "2. Polarización LP y CP",
            r"$\mathbf{E}_{\mathrm{ff}}^{\mathrm{CP}} = \frac{1}{\sqrt{2}}\left(\mathbf{E}_{\mathrm{ff}}^{(z)} + i\,\mathbf{E}_{\mathrm{ff}}^{(x)}\right)$",
            "LP: a_{max} = 500.8 (χ_{max}/GeV = 5.944). CP rotatoria: a_{max} = 354.1 (4.203).",
            ICE,
            TEAL,
            NAVY,
            INK,
            "#14213D",
        ),
        (
            "3. Degradación en f = 0.25",
            r"$\sqrt{T_{\mathrm{total}}} = \sqrt{0.9654} = 0.9825 \;\; (-1.75\%)$",
            "Ideal a_{max} = 517.7 (κ = 4.915): −1.5% perfil − 1.75% T = −3.3% (a_{max} = 500.8).",
            NAVY,
            AMBER,
            AMBER,
            WHITE,
            "#FFFFFF",
        ),
    ]

    for idx, (heading, tex, caption_txt, bg, bar_c, h_col, b_col, eq_hex) in enumerate(specs_15):
        cx = MARGIN_X_IN + idx * (cw + gap)
        add_rect(
            slide,
            cx,
            cy,
            cw,
            ch,
            bg,
            border_color=BORDER_SLATE if bg == ICE else None,
            border_pt=0.75,
            rounded=True,
            corner_radius=0.05,
        )
        add_rect(slide, cx + 0.12, cy + 0.02, cw - 0.24, 0.06, bar_c)
        ix = cx + 0.18
        iw = cw - 0.36
        add_textbox(slide, ix, cy + 0.14, iw, 0.28, heading, font_name=FONT_BODY, size_pt=12.8, color=h_col, bold=True, margin_lr_in=0.0, margin_tb_in=0.0)
        add_latex_eq(slide, tex, ix, cy + 0.44, iw, 0.64, color_hex=eq_hex, fontsize=11.2, align="center")
        add_textbox(slide, ix, cy + 1.16, iw, 0.62, caption_txt, font_name=FONT_BODY, size_pt=11.2, color=b_col, valign=MSO_ANCHOR.MIDDLE, margin_lr_in=0.0, margin_tb_in=0.0)

    add_footer(slide, 15)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~50 s]
A la izquierda mostramos los mapas focales |E|^2 implementados en y = 0 para f = 0.25 sin pérdidas (ideal vs. gaussiano apodizado), y a la derecha la curva esperada de referencia de la Fig. 4 del artículo: conforme el f-number disminuye desde 2.0 hacia 0.02, el campo y χ_max crecen hasta saturar cerca del límite bidipolar óptimo.
Abajo resumimos la formulación implementada: la integral vectorial de Debye en 3D con acumulación simultánea de B_ff = (1/c)(n × E_ff) y alineación de fase global en t = 0; el soporte para polarización lineal (a_max = 500.8, χ_max/GeV = 5.944) y circular mediante E^(z) + i E^(x) (a_max = 354.1, relación 1/√2); y el desglose exacto de la caída de -3.3% en f = 0.25 frente al ideal (a_max = 517.7, κ = 4.915): -1.5% por desacople de perfil radial más -1.75% por transmisión óptica (√0.9654). En la Parte III contrastaremos nuestra curva κ_eff(f) contra esta Fig. 4.""",
    )


def build_slide_16_qed_coupling(prs: Presentation) -> None:
    """Slide 16: Implemented QED LaTeX equations + expected Fig. 5 paper behavior."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Acoplamiento QED: ecuaciones y comportamiento esperado")

    left_w = 6.25
    right_x = MARGIN_X_IN + left_w + 0.22
    right_w = CONTENT_W_IN - left_w - 0.22

    # Card 1: Relativistic dynamics & chi
    add_rect(slide, MARGIN_X_IN, 1.08, left_w, 2.84, ICE, border_color=BORDER_SLATE, border_pt=0.75, rounded=True, corner_radius=0.05)
    add_rect(slide, MARGIN_X_IN + 0.12, 1.10, left_w - 0.24, 0.06, STEEL)
    c_x = MARGIN_X_IN + 0.22
    c_w = left_w - 0.44
    add_textbox(slide, c_x, 1.22, c_w, 0.30, "Dinámica relativista y parámetro cuántico", font_name=FONT_BODY, size_pt=14.0, color=NAVY, bold=True, margin_lr_in=0.0, margin_tb_in=0.0)
    add_textbox(slide, c_x, 1.54, c_w, 0.26, "1. Linealidad de Maxwell y muestreo en disco p(b) ∝ b, δt ~ N(0, σ_{δt}):", font_name=FONT_BODY, size_pt=11.6, color=INK, margin_lr_in=0.0, margin_tb_in=0.0)
    add_latex_eq(slide, r"$\mathbf{E}_c(P) = \mathbf{E}_c(P_0)\sqrt{\frac{P}{P_0}}, \qquad \mathbf{B}_c(P) = \mathbf{B}_c(P_0)\sqrt{\frac{P}{P_0}}$", c_x, 1.80, c_w, 0.52, color_hex="#14213D", fontsize=12.0, align="center")
    add_textbox(slide, c_x, 2.36, c_w, 0.34, "2. Integrador de Vay: deriva E×B exacta sin fuerza espuria si E + v×B ≈ 0.", font_name=FONT_BODY, size_pt=11.6, color=INK, margin_lr_in=0.0, margin_tb_in=0.0)
    add_textbox(slide, c_x, 2.74, c_w, 0.24, "3. Parámetro cuántico invariante:", font_name=FONT_BODY, size_pt=11.6, color=NAVY, bold=True, margin_lr_in=0.0, margin_tb_in=0.0)
    add_latex_eq(slide, r"$\chi = \frac{\gamma}{E_{\mathrm{cr}}}\sqrt{\left(\mathbf{E} + \mathbf{v}\times\mathbf{B}\right)^2 - \left(\frac{\mathbf{E}\cdot\mathbf{v}}{c}\right)^2}$", c_x, 3.00, c_w, 0.78, color_hex="#14213D", fontsize=12.5, align="center")

    # Card 2: LCFA rates, cuts & observables
    add_rect(slide, MARGIN_X_IN, 4.04, left_w, 2.86, ICE, border_color=BORDER_SLATE, border_pt=0.75, rounded=True, corner_radius=0.05)
    add_rect(slide, MARGIN_X_IN + 0.12, 4.06, left_w - 0.24, 0.06, TEAL)
    add_textbox(slide, c_x, 4.18, c_w, 0.30, "Emisión LCFA, cortes y observables", font_name=FONT_BODY, size_pt=14.0, color=NAVY, bold=True, margin_lr_in=0.0, margin_tb_in=0.0)
    add_textbox(slide, c_x, 4.50, c_w, 0.42, "1. Tasas LCFA sobre K_{1/3}, K_{2/3} (asíntota 5π/2); muestreo en cola t = −ln(1 − q) + pérdidas pequeñas.", font_name=FONT_BODY, size_pt=11.4, color=INK, margin_lr_in=0.0, margin_tb_in=0.0)
    add_textbox(slide, c_x, 4.94, c_w, 0.24, "2. Cortes cinemáticos de selección:", font_name=FONT_BODY, size_pt=11.4, color=NAVY, bold=True, margin_lr_in=0.0, margin_tb_in=0.0)
    add_latex_eq(slide, r"$\delta = \frac{\hbar\omega}{\varepsilon} > 0.5, \quad \alpha > \frac{0.6\,a_{\max}}{\gamma}\;\mathrm{(LP)}\;\;\text{ó}\;\;\frac{0.7\,a_{\max}^{\mathrm{CP}}}{\gamma}\;\mathrm{(CP)}$", c_x, 5.18, c_w, 0.56, color_hex="#14213D", fontsize=11.8, align="center")
    add_textbox(slide, c_x, 5.76, c_w, 0.24, "3. Sección eficaz y pureza de señal:", font_name=FONT_BODY, size_pt=11.4, color=NAVY, bold=True, margin_lr_in=0.0, margin_tb_in=0.0)
    add_latex_eq(slide, r"$\sigma = \frac{N_{\mathrm{signal}}}{n_e\,\tau_l\,c}, \qquad \eta = \frac{N_{\mathrm{signal}}}{N_{\mathrm{total}}}$", c_x, 6.02, c_w, 0.72, color_hex="#14213D", fontsize=12.8, align="center")

    # Right column: ONLY Fig. 5 expected maps, large and crisp
    add_rect(
        slide,
        right_x,
        1.08,
        right_w,
        5.82,
        WHITE,
        border_color=BORDER_SLATE,
        border_pt=0.85,
        rounded=True,
        corner_radius=0.04,
    )
    add_textbox(
        slide,
        right_x + 0.14,
        1.16,
        right_w - 0.28,
        0.34,
        "Comportamiento teórico esperado (Olofsson & Gonoskov, 2022)",
        font_name=FONT_BODY,
        size_pt=12.4,
        color=NAVY,
        bold=True,
        align=PP_ALIGN.CENTER,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_fitted_picture(
        slide,
        "paper_fig5_maps.png",
        right_x + 0.14,
        1.56,
        right_w - 0.28,
        4.68,
    )
    add_textbox(
        slide,
        right_x + 0.16,
        6.30,
        right_w - 0.32,
        0.50,
        "Mapas esperados de sección eficaz σ (cm^{2}) y pureza η (%) en el plano (ε, P) para polarización lineal (a) y circular (b).",
        font_name=FONT_BODY,
        size_pt=11.4,
        color=MUTED,
        align=PP_ALIGN.CENTER,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    add_footer(slide, 16)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~55 s]
En el bloque izquierdo resumimos las ecuaciones exactas implementadas para el acoplamiento QED de la Sección V: reescalado de Maxwell por √(P/P_0), integrador de Vay sin fuerza espuria sobre el disco transversal p(b) ∝ b, cálculo del parámetro invariante χ, tasas LCFA sobre K_{1/3} y K_{2/3} validadas frente a la asíntota 5π/2 con muestreo en cola t = -ln(1 - q), y los cortes cinemáticos en δ > 0.5 y α para calcular σ y pureza η.
A la derecha mostramos la Fig. 5 del artículo con el comportamiento teórico esperado que contrastaremos en la Parte III: mapas de sección eficaz σ y pureza η en el plano energía del electrón ε vs. potencia láser P tanto en polarización lineal (a) como circular (b).""",
    )


def build_slide_17_verification(prs: Presentation) -> None:
    """Slide 17 (matches v2 Slide 17): Verification summary & model limitations."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Verificación numérica y limitaciones del modelo")

    add_styled_table(
        slide,
        MARGIN_X_IN,
        1.22,
        CONTENT_W_IN,
        [0.46, 0.80, 0.80, 0.80, 0.80],
        [3.10, 5.25, 3.88],
        ["Criterio de verificación", "Prueba física / numérica aplicada", "Resultado verificado"],
        [
            [
                "Autoconsistencia del espejo",
                "Inyectar el perfil ideal bidipolar en el modelo de reflexión parabólica y compararlo con la fórmula bidipolar analítica.",
                "Solapamiento > 99.99% (1.00000000 en LP y CP)",
            ],
            [
                "Conservación de potencia",
                "Flujo neto firmado de Poynting en y = 0 a f = 0.25 (para f < 0.25 el flujo esperado pondera cada rayo por signo(n_{y})).",
                "Error relativo = 1.50% en grilla 64^{3} (umbral < 10%)",
            ],
            [
                "Consistencia de Faraday",
                "Contrastar el campo magnético B_{c} sintetizado en Debye frente al rotacional numérico +(i/ω)∇×E_{c}.",
                "Error L_{2} ≈ 8.7% (32^{3}, Δ = λ/8; umbral < 15%)",
            ],
            [
                "Calidad y reproducibilidad",
                "Batería automática de pruebas unitarias e integración junto con auditoría física independiente.",
                "55/55 pruebas aprobadas · Flujo reproducible",
            ],
        ],
        header_pt=12.5,
        body_pt=11.8,
    )

    add_accent_card(
        slide,
        MARGIN_X_IN,
        5.04,
        CONTENT_W_IN,
        1.86,
        "Limitaciones asumidas en el modelo actual",
        [
            [
                TextRunSpec("1. Frente colimado pre-espejo: ", bold=True, color=NAVY),
                TextRunSpec("se modela incidencia plana sin aberraciones de fase del tren óptico previo."),
            ],
            [
                TextRunSpec("2. Alcance de LCFA (a_{0} ≫ 1): ", bold=True, color=NAVY),
                TextRunSpec("omite efectos de longitud de formación finita y creación de pares e^{+}e^{−}. En UNAL (a_{0} ≈ 1.8×10^{−3}) el régimen es perturbativo; el resultado nulo se sostiene cinemáticamente (Compton lineal a 10 GeV: δ_{max} ≈ 0.19 < 0.5)."),
            ],
            [
                TextRunSpec("3. Partículas independientes: ", bold=True, color=NAVY),
                TextRunSpec("sin carga espacial, efectos colectivos ni agotamiento del pulso láser."),
            ],
        ],
        bg_color=ICE,
        accent_color=STEEL,
        accent_side="left",
        border_color=BORDER_SLATE,
        heading_pt=13.2,
        body_pt=11.5,
        space_after_pt=4.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(slide, 17)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~45 s]
Cerramos la Parte II con las pruebas que validan el modelo: solapamiento superior al 99.99% al pasar la Ec. (13) por el espejo parabólico hacia el bidipolo analítico, conservación de energía con 1.50% de error en f = 0.25 (ponderando por signo de ny en aperturas extremas), consistencia de Faraday dentro del 9% debido a diferencias finitas del rotacional, y 55 pruebas aprobadas.
Asumimos tres límites explícitos: frente colimado pre-espejo, régimen LCFA sin creación de pares —aclarando que para UNAL con a₀ de milésimas el régimen es perturbativo y Compton lineal tampoco supera el corte δ mayor a 0.5— y partículas independientes. Con esto damos paso a los resultados físicos de la Parte III.""",
    )


def build_presentation() -> Path:
    """Create and save the 9-slide Part II presentation (numbered 9-17)."""
    validate_inputs()
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)

    build_slide_9_divider(prs)
    build_slide_10_scope(prs)
    build_slide_11_pipeline(prs)
    build_slide_12_objectives_conventions(prs)
    build_slide_13_phases(prs)
    build_slide_14_optical_system(prs)
    build_slide_15_debye_synthesis(prs)
    build_slide_16_qed_coupling(prs)
    build_slide_17_verification(prs)

    OUTPUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PPTX))
    return OUTPUT_PPTX


def verify_structure(pptx_path: Path) -> None:
    """Reopen generated PPTX and validate slide count, notes, bounds, and forbidden strings."""
    prs = Presentation(str(pptx_path))
    if len(prs.slides) != 9:
        raise AssertionError(f"Expected 9 slides, found {len(prs.slides)}")

    forbidden_everywhere = (
        "lightpipes",
        "propuesta",
        "original",
        "pixi",
        ".py",
        ".npz",
        ".json",
        ".ipynb",
        "src/",
        "cli",
        "bi_dipole",
        "mirror_reflection",
        "expected_net",
    )
    forbidden_visible = (
        "secciones",
        "ec. (",
        "fig. ",
    )
    paper_section_re = re.compile(r"\bsecci[oó]n\s+[ivx0-9]+\b", re.IGNORECASE)
    max_x = Inches(SLIDE_W_IN + 0.02)
    max_y = Inches(SLIDE_H_IN + 0.02)

    for idx, slide in enumerate(prs.slides, start=FIRST_SLIDE_NUM):
        notes_text = slide.notes_slide.notes_text_frame.text.strip()
        if not notes_text:
            raise AssertionError(f"Slide {idx} is missing speaker notes.")
        low_notes = notes_text.lower()
        for bad in forbidden_everywhere:
            if bad in low_notes:
                raise AssertionError(f"Forbidden token '{bad}' found in Slide {idx} notes.")

        for shape in slide.shapes:
            if shape.left < -Inches(0.02) or shape.top < -Inches(0.02):
                raise AssertionError(f"Slide {idx} shape '{shape.name}' starts out of bounds.")
            if shape.left + shape.width > max_x or shape.top + shape.height > max_y:
                raise AssertionError(f"Slide {idx} shape '{shape.name}' exceeds canvas bounds.")
            if shape.has_text_frame:
                low_txt = shape.text_frame.text.lower()
                for bad in forbidden_everywhere + forbidden_visible:
                    if bad in low_txt:
                        raise AssertionError(f"Forbidden token '{bad}' on Slide {idx}: {shape.text_frame.text}")
                if paper_section_re.search(shape.text_frame.text):
                    raise AssertionError(f"Forbidden paper section ref on Slide {idx}: {shape.text_frame.text}")
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        low_cell = cell.text.lower()
                        for bad in forbidden_everywhere + forbidden_visible:
                            if bad in low_cell:
                                raise AssertionError(f"Forbidden token '{bad}' on Slide {idx} table: {cell.text}")
                        if paper_section_re.search(cell.text):
                            raise AssertionError(f"Forbidden paper section ref on Slide {idx} table: {cell.text}")

    print(f"Verified {pptx_path.name}: {len(prs.slides)} slides (9-17), bounds, notes & rules OK.")


if __name__ == "__main__":
    out = build_presentation()
    verify_structure(out)
