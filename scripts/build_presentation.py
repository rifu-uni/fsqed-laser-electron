"""Build the Part II Spanish presentation matching Proyecto_QED_Campo_Fuerte v2.pptx.

Produces ``docs/Desarrollo_Proyecto_QED_Optica.pptx`` (9 slides, numbered 9-17,
~6 min 30 s) covering implementation, organization, optical design, 3D Debye
synthesis, QED coupling, and numerical verification—matching the flat visual
system of ``docs/Proyecto_QED_Campo_Fuerte v2.pptx`` with zero code/file
names, zero LightPipes mentions, and clean handoff to Part III (Slides 18-24).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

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
)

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
                TextRunSpec("Sin láser de petavatio ni acelerador de GeV disponibles en laboratorio, implementamos una simulación integral parametrizada para el régimen del artículo (1 PW) y para el láser Ti:Sapphire de la UNAL (13 kW)."),
            ],
        ),
        (
            "Arquitectura",
            [
                TextRunSpec("Simulación desacoplada en dos módulos independientes: (1) "),
                TextRunSpec("óptica vectorial no paraxial", bold=True, color=NAVY),
                TextRunSpec(" (Secciones III y IV); (2) "),
                TextRunSpec("transporte relativista y emisión QED", bold=True, color=NAVY),
                TextRunSpec(" (Sección V), unidos por un paquete de campos 3D."),
            ],
        ),
        (
            "Enfoque óptico",
            [
                TextRunSpec("Evaluar un haz gaussiano realista con apodizador frente al perfil ideal I^{p}(R) de la Ec. (13), cuantificando pérdidas de transmisión y eficiencia focal κ_{eff}(f) en polarización lineal y circular."),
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
Al no contar con un láser de petavatio ni electrones de GeV en laboratorio, construimos una simulación modular en dos capas independientes: un módulo de óptica vectorial no paraxial para las Secciones III y IV, y un módulo QED relativista para la Sección V.
Trabajamos en Python vectorial con NumPy para la síntesis focal 3D y Numba para acelerar las trayectorias Monte Carlo, apoyándonos en los parámetros reales del láser Ti:Sapphire junto a los grupos GOIC y GOA de la UNAL.""",
    )


def build_slide_11_pipeline(prs: Presentation) -> None:
    """Slide 11 (matches v2 Slide 12): End-to-end simulation flow & outputs."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Simulación: del sistema óptico a la colisión",
        "Flujo modular en unidades SI · Convención fasorial e^{+iωt} · Láser hacia −ŷ y electrones hacia +ŷ",
    )

    stages = [
        ("1. Láser", "Haz gaussiano\ncolimado\n(Artículo y UNAL)", ICE, NAVY, INK),
        ("2. Apodizador", "Suavizado radial\ncon registro de\ntransmisión T", ICE, NAVY, INK),
        ("3. Espejo", "Paraboloide con\nreflexión local y\nf-number variable", ICE, NAVY, INK),
        ("4. Debye 3D", "Síntesis vectorial\nde E_{c} y B_{c}\n(LP y CP)", ICE, NAVY, INK),
        ("5. Paquete focal", "Campo 3D en SI,\nfase alineada y\nflujo verificado", AMBER, NAVY, NAVY),
        ("6. Electrón + QED", "Integrador de Vay,\nemisión LCFA y\ncortes de señal", TEAL, WHITE, WHITE),
    ]

    n_boxes = len(stages)
    arrow_w = 0.22
    gap = 0.06
    box_w = (CONTENT_W_IN - (n_boxes - 1) * (arrow_w + 2 * gap)) / n_boxes
    box_top = 1.54
    box_h = 2.08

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
        tf.margin_left = Inches(0.10)
        tf.margin_right = Inches(0.10)

        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.space_after = Pt(7.0)
        populate_paragraph(p0, title, font_name=FONT_BODY, size_pt=13.5, color=title_c, bold=True)

        lines = body.split("\n")
        for li, ln in enumerate(lines):
            p = tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            p.space_after = Pt(3.0 if li < len(lines) - 1 else 0.0)
            populate_paragraph(p, ln, font_name=FONT_BODY, size_pt=12.0, color=body_c)

        if idx < n_boxes - 1:
            arr_x = x + box_w + gap
            arr_y = box_top + box_h / 2.0 - 0.15
            arr = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(arr_x), Inches(arr_y), Inches(arrow_w), Inches(0.30)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            set_shape_border(arr, None)
            disable_shadow(arr)

        x += box_w + arrow_w + 2 * gap

    # Centered "Colisión simulada" label under amber + teal stages matching v2 Slide 12
    add_textbox(
        slide,
        colision_x_start,
        3.70,
        colision_x_end - colision_x_start,
        0.34,
        "Colisión simulada",
        font_name=FONT_BODY,
        size_pt=14.0,
        color=STEEL,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    add_textbox(
        slide,
        MARGIN_X_IN,
        4.18,
        CONTENT_W_IN,
        0.36,
        "Salidas conectadas hacia la Parte III",
        font_name=FONT_TITLE,
        size_pt=17.0,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    outputs = [
        ("Degradación vs. Ec. (13)", "RMSE, correlación r y transmisión T"),
        ("Eficiencia κ_{eff}(f)", "Curva en f-number con pérdidas"),
        ("Espacio de fases (u_{α}, u_{χ})", "Distribución angular en LP y CP"),
        ("Detección SFQED", "Sección eficaz σ, pureza η y disparos 3σ"),
    ]
    out_gap = 0.20
    out_w = (CONTENT_W_IN - 3 * out_gap) / 4.0
    out_y = 4.66
    out_h = 1.24

    for idx, (otitle, obody) in enumerate(outputs):
        ox = MARGIN_X_IN + idx * (out_w + out_gap)
        box = add_rect(slide, ox, out_y, out_w, out_h, NAVY, border_color=None, rounded=True, corner_radius=0.10)
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.14)
        tf.margin_right = Inches(0.14)

        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.space_after = Pt(5.0)
        populate_paragraph(p0, otitle, font_name=FONT_BODY, size_pt=13.5, color=AMBER, bold=True)

        p1 = tf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        populate_paragraph(p1, obody, font_name=FONT_BODY, size_pt=12.0, color=WHITE)

    add_textbox(
        slide,
        MARGIN_X_IN,
        6.14,
        CONTENT_W_IN,
        0.62,
        "A f = 0.25 (θ_{max} = 90°) pierde validez la aproximación paraxial; la difracción de gran apertura se resuelve con reflexión vectorial y Debye 3D. La incidencia sobre el espejo se modela colimada (sin aberraciones del tren previo).",
        font_name=FONT_BODY,
        size_pt=12.0,
        italic=True,
        color=MUTED,
        margin_lr_in=0.0,
    )

    add_footer(slide, 11)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~50 s]
Aquí vemos el flujo completo de extremo a extremo. Un haz gaussiano colimado atraviesa el apodizador, se refleja en el espejo parabólico y alimenta la cuadratura 3D de Debye para construir los campos complejos eléctrico y magnético en polarización lineal o circular.
El bloque ámbar marca la interfaz: un paquete de campo 3D validado en unidades SI que entrega las condiciones exactas al bloque turquesa de partículas con el integrador de Vay y emisión LCFA. Abajo quedan las cuatro salidas que alimentan los resultados de la Parte III.""",
    )


def build_slide_12_objectives_conventions(prs: Presentation) -> None:
    """Slide 12 (matches v2 Slide 13): Objectives & global physical conventions."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Objetivos técnicos y convenciones físicas")

    banner = add_rect(slide, MARGIN_X_IN, 1.16, CONTENT_W_IN, 1.24, NAVY, rounded=True, corner_radius=0.14)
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
        size_pt=14.5,
        color=WHITE,
    )

    left_w = 5.95
    right_x = MARGIN_X_IN + left_w + 0.30
    right_w = CONTENT_W_IN - left_w - 0.30

    add_textbox(
        slide,
        MARGIN_X_IN,
        2.58,
        left_w,
        0.36,
        "Metas técnicas del diseño",
        font_name=FONT_TITLE,
        size_pt=17.5,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    objectives = [
        ("1", STEEL, "Parametrizar los láseres del Artículo (1 PW, 5 ciclos = 13.34 fs) y de la UNAL (13 kW, 170 fs, 390–1040 nm)."),
        ("2", STEEL, "Conformar el haz apodizado y cuantificar su cercanía a la Ec. (13) mediante métricas ponderadas por área."),
        ("3", GOLD, "Calcular el campo focal vectorial (LP y CP) incorporando pérdidas de transmisión en κ_{eff}."),
        ("4", STEEL, "Acoplar la malla electromagnética 3D al integrador de Vay y a tasas cuánticas LCFA con cortes de señal."),
        ("5", GOLD, "Garantizar conservación de energía, autoconsistencia analítica y reproducibilidad integral."),
    ]

    cy = 3.08
    for num, badge_c, txt in objectives:
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(MARGIN_X_IN), Inches(cy + 0.06), Inches(0.40), Inches(0.40))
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
            0.70,
            txt,
            font_name=FONT_BODY,
            size_pt=12.3,
            color=INK,
            valign=MSO_ANCHOR.MIDDLE,
            margin_lr_in=0.0,
            margin_tb_in=0.0,
        )
        cy += 0.76

    add_textbox(
        slide,
        right_x,
        2.58,
        right_w,
        0.36,
        "Convenciones físicas globales",
        font_name=FONT_TITLE,
        size_pt=17.5,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    add_accent_card(
        slide,
        right_x,
        3.06,
        right_w,
        3.82,
        "Contrato único entre óptica y partículas",
        [
            [
                TextRunSpec("• Unidades SI estrictas: ", bold=True, color=NAVY),
                TextRunSpec("campos (V/m, T) y potencias (W) se almacenan en SI; a_{0} y χ se calculan de forma derivada."),
            ],
            [
                TextRunSpec("• Geometría de choque frontal: ", bold=True, color=NAVY),
                TextRunSpec("láser hacia −ŷ, electrón hacia +ŷ; con E ∥ +ẑ y B ∥ −x̂, la fuerza E + v×B suma constructivamente."),
            ],
            [
                TextRunSpec("• Fasor y pulso FWHM: ", bold=True, color=NAVY),
                TextRunSpec("bajo e^{+iωt}, Faraday da B_{c} = +(i/ω)∇×E_{c}; la envolvente de campo usa σ_{t} = τ_{FWHM}/√(4 ln 2)."),
            ],
            [
                TextRunSpec("• Apertura parabólica: ", bold=True, color=NAVY),
                TextRunSpec("f = L/(2R_{max}) y θ_{max} = 2 arctan(1/4f), por lo que f = 0.25 recolecta el hemisferio (θ_{max} = 90°)."),
            ],
        ],
        bg_color=ICE,
        accent_color=TEAL,
        accent_side="left",
        border_color=BORDER_SLATE,
        heading_pt=14.0,
        body_pt=12.1,
        space_after_pt=8.0,
        valign=MSO_ANCHOR.TOP,
    )

    add_footer(slide, 12)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~45 s]
La columna izquierda resume las cinco metas técnicas que guían la implementación, y la derecha fija las cuatro convenciones físicas globales que nunca se rompen entre módulos: unidades SI estrictas, geometría de choque frontal constructiva, convención fasorial e^(+iωt) con ancho de pulso definido sobre la intensidad, y la relación geométrica donde f = 0.25 corresponde a 90 grados de apertura.""",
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
                "Calibración de longitud de onda, potencia pico y duración FWHM para los escenarios del Artículo y UNAL.",
                "Condiciones iniciales en unidades SI",
            ],
            [
                "2. Conformación del haz",
                "Modelado gaussiano apodizado y comparación ponderada por área (R dR) frente al perfil ideal Ec. (13).",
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
                "Barrido κ_{eff}(f) (ver Parte III)",
            ],
            [
                "5. Dinámica QED",
                "Propagación relativista de electrones, emisión estocástica LCFA y aplicación de cortes cinemáticos de señal.",
                "Espacio de fases, σ, η y disparos 3σ",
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
Organizamos el desarrollo en seis fases incrementales: las cuatro primeras construyen y caracterizan el sistema óptico desde los parámetros del láser hasta el barrido en f-number; las dos últimas completan el acoplamiento al simulador cuántico relativista y la batería integral de verificación.""",
    )


def build_slide_14_optical_system(prs: Presentation) -> None:
    """Slide 14 (matches v2 Slide 15 + Eq. 13 plot): Beam shaping & parabolic mirror."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Sistema óptico: conformación del haz y espejo parabólico")

    banner = add_rect(slide, MARGIN_X_IN, 1.12, CONTENT_W_IN, 0.88, SLATE_BAR, rounded=True, corner_radius=0.14)
    tf_b = banner.text_frame
    tf_b.word_wrap = True
    tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_b.margin_left = Inches(0.24)
    tf_b.margin_right = Inches(0.24)
    p = tf_b.paragraphs[0]
    populate_paragraph(
        p,
        [
            TextRunSpec("Objetivo óptico: ", bold=True, color=NAVY),
            TextRunSpec("aproximar I^{p}(R) ∝ [(R/2L)^{2} + 1]^{−4} truncado en R < R_{max} con un haz gaussiano colimado apodizado, midiendo eficiencia de transmisión y ajuste de perfil antes del espejo parabólico."),
        ],
        font_name=FONT_BODY,
        size_pt=13.2,
        color=INK,
    )

    left_w = 5.45
    right_x = MARGIN_X_IN + left_w + 0.24
    right_w = CONTENT_W_IN - left_w - 0.24

    add_accent_card(
        slide,
        MARGIN_X_IN,
        2.16,
        left_w,
        1.52,
        "1. Haz gaussiano + apodizador (m = 8)",
        [
            "• Perfil: exp[−(r / 0.7)^{2}] · exp(−r^{16}), con r = R / R_{max}.",
            "• Transmisión de apertura: 98.31% (pérdida 1.69% en borde).",
            "• Apodizador: 98.20% ⇒ T_{total} = 96.54% (w_{0}/R_{max} = 0.7 óptimo en f = 0.25).",
        ],
        bg_color=ICE,
        accent_color=STEEL,
        border_color=BORDER_SLATE,
        heading_pt=13.0,
        body_pt=11.6,
        space_after_pt=3.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_accent_card(
        slide,
        MARGIN_X_IN,
        3.80,
        left_w,
        1.64,
        "2. Métricas ponderadas por área (R dR)",
        [
            "• La medida 2π R dR pondera cada anillo del espejo circular.",
            "• Al escalar a potencia unitaria (∫ I R dR = 1), el haz gaussiano más angosto concentra mayor pico central (8.46 vs. 6.86), dando 72% del error cuadrático en r < 0.5.",
        ],
        bg_color=ICE,
        accent_color=AMBER,
        border_color=BORDER_SLATE,
        heading_pt=13.0,
        body_pt=11.6,
        space_after_pt=3.5,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_accent_card(
        slide,
        MARGIN_X_IN,
        5.56,
        left_w,
        1.30,
        "3. Reflexión parabólica exacta",
        [
            "• Mapeo exacto r(θ) = tan(θ/2) / tan(θ_{max}/2) válido para f < 0.25.",
            "• Reflexión local E^{p} = E − 2(E·N)N y Jacobiano 2 / (1 + cos θ).",
        ],
        bg_color=NAVY,
        accent_color=TEAL,
        heading_color=AMBER,
        body_color=WHITE,
        heading_pt=13.0,
        body_pt=11.6,
        space_after_pt=3.5,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_rect(slide, right_x, 2.16, right_w, 4.70, WHITE, border_color=BORDER_SLATE, border_pt=0.85, rounded=True, corner_radius=0.04)
    add_fitted_picture(slide, "06_perfil_incidente_eq13.png", right_x + 0.08, 2.22, right_w - 0.16, 4.10)
    add_textbox(
        slide,
        right_x + 0.14,
        6.34,
        right_w - 0.28,
        0.48,
        "Curvas normalizadas al pico central (f = 0.25). El recuadro reporta ambas escalas de RMSE y la transmisión neta.",
        font_name=FONT_BODY,
        size_pt=11.0,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    add_footer(slide, 14)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~55 s]
En el sistema óptico modelamos un haz gaussiano de razón 0.7 con un apodizador super-gaussiano de orden 8, óptimo para f = 0.25. La transmisión de apertura es 98.31% y la del apodizador 98.20%, dejando 96.54% de transmisión neta.
Como muestra la gráfica, ponderamos el error por área circular R dR: en la escala normalizada al pico central el RMSE es apenas 0.0586 con correlación 0.99978; al normalizar ambos perfiles a potencia total unitaria, el haz gaussiano más estrecho concentra mayor energía cerca del eje, elevando el RMSE a 0.5451.
Luego proyectamos ese frente sobre el espejo parabólico con el mapeo tangente exacto, reflexión local y el Jacobiano 2/(1 + cos θ).""",
    )


def build_slide_15_debye_synthesis(prs: Presentation) -> None:
    """Slide 15: 3D Debye focal synthesis, LP/CP polarization, and exact loss accounting."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Síntesis del campo focal 3D: Debye y polarización",
        "Mapas |E|^{2} sin pérdidas en y = 0 (1 PW nominal, 0.8 μm, f = 0.25) y parámetros de diseño en paquete 64^{3}",
    )

    add_rect(slide, MARGIN_X_IN, 1.36, CONTENT_W_IN, 3.86, WHITE, border_color=BORDER_SLATE, border_pt=0.85, rounded=True, corner_radius=0.04)
    add_fitted_picture(slide, "01_campo_focal_xz.png", MARGIN_X_IN + 0.08, 1.40, CONTENT_W_IN - 0.16, 3.78)

    cards = [
        (
            "1. Cuadratura Debye 3D simultánea",
            [
                "Integra el espectro angular vectorizado sobre la esfera de propagación.",
                "Acumula E_{c} y B_{c} = (1/c)(n × E_{ff}) en paralelo y alinea la fase en t = 0.",
            ],
            ICE,
            STEEL,
            NAVY,
            INK,
        ),
        (
            "2. Polarización lineal y circular",
            [
                "LP: máxima amplitud (a_{max} = 500.8, χ_{max}/GeV = 5.944) con nodos cada medio ciclo.",
                "CP: superposición E^{(z)} + i E^{(x)} rotatoria constante a_{max} = 354.1 (χ_{max}/GeV = 4.203).",
            ],
            ICE,
            TEAL,
            NAVY,
            INK,
        ),
        (
            "3. Desglose de pérdidas en κ_{eff}",
            [
                "Frente al ideal (a_{max} = 517.7, |E_{0}| = 2.08×10^{15} V/m), la caída real de −3.3% combina:",
                "−1.5% por desacople de perfil + −1.75% por transmisión (√T = √0.9654) ⇒ a_{max} = 500.8.",
            ],
            NAVY,
            AMBER,
            AMBER,
            WHITE,
        ),
    ]

    gap = 0.22
    cw = (CONTENT_W_IN - 2 * gap) / 3.0
    cy = 5.34
    ch = 1.56
    for idx, (heading, lines, bg, bar_c, h_col, b_col) in enumerate(cards):
        cx = MARGIN_X_IN + idx * (cw + gap)
        add_accent_card(
            slide,
            cx,
            cy,
            cw,
            ch,
            heading,
            lines,
            bg_color=bg,
            accent_color=bar_c,
            accent_side="top",
            border_color=BORDER_SLATE if bg == ICE else None,
            heading_color=h_col,
            body_color=b_col,
            heading_pt=12.8,
            body_pt=11.4,
            space_after_pt=4.0,
            valign=MSO_ANCHOR.MIDDLE,
        )

    add_footer(slide, 15)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~45 s]
Al evaluar la integral angular de Debye en 3D obtenemos los mapas focales que ven arriba sin pérdidas: la geometría ideal a la izquierda y el haz gaussiano apodizado a la derecha, conservando el foco sub-longitud de onda.
Abajo destacamos tres elementos clave: la acumulación simultánea de los campos eléctrico y magnético con fase global alineada; el soporte completo para polarización lineal y circular, donde la amplitud circular cae por raíz de dos pero mantiene magnitud constante; y el desglose exacto del factor 3.3% respecto al ideal a f = 0.25: 1.5% proviene del perfil radial y 1.75% de la transmisión óptica.""",
    )


def build_slide_16_qed_coupling(prs: Presentation) -> None:
    """Slide 16: Coupling to Vay integrator & LCFA quantum emission (clean no-overlap bridge)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Acoplamiento al módulo QED y estadística de detección",
        "Interfaz entre la óptica focal 3D y la dinámica cuántica relativista (Sección V)",
    )

    col_gap = 0.28
    col_w = (CONTENT_W_IN - col_gap) / 2.0
    left_x = MARGIN_X_IN
    right_x = MARGIN_X_IN + col_w + col_gap

    add_accent_card(
        slide,
        left_x,
        1.54,
        col_w,
        4.80,
        "Interfaz electromagnética y dinámica relativista",
        [
            [
                TextRunSpec("1. Fasores espaciales complejos en SI: ", bold=True, color=NAVY),
                TextRunSpec("el paquete focal encapsula las grillas tridimensionales (E_{c}, B_{c}), la envolvente temporal gaussiana y la verificación de flujo antes de iniciar el seguimiento de partículas."),
            ],
            [
                TextRunSpec("2. Escalado por linealidad de Maxwell: ", bold=True, color=NAVY),
                TextRunSpec("para explorar múltiples potencias láser desde un mismo perfil óptico validado, los campos se reescalan de forma exacta mediante la raíz de la potencia."),
            ],
            [
                TextRunSpec("3. Integrador relativista de Vay: ", bold=True, color=NAVY),
                TextRunSpec("avanza el momento relativista preservando la deriva E×B exacta y evitando fuerzas espurias cuando E + v×B ≈ 0."),
            ],
            [
                TextRunSpec("4. Muestreo transversal y temporal: ", bold=True, color=NAVY),
                TextRunSpec("muestreo uniforme en el disco transversal (p(b) ∝ b) y capacidad de aplicar un desfase temporal aleatorio δt ~ N(0, σ_{δt})."),
            ],
        ],
        bg_color=ICE,
        accent_color=STEEL,
        accent_side="top",
        border_color=BORDER_SLATE,
        heading_pt=15.0,
        body_pt=12.8,
        space_after_pt=14.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_accent_card(
        slide,
        right_x,
        1.54,
        col_w,
        4.80,
        "Emisión cuántica LCFA y cortes de señal",
        [
            [
                TextRunSpec("1. Tabla de tasas diferenciales LCFA: ", bold=True, color=NAVY),
                TextRunSpec("evaluación numérica precalculada sobre las funciones de Bessel K_{1/3} y K_{2/3}, con prefactor de tasa validado frente a la asíntota 5π/2."),
            ],
            [
                TextRunSpec("2. Muestreo en cola fotónica: ", bold=True, color=NAVY),
                TextRunSpec("tabla inversa precalculada sobre grilla t = −ln(1 − q) integrada desde alta energía, con seguimiento ponderado de pérdidas pequeñas por paso."),
            ],
            [
                TextRunSpec("3. Discriminación cinemática: ", bold=True, color=NAVY),
                TextRunSpec("registra fotones duros (δ = ħω/ε > 0.5) y su ángulo de desviación para aislar eventos originados en la región de alto χ."),
            ],
            [
                TextRunSpec("4. Estadística de significancia 3σ: ", bold=True, color=NAVY),
                TextRunSpec("cuantifica la sección eficaz efectiva σ, la pureza de señal η y el número mínimo de disparos analizados en la Parte III."),
            ],
        ],
        bg_color=ICE,
        accent_color=TEAL,
        accent_side="top",
        border_color=BORDER_SLATE,
        heading_pt=15.0,
        body_pt=12.8,
        space_after_pt=14.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(slide, 16)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~45 s]
El acoplamiento entre óptica y partículas ocurre en dos etapas limpias. A la izquierda, el paquete de fasores espaciales complejos en unidades SI se reescala por linealidad de Maxwell al variar la potencia, y alimenta al integrador relativista de Vay con muestreo uniforme sobre el disco transversal y desfase temporal aleatorio.
A la derecha, la emisión cuántica consulta tablas LCFA validadas contra la asíntota 5π/2, usa muestreo inverso en cola sobre grilla t = menos logaritmo de 1 menos q, y aplica cortes en energía del fotón y ángulo de desviación para entregar σ, pureza η y disparos 3σ a la Parte III.""",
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
                "Inyectar el perfil ideal Ec. (13) en el modelo de reflexión parabólica y compararlo con la fórmula bidipolar analítica.",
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
Cerramos la Parte II con las pruebas que validan el modelo: solapamiento superior al 99.99% frente al bidipolo analítico, conservación de energía con 1.50% de error en f = 0.25 (ponderando por signo de ny en aperturas extremas), consistencia de Faraday dentro del 9% debido a diferencias finitas del rotacional, y 55 pruebas aprobadas.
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

    forbidden = (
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
    max_x = Inches(SLIDE_W_IN + 0.02)
    max_y = Inches(SLIDE_H_IN + 0.02)

    for idx, slide in enumerate(prs.slides, start=FIRST_SLIDE_NUM):
        notes_text = slide.notes_slide.notes_text_frame.text.strip()
        if not notes_text:
            raise AssertionError(f"Slide {idx} is missing speaker notes.")
        low_notes = notes_text.lower()
        for bad in forbidden:
            if bad in low_notes:
                raise AssertionError(f"Forbidden token '{bad}' found in Slide {idx} notes.")

        for shape in slide.shapes:
            if shape.left < -Inches(0.02) or shape.top < -Inches(0.02):
                raise AssertionError(f"Slide {idx} shape '{shape.name}' starts out of bounds.")
            if shape.left + shape.width > max_x or shape.top + shape.height > max_y:
                raise AssertionError(f"Slide {idx} shape '{shape.name}' exceeds canvas bounds.")
            if shape.has_text_frame:
                low_txt = shape.text_frame.text.lower()
                for bad in forbidden:
                    if bad in low_txt:
                        raise AssertionError(f"Forbidden token '{bad}' on Slide {idx}: {shape.text_frame.text}")
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        low_cell = cell.text.lower()
                        for bad in forbidden:
                            if bad in low_cell:
                                raise AssertionError(f"Forbidden token '{bad}' on Slide {idx} table: {cell.text}")

    print(f"Verified {pptx_path.name}: {len(prs.slides)} slides (9-17), bounds, notes & rules OK.")


if __name__ == "__main__":
    out = build_presentation()
    verify_structure(out)
