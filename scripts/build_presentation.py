"""Build the updated Spanish SFQED / Optics project presentation.

Produces ``docs/Desarrollo_Proyecto_QED_Optica.pptx`` matching the flat visual
system of ``docs/Proyecto_QED_Campo_Fuerte.pptx`` (slides 9-17), using exact
aspect-ratio image fitting, typographic subscripts/superscripts, consistent
slide chrome, and Spanish speaker notes.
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
ORIGINAL_PPTX = REPO_ROOT / "docs" / "Proyecto_QED_Campo_Fuerte.pptx"

SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.500
MARGIN_X_IN = 0.55
CONTENT_W_IN = SLIDE_W_IN - 2 * MARGIN_X_IN

FONT_TITLE = "Cambria"
FONT_BODY = "Calibri"

NAVY = RGBColor(0x0E, 0x24, 0x42)
INK = RGBColor(0x14, 0x21, 0x3D)
ICE = RGBColor(0xEE, 0xF2, 0xF8)
ICE_ALT = RGBColor(0xF7, 0xF9, 0xFC)
BORDER_SLATE = RGBColor(0xD4, 0xDC, 0xE8)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)
TEAL = RGBColor(0x0F, 0x8C, 0xAA)
STEEL = RGBColor(0x3B, 0x5B, 0xA5)
GOLD = RGBColor(0xA5, 0x8A, 0x4B)
MUTED = RGBColor(0x66, 0x75, 0x8F)
MUTED_LIGHT = RGBColor(0x94, 0xA3, 0xB8)
SUB_ICE = RGBColor(0xD6, 0xE0, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FOOTER_TEXT = "Olofsson y Gonoskov, Phys. Rev. A 106, 063512 (2022) — Desarrollo óptico"

REQUIRED_IMAGES = (
    "01_campo_focal_xz.png",
    "04_chi_vs_fnumber.png",
    "06_perfil_incidente_eq13.png",
    "07_unal_vs_paper_comparison.png",
    "08_fig5_lp_cp.png",
    "09_factibilidad_unal.png",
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
    """Fail fast if required assets are missing or output collides with source."""
    if OUTPUT_PPTX.resolve() == ORIGINAL_PPTX.resolve():
        raise ValueError("Refusing to overwrite original presentation.")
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
    """Create a flat rectangle or rounded rectangle shape with explicit fill/border."""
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
) -> None:
    """Populate a paragraph from string or styled runs with real sub/superscripts."""
    raw_specs = [TextRunSpec(content)] if isinstance(content, str) else list(content)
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
        run.font.italic = spec.italic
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
    populate_paragraph(p, text, font_name=font_name, size_pt=size_pt, color=color, bold=bold)
    return box


def add_header(slide, title: str, subtitle: str | None = None) -> None:
    """Add standard content-slide title, accent divider, and optional subtitle."""
    set_background(slide, WHITE)
    add_textbox(
        slide,
        MARGIN_X_IN,
        0.26,
        CONTENT_W_IN,
        0.58,
        title,
        font_name=FONT_TITLE,
        size_pt=28.0,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )
    add_rect(slide, MARGIN_X_IN, 0.84, 1.35, 0.04, AMBER, border_color=None)
    add_rect(slide, MARGIN_X_IN + 1.40, 0.855, CONTENT_W_IN - 1.40, 0.012, BORDER_SLATE, border_color=None)
    if subtitle:
        add_textbox(
            slide,
            MARGIN_X_IN,
            0.90,
            CONTENT_W_IN,
            0.30,
            subtitle,
            font_name=FONT_BODY,
            size_pt=12.5,
            color=MUTED,
            margin_lr_in=0.0,
            margin_tb_in=0.0,
        )


def add_footer(slide, slide_num: int) -> None:
    """Add left citation footer and single right-aligned slide number."""
    add_textbox(
        slide,
        MARGIN_X_IN,
        7.08,
        9.50,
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
    """Attach Spanish speaker notes with timing guidance."""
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
    accent_color: RGBColor = STEEL,
    accent_side: str = "left",
    heading_color: RGBColor = NAVY,
    body_color: RGBColor = INK,
    heading_pt: float = 13.5,
    body_pt: float = 11.5,
    space_after_pt: float = 4.0,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    """Add a flat rounded card with a left or top accent bar and multi-line text."""
    add_rect(
        slide,
        left_in,
        top_in,
        w_in,
        h_in,
        bg_color,
        border_color=BORDER_SLATE if bg_color == ICE else None,
        border_pt=0.75,
        rounded=True,
        corner_radius=0.05,
    )
    pad_left = 0.20
    pad_top = 0.14
    if accent_side == "left":
        add_rect(slide, left_in + 0.02, top_in + 0.10, 0.07, h_in - 0.20, accent_color)
        pad_left = 0.22
    elif accent_side == "top":
        add_rect(slide, left_in + 0.10, top_in + 0.02, w_in - 0.20, 0.06, accent_color)
        pad_top = 0.16

    tb = slide.shapes.add_textbox(
        Inches(left_in + pad_left),
        Inches(top_in + pad_top),
        Inches(w_in - pad_left - 0.16),
        Inches(h_in - pad_top - 0.12),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(space_after_pt)
    populate_paragraph(p0, heading, font_name=FONT_BODY, size_pt=heading_pt, color=heading_color, bold=True)

    for idx, line in enumerate(body_lines):
        p = tf.add_paragraph()
        if idx < len(body_lines) - 1:
            p.space_after = Pt(space_after_pt)
        populate_paragraph(p, line, font_name=FONT_BODY, size_pt=body_pt, color=body_color)
    return tb


def set_cell_borders(cell, border_hex: str = "D4DCE8", width_emu: int = 9525) -> None:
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
    header_pt: float = 11.5,
    body_pt: float = 11.0,
    first_col_bold: bool = True,
    align_cols: Sequence[PP_ALIGN] | None = None,
):
    """Build a navy-header, zebra-striped table with clean padding and borders."""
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
        bg = NAVY if is_header else (ICE if r_idx % 2 == 1 else WHITE)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.10)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            set_cell_borders(cell, "1B355B" if is_header else "D4DCE8")

            p = cell.text_frame.paragraphs[0]
            p.alignment = align_cols[c_idx] if align_cols else PP_ALIGN.LEFT
            txt_color = WHITE if is_header else (NAVY if (first_col_bold and c_idx == 0) else INK)
            is_bold = is_header or (first_col_bold and c_idx == 0)
            pt = header_pt if is_header else body_pt
            populate_paragraph(p, val, font_name=FONT_BODY, size_pt=pt, color=txt_color, bold=is_bold)
    return table_shape


# ---------------------------------------------------------------------------
# Individual slides
# ---------------------------------------------------------------------------


def build_slide_1_cover(prs: Presentation) -> None:
    """Slide 1: Dark navy divider/cover matching Slide 9."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, NAVY)

    add_rect(slide, 10.65, 0.0, 2.683, 7.50, RGBColor(0x13, 0x2D, 0x52))
    add_rect(slide, 10.65, 0.0, 0.06, 7.50, TEAL)

    add_textbox(
        slide,
        0.90,
        1.90,
        9.40,
        0.42,
        "DESARROLLO DEL PROYECTO · MÓDULO ÓPTICO Y PIPELINE INTEGRADO",
        font_name=FONT_BODY,
        size_pt=13.0,
        color=AMBER,
        bold=True,
        margin_lr_in=0.0,
    )
    add_textbox(
        slide,
        0.90,
        2.42,
        9.40,
        1.70,
        "Simulación Óptica Vectorial y\nPipeline Integrado SFQED",
        font_name=FONT_TITLE,
        size_pt=40.0,
        color=WHITE,
        bold=True,
        margin_lr_in=0.0,
    )
    add_rect(slide, 0.90, 4.30, 2.50, 0.07, AMBER)
    add_textbox(
        slide,
        0.90,
        4.55,
        9.30,
        0.95,
        "Reproducción computacional de Olofsson & Gonoskov (Phys. Rev. A 106, 063512, 2022)\ny evaluación de factibilidad para el láser Ti:Sapphire de la UNAL",
        font_name=FONT_BODY,
        size_pt=16.5,
        color=SUB_ICE,
        margin_lr_in=0.0,
    )
    add_textbox(
        slide,
        0.90,
        6.50,
        9.40,
        0.40,
        "Introducción a la Física Subatómica — Trabajo Final   ·   Paquetes src/optics y src/particles",
        font_name=FONT_BODY,
        size_pt=12.0,
        color=MUTED_LIGHT,
        margin_lr_in=0.0,
    )
    add_textbox(
        slide,
        12.00,
        6.50,
        0.80,
        0.40,
        "1",
        font_name=FONT_BODY,
        size_pt=11.0,
        color=MUTED_LIGHT,
        align=PP_ALIGN.RIGHT,
        margin_lr_in=0.0,
    )

    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~20 s]
Hola a todos. En esta sección les presento el desarrollo computacional del proyecto, enfocado en el módulo de óptica no paraxial y su integración con la simulación de física QED de campo fuerte.
Partimos de la propuesta inicial basada en LightPipes y la transformamos en un pipeline vectorial completo en Python, validado contra Olofsson & Gonoskov (2022) y aplicado también a los parámetros reales del láser Ti:Sapphire de la UNAL.""",
    )


def build_slide_2_architecture(prs: Presentation) -> None:
    """Slide 2: Evolution from LightPipes proposal to non-paraxial Debye architecture."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Del diseño inicial a la arquitectura implementada",
        "Evolución desde la propuesta preliminar hacia un solver vectorial no paraxial modular y verificado",
    )

    rows = [
        (
            "Cambio clave",
            AMBER,
            NAVY,
            [
                TextRunSpec("Se reemplazó "),
                TextRunSpec("LightPipes", bold=True, color=NAVY),
                TextRunSpec(" (escalar y paraxial) por un "),
                TextRunSpec("solver vectorial no paraxial", bold=True, color=NAVY),
                TextRunSpec(" (integral de Debye en NumPy, "),
                TextRunSpec("src/optics", bold=True),
                TextRunSpec("): a "),
                TextRunSpec("f = 0.25 (θ_{max} = 90°)", bold=True),
                TextRunSpec(" la aproximación paraxial pierde validez."),
            ],
        ),
        (
            "Arquitectura",
            NAVY,
            WHITE,
            [
                TextRunSpec("Dos paquetes independientes ("),
                TextRunSpec("src/optics", bold=True, color=NAVY),
                TextRunSpec(" y "),
                TextRunSpec("src/particles", bold=True, color=NAVY),
                TextRunSpec(") desacoplados mediante "),
                TextRunSpec("field packs .npz", bold=True),
                TextRunSpec(" en unidades SI estrictas y validados contra "),
                TextRunSpec("data/schema.json", bold=True),
                TextRunSpec("."),
            ],
        ),
        (
            "Pipeline óptico",
            STEEL,
            WHITE,
            [
                TextRunSpec("Modo "),
                TextRunSpec("gaussiano realista", bold=True, color=NAVY),
                TextRunSpec(" (haz colimado + apodizador super-gaussiano m = 8 + espejo parabólico) comparado frente al límite "),
                TextRunSpec("ideal Sheppard–Larkin", bold=True, color=NAVY),
                TextRunSpec("."),
            ],
        ),
        (
            "Nuevas mejoras",
            TEAL,
            WHITE,
            [
                TextRunSpec("Soporte de "),
                TextRunSpec("polarización circular (CP) y lineal (LP)", bold=True, color=NAVY),
                TextRunSpec(", pérdidas de apertura/apodizador en κ_{eff}, métricas ponderadas por área (R dR) y barrido "),
                TextRunSpec("f ∈ [0.02, 2.0]", bold=True),
                TextRunSpec("."),
            ],
        ),
        (
            "Verificación",
            GOLD,
            WHITE,
            [
                TextRunSpec("Suite de "),
                TextRunSpec("55 pruebas automatizadas", bold=True, color=NAVY),
                TextRunSpec(" (pixi run test), auditoría física independiente de todo el pipeline y notebook reproducible ("),
                TextRunSpec("notebooks/integrated_pipeline.ipynb", bold=True),
                TextRunSpec(")."),
            ],
        ),
    ]

    y = 1.38
    row_h = 0.96
    gap_y = 0.14
    label_w = 2.45
    bar_x = MARGIN_X_IN + label_w + 0.18
    bar_w = CONTENT_W_IN - label_w - 0.18

    for label, pill_bg, pill_fg, body_runs in rows:
        pill = add_rect(
            slide, MARGIN_X_IN, y, label_w, row_h, pill_bg, border_color=None, rounded=True, corner_radius=0.14
        )
        tf_p = pill.text_frame
        tf_p.word_wrap = True
        tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
        p_pill = tf_p.paragraphs[0]
        p_pill.alignment = PP_ALIGN.CENTER
        populate_paragraph(p_pill, label, font_name=FONT_BODY, size_pt=14.5, color=pill_fg, bold=True)

        bar = add_rect(
            slide, bar_x, y, bar_w, row_h, ICE, border_color=BORDER_SLATE, border_pt=0.75, rounded=True, corner_radius=0.10
        )
        tf_b = bar.text_frame
        tf_b.word_wrap = True
        tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf_b.margin_left = Inches(0.24)
        tf_b.margin_right = Inches(0.20)
        p_bar = tf_b.paragraphs[0]
        populate_paragraph(p_bar, body_runs, font_name=FONT_BODY, size_pt=13.5, color=INK)

        y += row_h + gap_y

    add_footer(slide, 2)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~45 s]
En nuestra propuesta original pensábamos usar LightPipes. Al avanzar en la física vimos una limitación fundamental: LightPipes es escalar y paraxial, mientras que el esquema de Olofsson y Gonoskov opera a f-number 0.25, es decir, un ángulo de apertura de 90 grados (todo un hemisferio). Ahí el campo longitudinal y las componentes vectoriales no son despreciables.
Por eso construimos nuestro propio solver vectorial no paraxial mediante la integral de Debye en src/optics, completamente desacoplado del simulador de partículas src/particles a través de paquetes .npz en unidades SI y validados con un esquema JSON.
Además incorporamos polarización circular, pérdidas ópticas reales en el κ efectivo, métricas ponderadas por área y un barrido completo de f-number, todo respaldado por 55 pruebas unitarias y de integración.""",
    )


def build_slide_3_pipeline(prs: Presentation) -> None:
    """Slide 3: End-to-end pipeline flow diagram."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Pipeline integrado: del haz láser a la señal SFQED",
        "Flujo desacoplado en unidades SI · Convención fasorial e^{+iωt} · Láser converge hacia −ŷ y electrones ingresan por +ŷ",
    )

    stages = [
        ("1. Láser Ti:Sapphire", "Haz gaussiano colimado\nw_{0}/R_{max} = 0.7\nPaper: 1 PW\nUNAL: 13 kW", ICE, NAVY, INK, BORDER_SLATE),
        ("2. Apodizador", "Super-gaussiano (m = 8)\nSuaviza bordes del disco\nT_{ap} = 98.3%\nT_{apod} = 98.2%", ICE, NAVY, INK, BORDER_SLATE),
        ("3. Espejo parabólico", "r = tan(θ/2) / tan(θ_{max}/2)\nReflexión local exacta\nJacobiano 2/(1 + cos θ)", ICE, NAVY, INK, BORDER_SLATE),
        ("4. Cuadratura Debye", "Síntesis 3D vectorizada\nE_{c} y B_{c} exactos\nSoporte LP y CP", ICE, NAVY, INK, BORDER_SLATE),
        ("5. Campo focal .npz", "Grilla (N_{f}, 3, N_{z}, N_{y}, N_{x})\nAlineación de fase global\nValidado con schema.json", AMBER, NAVY, NAVY, None),
        ("6. Electrón + LCFA", "Pusher Vay relativista\nEmisión estocástica QED\nCortes y disparos 3σ", TEAL, WHITE, WHITE, None),
    ]

    n_boxes = len(stages)
    arrow_w = 0.22
    gap = 0.06
    box_w = (CONTENT_W_IN - (n_boxes - 1) * (arrow_w + 2 * gap)) / n_boxes
    box_top = 1.48
    box_h = 2.60

    x = MARGIN_X_IN
    for idx, (title, body, bg, title_c, body_c, border_c) in enumerate(stages):
        card = add_rect(
            slide, x, box_top, box_w, box_h, bg, border_color=border_c, border_pt=0.9, rounded=True, corner_radius=0.09
        )
        tf = card.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.11)
        tf.margin_right = Inches(0.11)
        tf.margin_top = Inches(0.14)
        tf.margin_bottom = Inches(0.14)

        p_title = tf.paragraphs[0]
        p_title.alignment = PP_ALIGN.CENTER
        p_title.space_after = Pt(10.0)
        populate_paragraph(p_title, title, font_name=FONT_BODY, size_pt=12.5, color=title_c, bold=True)

        lines = body.split("\n")
        for line_i, line in enumerate(lines):
            p_line = tf.add_paragraph()
            p_line.alignment = PP_ALIGN.CENTER
            p_line.space_after = Pt(4.0 if line_i < len(lines) - 1 else 0.0)
            populate_paragraph(p_line, line, font_name=FONT_BODY, size_pt=10.3, color=body_c)

        if idx < n_boxes - 1:
            arr_x = x + box_w + gap
            arr_y = box_top + box_h / 2.0 - 0.16
            arr = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(arr_x), Inches(arr_y), Inches(arrow_w), Inches(0.32)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            set_shape_border(arr, None)
            disable_shadow(arr)

        x += box_w + arrow_w + 2 * gap

    add_textbox(
        slide,
        MARGIN_X_IN,
        4.34,
        CONTENT_W_IN,
        0.34,
        "Salidas verificadas del pipeline",
        font_name=FONT_TITLE,
        size_pt=16.0,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    outputs = [
        ("Degradación frente a Ec. (13)", "RMSE = 0.545 (pot. unit.) · r = 0.9998 · T_{total} = 96.5%\nCuantificación ponderada por área (R dR)"),
        ("Curvas Fig. 4 (Paper vs. UNAL)", "Barrido f ∈ [0.02, 2.0] con pérdidas incluidas\nf = 0.25: Ideal κ = 4.915 vs. Gauss neto κ = 4.756"),
        ("Mapas Fig. 5 y factibilidad 3σ", "Sección eficaz σ, pureza η y disparos requeridos\nBrecha cuantitativa del láser Ti:Sapphire UNAL"),
    ]
    out_gap = 0.24
    out_w = (CONTENT_W_IN - 2 * out_gap) / 3.0
    out_y = 4.76
    out_h = 1.28

    for idx, (otitle, obody) in enumerate(outputs):
        ox = MARGIN_X_IN + idx * (out_w + out_gap)
        box = add_rect(slide, ox, out_y, out_w, out_h, NAVY, border_color=None, rounded=True, corner_radius=0.10)
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.16)
        tf.margin_right = Inches(0.16)

        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.space_after = Pt(5.0)
        populate_paragraph(p0, otitle, font_name=FONT_BODY, size_pt=13.0, color=AMBER, bold=True)

        for ln in obody.split("\n"):
            p = tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            p.space_after = Pt(2.0)
            populate_paragraph(p, ln, font_name=FONT_BODY, size_pt=10.8, color=WHITE)

    add_rect(slide, MARGIN_X_IN, 6.24, CONTENT_W_IN, 0.62, ICE_ALT, border_color=BORDER_SLATE, border_pt=0.75, rounded=True, corner_radius=0.08)
    add_textbox(
        slide,
        MARGIN_X_IN + 0.16,
        6.30,
        CONTENT_W_IN - 0.32,
        0.50,
        [
            TextRunSpec("Decisión de modelado: ", bold=True, color=NAVY),
            TextRunSpec(
                "se asume incidencia colimada sobre el espejo parabólico para no introducir aberraciones paraxiales inventadas; toda la física de apertura extrema se resuelve en la reflexión vectorial y la integral de Debye.",
                color=INK,
            ),
        ],
        font_name=FONT_BODY,
        size_pt=11.2,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(slide, 3)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~50 s]
Así queda el flujo completo de principio a fin.
A la izquierda entra el haz Ti:Sapphire colimado con relación cintura/radio w0/Rmax = 0.7 —ya sea con los parámetros del artículo a 1 petavatio o los de la UNAL a 13 kilovatios—. Pasa por un apodizador super-gaussiano de orden 8 que suaviza los bordes antes de reflejarse en el espejo parabólico.
En los pasos 3 y 4 aplicamos la reflexión vectorial local exacta y el Jacobiano parabólico para alimentar la cuadratura 3D de Debye, obteniendo tanto Ec como Bc.
La caja ámbar representa el punto de contrato: el field pack .npz con la grilla 3D compleja en unidades SI, la fase alineada y validación por esquema. Desde ahí, el módulo de partículas (caja turquesa) propaga electrones relativistas con el pusher de Vay y muestrea fotones QED en aproximación LCFA.
Con esto producimos tres bloques de resultados: la comparación con la Ecuación (13), las curvas de la Figura 4 —donde a f = 0.25 el gaussiano neto alcanza 4.756 frente a 4.915 del ideal, solo 3.3% menos— y los mapas de detección 3σ de la Figura 5.""",
    )


def build_slide_4_physics(prs: Presentation) -> None:
    """Slide 4: Detailed optics module physics (reflection, LP/CP, losses, conservation)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Física del módulo óptico: reflexión, polarización y pérdidas",
        "Implementación no paraxial en src/optics/focus.py, gaussian.py, sweep.py y cli.py",
    )

    left_w = 6.35
    right_x = MARGIN_X_IN + left_w + 0.28
    right_w = CONTENT_W_IN - left_w - 0.28

    add_accent_card(
        slide,
        MARGIN_X_IN,
        1.32,
        left_w,
        1.78,
        "1. Espejo parabólico exacto (focus.py)",
        [
            "Mapeo radial exacto entre el disco incidente y el ángulo polar de enfoque:  r(θ) = tan(θ/2) / tan(θ_{max}/2).",
            "Reflexión local sin aproximación paraxial:  E^{p} = E − 2(E·N)N, donde N es la normal del paraboloide.",
            "Jacobiano geométrico de amplitud 2 / (1 + cos θ): válido incluso para apertura extrema f < 0.25 (θ < π).",
        ],
        accent_color=STEEL,
        heading_pt=13.3,
        body_pt=11.1,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_accent_card(
        slide,
        MARGIN_X_IN,
        3.22,
        left_w,
        1.78,
        "2. Polarización lineal (LP) vs. circular (CP)",
        [
            [
                TextRunSpec("z-lineal (LP): ", bold=True, color=NAVY),
                TextRunSpec("E ∥ +ẑ  y  B ∥ −x̂ para el láser hacia −ŷ; así E + v×B suma constructivamente sobre el electrón (+ŷ)."),
            ],
            [
                TextRunSpec("Circular (CP): ", bold=True, color=NAVY),
                TextRunSpec("superposición coherente E_{ff}^{(z)} + i·E_{ff}^{(x)} con amplitud instantánea rotatoria constante E_{0}/√2."),
            ],
            "La alineación de fase prioriza E_{z} para igualar la referencia t = 0 entre LP y CP.",
        ],
        accent_color=TEAL,
        heading_pt=13.3,
        body_pt=11.1,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_accent_card(
        slide,
        MARGIN_X_IN,
        5.12,
        left_w,
        1.76,
        "3. Pérdidas de transmisión en κ_{eff} (sweep.py / cli.py)",
        [
            "La eficiencia total es  T_{total} = T_{apertura} · T_{apodizador} = 0.9831 · 0.9820 = 96.54%.",
            "Al escalar la potencia efectiva en el foco por T_{total}, la amplitud del campo y κ_{eff} escalan con √T_{total}.",
            "Con --account-for-losses activo por defecto, 1.00 PW en fuente entrega 9.654×10^{14} W en la región focal.",
        ],
        accent_color=AMBER,
        heading_pt=13.3,
        body_pt=11.1,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_accent_card(
        slide,
        right_x,
        1.32,
        right_w,
        2.62,
        "Auto-consistencia analítica (ideal_far_field)",
        [
            "Al inyectar la distribución ideal teórica de la Ec. (13):",
            [TextRunSpec("I^{p}(R) ∝ [ (R / 2L)^{2} + 1 ]^{−4}", bold=True, color=AMBER)],
            "a través de la misma función mirror_reflection_far_field que usa el haz gaussiano, se recupera exactamente el campo lejano bidipolar analítico (bi_dipole_far_field).",
            [
                TextRunSpec("Solapamiento normalizado |⟨E_{bi} | E_{ideal}⟩| = 1.00000000", bold=True, color=WHITE),
                TextRunSpec(" en LP y CP."),
            ],
        ],
        bg_color=NAVY,
        accent_color=AMBER,
        accent_side="top",
        heading_color=AMBER,
        body_color=SUB_ICE,
        heading_pt=13.8,
        body_pt=11.5,
        space_after_pt=5.5,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_accent_card(
        slide,
        right_x,
        4.08,
        right_w,
        2.80,
        "Síntesis de B_{c} y flujo esperado con signo",
        [
            [
                TextRunSpec("B_{c} en Debye: ", bold=True, color=NAVY),
                TextRunSpec("se acumula en paralelo con E_{c} vía B_{ff}(n) = (1/c)(n × E_{ff}(n)), verificado contra (i/ω)∇×E_{c}."),
            ],
            [
                TextRunSpec("Corrección de flujo para f < 0.25: ", bold=True, color=NAVY),
                TextRunSpec("la integral de Poynting ∫ S_{y} dx dz en y = 0 siempre es con signo. Lo corregido en expected_net_y_flux fue el valor esperado objetivo, ponderando cada haz de rayos por signo(n_{y})."),
            ],
            [
                TextRunSpec("Error relativo de potencia: ", bold=True, color=NAVY),
                TextRunSpec("1.50% en grilla 64^{3} (muy por debajo del umbral 10% exigido por load_field_pack)."),
            ],
        ],
        bg_color=ICE,
        accent_color=TEAL,
        accent_side="top",
        heading_color=NAVY,
        body_color=INK,
        heading_pt=13.5,
        body_pt=11.2,
        space_after_pt=5.5,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(slide, 4)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~55 s]
Aquí resumimos la física dentro de src/optics.
Primero, en focus.py mapeamos cada radio R del espejo parabólico al ángulo polar θ y aplicamos la reflexión local exacta E − 2(E·N)N con su Jacobiano 2/(1 + cos θ), válido incluso para f < 0.25.
Segundo, además de la polarización z-lineal, implementamos polarización circular como la superposición compleja E_z + i E_x. Mientras el campo lineal oscila hasta cero cada medio ciclo, el campo circular rota con envolvente constante E_0/√2, alineando la fase sobre E_z para tener el mismo t = 0 de referencia.
Tercero, las pérdidas por apertura y apodizador dejan pasar el 96.54% de la potencia; esto reduce la amplitud focal en raíz de T y se incluye por defecto en κ_eff.
A la derecha vemos las dos verificaciones clave: al pasar la Ec. 13 por el espejo recuperamos bi_dipole_far_field con solapamiento 1.00000000; y en el plano focal y = 0, donde la integral de Poynting siempre lleva signo, corregimos la potencia neta esperada ponderando cada rayo por signo(n_y) cuando f < 0.25, con solo 1.50% de error numérico.""",
    )


def build_slide_5_eq13(prs: Presentation) -> None:
    """Slide 5: Eq. (13) incident profile validation and area-weighted metrics."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Validación Ec. (13): perfil incidente y eficiencia del apodizador",
        "Comparación entre perfil ideal bidipolar y haz gaussiano apodizado (f = 0.25, w_{0}/R_{max} = 0.7, m = 8)",
    )

    add_rect(slide, MARGIN_X_IN, 1.30, 7.62, 5.52, WHITE, border_color=BORDER_SLATE, border_pt=0.9, rounded=True, corner_radius=0.03)
    add_fitted_picture(slide, "06_perfil_incidente_eq13.png", MARGIN_X_IN + 0.08, 1.36, 7.46, 4.92)
    add_textbox(
        slide,
        MARGIN_X_IN + 0.14,
        6.30,
        7.34,
        0.46,
        "Gráfica normalizada al pico I^{p}(0) = 1 (RMSE_{área} = 0.059). Las métricas del recuadro normalizan ambos perfiles a potencia total unitaria (∫ I R dR = 1).",
        font_name=FONT_BODY,
        size_pt=10.4,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    right_x = MARGIN_X_IN + 7.82
    right_w = CONTENT_W_IN - 7.82
    tile_gap = 0.16
    tile_w = (right_w - tile_gap) / 2.0
    tile_h = 1.24

    kpis = [
        ("Correlación r", "0.9998", "Ponderada por área R dR", STEEL, ICE, NAVY, INK),
        ("RMSE (pot. unit.)", "0.545", "MSE = 0.297 · 27.3% rel.", AMBER, ICE, NAVY, INK),
        ("T_{apertura}", "98.31%", "Potencia dentro de R_{max}", TEAL, ICE, NAVY, INK),
        ("T_{total}", "96.54%", "T_{apod} = 98.20% (m = 8)", AMBER, NAVY, AMBER, WHITE),
    ]

    for idx, (lbl, val, sub, bar_c, bg_c, val_c, sub_c) in enumerate(kpis):
        col = idx % 2
        row = idx // 2
        tx = right_x + col * (tile_w + tile_gap)
        ty = 1.30 + row * (tile_h + 0.16)
        add_rect(
            slide,
            tx,
            ty,
            tile_w,
            tile_h,
            bg_c,
            border_color=BORDER_SLATE if bg_c == ICE else None,
            border_pt=0.8,
            rounded=True,
            corner_radius=0.08,
        )
        add_rect(slide, tx + 0.10, ty + 0.03, tile_w - 0.20, 0.06, bar_c)
        add_textbox(
            slide,
            tx + 0.10,
            ty + 0.15,
            tile_w - 0.20,
            0.26,
            lbl,
            font_name=FONT_BODY,
            size_pt=11.0,
            color=MUTED_LIGHT if bg_c == NAVY else MUTED,
            bold=True,
            align=PP_ALIGN.CENTER,
        )
        add_textbox(
            slide,
            tx + 0.08,
            ty + 0.42,
            tile_w - 0.16,
            0.46,
            val,
            font_name=FONT_TITLE,
            size_pt=24.0,
            color=val_c,
            bold=True,
            align=PP_ALIGN.CENTER,
        )
        add_textbox(
            slide,
            tx + 0.08,
            ty + 0.90,
            tile_w - 0.16,
            0.26,
            sub,
            font_name=FONT_BODY,
            size_pt=9.8,
            color=sub_c,
            align=PP_ALIGN.CENTER,
        )

    add_accent_card(
        slide,
        right_x,
        4.10,
        right_w,
        2.72,
        "Normalización a potencia unitaria y área R dR",
        [
            [
                TextRunSpec("¿Por qué RMSE = 0.545 si las curvas se ven tan cercanas? ", bold=True, color=NAVY),
                TextRunSpec("La gráfica normaliza por I(0) = 1 (RMSE = 0.059), pero comparison.py normaliza cada perfil a potencia total unitaria (∫ I R dR = 1). Al ser más estrecho, el haz gaussiano concentra más energía en el eje (pico 8.46 vs. 6.86): el 72% del error cuadrático ocurre en r < 0.5."),
            ],
            [
                TextRunSpec("Óptimo w_{0}/R_{max} = 0.7 (en f = 0.25): ", bold=True, color=NAVY),
                TextRunSpec("equilibra truncamiento de borde vs. sub-iluminación del espejo para maximizar κ_{eff,neto} ≈ 4.756 (64^{3})."),
            ],
        ],
        accent_color=AMBER,
        heading_pt=12.8,
        body_pt=10.6,
        space_after_pt=5.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(slide, 5)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~50 s]
Para comparar cuantitativamente nuestro haz gaussiano apodizado frente al perfil ideal de la Ecuación (13), evaluamos las métricas ponderadas por área de disco 2π R dR en comparison.py.
Vale la pena aclarar dos normalizaciones: en la gráfica de la izquierda ambas curvas están escaladas a su pico central I(0) = 1, donde se ve una coincidencia muy cercana (RMSE = 0.059 y correlación r = 0.9998). Sin embargo, para comparar perfiles a igual potencia incidente, comparison.py normaliza ambos a integral ∫ I R dR = 1. Al caer más rápido hacia el borde, el haz gaussiano concentra más potencia cerca del eje central (pico 8.46 frente a 6.86 del ideal), de modo que el 72% del error cuadrático ponderado proviene de r < 0.5, dando RMSE = 0.545 (27.3% relativo).
Por otro lado, el truncamiento de apertura y el apodizador m = 8 apenas absorben 3.46%, dejando T_total = 96.54%, y w0/Rmax = 0.7 maximiza κ efectivo precisamente para f = 0.25.""",
    )


def build_slide_6_debye_npz(prs: Presentation) -> None:
    """Slide 6: 3D Debye focal field & .npz contract metrics."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Síntesis Debye 3D: campo focal vectorial y contrato .npz",
        "Comparación en el plano focal y = 0 (1 PW nominal, λ_{0} = 0.8 μm, 5 ciclos = 13.34 fs, f = 0.25, grilla 64^{3})",
    )

    add_rect(slide, MARGIN_X_IN, 1.28, CONTENT_W_IN, 4.02, WHITE, border_color=BORDER_SLATE, border_pt=0.9, rounded=True, corner_radius=0.03)
    add_fitted_picture(slide, "01_campo_focal_xz.png", MARGIN_X_IN + 0.16, 1.34, CONTENT_W_IN - 0.32, 3.88)

    cards = [
        (
            "Ideal LP (1 PW sin pérdidas)",
            [
                [TextRunSpec("a_{max} = 517.7", bold=True, color=NAVY)],
                "χ_{max} / GeV = 6.145",
                "|E(0,0)| = 2.08 × 10^{15} V/m",
                "Referencia teórica Ec. (13)",
            ],
            ICE,
            STEEL,
            NAVY,
            INK,
        ),
        (
            "Gaussiano LP (post-T = 96.5%)",
            [
                [TextRunSpec("a_{max} = 500.8 (−3.3%)", bold=True, color=NAVY)],
                "χ_{max} / GeV = 5.945",
                "|E(0,0)| = 2.01 × 10^{15} V/m",
                "Potencia efectiva: 9.65 × 10^{14} W",
            ],
            ICE,
            AMBER,
            NAVY,
            INK,
        ),
        (
            "Gaussiano CP (post-T = 96.5%)",
            [
                [TextRunSpec("a_{max} = 354.1 (× 1/√2)", bold=True, color=NAVY)],
                "χ_{max} / GeV = 4.204",
                "|E| instantáneo rotatorio constante",
                "Sin cruces por cero del campo",
            ],
            ICE,
            TEAL,
            NAVY,
            INK,
        ),
        (
            "Contrato .npz (schema.json)",
            [
                [TextRunSpec("E_{c}, B_{c} (N_{f}, 3, 64, 64, 64)", bold=True, color=AMBER)],
                "Tipo complex128 en unidades SI",
                "Fase global alineada en pico E_{z}",
                "Error flujo Poynting: 1.50%",
            ],
            NAVY,
            AMBER,
            AMBER,
            WHITE,
        ),
    ]

    gap = 0.20
    cw = (CONTENT_W_IN - 3 * gap) / 4.0
    cy = 5.44
    ch = 1.48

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
            heading_color=h_col,
            body_color=b_col,
            heading_pt=12.0,
            body_pt=10.6,
            space_after_pt=2.5,
            valign=MSO_ANCHOR.MIDDLE,
        )

    add_footer(slide, 6)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~45 s]
Al propagar los perfiles al foco mediante la cuadratura vectorizada de Debye en 3D obtenemos el campo focal que ven en la parte superior: a la izquierda el perfil ideal Sheppard-Larkin y a la derecha el gaussiano realista apodizado. Se observa que el punto focal sub-longitud de onda mantiene la estructura bidipolar, con un lóbulo central ligeramente más ancho en el caso realista.
En las tarjetas inferiores están los números exactos verificados para 1 PW nominal a f = 0.25: el modelo ideal alcanza a_max = 517.7 y un campo de 2.08×10¹⁵ V/m, mientras el gaussiano con pérdidas reales alcanza a_max = 500.8 (apenas 3.3% menos).
En polarización circular la amplitud instantánea se escala exactamente por 1/√2, bajando a_max a 354.1 pero manteniendo una magnitud rotatoria constante sin cruces por cero.
Todo esto queda empaquetado en un archivo .npz con Ec y Bc en complex128, unidades SI, fase global alineada y un error de conservación de flujo de Poynting de apenas 1.50%.""",
    )


def build_slide_7_fig4(prs: Presentation) -> None:
    """Slide 7: Fig. 4 reproduction across f in [0.02, 2.0] and Paper vs. UNAL."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Fig. 4: barrido de f-number (0.02–2.0) — Paper vs. UNAL",
        "Evolución de κ_{eff}(f) con pérdidas reales frente al límite bidipolar y contraste entre láser PW y Ti:Sapphire campus UNAL",
    )

    left_w = 6.22
    right_x = MARGIN_X_IN + left_w + 0.24
    right_w = CONTENT_W_IN - left_w - 0.24

    add_rect(slide, MARGIN_X_IN, 1.28, left_w, 4.10, WHITE, border_color=BORDER_SLATE, border_pt=0.85, rounded=True, corner_radius=0.03)
    add_fitted_picture(slide, "04_chi_vs_fnumber.png", MARGIN_X_IN + 0.06, 1.32, left_w - 0.12, 4.02)

    add_styled_table(
        slide,
        MARGIN_X_IN,
        5.48,
        left_w,
        [0.34, 0.34, 0.34, 0.34],
        [1.25, 1.45, 1.70, 1.82],
        ["f-number", "Apertura ζ", "κ Ideal (Ec. 13)", "κ Gauss neto (con T)"],
        [
            ["f = 0.02", "170.9°", "5.255", "1.397"],
            ["f = 0.25", "90.0°", "4.915", "4.754*"],
            ["f = 2.00", "14.3°", "1.120", "0.937"],
        ],
        header_pt=10.5,
        body_pt=10.5,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )

    add_rect(slide, right_x, 1.28, right_w, 2.48, WHITE, border_color=BORDER_SLATE, border_pt=0.85, rounded=True, corner_radius=0.03)
    add_fitted_picture(slide, "07_unal_vs_paper_comparison.png", right_x + 0.06, 1.32, right_w - 0.12, 2.40)

    add_accent_card(
        slide,
        right_x,
        3.88,
        right_w,
        2.96,
        "Hallazgos clave del barrido y comparación",
        [
            [
                TextRunSpec("Alineación con PDF Fig. 4: ", bold=True, color=NAVY),
                TextRunSpec("el barrido cubre f ∈ [0.02, 2.0]. El perfil ideal converge suavemente al límite bidipolar κ_{max} = 5.255 (*cuadratura de barrido 4.754 vs. 4.756 en grilla 64^{3})."),
            ],
            [
                TextRunSpec("¿Por qué cae el gaussiano a f < 0.15? ", bold=True, color=NAVY),
                TextRunSpec("Con w_{0}/R_{max} = 0.7 fijo, la Ec. (13) se estrecha como ~4f·R_{max} al bajar f; el haz gaussiano sobre-ilumina el borde enviando potencia hacia θ → 180° (donde el campo bidipolar se anula). Para w_{0}/R_{max} = 0.7, el óptimo está en f ≈ 0.15–0.25."),
            ],
            [
                TextRunSpec("Paper vs. UNAL (f = 0.25): ", bold=True, color=NAVY),
                TextRunSpec("Paper (1 PW, 13.3 fs) logra χ_{max}/GeV = 5.95 (2.01×10^{15} V/m); UNAL (13 kW, 170 fs) llega a 2.14×10^{−5}/GeV (7.25×10^{9} V/m), factor 2.8×10^{5} menor en campo."),
            ],
        ],
        bg_color=ICE,
        accent_color=STEEL,
        heading_pt=12.8,
        body_pt=10.5,
        space_after_pt=4.5,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(slide, 7)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~55 s]
En la Figura 4 del artículo se estudia cómo crece el parámetro κ efectivo al cerrar el f-number desde 2.0 hasta 0.02, es decir, de 14 grados hasta 171 grados de apertura.
La curva azul corresponde al perfil ideal de la Ec. (13) y converge al límite teórico bidipolar κ = 5.255. En naranja vemos el haz gaussiano realista en foco y en rojo con las pérdidas de transmisión T = 96.5% incluidas.
Noten un resultado muy instructivo: manteniendo fija la razón w0/Rmax = 0.7, la curva gaussiana cae bruscamente para f < 0.15. Esto sucede porque la distribución ideal se estrecha como ~4f·R_max al cerrar el paraboloide, mientras nuestro gaussiano sigue sobre-iluminando los anillos externos y enviando potencia hacia θ → 180°, donde la proyección del campo bidipolar tiende a cero. Así que con w0/Rmax = 0.7 fijo, el óptimo práctico se ubica en f ≈ 0.15–0.25.
A la derecha comparamos el láser de 1 PW (13.3 fs) contra el Ti:Sapphire de 13 kW (170 fs) de la UNAL: la misma forma geométrica κ(f), pero separada por un factor 2.8×10⁵ (~5.4 órdenes) en campo eléctrico.""",
    )


def build_slide_8_fig5(prs: Presentation) -> None:
    """Slide 8: QED Sec. V & Fig. 5 reproduction (LP vs CP)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Extensión QED (Sec. V): mapas de sección eficaz y pureza (Fig. 5)",
        "Impacto de polarización (LP vs. CP), degradación óptica y correcciones de auditoría en src/particles (N_{e} = 5000/punto)",
    )

    left_w = 7.28
    right_x = MARGIN_X_IN + left_w + 0.22
    right_w = CONTENT_W_IN - left_w - 0.22

    add_rect(slide, MARGIN_X_IN, 1.28, left_w, 5.56, WHITE, border_color=BORDER_SLATE, border_pt=0.85, rounded=True, corner_radius=0.03)
    add_fitted_picture(slide, "08_fig5_lp_cp.png", MARGIN_X_IN + 0.08, 1.32, left_w - 0.16, 5.14)
    add_textbox(
        slide,
        MARGIN_X_IN + 0.12,
        6.48,
        left_w - 0.24,
        0.32,
        "(a) Arriba: Polarización lineal LP — log_{10}(σ/cm^{2}) y pureza η (%).   (b) Abajo: Polarización circular CP.",
        font_name=FONT_BODY,
        size_pt=10.0,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    add_accent_card(
        slide,
        right_x,
        1.28,
        right_w,
        1.78,
        "Correcciones de auditoría en src/particles",
        [
            [TextRunSpec("Prefactor LCFA: ", bold=True, color=NAVY), TextRunSpec("se eliminó un factor espurio 2/3 en la tasa diferencial (sube 1.5× y corrige el límite asintótico de 5π/3 a 5π/2).")],
            [TextRunSpec("Cola inversa-CDF: ", bold=True, color=NAVY), TextRunSpec("tabla inversa en grilla t = −ln(1 − q) integrada desde alta energía.")],
            [TextRunSpec("Pérdidas pequeñas: ", bold=True, color=NAVY), TextRunSpec("acumulación ponderada en lugar de descarte silencioso.")],
        ],
        accent_color=TEAL,
        heading_pt=12.6,
        body_pt=10.3,
        space_after_pt=3.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_textbox(
        slide,
        right_x,
        3.16,
        right_w,
        0.28,
        "Resultados a 100 TW, 10 GeV, 5 ciclos (f = 0.25)",
        font_name=FONT_BODY,
        size_pt=11.3,
        color=NAVY,
        bold=True,
        margin_lr_in=0.0,
        margin_tb_in=0.0,
    )

    add_styled_table(
        slide,
        right_x,
        3.46,
        right_w,
        [0.34, 0.34, 0.34, 0.34, 0.34],
        [1.22, 1.30, 0.92, 1.29],
        ["Escenario", "σ (cm^{2})", "Pureza η", "Disparos 3σ"],
        [
            ["Ideal LP", "1.84 × 10^{−12}", "16.9%", "~430"],
            ["Gauss LP", "1.77 × 10^{−12}", "13.1%", "~737*"],
            ["Ideal CP", "1.72 × 10^{−11}", "59.4%", "~3.7"],
            ["Gauss CP", "1.51 × 10^{−11}", "49.5%", "~6.1"],
        ],
        header_pt=10.3,
        body_pt=10.3,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )

    add_accent_card(
        slide,
        right_x,
        5.28,
        right_w,
        1.56,
        "Conclusión física: ventaja de CP y dispersión MC",
        [
            [
                TextRunSpec("CP mejora pureza: ", bold=True, color=AMBER),
                TextRunSpec("alcanza η ≈ 49.5% a 100 TW y ≈ 100% a 1 PW (~95 disparos 3σ: sube frente a 6.1 porque a 1 PW los electrones radian energía antes del pico). *Con N_{e}=5000 por corrida Monte Carlo, el factor ~1.7× (LP) es indicativo frente a la varianza estadística."),
            ],
        ],
        bg_color=NAVY,
        accent_color=AMBER,
        accent_side="left",
        heading_color=AMBER,
        body_color=WHITE,
        heading_pt=12.0,
        body_pt=10.0,
        space_after_pt=2.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(slide, 8)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~55 s]
Pasando del campo focal a la señal de partículas en la Sección V, aquí reproducimos los mapas de la Figura 5 con los campos gaussianos realistas en polarización lineal (arriba, a) y circular (abajo, b), tras aplicar las tres correcciones críticas de nuestra auditoría en src/particles: en particular, eliminamos un factor 2/3 espurio en la tasa diferencial LCFA —lo que elevó la tasa 1.5× y corrigió su límite asintótico de 5π/3 a 5π/2—, usamos tabla inversa-CDF sobre grilla −ln(1−q) e integramos pérdidas pequeñas en modo ponderado.
La tabla muestra el caso de 100 TW y 10 GeV: en LP la pureza η baja de 16.9% a 13.1% y los disparos pasan de ~430 a ~737 (una razón ~1.7× que debe leerse como indicativa dada la dispersión Monte Carlo entre corridas de 5000 macro-electrones).
En contraste, CP eleva η a 49.5% y reduce el umbral 3σ a solo ~6.1 disparos; y a 1 PW alcanza η ≈ 100% con ~95 disparos (sube respecto a 100 TW porque a 1 PW los electrones pierden energía antes del pico focal).""",
    )


def build_slide_9_feasibility(prs: Presentation) -> None:
    """Slide 9: UNAL Campus laser SFQED feasibility gap heatmap."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Factibilidad SFQED: brecha del láser Ti:Sapphire UNAL",
        "Panel A: χ_{max}/2 en (ε, P) · Panel B: disparos 3σ (CP) · Panel C1: sintonía 390–1040 nm · Panel C2: jitter temporal",
    )

    left_w = 7.48
    right_x = MARGIN_X_IN + left_w + 0.22
    right_w = CONTENT_W_IN - left_w - 0.22

    add_rect(slide, MARGIN_X_IN, 1.28, left_w, 5.56, WHITE, border_color=BORDER_SLATE, border_pt=0.85, rounded=True, corner_radius=0.03)
    add_fitted_picture(slide, "09_factibilidad_unal.png", MARGIN_X_IN + 0.08, 1.32, left_w - 0.16, 5.14)
    add_textbox(
        slide,
        MARGIN_X_IN + 0.12,
        6.48,
        left_w - 0.24,
        0.32,
        "Marcadores — Panel A: UNAL 13 kW en rojo (★ 1 GeV, ▲ 10 GeV) · Panel B: Paper 100 TW (★) y LUXE (■).",
        font_name=FONT_BODY,
        size_pt=9.8,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    add_accent_card(
        slide,
        right_x,
        1.28,
        right_w,
        1.32,
        "Brecha en potencia láser (χ_{max}/2 = 1)",
        [
            [TextRunSpec("8.70 × 10^{7}×", bold=True, size_pt=21.0, color=AMBER, font_name=FONT_TITLE), TextRunSpec("  a ε = 10 GeV (≈ 1.13 TW)", color=WHITE, size_pt=11.5)],
            [TextRunSpec("8.70 × 10^{9}×", bold=True, size_pt=13.5, color=SUB_ICE), TextRunSpec("  si el electrón tiene ε = 1 GeV", color=SUB_ICE, size_pt=11.0)],
        ],
        bg_color=NAVY,
        accent_color=AMBER,
        heading_color=MUTED_LIGHT,
        body_color=WHITE,
        heading_pt=11.5,
        body_pt=11.5,
        space_after_pt=3.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_accent_card(
        slide,
        right_x,
        2.72,
        right_w,
        1.24,
        "Energía requerida a P = 13 kW (f = 0.25)",
        [
            [TextRunSpec("ε_{req} = 93.3 TeV", bold=True, size_pt=21.0, color=WHITE, font_name=FONT_TITLE)],
            [TextRunSpec("Evaluada a κ_{neto} = 4.756 (muy sobre 1 TeV)", color=WHITE, size_pt=10.8)],
        ],
        bg_color=TEAL,
        accent_color=NAVY,
        heading_color=SUB_ICE,
        body_color=WHITE,
        heading_pt=11.5,
        body_pt=11.0,
        space_after_pt=2.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_accent_card(
        slide,
        right_x,
        4.08,
        right_w,
        2.76,
        "¿Alcanza con sintonía o mejor óptica?",
        [
            [
                TextRunSpec("Sintonía λ_{0} (Panel C1): ", bold=True, color=NAVY),
                TextRunSpec("bajar de 800 nm a 390 nm gana solo "),
                TextRunSpec("2.05×", bold=True, color=NAVY),
                TextRunSpec(" en χ_{max} (2.14×10^{−5} → 4.40×10^{−5} /GeV; aún exige 45.5 TeV)."),
            ],
            [
                TextRunSpec("Jitter temporal (Panel C2): ", bold=True, color=NAVY),
                TextRunSpec("un desajuste σ_{Δt} / τ_{FWHM} = 1 reduce en ~55% la fracción de alto χ."),
            ],
            [
                TextRunSpec("Conclusión: ", bold=True, color=NAVY),
                TextRunSpec("a 13 kW, σ queda bajo el piso numérico (η no definida). Aunque ≈ 1.1 TW cruzan χ_{max}/2 = 1 a 10 GeV, lograr detección 3σ limpia en decenas de disparos exige el régimen ~100 TW–1 PW (Paper o LUXE)."),
            ],
        ],
        bg_color=ICE,
        accent_color=STEEL,
        heading_pt=12.6,
        body_pt=10.4,
        space_after_pt=4.5,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(slide, 9)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~55 s]
Finalmente evaluamos si optimizando el espejo parabólico el láser Ti:Sapphire de la UNAL (13 kW, 170 fs) podría observar señal SFQED.
En el Panel A la línea negra gruesa marca χ_max / 2 = 1, y los dos marcadores rojos en la zona azul inferior muestran al láser UNAL a 1 y 10 GeV. Como χ escala como √P · ε, necesitaríamos 8.7×10⁷ veces más potencia —alrededor de 1.13 TW— para apenas cruzar el umbral a 10 GeV, o bien electrones de 93.3 TeV manteniendo fijos los 13 kW a f = 0.25. Y para obtener una señal limpia con alta pureza en decenas de disparos, como muestra el Panel B, hay que operar en la zona de ~100 TW a 1 PW (como Paper o LUXE).
En el Panel C1 verificamos la sintonización hasta 390 nm: como χ ∝ 1/λ₀ a potencia fija, reducir la longitud de onda apenas multiplica la señal por 2.05×. Y el Panel C2 muestra que el jitter temporal reduce aún más la fracción de alto χ. Así, a 13 kW la sección eficaz queda por debajo del piso numérico de detección.""",
    )


def build_slide_10_summary(prs: Presentation) -> None:
    """Slide 10: Project development summary table & limitations."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "Balance de desarrollo: logros, validación y limitaciones",
        "Cumplimiento de objetivos planteados frente a la implementación final verificada",
    )

    add_styled_table(
        slide,
        MARGIN_X_IN,
        1.30,
        CONTENT_W_IN,
        [0.42, 0.68, 0.68, 0.68, 0.68, 0.68],
        [3.15, 5.18, 3.90],
        ["Objetivo del proyecto", "Implementación final", "Evidencia / Métrica verificada"],
        [
            [
                "1. Haz Ti:Sapphire y perfil Ec. (13)",
                "gaussian.py + espejo parabólico exacto (w_{0}/R_{max} = 0.7, m = 8)",
                "r = 0.9998 · RMSE = 0.545 (pot. unit.) · T_{total} = 96.54%",
            ],
            [
                "2. Campo focal no paraxial y Fig. 4",
                "Solver vectorial no paraxial (LP y CP) y barrido f ∈ [0.02, 2.0]",
                "f = 0.25: Ideal κ = 4.915 · Gauss κ_{neto} = 4.756",
            ],
            [
                "3. Contrato de datos y conservación",
                "Field packs .npz (SI) + schema.json + flujo esperado con signo",
                "Error Poynting 1.50% (64^{3}) · 55/55 pruebas pasan",
            ],
            [
                "4. Extensión QED (Sec. V y Fig. 5)",
                "Pusher Vay + LCFA corregido + estadística de disparos 3σ",
                "CP 100 TW: η ≈ 49.5% (~6.1 disp.) · 1 PW: η ≈ 100% (~95)",
            ],
            [
                "5. Evaluación láser campus UNAL",
                "Preset --preset unal + mapa de factibilidad (ε, P, λ_{0}, Δt)",
                "Brecha 8.70×10^{7}× (10 GeV) · σ bajo piso numérico a 13 kW",
            ],
        ],
        header_pt=12.0,
        body_pt=11.0,
    )

    add_accent_card(
        slide,
        MARGIN_X_IN,
        5.32,
        CONTENT_W_IN,
        1.58,
        "Limitaciones asumidas y trabajo futuro",
        [
            [
                TextRunSpec("1. Incidencia colimada pre-espejo: ", bold=True, color=NAVY),
                TextRunSpec("no se modeló propagación paraxial ni aberraciones de frente de onda antes del paraboloide (extensible vía FFT 2D hacia mirror_reflection_far_field)."),
            ],
            [
                TextRunSpec("2. Régimen LCFA (a_{0} ≫ 1): ", bold=True, color=NAVY),
                TextRunSpec("no incluye creación de pares e^{+}e^{−} Breit–Wheeler ni correcciones fuera de la aproximación localmente constante."),
            ],
            [
                TextRunSpec("3. Partículas independientes: ", bold=True, color=NAVY),
                TextRunSpec("se desprecian efectos colectivos, carga espacial y reacción del haz sobre el pulso láser."),
            ],
        ],
        bg_color=ICE,
        accent_color=STEEL,
        accent_side="left",
        heading_pt=12.8,
        body_pt=10.8,
        space_after_pt=3.0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_footer(slide, 10)
    set_speaker_notes(
        slide,
        """[Tiempo sugerido: ~45 s]
Para cerrar, esta tabla resume la correspondencia entre los objetivos planteados al inicio del curso y lo que finalmente desarrollamos y verificamos en el repositorio.
Logramos modelar el sistema óptico real más allá de la aproximación paraxial, validar cuantitativamente la Ecuación (13) con ponderación por área, reproducir la Figura 4 en todo el rango f = 0.02 a 2.0, extender el solver a polarización circular y acoplarlo de forma robusta al simulador QED para reproducir la Figura 5 y diagnosticar la brecha de factibilidad del láser UNAL. Todo el flujo está cubierto por 55 pruebas automatizadas y una auditoría física independiente.
Como limitaciones explícitas —y posibles extensiones futuras— quedan el modelado de aberraciones de fase antes del espejo mediante propagación angular 2D, la creación de pares Breit–Wheeler en régimen extremo y los efectos colectivos del haz. Muchas gracias.""",
    )


def build_presentation() -> Path:
    """Create and save the full 10-slide presentation."""
    validate_inputs()
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)

    build_slide_1_cover(prs)
    build_slide_2_architecture(prs)
    build_slide_3_pipeline(prs)
    build_slide_4_physics(prs)
    build_slide_5_eq13(prs)
    build_slide_6_debye_npz(prs)
    build_slide_7_fig4(prs)
    build_slide_8_fig5(prs)
    build_slide_9_feasibility(prs)
    build_slide_10_summary(prs)

    OUTPUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PPTX))
    return OUTPUT_PPTX


def verify_structure(pptx_path: Path) -> None:
    """Reopen generated PPTX and validate slide count, notes, and shape bounds."""
    prs = Presentation(str(pptx_path))
    if len(prs.slides) != 10:
        raise AssertionError(f"Expected 10 slides, found {len(prs.slides)}")

    max_x = Inches(SLIDE_W_IN + 0.02)
    max_y = Inches(SLIDE_H_IN + 0.02)
    for idx, slide in enumerate(prs.slides, start=1):
        notes_text = slide.notes_slide.notes_text_frame.text.strip()
        if not notes_text:
            raise AssertionError(f"Slide {idx} is missing speaker notes.")
        for shape in slide.shapes:
            if shape.left < -Inches(0.02) or shape.top < -Inches(0.02):
                raise AssertionError(f"Slide {idx} shape '{shape.name}' starts out of bounds.")
            if shape.left + shape.width > max_x or shape.top + shape.height > max_y:
                raise AssertionError(
                    f"Slide {idx} shape '{shape.name}' exceeds canvas bounds: "
                    f"right={(shape.left + shape.width)/914400:.2f}, "
                    f"bottom={(shape.top + shape.height)/914400:.2f}"
                )
    print(f"Verified {pptx_path.name}: {len(prs.slides)} slides, all bounds & speaker notes OK.")


if __name__ == "__main__":
    out = build_presentation()
    verify_structure(out)
