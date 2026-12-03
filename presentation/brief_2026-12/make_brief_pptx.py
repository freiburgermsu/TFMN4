#!/usr/bin/env python
"""make_brief_pptx.py -- the December 2026 brief deck of the TFMN4 / verAB competition analysis, as a PowerPoint
file in the style of the salterns, EmilyKin and codiffusion_bioreactor briefs (same palette, Cambria headings
over Calibri, one figure per slide with stat cards beside it, a sources footer, and the explanation in the
speaker notes).

It covers the system and the data, the models and their math, the results in the order they were obtained
(WGS, amplicon, LIMS re-analysis, community unmixing), the biology they support, and what to measure next. The
numbers on the slides are read from figure_data.json, which make_brief_figures.py computes from the
repository's result files (run it first). The formatting and layout helpers below are copied verbatim from
salterns/presentation/brief_2026-12/make_brief_pptx.py (which took them from the prFBA and codiffusion decks).

  ~/Documents/py_venv/bin/python presentation/brief_2026-12/make_brief_figures.py
  ~/Documents/py_venv/bin/python presentation/brief_2026-12/make_brief_pptx.py
  -> presentation/brief_2026-12/tfmn4_brief_2026-12.pptx
"""
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "tfmn4_brief_2026-12.pptx")
FD = json.load(open(os.path.join(HERE, "figure_data.json")))
MAN = json.load(open(os.path.join(ROOT, "lims_data", "manifest.json")))

def r2(lo_hi, unit=""):
    """'a–b' from a [lo, hi] pair, without decimals where they are zero."""
    def f(v):
        return f"{v:,.0f}" if float(v).is_integer() else f"{v:,}"
    lo, hi = lo_hi
    return (f(lo) if lo == hi else f"{f(lo)}–{f(hi)}") + unit


def span(lo_hi):
    """'−24 to 41': a range that crosses zero, with a true minus sign."""
    f = lambda v: f"{v:,.0f}".replace("-", "−")
    return f"{f(lo_hi[0])} to {f(lo_hi[1])}"


def hu(v):
    """Round half up (Python's format rounds 60.5 to 60)."""
    return int(v + 0.5)


def pct(v, nd=0):
    return f"{100 * v:.{nd}f} %"



L, D, DS, SW, WS, MU = FD["library"], FD["data"], FD["design"], FD["sweeps"], FD["wgs_s"], FD["mu"]
AL, AS, S12, SEG, CN, CO = FD["alleles"], FD["assay"], FD["s12"], FD["seg"], FD["cn"], FD["conc"]
FL, UX, JT = FD["flags"], FD["unmix"], FD["joint"]
INDEP = ["TFMN4_methoxybenzoate_ACN3788_amplicon", "TFMN7_methoxybenzoate_ACN3788_amplicon",
         "TFMN7_guaiacol_ACN3788_amplicon", "TFMN7_guaiacol_ACN3882_amplicon",
         "TFMN7_isovanillate_ACN3788_amplicon", "TFMN7_veratrate_ACN3788_amplicon"]
SHORTN = {"TFMN4_methoxybenzoate_ACN3788_amplicon": "TFMN4 · 4MXB",
          "TFMN4_methoxybenzoate_ACN3788_wgs": "TFMN4 · 4MXB · WGS",
          "TFMN7_methoxybenzoate_ACN3788_amplicon": "TFMN7 · 4MXB (sub-libs)",
          "TFMN7_guaiacol_ACN3788_amplicon": "TFMN7 · guaiacol",
          "TFMN7_guaiacol_ACN3882_amplicon": "TFMN7 · guaiacol · ACN3882",
          "TFMN7_isovanillate_ACN3788_amplicon": "TFMN7 · isovanillate",
          "TFMN7_veratrate_ACN3788_amplicon": "TFMN7 · veratrate"}
OD_ROWS = [d["od_rows"] for d in MAN["barcode_datasets"]]
ENVR2 = [D["envs"][k]["global_r2"] for k in INDEP]
MINRICH = min(D["envs"][k]["rich_last"] for k in ("TFMN7_isovanillate_ACN3788_amplicon",
                                                  "TFMN7_veratrate_ACN3788_amplicon"))

# ------------------------------------------------ palette and type (prFBA make_deck.py)
INK = RGBColor(0x10, 0x29, 0x2E)
DEEP = RGBColor(0x05, 0x34, 0x3D)
CARD_DARK = RGBColor(0x0A, 0x4A, 0x55)
TEAL = RGBColor(0x02, 0x80, 0x90)
SEAFOAM = RGBColor(0x00, 0xA8, 0x96)
MINT = RGBColor(0x02, 0xC3, 0x9A)
AMBER = RGBColor(0xE8, 0x87, 0x1A)
AMBER_TXT = RGBColor(0xC9, 0x6E, 0x0A)
MUTED = RGBColor(0x5B, 0x71, 0x79)
LIGHT = RGBColor(0xEF, 0xF5, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PAPER = RGBColor(0xFA, 0xFC, 0xFC)            # content-slide background, the charts' own
PALE_MINT = RGBColor(0xCF, 0xE3, 0xE3)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5
M = 0.6
TITLE_Y, TITLE_H = 0.42, 0.85
BODY_TOP = 1.5


# ------------------------------------------------ helpers (prFBA make_deck.py)
def textbox(slide, x, y, w, h, *, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    return tf


def para(tf, text, *, size=15, bold=False, color=INK, font=BODY, space_after=6,
         align=PP_ALIGN.LEFT, italic=False, first=False, line=None):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    if line:
        p.line_spacing = line
    r = p.add_run()
    r.text = text
    f = r.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, font
    f.color.rgb = color
    return p


def rect(slide, x, y, w, h, fill, *, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None, adj=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            s.adjustments[0] = adj
        except (IndexError, AttributeError):
            pass
    s.text_frame.word_wrap = True
    s.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    return s


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def background(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def title(slide, text, *, sub=None, dark=False):
    tf = textbox(slide, M, TITLE_Y, W - 2 * M, TITLE_H)
    para(tf, text, size=30, bold=True, color=WHITE if dark else INK, font=HEAD, first=True, space_after=2)
    if sub:
        para(tf, sub, size=13.5, color=MINT if dark else MUTED, space_after=0)


def stat(slide, x, y, w, value, label, *, color=TEAL, vsize=28, h=1.45, tint=LIGHT, label_color=MUTED,
         label_size=12):
    card = rect(slide, x, y, w, h, tint)
    tf = card.text_frame
    tf.margin_left = tf.margin_right = Inches(0.16)
    tf.margin_top = tf.margin_bottom = Inches(0.12)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    para(tf, value, size=vsize, bold=True, color=color, font=HEAD, first=True, space_after=2)
    para(tf, label, size=label_size, color=label_color, space_after=0, line=0.95)
    return card


def footer(slide, text, *, dark=False):
    tf = textbox(slide, M, H - 0.6, W - 2 * M, 0.3)
    para(tf, text, size=11, color=MINT if dark else MUTED, first=True, space_after=0)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def picture(slide, name, x, y, *, w=None, h=None, alt=""):
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    pic = slide.shapes.add_picture(os.path.join(HERE, name), Inches(x), Inches(y), **kw)
    pic.name = name.rsplit(".", 1)[0]
    if alt:                                    # alt text, for screen readers
        pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


# ------------------------------------------------ the figure-and-cards slide
FIG_W = 8.55                                 # chart width; the cards take the rest
CARD_X = M + FIG_W + 0.3
CARD_W = W - M - CARD_X


def figure_slide(prs, *, head, sub, fig, alt, cards, foot, text):
    """One chart on the left, three stat cards on the right (prFBA brief slides 6-8)."""
    s = blank(prs)
    background(s, PAPER)
    title(s, head, sub=sub)
    picture(s, fig, M, BODY_TOP + 0.15, w=FIG_W, alt=alt)
    for i, (value, label, color) in enumerate(cards):
        stat(s, CARD_X, BODY_TOP + 0.15 + i * 1.62, CARD_W, value, label, color=color, h=1.42)
    footer(s, foot)
    notes(s, text)
    return s



# ------------------------------------------------ salterns additions to the helpers
def fig_slide(prs, *, head, sub, fig, alt, cards, foot, text, fig_w=FIG_W):
    """figure_slide with the chart centred vertically on the card column."""
    from PIL import Image
    s = blank(prs)
    background(s, PAPER)
    title(s, head, sub=sub)
    wpx, hpx = Image.open(os.path.join(HERE, fig)).size
    fh = fig_w * hpx / wpx
    top, bottom = BODY_TOP + 0.15, BODY_TOP + 0.15 + 2 * 1.62 + 1.42
    picture(s, fig, M, max(top, top + (bottom - top - fh) / 2), w=fig_w, alt=alt)
    cx = M + fig_w + 0.3
    for i, (value, label, color) in enumerate(cards):
        stat(s, cx, top + i * 1.62, W - M - cx, value, label, color=color, h=1.42, vsize=26)
    footer(s, foot)
    notes(s, text)
    return s


def stage_cards(s, stages, *, y, h, num_size=28):
    """The pipeline row of the EmilyKin/codiffusion decks: cards joined by arrows, the last one dark."""
    arrow_w, gap = 0.3, 0.08
    n = len(stages)
    cw = (W - 2 * M - (n - 1) * (arrow_w + 2 * gap)) / n
    for i, (num, name, detail, crit) in enumerate(stages):
        x = M + i * (cw + arrow_w + 2 * gap)
        last = i == n - 1
        card = rect(s, x, y, cw, h, DEEP if last else LIGHT)
        tf = card.text_frame
        tf.margin_left = tf.margin_right = Inches(0.14)
        tf.margin_top = Inches(0.18)
        para(tf, num, size=num_size, bold=True, color=MINT if last else TEAL, font=HEAD, first=True, space_after=2)
        para(tf, name, size=14.5, bold=True, color=WHITE if last else INK, space_after=5)
        para(tf, detail, size=11.5, color=PALE_MINT if last else MUTED, space_after=5, line=0.98)
        para(tf, crit, size=11.5, color=WHITE if last else INK, space_after=0, line=0.98)
        if not last:
            ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + cw + gap), Inches(y + h / 2 - 0.13),
                                    Inches(arrow_w), Inches(0.26))
            ar.fill.solid()
            ar.fill.fore_color.rgb = TEAL
            ar.line.fill.background()
            ar.shadow.inherit = False


def band(s, y, head, text, *, h=0.95):
    b = rect(s, M, y, W - 2 * M, h, WHITE, line=RGBColor(0xCF, 0xE0, 0xE1))
    tf = b.text_frame
    tf.margin_left = tf.margin_right = Inches(0.3)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = para(tf, head + "   ", size=13, bold=True, color=TEAL, first=True, space_after=0)
    r = p.add_run()
    r.text = text
    r.font.size, r.font.name, r.font.color.rgb = Pt(13.5), BODY, INK


def table_rows(s, header, rows, *, y, widths, row_h, size=12.5, head_size=12, first_bold=True):
    """A plain table of rounded rows: a teal header line, then one light card per row."""
    x0 = M
    tf = None
    xs = [x0]
    for w in widths[:-1]:
        xs.append(xs[-1] + w)
    for x, w, t in zip(xs, widths, header):
        tf = textbox(s, x + 0.15, y, w - 0.3, 0.3)
        para(tf, t, size=head_size, bold=True, color=TEAL, first=True, space_after=0)
    y += 0.36
    for i, row in enumerate(rows):
        rect(s, x0, y, sum(widths), row_h - 0.08, LIGHT if i % 2 == 0 else WHITE,
             line=None if i % 2 == 0 else RGBColor(0xDC, 0xE6, 0xE6))
        for j, (x, w, t) in enumerate(zip(xs, widths, row)):
            tf = textbox(s, x + 0.15, y + 0.05, w - 0.3, row_h - 0.18, anchor=MSO_ANCHOR.MIDDLE)
            para(tf, t, size=size, bold=(j == 0 and first_bold), color=INK if j != 1 else MUTED, first=True,
                 space_after=0, line=0.95)
        y += row_h
    return y



# ------------------------------------------------ TFMN4 additions to the helpers
def text_card(s, x, y, w, h, heading, items, *, size=13.5, dark=False):
    """A card with a small caps heading and bold-lead paragraphs (the salterns 'draft' card)."""
    card = rect(s, x, y, w, h, DEEP if dark else LIGHT)
    tf = card.text_frame
    tf.margin_left = tf.margin_right = Inches(0.28)
    tf.margin_top = Inches(0.2)
    para(tf, heading, size=12, bold=True, color=MINT if dark else TEAL, first=True, space_after=6)
    for head, body in items:
        p = para(tf, (head + "  ") if head else "", size=size, bold=True, color=WHITE if dark else INK,
                 space_after=7, line=1.0)
        r = p.add_run()
        r.text = body
        r.font.size, r.font.name, r.font.bold = Pt(size), BODY, False
        r.font.color.rgb = PALE_MINT if dark else MUTED
    return card


def eq_card(s, x, y, w, h, heading, lines, *, size=15):
    """Equations in Cambria, each with a muted gloss underneath."""
    card = rect(s, x, y, w, h, LIGHT)
    tf = card.text_frame
    tf.margin_left = tf.margin_right = Inches(0.3)
    tf.margin_top = Inches(0.2)
    para(tf, heading, size=12, bold=True, color=TEAL, first=True, space_after=8)
    for eq, gloss in lines:
        para(tf, eq, size=size, color=INK, font=HEAD, space_after=1, line=1.0)
        para(tf, gloss, size=11.5, color=MUTED, space_after=8, line=0.98)
    return card


def card_grid(s, cards, *, cols, y, h, gap=0.28, head_size=17, body_size=12.5, top=BODY_TOP):
    """Cards of (tag, head, body, dark) in a grid; the tag is the small teal caption."""
    rows = (len(cards) + cols - 1) // cols
    cw = (W - 2 * M - gap * (cols - 1)) / cols
    for i, (tag, head, body, dark) in enumerate(cards):
        x = M + (i % cols) * (cw + gap)
        yy = y + (i // cols) * (h + gap)
        c = rect(s, x, yy, cw, h, DEEP if dark else LIGHT)
        tf = c.text_frame
        tf.margin_left = tf.margin_right = Inches(0.22)
        tf.margin_top = Inches(0.16)
        para(tf, tag, size=11, bold=True, color=MINT if dark else TEAL, first=True, space_after=3)
        para(tf, head, size=head_size, bold=True, color=WHITE if dark else INK, font=HEAD, space_after=5, line=0.95)
        para(tf, body, size=body_size, color=PALE_MINT if dark else MUTED, space_after=0, line=0.98)


def light_slide(prs, head, sub):
    s = blank(prs)
    background(s, PAPER)
    title(s, head, sub=sub)
    return s


# ------------------------------------------------ slides
def s_cover(prs):
    s = blank(prs)
    background(s, DEEP)
    tf = textbox(s, M, 1.3, W - 2 * M, 2.3)
    para(tf, "verAB variant fitness", size=60, bold=True, color=WHITE, font=HEAD, first=True, space_after=2)
    para(tf, "Growth rates of Rieske O-demethylase variant pairs competing in Acinetobacter on methoxylated "
             "aromatics: the data, the models and what they show", size=22, color=MINT, font=HEAD, space_after=0)
    n_cult = sum(D["envs"][k]["n_cultures"] for k in INDEP)
    npairs = [D["envs"][k]["n_variants"] for k in INDEP]
    chips = (f"~200 × ~200 library · {min(npairs):,}–{max(npairs):,} pairs seen per environment · {n_cult} cultures",
             f"One static rate per pair: read shares R² ≈ {S12['r2']:.2f}",
             "Community growth cannot unmix the pairs")
    gap = 0.3
    cw = (W - 2 * M - gap * (len(chips) - 1)) / len(chips)
    for i, t in enumerate(chips):
        c = rect(s, M + i * (cw + gap), 4.0, cw, 0.75, CARD_DARK, line=SEAFOAM)
        ctf = c.text_frame
        ctf.margin_top = ctf.margin_bottom = 0
        ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
        para(ctf, t, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER, first=True, space_after=0)
    tf2 = textbox(s, M, 5.9, W - 2 * M, 0.7)
    para(tf2, "Andrew Freiburger  ·  TFMN4 and TFMN7 verAB competitions (github.com/freiburgermsu/TFMN4)  ·  "
              "Status update, 2 December 2026", size=13, color=MINT, first=True, space_after=0)
    notes(s, "A complete pass over the TFMN4 repository: the verAB barcode competitions, every model fitted to "
             "them, and what the results say about the enzymes and the populations. The question throughout is how "
             "fast each verA-verB enzyme pair lets its host grow. The deck goes from the system and the data to the "
             "models and their math, then the results in the order they were obtained: the first WGS analysis of "
             "TFMN4, the deeper amplicon data, the re-analysis of every environment in the lab's LIMS database, and "
             "the community-unmixing test added this week. Every number on the slides is computed from the "
             "repository's result files by presentation/brief_2026-12/make_brief_figures.py (figure_data.json).")


def s_system(prs):
    s = light_slide(prs, "The system: a pooled two-component O-demethylase library",
                    "Every cell carries one verA oxygenase and one verB reductase; the pairs compete for growth "
                    "on a methoxylated aromatic")
    lw = 7.55
    text_card(s, M, BODY_TOP + 0.1, lw, 5.0, "WHAT COMPETES", (
        ("VerA", f"the terminal oxygenase: {L['n_verA_rieske']} of {L['n_verA']} candidates are Rieske / "
                 f"[2Fe-2S] domain proteins, from {L['n_verA_taxa']} source taxa; {L['n_verA_ai']} are "
                 "AI-generated sequences"),
        ("VerB", f"its reductase: {L['n_verB_reductase']} of {L['n_verB']} candidates are family-1 "
                 f"flavodoxin / ferredoxin-NADPH reductases ({L['n_verB_vanillate_od']} annotated vanillate "
                 "O-demethylase oxidoreductase)"),
        ("Library", "verABLib_large pairs ~200 verA with ~200 verB; sub-libraries pair a subset of verA with "
                    "every verB; each pair is read as a verA–verB barcode, a 'Candidate'"),
        ("Host", "ACN3788 and ACN3882, from the lab's Acinetobacter baylyi ADP1 series (its ACN37xx hosts carry "
                 "clean ∆ver deletions, ∆verBA…-ΩK); kanamycin keeps the construct"),
        ("Selection", "4 mM 4-methoxybenzoate (4MXB), guaiacol, isovanillate or veratrate: each carries an "
                      "aromatic methoxy group, the kind of substrate these demethylases attack")),
        size=13.5)
    x = M + lw + 0.3
    cw = W - M - x
    npairs = [D["envs"][k]["n_variants"] for k in INDEP]
    cards = ((f"{L['n_verA']} × {L['n_verB']}", f"verA × verB candidates in the library design; "
              f"{min(npairs):,}–{max(npairs):,} distinct pairs are actually seen per environment", TEAL),
             (f"{L['n_verA_ai']}", "verA candidates are AI-generated designs, competing with natural sequences",
              AMBER_TXT),
             ("4", "carbon sources, all methoxylated aromatics at 4 mM with kanamycin; pyruvate as an easy "
                   "control on one well", TEAL))
    for i, (v, lab, col) in enumerate(cards):
        stat(s, x, BODY_TOP + 0.1 + i * 1.7, cw, v, lab, color=col, h=1.5, vsize=28, label_size=12.5)
    footer(s, "LIMS mirror: Library_candidates (verABLib_large), Transformation_libraries, DNA_constructs, Strains "
              "(ACN37xx genotypes) · lims_data/manifest.json (conditions)")
    notes(s, "The verAB system is a two-component Rieske O-demethylase: VerA is the oxygenase with the Rieske "
             "[2Fe-2S] cluster that attacks the aromatic methoxy group, and VerB is the reductase that feeds it "
             "electrons from NAD(P)H. The library combines candidate genes from many bacteria (and, for 40 verA, "
             "AI-generated designs) into every pairing, so each cell's growth on a methoxylated aromatic reports "
             "how well its particular VerA-VerB pair works. The annotations are those stored in the LIMS "
             "(Library_candidates); the host genotype comes from the ACN37xx strain records (ACN3763, ACN3764, "
             "ACN3789: clean ver deletions with an ΩK cassette in ADP1 backgrounds). ACN3788 has no Strains record "
             "in the LIMS mirror and ACN3882 no genotype, so their exact background should be confirmed with the "
             "wet lab. The four carbon sources differ in where and how many methoxy groups they carry "
             "(guaiacol is a methoxyphenol, isovanillate and 4-methoxybenzoate are methoxybenzoates, veratrate is "
             "dimethoxylated), which is why selection strength could differ between them.")


def s_design(prs):
    fig_slide(
        prs, head="The experiment: robot-run serial transfer",
        sub="TFMN4, well B4 on 4-methoxybenzoate: one OD growth curve per ~26 h cycle; barcodes are sequenced at "
            "stationary phase",
        fig="F_od.png",
        alt="Net OD of well B4 over 14 serial-transfer cycles on a log scale, each cycle rising from a dilution "
            "to a plateau near 0.4; triangles mark the transfers that were sequenced",
        cards=((r2(DS["hours_per_transfer"], " h"), "per transfer cycle, from the plate reader's clock (the "
                                                   "task note said 10 h)", TEAL),
               (r2([round(v, 1) for v in DS["gen_per_cycle"]]), "generations per cycle: log₂ of plateau over "
                                                               "inoculum OD", TEAL),
               (r2([round(v, 1) for v in DS["tau_exp"]], " h"), "of exponential growth per cycle (τ_exp): the "
                                                                "right denominator for per-hour rates", MINT)),
        foot="lims_data/od/TFMN4_methoxybenzoate_ACN3788_amplicon.csv · intermediate/od_time_axis.csv (s02) · "
             "intermediate/od_bulk_rate.csv (s08)",
        text="Each culture is a well of a 96-well plate run by the lab robot. Every cycle the robot dilutes the "
             "culture into fresh medium, reads OD as it grows to a plateau, and passes it on; selected transfers "
             "are sampled for barcode sequencing at the end of the cycle, when the culture is at stationary phase. "
             "Two consequences shape all the modelling. First, the measured cycle is about 26.4 h, not the 10 h of "
             "the original task note, but most of it is stationary: growth happens in about 7-8 h of exponential "
             "phase, so selection coefficients per cycle convert to per-hour rates through τ_exp, not 26 h. "
             "Second, because sequencing happens at stationary phase, the reads measure composition but the OD "
             "at that moment carries no growth information; the only absolute growth number is the "
             "within-cycle exponential slope of OD (slide 9). Triangles: transfers sequenced by both WGS and "
             "amplicon (navy) and by amplicon only (orange).")


def s_data(prs):
    s = light_slide(prs, "Five data sources, eight environments",
                    "From the first WGS read-out of TFMN4 to the lab's LIMS database; every environment is fitted "
                    "separately")
    e4 = D["envs"]["TFMN4_methoxybenzoate_ACN3788_amplicon"]
    t7 = [k for k in INDEP if k.startswith("TFMN7")]
    rows = (("WGS barcodes", f"{D['wgs_cultures']} TFMN4 4MXB cultures × T3, T4, T6, T13; {D['wgs_variants']} "
                             f"pairs ({D['wgs_verA']} verA × {D['wgs_verB']} verB); {D['wgs_depth'][0]}–"
                             f"{D['wgs_depth'][2]} reads per sample", "the first analysis (outputs/)"),
            ("Amplicon, well B4", "B4 on 4MXB and on pyruvate × T3, T4, T13; three primer sets",
             "assay check, joint fit, pyruvate contrast"),
            ("Robotic OD", f"every well, every cycle: {min(OD_ROWS):,}–{max(OD_ROWS):,} readings per environment, "
                           "14–20 cycles", "community rate μ, time axis, generations"),
            ("LIMS amplicon", f"TFMN4: {e4['n_cultures']} cultures × 8 transfers, ~{e4['depth']:,} reads, "
                              f"{e4['n_variants']:,} pairs · TFMN7: "
                              f"{sum(D['envs'][k]['n_cultures'] for k in t7)} cultures, 5 environments × "
                              "T1–T4, T17", "the per-environment re-analysis (outputs_lims/)"),
            ("Copy number", f"{len(D['copy_number_envs'])} sets: dgoA and KanR in TFMN1/TFMN4 and EASy lineages "
                            "(pyruvate); the verAB cassette on three carbon sources; verC",
             "amplification rates (cn pipeline)"))
    table_rows(s, ("SOURCE", "DESIGN", "USED FOR"), rows, y=BODY_TOP + 0.05, widths=(2.35, 6.55, 3.23),
               row_h=0.92, size=13)
    footer(s, "SeqCenter_2026-05-26_…_extracted_barcodes.csv · amplicon_data/ · TFMN4_robotic_OD_processed_final.csv · "
              "lims_data/manifest.json · copy-number-dgoA_.csv")
    notes(s, "The repository started from three files: SeqCenter whole-genome reads in which the verAB barcode locus "
             f"was covered about 200 times (hence only {D['wgs_depth'][1]} reads per sample and a detection floor "
             "near 0.5 %), the robotic OD file, and a dgoA copy-number table. Plasmidsaurus amplicons of one well "
             "(B4) followed. In October the lab's LIMS mirror (a 445 MB SQLite copy, git-ignored) brought an "
             "8-transfer amplicon series of all 11 TFMN4 cultures at about 3,900 reads per cell, the TFMN7 "
             "competition on four carbon sources and two hosts, and more copy-number data. Each environment "
             "(experiment × carbon source × host × assay) is extracted by lims01_extract.py and run through the "
             "same pipelines separately; nothing is pooled across environments. The DB's WGS counts reproduce "
             "the original outputs exactly, which validates the extraction.")


def s_sweeps(prs):
    W_ = SW
    fig_slide(
        prs, head="Every culture sweeps: a few pairs take over",
        sub="TFMN4 on 4MXB, deep amplicon, 8 transfers (A183 excluded, see slide 18): one culture's composition, "
            "and all 11 cultures' top share and richness",
        fig="F_sweeps.png", fig_w=8.7,
        alt="Left: stacked shares in well B4 where A81-B8 rises from about 5 percent to 79 percent; middle: the "
            "top pair's share rises in every culture; right: variants detected fall in every culture",
        cards=((f"{W_['rich_median'][0]:.0f} → {W_['rich_median'][1]:.0f}", f"variants detected per culture "
                f"(median), T{W_['transfers'][0]} → T{W_['transfers'][-1]}", TEAL),
               (f"{W_['dom_median'][0] * 100:.0f} → {W_['dom_median'][1] * 100:.0f} %", "median share of each "
                "culture's top pair", TEAL),
               (f"{W_['top'][0]} {W_['top_final'][0] * 100:.0f} %", f"of well B4 by T{W_['transfers'][-1]}, "
                "from a few percent at T2", MINT)),
        foot="outputs_lims/barcode/TFMN4_methoxybenzoate_ACN3788_amplicon_excl_A183/intermediate/"
             "barcode_4transfer_long.csv",
        text="The defining pattern of the data: read depth stays fixed, but the number of pairs seen falls and the "
             "top pair's share climbs, in every culture. That is competitive exclusion at work, and it is what a "
             "selection model must reproduce. The view uses the sensitivity copy of the TFMN4 amplicon data without "
             "verA A183, which appears abruptly at T10/T13 and is suspected contamination (slide 18). In the "
             "shallow WGS data the same collapse looks like 30 → 9 pairs per culture, partly because rare pairs "
             "fall under the ~0.5 % detection floor of ~190 reads.")


def s_math(prs):
    s = light_slide(prs, "Reads give shares, so only rate differences are identifiable",
                    "The replicator equation behind every per-pair estimate (METHODS §2–4)")
    lw = 7.9
    eq_card(s, M, BODY_TOP + 0.1, lw, 5.05, "THE MODEL", (
        ("dNᵢ/dt = rᵢ · Nᵢ", "each pair grows exponentially at its own rate during a cycle"),
        ("fᵢ = Nᵢ / Σⱼ Nⱼ", "sequencing sees shares: depth is arbitrary, the community size is unknown"),
        ("d ln(fᵢ / fⱼ)/dt = rᵢ − rⱼ", "the community size cancels, so only differences between rates survive"),
        ("CLRᵢ(t) = ln(cᵢ + ½) − mean over pairs of ln(c + ½)", "centred log-ratio of counts; its slope is sᵢ = "
                                                               "rᵢ − r̄, fitted with weights cᵢ + ½ (Poisson)"),
        ("per cycle  →  ÷ Δg  →  per generation  →  ÷ τ_exp  →  per hour",
         "Δg ≈ 3.4 generations per cycle; τ_exp ≈ 7–8 h of exponential growth")), size=16)
    x = M + lw + 0.3
    cw = W - M - x
    cards = ((f"{WS['s_min']:+.2f} to {WS['s_max']:+.2f}".replace("-", "−"), f"selection coefficients per cycle, "
              f"{WS['n_estimable']} estimable WGS trajectories", TEAL),
             (f"{WS['clean_top']}", f"cleanest sweep: share {WS['clean_f'][0]} → {WS['clean_f'][1]}, s = "
              f"{WS['clean_s']}/cycle, R² {WS['clean_r2']}", TEAL),
             (f"{WS['frac_nonmonotone'] * 100:.0f} %", "of fully sampled WGS trajectories go down and up: one slope "
              "is a first-order summary", AMBER_TXT))
    for i, (v, lab, col) in enumerate(cards):
        stat(s, x, BODY_TOP + 0.1 + i * 1.7, cw, v, lab, color=col, h=1.5, vsize=26, label_size=12.5)
    footer(s, "scripts/config.py (clr_matrix, weighted_linfit) · s03_estimate_growth.py · "
              "outputs/selection_coefficients_long.csv · docs/METHODS.md")
    notes(s, "Why the deliverable is a relative rate. Within a cycle each pair i grows as dN/dt = r N. Sequencing "
             "reports only shares, so the absolute population cancels out of every ratio, and only rate "
             "differences can be estimated from reads. The pipeline therefore fits, per culture and pair, a "
             "weighted straight line to the centred log-ratio of counts across the sequenced transfers; its slope "
             "is the selection coefficient s, the pair's rate relative to the community's (geometric) mean. A "
             "pseudocount of one half turns zeros into a below-detection share. The slope is gauge-robust per "
             "cycle; per generation divides by the generations per cycle, and per hour by the exponential-phase "
             "hours τ_exp. Absolute rates need extra information, which only the OD can give (slides 9 and 11).")


def s_pipeline(prs):
    s = light_slide(prs, "The analysis pipeline: from per-culture slopes to absolute rates",
                    "Each stage adds one kind of information; every stage runs on every environment")
    stage_cards(s, (
        ("s03", "per-culture rates", "weighted CLR slope per pair in each culture", "relative to that culture"),
        ("s09", "one scale", "s = β + γ across cultures, bridged by shared pairs; pooling to alleles",
         "pair effects on a common scale"),
        ("s05", "allele effects", "verA / verB marginals against a neutral-drift null", "alleles that beat "
                                                                                        "founder noise"),
        ("s12", "absolute rates", "softmax replicator fit to all reads plus the OD rate",
         "one static rate per pair, 1/h"),
        ("s14", "rate changes", "broken-stick: the rate may rise once", "dip-then-rise dynamics"),
        ("s15", "unmixing", "invert μ = Σ fᵢ rᵢ across cultures, REML", "rates from community growth alone")),
        y=BODY_TOP + 0.15, h=3.85, num_size=24)
    band(s, BODY_TOP + 4.3, "THEN", "the same code runs per LIMS environment (8 barcode, 7 copy-number); every "
                                    "iterative fit is solved to convergence (damped Newton on the exact Hessian, "
                                    "on the GPU); a cn pipeline fits copy number")
    footer(s, "scripts/run_all.py · lims_run_all.py · newton_solver.py · s15d_unmixing_all.py · figure_atlas.html "
              "(every figure)")
    notes(s, "The pipeline, in the order it was built. s01-s04 prepare the data and estimate a selection "
             "coefficient per pair and culture. s09 puts those on one scale: each culture's coefficients are "
             "relative to its own mean, so a two-way model s = β(pair) + γ(culture) ties the cultures together "
             "through pairs seen in several of them (the 11 TFMN4 cultures form one connected bridge graph); s09b "
             "shrinks single-culture pairs toward their alleles' means. s05/s10 test verA and verB alleles against "
             "a neutral-drift null built by permuting labels. s08 measures the community rate from OD; s11 tests "
             "whether it can anchor the pairs (it cannot). s12 fits one static absolute rate per pair to all the "
             "reads and the OD at once, with four layers of error. s14 lets a rate change once. s15 asks whether "
             "community growth alone can recover the rates. Since October every iterative fit is solved to "
             "convergence; the earlier iteration-capped fits moved by up to 0.015/h between machines.")


def s_models(prs):
    s = light_slide(prs, "The models and their math", "What each estimator assumes and what it returns")
    rows = (("Slope (s03)", "CLRᵢ(t) = aᵢ + sᵢ t,  weights c + ½", "relative rate in one culture; ≥ 2 timepoints"),
            ("Bridge (s09)", "s_ci = βᵢ + γ_c + ε,  Σ γ_c = 0", "one relative scale across cultures"),
            ("Pooling (s09b)", "β̃ᵢ = λ βᵢ + (1 − λ)(a_A + b_B)", "single-culture pairs shrunk to allele means"),
            ("Drift null (s05)", "allele marginal vs permuted labels", "alleles beyond founder noise"),
            ("Community (s08)", "μ = max d ln OD / dt  (3-reading window)", "the one absolute rate: μ = Σ fᵢ rᵢ"),
            ("Global fit (s12)", "f = softmax(logA_ci + rᵢ x_t);  L = −Σ c ln f + w_OD Σ (Σ f r − μ)² + w_r Σ (r − μ̄)²",
             "absolute rate per pair; weights set by hand"),
            ("Two-phase (s14)", "y = a + r₁ x + (r₂ − r₁)(x − τ)₊,  r₂ > r₁", "adopted if ΔBIC > 6 and > 10 % change"),
            ("Unmixing (s15)", "μ_ct = α_t + g_c + Σᵢ f_cti rᵢ + ε,  variances by REML", "rates from community "
                                                                                          "growth; nothing hand-set"))
    table_rows(s, ("MODEL", "EQUATION", "GIVES"), rows, y=BODY_TOP - 0.05, widths=(2.15, 6.6, 3.38), row_h=0.6,
               size=12.5)
    footer(s, "docs/METHODS.md §2–12 · docs/COMMUNITY_UNMIXING.md · scripts/s03, s05, s08, s09, s09b, s12, s14, s15")
    notes(s, "The eight estimators in one place. The first four stay relative: the slope per culture, the bridge "
             "that puts cultures on one scale, empirical-Bayes pooling toward allele means, and a permutation null "
             "for allele effects. s08 is the only absolute measurement: the steepest 3-reading slope of ln OD in a "
             "cycle, which for an exponentially growing mixture equals the share-weighted mean of the pairs' rates. "
             "s12 combines everything: a latent log-abundance per culture and pair grows at one global rate per "
             "pair along an exponential-phase clock; the softmax gives predicted shares, scored by a multinomial "
             "likelihood, plus a term pulling the predicted community rate toward the OD rate and a ridge pulling "
             "rates toward the community mean (weights 5 and 50, set by hand). s14 is a continuous broken-stick "
             "whose knot sits at a sampled transfer and whose rate may only increase. s15 inverts the community "
             "identity with REML-estimated variances.")


def s_mu(prs):
    fig_slide(
        prs, head="OD gives one absolute number: the community growth rate",
        sub="Steepest within-cycle slope of ln OD per culture × transfer; for a mixture it equals the "
            "share-weighted mean rate of the pairs",
        fig="F_mu.png",
        alt="Community growth rate per culture and transfer by environment, mostly 0.2 to 0.4 per hour; first "
            "transfers of TFMN7 near 0.15, the pyruvate well near 0.7 to 1.2",
        cards=((r2([round(v, 2) for v in MU["env_median"]], "/h"), "community rate per environment (median of "
                                                                  "the reliable cells): doubling 2.2–2.9 h", TEAL),
               (f"{MU['ratio']}×", f"faster on pyruvate: {MU['pyruvate']:.2f} vs {MU['b4_4mxb']:.2f}/h in the same "
                                   "well (B4)", MINT),
               (f"{MU['tfmn7_t1'][0]:.2f}–{MU['tfmn7_t1'][1]:.2f}/h", "in TFMN7's first cycle after transformation, so only the last two "
                                          "sequenced transfers set the level", AMBER_TXT)),
        foot="outputs_lims/barcode/<env>/intermediate/od_bulk_rate.csv (s08) · outputs_amplicon_{4MXB,pyruvate}/ · "
             "s11_falsification_figures.py",
        text="The OD growth curves give the one quantity that is absolute: the community's exponential-phase rate, "
             "which by the replicator identity is the share-weighted mean of the pairs' rates. It is about "
             "0.24-0.32 per hour on the methoxylated aromatics and nearly three times faster on pyruvate, the "
             "expected easy-versus-hard carbon-source contrast. Early cycles are atypically slow (the first cycle "
             "after transformation), which is why the repo pins the level with the last two sequenced transfers. "
             "The first attempt to turn this into per-pair absolute rates (r = μ + s/τ_exp) failed a go/no-go test "
             "in s11: the per-culture gauge does not correlate with μ (corr ≈ 0), μ hardly differs between cultures "
             "beyond noise, and the correction is only 2-12 % of μ. Slide 19 revisits this properly.")


def s_alleles(prs):
    A = AL["pct"]
    fig_slide(
        prs, head="Who wins is founder luck more than allele quality",
        sub="TFMN4 on 4MXB: each verA allele's marginal effect ranked among all verA alleles, WGS against the "
            "deep amplicon of the same cultures",
        fig="F_alleles.png",
        alt="Percentile of verA marginal effects: alleles near the top in WGS, such as A90 and A78, fall to the "
            "middle or bottom in the amplicon data",
        cards=((f"{AL['a81_wins']} of {AL['n_cultures']}", "sweeps won by verA A81, yet its marginal effect stays "
                                                          "inside the neutral-drift envelope", AMBER_TXT),
               (f"{A['A90'][0]}th → {A['A90'][2]}th", f"percentile of A90 from WGS to all 8 amplicon transfers "
                                                     f"(A78: {A['A78'][0]}th → {A['A78'][2]}th)", TEAL),
               (f"{AS['freq_r']:.2f}", f"WGS vs amplicon log-share correlation on the same cells; the top pair "
                                      f"agrees in {AS['dominant'] * 100:.0f} %", MINT)),
        foot="outputs/allele_effects_verA.csv (s05) · outputs_lims/comparison/wgs_vs_amplicon_TFMN4_{alleles,stats}.csv · "
             "docs/LIMS_REANALYSIS.md §4.1",
        text="A81 wins six of the eleven TFMN4 sweeps, but its marginal effect is within what neutral drift "
             "produces: it wins because it starts common in those cultures, a founder effect. The WGS analysis "
             f"flagged A90 (+{AL['a90'][0]}/cycle) and A78 (+{AL['a78'][0]}/cycle) as the robust, drift-confirmed "
             "advantages. The deep amplicon of the same cultures does not reproduce them: ranked against the median "
             f"allele (which removes the assay's own gauge), A90 falls from the {A['A90'][0]}th to the "
             f"{A['A90'][1]}th percentile on the same four transfers and the {A['A90'][2]}th over all eight. The "
             "assays themselves agree well on shares (log r 0.78, 95 % of WGS pairs seen in the amplicon), so the "
             "difference is in the small allele effects, not the measurements.")


def s_s12(prs):
    I_ = S12["ident"]
    fig_slide(
        prs, head="One static rate per pair reproduces the reads",
        sub="Global fit (s12), TFMN4 WGS: one absolute rate per pair shared by all cultures, fitted to every read "
            "and to the OD rate",
        fig="F_s12.png",
        alt="Forest of the 15 fastest pairs' global growth rates with bootstrap intervals, 0.36 to 0.46 per hour, "
            "all to the right of the community mean of 0.32",
        cards=((f"R² {S12['r2']:.2f}", f"of read shares reproduced; {r2([round(min(ENVR2), 2), round(max(ENVR2), 2)])} "
                                      "across the LIMS environments", TEAL),
               (f"{S12['loso']:.3f}/h", "median leave-one-culture-out SD: the rates really are near-static across "
                                       "cultures", TEAL),
               (f"{I_.get('data-pinned', 0)} of {S12['n_rates']}", "rates are data-pinned; the level and spread of the "
                                                                    "rest ride on the OD anchor and the ridge", AMBER_TXT)),
        foot="outputs/global_variant_growth_rates.csv (s12, s12b) · intermediate/s12b_refit_convergence.csv · METHODS §9",
        text=f"s12 answers the request for one mostly-static absolute rate per pair. It reproduces the read shares "
             f"with pseudo-R² {S12['r2']:.2f}, and rates span {S12['rate_range'][0]:.2f}-{S12['rate_range'][1]:.2f} "
             f"per hour around the community mean {S12['mu_bar']:.2f}. Errors come four ways: Laplace "
             f"(median {S12['se_laplace']}/h), bootstrap (median {S12['se_boot']}/h), leave-one-culture-out "
             f"(median {S12['loso']}/h, small, so the rates are near-static) and sensitivity to the OD weight. "
             "But the absolute level is anchor-dependent: only the relative ordering is data-driven, and most rates "
             "are flagged mixed or anchor/prior-driven. Slide 21 shows that community growth itself rejects the "
             "s12 spread.")


def s_segmented(prs):
    G_ = SEG
    fig_slide(
        prs, head="Some pairs dip, then surge: a complementary two-phase fit",
        sub="s14 lets a pair's rate rise once, at a sampled transfer; adopted only on strong evidence (ΔBIC > 6, "
            "> 10 % change)",
        fig="F_segmented.png",
        alt="Three WGS trajectories in centred log-ratio units with a single-slope line and a two-phase line that "
            "first falls and then rises after transfer 4 or 6",
        cards=((f"{G_['n_adopted']} of {G_['n_testable']}", f"testable WGS trajectories accelerate; {G_['n_held']} "
                                                            "prefer a slow-down, which is not allowed", TEAL),
               (f"{G_['wgs_loocv'][0]:.2f}", f"held-out error ratio at 4 WGS transfers ({G_['wgs_loocv'][1]} better): "
                                             "parity, the knot is not pinned", AMBER_TXT),
               (f"{G_['amp_loocv'][0]:.2f}", f"with 8 amplicon transfers ({G_['amp_loocv'][1]} better): the two-phase "
                                             "model now predicts", MINT)),
        foot="outputs/segmented_growth_rates.csv (s14) · model_comparison_summary.csv (s14d) · model_fit_error.csv "
             "(s14e) · environment_summary_barcode.csv",
        text="A single slope averages dip-then-rise dynamics to near zero. s14 fits four parameters per pair "
             "(initial abundance, initial rate, final rate, breakpoint) as a continuous broken-stick, allowing only "
             f"an increase. In the WGS data {G_['n_adopted']} of {G_['n_testable']} testable trajectories adopt it; "
             f"where adopted, in-sample R² rises from {G_['r2'][0]} to {G_['r2'][1]}. Acceleration clusters by "
             f"allele (verB B26 accelerates in {G_.get('b26', ['?', '?'])[0]} of {G_.get('b26', ['?', '?'])[1]} "
             "testable pairs). Out of sample, four transfers cannot pin the knot, so it ties the one-slope model; "
             "with the 8-transfer amplicon the two-phase fit predicts held-out timepoints clearly better. Many more "
             "pairs prefer a slow-down than a speed-up, consistent with founders that fade.")


def s_assays(prs):
    s = light_slide(prs, "Two assays on one set of cultures, and a joint fit",
                    "Shallow WGS (~190 reads) against the deep verAB amplicon (~3,900 reads) of the 11 TFMN4 cultures")
    J = JT
    card_grid(s, (
        ("SHARES AGREE", f"log r = {AS['freq_r']:.2f}", f"WGS vs amplicon shares on the same culture × transfer cells; "
                                                         f"{AS['wgs_seen'] * 100:.0f} % of WGS pairs are seen in the "
                                                         "amplicon", False),
        ("TOP PAIR", f"{AS['dominant'] * 100:.0f} %", "of cells name the same dominant pair in both assays", False),
        ("SLOPES", f"ρ = {AS['slope_same']:.2f}", f"WGS vs amplicon slopes on the same four transfers; amplicon "
                                                  f"4 vs 8 transfers ρ = {AS['slope_4v8']:.2f}", False),
        ("COVERAGE", f"{AS['n_est'][1]:,} vs {AS['n_est'][0]}", f"estimable trajectories, amplicon vs WGS "
                                                               f"(×{AS['n_est'][1] / AS['n_est'][0]:.1f})", False),
        ("JOINT FIT, WELL B4", f"{J['n_both']} pairs tighten", f"median SE ratio {J['se_ratio']} (ESS ×{J['ess']}) "
                                                               "where both assays see a pair; no assay offset", False),
        ("JOINT FIT, NEW", f"{J['n_amp_only']} pairs", f"newly estimable from the deep amplicon; {J['n_wgs_only']} "
                                                       "WGS-only pairs unchanged", True)),
        cols=3, y=BODY_TOP + 0.15, h=2.25, head_size=24, body_size=13)
    footer(s, "outputs_lims/comparison/wgs_vs_amplicon_TFMN4_stats.csv · outputs_joint_4MXB/"
              "joint_variant_growth_rates_4MXB.csv (s13) · docs/INTEGRATION.md · docs/AMPLICON.md")
    notes(s, "The WGS read-out covered the verAB locus only about 200 times, so the amplicon resequencing was the "
             "test of whether the WGS-era results hold. Shares and the dominant pair agree well; slopes agree "
             "moderately on the same four transfers (they are noisier with ~190 reads). The amplicon makes 5.6 times "
             "more trajectories estimable. Before the LIMS series arrived, a joint model fused WGS and the "
             "amplicon of well B4 into one 4MXB estimate per pair: it found no assay offset and tightened the pairs "
             "both assays measure deeply only modestly (about 11 % lower SE), while making 131 pairs estimable for "
             "the first time: an enhancement of coverage more than of precision. A separate counts-only fit "
             "(s13d) confirms the amplicon shifts no rate.")


def s_copynumber(prs):
    C_ = CN
    van = C_["envs"].get("verAB · vanillate · TFMN", {})
    eas = C_["envs"].get("dgoA · pyruvate · EASy", {})
    tf = C_["envs"].get("dgoA · pyruvate · TFMN", {})
    fig_slide(
        prs, head="Copy number: dgoA amplification is rare and saturates",
        sub="A direct per-lineage measurement, so absolute amplification rates are identifiable; dgoA lineages on "
            "pyruvate with ≥ 4 transfers",
        fig="F_copynumber.png",
        alt="Forest of dgoA copy-number change per transfer for 24 lineages; only TFMN1.pgi.1 has an interval "
            "clear of zero",
        cards=((f"{C_['n_amplifying']} of {C_['n_reliable']}", f"lineages amplify after FDR: {C_['pgi'][0]} "
                f"+{C_['pgi'][1]} ± {C_['pgi'][2]} per transfer, q = {C_['pgi'][3]}", TEAL),
               (f"{tf.get('decel', 0)} of {tf.get('testable', 0)}", "testable lineages amplify then plateau, a "
                                                                    "shape a rising rate cannot fit", AMBER_TXT),
               (f"{van.get('amp', 0)} of {van.get('n', 0)}", "verAB lineages on vanillate rise (FDR), but the "
                                                            "adjacent 6 kb region rises identically", MINT)),
        foot="outputs_copynumber/dgoA_growth_rates.csv (cn02) · outputs_lims/comparison/environment_summary_copy_number.csv · "
             "docs/COPY_NUMBER.md",
        text="Copy number is measured directly per lineage, so unlike the barcodes its rate of change is absolute. "
             "The 1-variable model regresses ln(copy number) on transfer using per-transfer means (the unit of "
             "replication); low-leverage lineages (the 55 with only three transfers) are flagged and multiplicity "
             f"is controlled by FDR. A naive fit would report eleven amplifiers; exactly one survives, {C_['pgi'][0]} "
             f"(+{C_['pgi'][1]} ± {C_['pgi'][2]} per transfer, about 7 % more copies per transfer). Most lineages "
             "rise and then saturate, which the increasing-only two-phase model cannot represent. The long-term "
             f"EASy lineages ({eas.get('n', 0)}) show no FDR-significant trend in dgoA or the Kan cassette. The "
             "verAB cassette rises slightly on vanillate, but so does the neighbouring region 85 bp away: either a "
             "co-amplified segment or technical drift, which needs a distal control region to settle.")


def s_envs(prs):
    s = light_slide(prs, "Eight environments, each fitted alone",
                    "Experiment × carbon source × host × assay from the LIMS mirror; the WGS run reproduces the "
                    "original outputs exactly")
    rows = []
    for k in INDEP + ["TFMN4_methoxybenzoate_ACN3788_wgs"]:
        e = D["envs"][k]
        nm = SHORTN[k]
        rows.append((nm, f"{e['n_cultures']} × T{e['transfers'].replace(',', ', T')}",
                     f"{e['n_variants']:,}  ·  ~{e['depth']:,} reads", f"{e['rich_first']:.0f} → {e['rich_last']:.0f}",
                     f"{e['mu']:.2f}", f"{e['top_winner']} ({e['top_winner_wins']})"))
    table_rows(s, ("ENVIRONMENT", "CULTURES × TRANSFERS", "PAIRS · DEPTH", "RICHNESS", "μ (1/h)", "TOP verA (WINS)"),
               rows, y=BODY_TOP - 0.05, widths=(2.75, 3.2, 2.35, 1.35, 1.0, 1.48), row_h=0.64, size=12.5)
    footer(s, "outputs_lims/comparison/environment_summary_barcode.csv · lims_data/manifest.json · "
              "outputs_lims/REPORT.md · docs/LIMS_REANALYSIS.md")
    notes(s, "The environments of the LIMS re-analysis. TFMN4 is the original 4MXB experiment, now with eight "
             "amplicon transfers (and its WGS copy, which reproduces the repository's original outputs number for "
             "number). TFMN7 ran the large library on guaiacol in two host strains, on isovanillate and on "
             "veratrate, and nine sub-libraries on 4MXB, sampled at T1-T4 and T17. Guaiacol is split by host "
             "because a different genetic background would otherwise be fitted as one population. Richness is the "
             "median number of pairs detected per culture at the first and last sequenced transfer; μ is the "
             "median community rate of the reliable cells; the last column is the verA allele that won the most "
             "cultures. An eighth run, TFMN4 without verA A183, is a sensitivity copy (slide 18).")


def s_selection(prs):
    e = D["envs"]
    g1, g2 = e["TFMN7_guaiacol_ACN3788_amplicon"], e["TFMN7_guaiacol_ACN3882_amplicon"]
    iso, ver = e["TFMN7_isovanillate_ACN3788_amplicon"], e["TFMN7_veratrate_ACN3788_amplicon"]
    mx = e["TFMN7_methoxybenzoate_ACN3788_amplicon"]
    fig_slide(
        prs, head="The carbon source sets how hard selection is",
        sub="Richness per culture from the first to the last sequenced transfer, and the 5–95 % spread of relative "
            "growth rates, per environment",
        fig="F_environments.png", fig_w=8.7,
        alt="Richness falls from hundreds to about 20 to 50 on guaiacol and 4MXB but stays above 150 on isovanillate "
            "and veratrate; the spread of selection coefficients is similar across environments",
        cards=((f"{g1['rich_first']:.0f} → {g1['rich_last']:.0f}", f"pairs on guaiacol ({g2['rich_first']:.0f} → "
                f"{g2['rich_last']:.0f} in ACN3882): hard sweeps, verA {g1['top_winner']} wins "
                f"{g1['top_winner_wins']} and {g2['top_winner_wins']}", TEAL),
               (f"> {min(iso['rich_last'], ver['rich_last']):.0f}", "pairs remain on isovanillate and veratrate at "
                                                                     "T17: weak selection", MINT),
               (f"{mx['rich_first']:.0f} → {mx['rich_last']:.0f}", "TFMN7 4MXB sub-libraries: intermediate, with "
                                                                    "sub-library-specific winners", TEAL)),
        foot="outputs_lims/comparison/environment_summary_barcode.csv · docs/LIMS_REANALYSIS.md §4.3",
        text="With the same large library, the carbon source decides how fast diversity collapses. On guaiacol, in "
             "both hosts, a few pairs carrying verA A183 sweep almost every culture; on isovanillate and veratrate "
             "most pairs persist to T17; 4-methoxybenzoate is in between, with winners that depend on the "
             "sub-library. The spread of per-pair selection coefficients (right) is similar everywhere, so what "
             "differs is how strongly the best pairs stand out and how long selection runs. The library-matched "
             "comparison in LIMS_REANALYSIS §4.3 confirms the contrast is not a library artefact. Note that A183 "
             "is also the allele suspected of contaminating the TFMN4 amplicon at T10/T13 (slide 18).")


def s_replication(prs):
    fig_slide(
        prs, head="Allele effects barely replicate, even within one carbon source",
        sub="Spearman correlation of verA + verB allele effects between every pair of environments (alleles "
            "with ≥ 3 pairs in both)",
        fig="F_concordance.png", fig_w=5.9,
        alt="Upper-triangle heatmap of correlations between environments, all between minus 0.13 and plus 0.28",
        cards=((f"{CO['mxb']:.2f}", "between the two 4MXB experiments (TFMN4 and TFMN7), the most direct "
                                    "replicate", AMBER_TXT),
               (f"{CO['gua']:.2f}", "between the two guaiacol hosts, same library and carbon source", AMBER_TXT),
               (f"{CO['rho'][0]:+.2f} to {CO['rho'][1]:+.2f}".replace("-", "−"),
                f"across all {CO['n_pairs']} environment pairs (median {CO['rho_median']:.2f}): carbon-specific "
                "effects cannot be told from irreproducibility", TEAL)),
        foot="outputs_lims/comparison/allele_concordance.csv · allele_effects_across_environments.csv · "
             "docs/LIMS_REANALYSIS.md §4.4",
        text="If verA and verB alleles had consistent intrinsic effects, the same alleles would rank similarly "
             "wherever they compete. They do not: the two 4MXB experiments correlate at 0.17 and the two guaiacol "
             "hosts at 0.17, no better than unrelated carbon sources. Some alleles are robust (beyond the drift null) "
             "in both members of a pair and mostly agree in sign, but the overall concordance is weak. With "
             "founder effects deciding many winners and per-pair differences of a few percent of the growth rate, "
             "this is expected; it also means a carbon-source-specific allele effect cannot be separated from "
             "experiment-to-experiment noise with these designs.")


def s_flags(prs):
    s = light_slide(prs, "Four data-quality questions for the wet lab",
                    "Found while re-analysing the LIMS data; each has a sensitivity check or a stated consequence")
    F_ = FL
    card_grid(s, (
        ("SUSPECTED CONTAMINATION", "verA A183 in TFMN4",
         f"absent through T8 (≤ {F_['a183_early_max']} % of reads), then {F_['a183_t10'][0]}–{F_['a183_t10'][1]} % at "
         f"T10 and {F_['a183_t13'][0]}–{F_['a183_t13'][1]} % at T13 in all {F_['n_cultures']} cultures, only in two "
         "amplicon orders, never in WGS; a run without A183 changes nothing else", False),
        ("CONTROL WITH READS", f"noDNA well, {F_['nodna'][2]:,} reads",
         f"{F_['nodna'][0].replace('TFMN7verAB.', '')} at T{F_['nodna'][1]} carries almost only {F_['nodna'][3]}: "
         "carry-over or well mix-up", False),
        ("PLATE EFFECT", "TFMN7 4MXB, T3 and T4 only",
         "sub-libraries 4, 5, 9 (plate columns 4, 5, 8) grow at 0.47–0.79/h vs 0.24–0.36/h; gone by T17; mimicked "
         "variant effects in the unmixing", False),
        ("COPY NUMBER", "verAB on vanillate",
         "the cassette's rise is shared by the region 85 bp away: a co-amplified segment or drift; needs a distal "
         "control region", False)),
        cols=2, y=BODY_TOP + 0.15, h=2.3, head_size=21, body_size=13.5)
    footer(s, "lims_data/inventory/barcode_nodna_controls.csv · lims01_extract.py (SENSITIVITY_EXCLUSIONS) · "
              "outputs_lims/…_excl_A183/ · docs/COMMUNITY_UNMIXING.md §2.3")
    notes(s, "Four open questions that the data alone cannot resolve. A183 (mostly A183-B63) appears abruptly at "
             "T10/T13 in all eleven TFMN4 cultures at once, only in two June amplicon orders and never in the WGS "
             "of the same cultures, where about 30 reads per culture would be expected at T13: contamination of the "
             "amplicon material by an A183-carrying population, or a WGS reference gap. A sensitivity run without "
             "A183 is provided and changes no other conclusion. A no-DNA control well holds thousands of reads of "
             "one pair. In TFMN7 on 4MXB three sub-libraries in three plate columns grow far faster at T3/T4 only. "
             "And the verAB copy-number rise on vanillate is matched by the adjacent region. Each is worth a "
             "question to the experimentalists before the affected numbers are cited.")


def s_unmix_model(prs):
    s = light_slide(prs, "Community unmixing: rates from community growth",
                    "Complementary to slopes (s15): the community rate is the share-weighted mean of the pairs' "
                    "rates, so invert it across cultures")
    lw = 7.9
    eq_card(s, M, BODY_TOP + 0.1, lw, 5.05, "THE MODEL", (
        ("μ_ct = Σᵢ f_cti · rᵢ", "the replicator identity: one equation per culture × transfer cell"),
        ("μ_ct = α_t + g_c + Σᵢ f_cti (m + uᵢ) + ε_ct", "per-transfer offsets, a culture (well) effect, the community "
                                                         "level m and each pair's deviation uᵢ"),
        ("uᵢ ~ N(0, τ²)  or  verA + verB + residual", "iid pairs (M1) or allele-additive (M2), against the "
                                                      "composition-blind M0"),
        ("ε ~ N(0, κ·se² + σ_t²)", "s08's slope SE rescaled, plus a noise floor per transfer"),
        ("τ, κ, σ_t, culture variance: REML;  posteriors averaged over τ", "nothing hand-set: shrinkage is decided "
                                                                         "by the data")), size=16)
    x = M + lw + 0.3
    cw = W - M - x
    cards = (("REML", "empirical-Bayes ridge: if the data hold no composition signal, τ → 0 and every pair "
                      "collapses onto m", TEAL),
             ("−191.9 vs −136.9", "REML AIC, per-transfer vs pooled noise (TFMN7 4MXB): late, dominated cells are "
                                  "noisier", TEAL),
             ("z-SD ≈ 1", "τ-integrated posteriors are calibrated when signal is real; a plug-in τ̂ ≈ 0 gave z-SD "
                          "up to 4", MINT))
    for i, (v, lab, col) in enumerate(cards):
        stat(s, x, BODY_TOP + 0.1 + i * 1.7, cw, v, lab, color=col, h=1.5, vsize=24, label_size=12.5)
    footer(s, "scripts/unmixing_core.py · s15_community_unmixing.py · docs/COMMUNITY_UNMIXING.md §1 · METHODS §12")
    notes(s, "The question asked this week: is the measured community growth rate the share-weighted sum of the "
             "pairs' rates, and can each pair's rate be recovered from community data instead of from frequency "
             "trajectories? During exponential growth the identity is exact, so each culture × transfer cell is a "
             "linear equation in the unknown rates. With many cells of different composition the system can in "
             "principle be inverted. Transfer offsets keep cycle-level effects (slow first cycles, plate batches) "
             "from being blamed on the pairs that dominate that cycle; a culture effect keeps a well effect from "
             "being credited to that well's winner; the noise floor is per transfer because an iid pair effect adds "
             "variance τ² Σ f² to a cell, large exactly where one pair dominates. Every variance is a REML "
             "estimate, and the headline rates average over the uncertainty in τ. Five sensitivities check each "
             "design choice.")


def s_unmix_results(prs):
    U_ = UX
    fig_slide(
        prs, head="Composition cannot be read back out of community growth",
        sub="Left: slope of μ on composition × rate (expected 1). Right: spread of μ that composition predicts vs "
            "the noise of one μ",
        fig="F_unmix.png", fig_w=8.7,
        alt="Left: forward-check slopes with wide intervals around zero and one, pooled 0.48; right: predicted "
            "spread 0.001 to 0.009 per hour, far below noise of 0.009 to 0.058, with power 0 to 7 percent",
        cards=((f"{U_['pooled'][0]:.2f}", f"pooled slope over {U_['n_indep']} independent environments, 95 % CI "
                f"{U_['pooled'][1]:.2f} to {U_['pooled'][2]:.2f}: neither 1 nor 0 confirmed".replace("-", "−"), TEAL),
               (f"{U_['comp_sd'][0]:.3f}–{U_['comp_sd'][1]:.3f}", f"1/h spread composition predicts, against "
                f"{U_['noise'][0]:.3f}–{U_['noise'][1]:.3f}/h of noise per cell", AMBER_TXT),
               (f"{U_['indep_power'][0] * 100:.0f}–{U_['indep_power'][1] * 100:.0f} %",
                f"power to detect the trajectory rates; 80 % needs ×{U_['indep_need'][0]:.2f}–"
                f"{U_['indep_need'][1]:.2f} noise in {len(U_['indep_reached'])} environments", MINT)),
        foot="outputs_lims/comparison/community_unmixing_{environments,forward_meta}.csv · <env>/community_unmixing_power.csv",
        text=f"In principle yes, in these data no. Weighting each cell's composition by the relative rates from read "
             f"trajectories (no OD used) should predict within-transfer differences of μ with slope 1; pooled over "
             f"six independent environments the slope is {U_['pooled'][0]} (95 % CI {U_['pooled'][1]} to "
             f"{U_['pooled'][2]}). The reason is the signal budget: composition moves μ by only "
             f"{U_['comp_sd'][0]:.3f}-{U_['comp_sd'][1]:.3f}/h between cultures, while one max-slope μ carries "
             f"{U_['noise'][0]:.3f}-{U_['noise'][1]:.3f}/h of noise. Unmixing finds no detectable spread of pair "
             f"rates in any environment (bootstrap p ≥ {U_['p_boot_min']}) and bounds its SD at "
             f"{U_['upper'][0]:.2f}-{U_['upper'][1]:.2f}/h, consistent with but much looser than the "
             f"{U_['implied'][0]:.3f}-{U_['implied'][1]:.3f}/h the trajectories imply. Simulated on each real design, "
             f"today's data would detect those rates {U_['indep_power'][0]:.0%}-{U_['indep_power'][1]:.0%} of the "
             f"time; 80 % needs the community rate 6-11× more precise in TFMN4 and TFMN7 4MXB/guaiacol, and is not "
             f"reached at 20× where each winner lives in one culture or selection is weak. Only "
             f"{U_['resolvable'][0]}-{U_['resolvable'][1]} dominant pairs per environment are resolvable at all.")


def s_unmix_s12(prs):
    U_ = UX
    s = light_slide(prs, "What unmixing did establish",
                    "Community growth rejects the s12 spread, and every apparent signal traced to a confound")
    lw = 7.55
    text_card(s, M, BODY_TOP + 0.1, lw, 5.0, "THREE APPARENT SIGNALS, THREE CONFOUNDS", (
        ("Noise that grows as cultures sweep.", "With one noise floor, iid pair effects absorbed the extra noise "
                                                "of late, one-pair cells (ACN3882, TFMN7 4MXB, p ≈ 0.005); per-transfer "
                                                "floors remove it"),
        ("A plate-column effect.", "TFMN7 4MXB sub-libraries 4, 5, 9 run fast at T3/T4 only; replicate cultures "
                                   "share pairs, so models without a construct × transfer effect called it pair "
                                   "growth (spreads 0.05–0.14/h, 3–10× too large)"),
        ("Well effects labelled as founders.", "Without a culture effect TFMN4 shows a signal (τ ≈ 0.07/h), carried "
                                               "by pairs each dominating one culture and unrelated to their "
                                               "trajectory rates (ρ = 0.18)"),
        ("Lesson.", "with founder-effect sweeps, a culture's winner and its well are the same column of data; only "
                    "shared pairs or changing composition can separate them")), size=13)
    x = M + lw + 0.3
    cw = W - M - x
    cards = ((r2([round(v, 3) for v in U_["s12_implied"]], "/h"), f"SD of s12 rates across pairs per environment, vs "
              f"{U_['implied'][0]:.3f}–{U_['implied'][1]:.3f}/h from trajectories", AMBER_TXT),
             (f"{U_['s12_excl1']} of {U_['n_env']}", "environments where composition × s12 rate predicts μ with a "
                                                    "slope whose CI excludes 1 (slopes ≈ 0.1)", AMBER_TXT),
             (f"{U_['power_s12_hi'][0] * 100:.0f}–{U_['power_s12_hi'][1] * 100:.0f} %", "power to see an s12-sized "
              "spread in TFMN4 and TFMN7 4MXB: a rejection, not a null", TEAL))
    for i, (v, lab, col) in enumerate(cards):
        stat(s, x, BODY_TOP + 0.1 + i * 1.7, cw, v, lab, color=col, h=1.5, vsize=24, label_size=12.5)
    footer(s, "docs/COMMUNITY_UNMIXING.md §2.1, §2.3 · community_unmixing_{summary,forward,power}.csv")
    notes(s, "Two things the unmixing did establish. First, the s12 absolute rates spread far wider than the "
             "trajectory-only rates (because s12 also fits the OD with a hand-set prior). If they were right, "
             "cultures dominated by s12-fast pairs would grow detectably faster, and the power simulation says that "
             "would be seen 56-87 % of the time in TFMN4 and TFMN7 4MXB. It is not: the slopes are near 0.1 with "
             "intervals excluding 1. So community growth rejects the s12 spread; s12's ordering may still be "
             "useful, its absolute differences are not. Second, a lesson about this experimental design: every "
             "'detection' seen while building the analysis was a confound (noise structure, a plate-column effect, "
             "well effects). A design that is meant to unmix needs cultures that share pairs at known, different "
             "ratios.")


def s_biology(prs):
    s = light_slide(prs, "What the data say about the biology", "Six findings the analyses support, with the caveats "
                                                                 "of slides 17–18 and 21")
    e = D["envs"]
    mxs = [e[k] for k in INDEP]
    card_grid(s, (
        ("SELECTION", "Strong and fast", f"every culture sweeps; the median top pair goes from {SW['dom_median'][0] * 100:.0f} "
                                         f"to {SW['dom_median'][1] * 100:.0f} % of reads in 11 transfers (TFMN4)", False),
        ("FOUNDERS", "Winners start common", f"A81 wins {AL['a81_wins']} of {AL['n_cultures']} TFMN4 sweeps without an "
                                             "allele advantage; WGS-era A90 / A78 advantages do not replicate", False),
        ("EFFECT SIZE", "Pairs differ by a few %", f"relative rates SD {UX['implied'][0]:.3f}–{UX['implied'][1]:.3f}/h "
                                                   f"against community rates {min(m['mu'] for m in mxs):.2f}–"
                                                   f"{max(m['mu'] for m in mxs):.2f}/h; one rate per pair fits the "
                                                   "reads", False),
        ("CARBON SOURCE", "Guaiacol selects hardest", f"verA A183 sweeps guaiacol in both hosts; isovanillate and "
                                                      f"veratrate keep > {min(e['TFMN7_isovanillate_ACN3788_amplicon']['rich_last'], e['TFMN7_veratrate_ACN3788_amplicon']['rich_last']):.0f} "
                                                      "pairs; 4MXB in between", False),
        ("DYNAMICS", "Mostly static, some rise late", f"rates vary {S12['loso']}/h between cultures; dip-then-rise "
                                                      f"in {SEG['n_adopted']} of {SEG['n_testable']} WGS and 53–228 "
                                                      "amplicon trajectories per environment", False),
        ("GENOME", "Copy number rarely moves", f"one dgoA amplifier ({CN['pgi'][0]}), most lineages saturate; the "
                                               "verAB rise on vanillate is shared with its neighbour", True)),
        cols=3, y=BODY_TOP + 0.15, h=2.3, head_size=20, body_size=13)
    footer(s, "slides 5, 10, 11, 12, 14, 16, 20 · outputs_lims/REPORT.md")
    notes(s, "The biological reading, kept to what the data support. Selection is strong: every culture loses "
             "diversity fast and a few pairs take over within about a dozen transfers. Who takes over is decided "
             "largely by who starts common, so single-culture winners say little about enzyme quality. The "
             "intrinsic differences between pairs are small, a few percent of the growth rate, and mostly static; "
             "a minority of trajectories accelerate late (dip then rise), which could reflect secondary mutations "
             "or frequency dependence and is not resolved here. The carbon source matters most for how hard "
             "selection is: guaiacol is swept by A183 pairs in two hosts (bearing in mind the A183 question in "
             "TFMN4), while isovanillate and veratrate barely select. Allele effects do not replicate well across "
             "environments. Gene amplification is rare and saturating in these data.")


def s_next(prs):
    s = light_slide(prs, "What would sharpen the answers",
                    "Each limit above maps to a measurement (docs/EXPERIMENTAL_REQUIREMENTS.md)")
    stage_cards(s, (
        ("A", "absolute rates", "sample barcodes during exponential growth, with a spike-in or ddPCR anchor",
         "per-pair cells per hour in the competition"),
        ("B", "intrinsic rates", "monoculture growth curves of the top pairs (A81-B8, A183-B63, …)",
         "validates the rankings directly"),
        ("C", "unmixing", "defined, overlapping mixtures and model-fitted OD (6–11× more precise)",
         "makes s15 work on purpose"),
        ("D", "founders vs fitness", "many wells seeded from one library prep at known shares",
         "separates luck from allele effects"),
        ("E", "open flags", "A183, the noDNA well, the T3/T4 column effect, verAB co-amplification",
         "resolve before citing those numbers")),
        y=BODY_TOP + 0.15, h=3.6, num_size=30)
    band(s, BODY_TOP + 4.05, "ALSO", "a mock community at known ratios through the amplicon PCR (composition-dependent "
                                     "bias would masquerade as selection) and an OD → biomass calibration for gDW per hour")
    footer(s, "docs/EXPERIMENTAL_REQUIREMENTS.md (Goals A–C) · docs/COMMUNITY_UNMIXING.md §2.4 · docs/LIMS_REANALYSIS.md")
    notes(s, "What to measure next, by goal. Absolute per-pair rates inside the competition need two things the "
             "current design lacks: barcodes sampled during growth rather than at stationary phase, and an absolute "
             "abundance anchor. Intrinsic rates come most directly from monocultures of the top pairs, which would "
             "also test whether the competition rankings hold. Unmixing community growth becomes feasible only with "
             "known, overlapping compositions and a community rate several times more precise than one 3-reading "
             "window. Separating founder luck from allele effects needs replicate wells seeded identically. And "
             "the four data-quality flags should be settled with the wet lab first.")


def s_summary(prs):
    s = blank(prs)
    background(s, DEEP)
    title(s, "What the TFMN4 analysis says", dark=True)
    e = D["envs"]
    g1 = e["TFMN7_guaiacol_ACN3788_amplicon"]
    rows = ((f"R² {S12['r2']:.2f}", "one static growth rate per pair reproduces the read shares across cultures; "
                                    "the pairs differ by only a few percent of the community rate", MINT),
            (f"{AL['a81_wins']} of {AL['n_cultures']}", "TFMN4 sweeps won by verA A81 without an allele advantage: "
                                                        "founder effects decide most winners", AMBER),
            (f"{g1['rich_first']:.0f} → {g1['rich_last']:.0f}", f"pairs left on guaiacol, against > {MINRICH:.0f} on "
                                                                "isovanillate and veratrate: the carbon source sets "
                                                                "selection", MINT),
            (f"{UX['indep_power'][0] * 100:.0f}–{UX['indep_power'][1] * 100:.0f} %", "power to unmix per-pair rates "
             "from community growth: the identity holds, but composition moves μ by < 0.01/h", AMBER))
    for i, (v, lab, col) in enumerate(rows):
        y = BODY_TOP + 0.1 + i * 1.22
        rect(s, M, y, W - 2 * M, 1.0, CARD_DARK)
        tf = textbox(s, M + 0.3, y + 0.08, 3.3, 0.85, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, v, size=32, bold=True, color=col, font=HEAD, first=True, space_after=0)
        tf = textbox(s, M + 3.8, y + 0.08, W - 2 * M - 4.1, 0.85, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, lab, size=19, color=WHITE, first=True, space_after=0)
    footer(s, "github.com/freiburgermsu/TFMN4  ·  charts and numbers: presentation/brief_2026-12/make_brief_figures.py",
           dark=True)
    notes(s, "Four take-aways. First, the competition is well described by one static rate per pair, and those "
             "rates differ by only a few percent of the community's growth rate. Second, most sweeps are won by "
             "whichever pair starts common, so a pair's winning record is weak evidence of a better enzyme, and "
             "allele effects replicate poorly across experiments. Third, the carbon source sets the strength of "
             "selection: guaiacol sweeps hard, isovanillate and veratrate barely select. Fourth, the community "
             "growth rate is in principle the share-weighted mean of the pairs' rates, but with these designs and "
             "this OD precision it cannot be inverted to per-pair rates; absolute per-pair rates need new data.")


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    for fn in (s_cover, s_system, s_design, s_data, s_sweeps, s_math, s_pipeline, s_models, s_mu, s_alleles,
               s_s12, s_segmented, s_assays, s_copynumber, s_envs, s_selection, s_replication, s_flags,
               s_unmix_model, s_unmix_results, s_unmix_s12, s_biology, s_next, s_summary):
        fn(prs)
    prs.core_properties.title = "verAB variant fitness: the TFMN4 analysis (status, 2 December 2026)"
    prs.core_properties.author = "Andrew Freiburger"
    prs.save(OUT)
    print(f"{len(prs.slides._sldIdLst)} slides -> {OUT}")


if __name__ == "__main__":
    main()
