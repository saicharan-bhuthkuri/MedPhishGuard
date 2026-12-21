"""Generate the four publication-ready vector SVG figures for main.typ.

Reads measured data directly from results_v5/, results_v4/, and git commit
33ee6f3 (v1 baseline) so every plotted value matches the repository artifacts.
"""

from __future__ import annotations

import csv
import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT = "'Times New Roman', Times, 'Liberation Serif', Georgia, serif"

# Classic restrained IEEE publication palette (print- & grayscale-friendly)
NAVY = "#1A1A1A"
SLATE_DARK = "#1F2937"
SLATE = "#4B5563"
SLATE_MID = "#6B7280"
GRID = "#E5E7EB"
BORDER = "#6B7280"
BG_SOFT = "#F8F9FA"

BLUE = "#2B4C7E"
BLUE_LIGHT = "#EDF2F7"
BLUE_BORDER = "#4A6FA5"

AMBER = "#8A6234"
AMBER_LIGHT = "#F6F2EA"
AMBER_BORDER = "#9A7B4F"

TEAL = "#2C584D"
TEAL_LIGHT = "#ECF3F0"
TEAL_BORDER = "#4A7C6F"

CRIMSON = "#8B1E1E"
CRIMSON_LIGHT = "#F5ECEC"
CRIMSON_BORDER = "#A85555"

PURPLE = "#6D28D9"


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def svg_header(w: int, h: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="{FONT}">',
        "<defs>",
        '  <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{SLATE}"/>',
        "  </marker>",
        '  <marker id="arr-dash" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{SLATE_MID}"/>',
        "  </marker>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
    ]


def text_el(
    x: float,
    y: float,
    s: str,
    size: float = 14,
    weight: str = "normal",
    fill: str = NAVY,
    anchor: str = "start",
    style: str = "normal",
) -> str:
    st = f' font-style="{style}"' if style != "normal" else ""
    wt = f' font-weight="{weight}"' if weight != "normal" else ""
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}"{wt}{st} '
        f'fill="{fill}" text-anchor="{anchor}">{esc(s)}</text>'
    )


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str,
    rx: float = 7,
    sw: float = 1.6,
    dash: str = "",
) -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'
    )


def line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = GRID,
    sw: float = 1.0,
    dash: str = "",
    marker: str = "",
) -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    mk = f' marker-end="url(#{marker})"' if marker else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{stroke}" stroke-width="{sw}"{da}{mk}/>'
    )


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_git_json(commit: str, rel_path: str):
    out = subprocess.check_output(
        ["git", "show", f"{commit}:{rel_path}"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )
    return json.loads(out)


# ---------------------------------------------------------------------------
# Figure 1: Classic IEEE / TikZ-Style Technical Architecture Diagram
# ---------------------------------------------------------------------------
def build_fig1() -> Path:
    """Classic IEEE / TikZ-style technical architecture diagram.

    Plain white canvas, Times/serif math typography, muted desaturated tints,
    sharp orthogonal routing arrows, no banner headers, gradients, or shadows.
    """
    v7_alert = load_json(ROOT / "results_v7" / "table10_alert.json")
    v7_edge = load_json(ROOT / "results_v7" / "table8_edge_profiling.json")
    eg = v7_edge["edge_gateway"]
    ad = v7_edge["android_device"]
    sid_a = v7_alert["sample_id"]
    aw = v7_alert["attention_weights"]
    au, av, am = aw["url_text"], aw["screenshot"], aw["metadata"]
    prob = v7_alert["probability"]
    # Match table_x rounded text (half-up for values like 0.9125 -> 0.913)
    import re as _re
    _pm = _re.search(r"p\s*=\s*([0-9.]+)", v7_alert.get("table_x", {}).get("Classification", ""))
    prob_label = _pm.group(1) if _pm else f"{prob:.3f}"
    tau = v7_alert["threshold_tau"]
    shap_top = v7_alert["top_shap_features"]

    # Classic restrained academic palette (print- & grayscale-friendly)
    INK = "#1A1A1A"
    SUB = "#4B5563"
    RULE = "#6B7280"
    FAINT = "#D1D5DB"
    U_BG, U_BD, U_FG = "#EDF2F7", "#4A6FA5", "#2B4C7E"   # muted steel-blue
    V_BG, V_BD, V_FG = "#F6F2EA", "#9A7B4F", "#6B4E2E"   # muted ochre-sand
    M_BG, M_BD, M_FG = "#ECF3F0", "#4A7C6F", "#2C584D"   # muted sage-teal
    F_BG = "#F8F9FA"

    SERIF = "'Times New Roman', Times, 'Liberation Serif', Georgia, serif"
    SANS = "Arial, Helvetica, sans-serif"

    def stext(
        x: float,
        y: float,
        content: str,
        size: float = 11.5,
        weight: str = "normal",
        fill: str = INK,
        anchor: str = "start",
        italic: bool = False,
        family: str = SERIF,
    ) -> str:
        wt = f' font-weight="{weight}"' if weight != "normal" else ""
        it = ' font-style="italic"' if italic else ""
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}"'
            f'{wt}{it} fill="{fill}" text-anchor="{anchor}">{content}</text>'
        )

    def rect(
        x: float,
        y: float,
        w_r: float,
        h_r: float,
        fill: str = "#FFFFFF",
        stroke: str = INK,
        sw: float = 1.0,
        rx: float = 0.0,
        dash: str = "",
    ) -> str:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return (
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w_r:.1f}" height="{h_r:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'
        )

    def seg(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = INK,
        sw: float = 1.0,
        dash: str = "",
        arrow: bool = False,
    ) -> str:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = ' marker-end="url(#tikza)"' if arrow else ""
        return (
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{da}{mk}/>'
        )

    def poly(
        pts: list[tuple[float, float]],
        stroke: str = INK,
        sw: float = 1.0,
        dash: str = "",
        arrow: bool = False,
    ) -> str:
        d = "M " + " L ".join(f"{px_:.1f} {py_:.1f}" for px_, py_ in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = ' marker-end="url(#tikza)"' if arrow else ""
        return (
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linejoin="miter"{da}{mk}/>'
        )

    def math_sub(var: str, sub: str, sup: str = "") -> str:
        out = f'<tspan font-style="italic">{esc(var)}</tspan>'
        if sub:
            out += f'<tspan dy="2.8" font-size="74%">{esc(sub)}</tspan><tspan dy="-2.8">&#x200B;</tspan>'
        if sup:
            out += f'<tspan dy="-3.8" font-size="70%">{esc(sup)}</tspan><tspan dy="3.8">&#x200B;</tspan>'
        return out

    w, h = 1040, 444
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}">',
        "<defs>",
        '  <marker id="tikza" viewBox="0 0 8 8" refX="7.4" refY="4" '
        'markerWidth="6.0" markerHeight="6.0" orient="auto">',
        f'    <path d="M 0 1 L 7.4 4 L 0 7 L 1.6 4 z" fill="{INK}"/>',
        "  </marker>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
    ]

    # Small plain italic stage headers along top (no colored pills, no banner!)
    stage_hdrs = [
        (106, "Modal Inputs"),
        (308, "Lightweight Encoders"),
        (566, "Adaptive Attention Fusion"),
        (872, "Scoring &amp; Explanations"),
    ]
    for cx, title in stage_hdrs:
        p.append(stext(cx, 24, title, size=12.5, weight="bold", fill=INK, anchor="middle"))
    p.append(seg(20, 32, w - 20, 32, stroke=INK, sw=0.8))

    # Row centerlines for U, V, M
    ys = (88, 184, 280)
    bh = 74

    # -----------------------------------------------------------------------
    # COLUMN 1: INPUTS (x=22, w=168)
    # -----------------------------------------------------------------------
    inputs = [
        (ys[0], U_BG, U_BD, U_FG, "URL &amp; Notification", "U", "SMS / email + norm. URL", "NFKC, punycode, IDN aug."),
        (ys[1], V_BG, V_BD, V_FG, "Webpage Screenshot", "V", "Isolated sandbox render", "crop, affine, blur, JPEG"),
        (ys[2], M_BG, M_BD, M_FG, "Domain Metadata", "M", "17-d WHOIS/TLS/DNS/IDN", "log1p scale, missing flag"),
    ]
    for yc, bg, bd, fg, title, sym, l1, l2 in inputs:
        y0 = yc - bh / 2
        p.append(rect(22, y0, 168, bh, fill=bg, stroke=bd, sw=1.1, rx=2))
        p.append(stext(106, y0 + 21, f"{title} ({math_sub(sym, '')})", size=11.8, weight="bold", fill=fg, anchor="middle"))
        p.append(seg(36, y0 + 29, 176, y0 + 29, stroke=bd, sw=0.5))
        p.append(stext(106, y0 + 46, l1, size=10.8, fill=INK, anchor="middle"))
        p.append(stext(106, y0 + 62, l2, size=9.8, fill=SUB, anchor="middle", italic=True))

    # -----------------------------------------------------------------------
    # COLUMN 2: ENCODERS (x=220, w=176) — clean TikZ neural symbols
    # -----------------------------------------------------------------------
    # 2a. TinyBERT (3 thin stacked Transformer blocks)
    y0 = ys[0] - bh / 2
    p.append(rect(220, y0, 176, bh, fill="#FFFFFF", stroke=U_BD, sw=1.2, rx=2))
    p.append(rect(220, y0, 176, 19, fill=U_BG, stroke=U_BD, sw=0.9, rx=0))
    p.append(stext(308, y0 + 13.5, "TinyBERT Encoder", size=11.3, weight="bold", fill=U_FG, anchor="middle"))
    tx = 233
    for off in (28, 40, 52):
        p.append(rect(tx, y0 + off, 40, 8, fill=U_BG, stroke=U_FG, sw=0.85))
    # Subtle self-attention arc above top block
    p.append(f'<path d="M {tx+8} {y0+28} Q {tx+20} {y0+21} {tx+32} {y0+28}" fill="none" stroke="{U_FG}" stroke-width="0.9"/>')
    p.append(stext(284, y0 + 41, f"{math_sub('F', 'U')} = {math_sub('E', 'U')}({math_sub('U', '')})", size=12.0, fill=INK))
    p.append(stext(284, y0 + 57, "top layers unfrozen", size=9.8, fill=SUB, italic=True))

    # 2b. MobileNetV2 (4 shrinking CNN feature maps, isometric-clean)
    y0 = ys[1] - bh / 2
    p.append(rect(220, y0, 176, bh, fill="#FFFFFF", stroke=V_BD, sw=1.2, rx=2))
    p.append(rect(220, y0, 176, 19, fill=V_BG, stroke=V_BD, sw=0.9, rx=0))
    p.append(stext(308, y0 + 13.5, "MobileNetV2 (CNN)", size=11.3, weight="bold", fill=V_FG, anchor="middle"))
    for sx_b, sy_b, sw_b, sh_b in ((232, y0 + 26, 6, 38), (241, y0 + 30, 7, 30), (251, y0 + 34, 8, 22), (262, y0 + 38, 10, 14)):
        p.append(rect(sx_b, sy_b, sw_b, sh_b, fill=V_BG, stroke=V_FG, sw=0.85))
    p.append(stext(284, y0 + 41, f"{math_sub('F', 'V')} = {math_sub('E', 'V')}({math_sub('V', '')})", size=12.0, fill=INK))
    p.append(stext(284, y0 + 57, "BN-frozen stem", size=9.8, fill=SUB, italic=True))

    # 2c. Metadata MLP (clean 4-3-2 line-art neural graph)
    y0 = ys[2] - bh / 2
    p.append(rect(220, y0, 176, bh, fill="#FFFFFF", stroke=M_BD, sw=1.2, rx=2))
    p.append(rect(220, y0, 176, 19, fill=M_BG, stroke=M_BD, sw=0.9, rx=0))
    p.append(stext(308, y0 + 13.5, "Metadata MLP", size=11.3, weight="bold", fill=M_FG, anchor="middle"))
    ncols = [
        (235, [y0 + 29, y0 + 40, y0 + 51, y0 + 62]),
        (252, [y0 + 34, y0 + 45.5, y0 + 57]),
        (269, [y0 + 40, y0 + 51]),
    ]
    for ci in range(len(ncols) - 1):
        ax, ays = ncols[ci]
        bx, bys = ncols[ci + 1]
        for ay in ays:
            for by in bys:
                p.append(seg(ax, ay, bx, by, stroke="#9CA3AF", sw=0.6))
    for nx, nys in ncols:
        for ny in nys:
            p.append(f'<circle cx="{nx}" cy="{ny}" r="2.8" fill="{M_BG}" stroke="{M_FG}" stroke-width="0.9"/>')
    p.append(stext(284, y0 + 41, f"{math_sub('F', 'M')} = {math_sub('E', 'M')}({math_sub('M', '')})", size=12.0, fill=INK))
    p.append(stext(284, y0 + 57, "mask-aware dense", size=9.8, fill=SUB, italic=True))

    # Arrows Input -> Encoder
    for yc in ys:
        p.append(seg(190, yc, 219, yc, stroke=INK, sw=1.1, arrow=True))

    # -----------------------------------------------------------------------
    # COLUMN 3: ADAPTIVE ATTENTION FUSION (dashed TikZ block x=428, w=276)
    # -----------------------------------------------------------------------
    fx, fy, fw, fh = 428, 44, 276, 282
    p.append(rect(fx, fy, fw, fh, fill=F_BG, stroke=RULE, sw=1.1, dash="5,3"))

    # Projection + mask boxes (U, V, M)
    px_box = fx + 14
    for yc, bg, bd, fg, sym in (
        (ys[0], U_BG, U_BD, U_FG, "U"),
        (ys[1], V_BG, V_BD, V_FG, "V"),
        (ys[2], M_BG, M_BD, M_FG, "M"),
    ):
        p.append(rect(px_box, yc - 16, 40, 32, fill=bg, stroke=bd, sw=1.0, rx=1))
        p.append(stext(px_box + 20, yc + 4, math_sub("P", sym), size=11.8, weight="bold", fill=fg, anchor="middle"))
        p.append(seg(396, yc, px_box - 1, yc, stroke=INK, sw=1.1, arrow=True))
    p.append(stext(px_box + 20, fy + 16, "Proj. → d", size=9.3, fill=SUB, anchor="middle", italic=True))

    # Attention scoring sub-block (x=fx+78, w=122)
    ax_b, ay_b, aw_b, ah_b = fx + 78, fy + 26, 122, 198
    p.append(rect(ax_b, ay_b, aw_b, ah_b, fill="#FFFFFF", stroke=INK, sw=1.1, rx=1))
    p.append(stext(ax_b + aw_b / 2, ay_b + 17, "Attention Scoring", size=10.8, weight="bold", fill=INK, anchor="middle"))
    p.append(seg(ax_b + 10, ay_b + 24, ax_b + aw_b - 10, ay_b + 24, stroke=FAINT, sw=0.8))

    p.append(
        stext(
            ax_b + aw_b / 2,
            ay_b + 43,
            f"{math_sub('e', 'i')} = {math_sub('w', 'i', 'T')} tanh({math_sub('W', 'i')}{math_sub('F', 'i')}+{math_sub('b', 'i')})",
            size=9.7,
            fill=INK,
            anchor="middle",
        )
    )
    p.append(
        stext(
            ax_b + aw_b / 2,
            ay_b + 62,
            f"{math_sub('α', 'i')} = softmax({math_sub('e', 'i')})",
            size=10.2,
            weight="bold",
            fill=INK,
            anchor="middle",
        )
    )
    p.append(stext(ax_b + aw_b / 2, ay_b + 76, "mask → 0 if offline", size=9.0, fill=SUB, anchor="middle", italic=True))

    # Clean minimal bar chart of MPG_02221 weights inside Attention block (print-friendly)
    p.append(seg(ax_b + 10, ay_b + 86, ax_b + aw_b - 10, ay_b + 86, stroke=FAINT, sw=0.8))
    p.append(stext(ax_b + aw_b / 2, ay_b + 101, f"Example ({sid_a})", size=8.8, fill=SUB, anchor="middle", italic=True))
    for bi, (sym, val, col) in enumerate((("U", au, U_FG), ("V", av, V_FG), ("M", am, M_FG))):
        by_r = ay_b + 114 + bi * 22
        p.append(stext(ax_b + 11, by_r + 8, math_sub("α", sym), size=9.8, fill=INK))
        p.append(rect(ax_b + 31, by_r, 56, 9, fill="#F3F4F6", stroke=FAINT, sw=0.6))
        p.append(rect(ax_b + 31, by_r, val * 56.0 / 0.50, 9, fill=col, stroke=col, sw=0.5))
        p.append(stext(ax_b + 93, by_r + 8, f"{val:.2f}", size=9.0, fill=INK, family=SANS))

    p.append(stext(ax_b + aw_b / 2, ay_b + 188, "∑ αᵢ = 1 (normalized)", size=8.9, fill=SUB, anchor="middle", italic=True))

    # Orthogonal arrows from Proj chips into Attention block AND bypass lines to ⊗/⊕
    for bi, yc in enumerate(ys):
        tgt_y = ay_b + 118.5 + bi * 22
        p.append(poly([(px_box + 40, yc), (px_box + 52, yc), (px_box + 52, tgt_y), (ax_b - 1, tgt_y)], stroke=INK, sw=0.95, arrow=True))

    # Weighted-sum circular operator node (⊕) at right side of Fusion box
    sx_c, sy_c = fx + 236, ys[1] - 15
    p.append(f'<circle cx="{sx_c}" cy="{sy_c}" r="16" fill="#FFFFFF" stroke="{INK}" stroke-width="1.3"/>')
    p.append(seg(sx_c - 7, sy_c, sx_c + 7, sy_c, stroke=INK, sw=1.3))
    p.append(seg(sx_c, sy_c - 7, sx_c, sy_c + 7, stroke=INK, sw=1.3))
    p.append(seg(ax_b + aw_b, sy_c, sx_c - 17, sy_c, stroke=INK, sw=1.1, arrow=True))
    p.append(stext(sx_c, sy_c + 30, f"{math_sub('F', 'fusion')}", size=10.6, weight="bold", fill=INK, anchor="middle"))
    p.append(stext(sx_c, sy_c + 43, "= ∑ αᵢ Fᵢ", size=9.4, fill=SUB, anchor="middle", italic=True))

    # Plain training-time regularization footnote inside bottom of dashed fusion box
    p.append(seg(fx + 14, fy + 238, fx + fw - 14, fy + 238, stroke=FAINT, sw=0.8))
    p.append(
        stext(
            fx + fw / 2,
            fy + 255,
            "Training loss:  BCE + aux. per-branch BCE",
            size=9.2,
            fill=SUB,
            anchor="middle",
            italic=True,
        )
    )
    p.append(
        stext(
            fx + fw / 2,
            fy + 269,
            "modality dropout, entropy reg., label smoothing (0.03)",
            size=8.9,
            fill=SUB,
            anchor="middle",
            italic=True,
        )
    )

    # -----------------------------------------------------------------------
    # COLUMN 4: CLASSIFIER, THRESHOLD AXIS & EXPLAINABILITY (x=736, w=282)
    # -----------------------------------------------------------------------
    x4, w4 = 736, 282

    # 4a. Risk Classifier & plain axis threshold bar (y=44, h=124)
    p.append(rect(x4, 44, w4, 124, fill="#FFFFFF", stroke=INK, sw=1.2, rx=2))
    p.append(rect(x4, 44, w4, 21, fill="#F3F4F6", stroke=INK, sw=0.9, rx=0))
    p.append(
        stext(
            x4 + w4 / 2,
            58.5,
            f"Sigmoid Classifier:   {math_sub('p', '')} = σ({math_sub('w', 'f', 'T')}{math_sub('F', 'fusion')}+{math_sub('b', 'f')})",
            size=10.6,
            weight="bold",
            fill=INK,
            anchor="middle",
        )
    )

    # Orthogonal arrow from ⊕ -> Classifier
    p.append(poly([(sx_c + 16, sy_c), (fx + fw + 16, sy_c), (fx + fw + 16, 106), (x4 - 1, 106)], stroke=INK, sw=1.15, arrow=True))

    # Plain academic 1D probability axis (0 --- τ=0.76 --- p=0.995 --- 1)
    gx0, gy0, gw0 = x4 + 26, 109, w4 - 52
    # Light shaded alert zone [tau, 1.0]
    tx_tau = gx0 + gw0 * tau
    px_val = gx0 + gw0 * min(prob, 0.995)
    p.append(rect(tx_tau, gy0 - 11, gx0 + gw0 - tx_tau, 22, fill="#F2EBEB", stroke="none", sw=0))
    p.append(seg(gx0, gy0, gx0 + gw0, gy0, stroke=INK, sw=1.2))
    for tv, tlab in ((0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")):
        tx_t = gx0 + gw0 * tv
        p.append(seg(tx_t, gy0 - 4, tx_t, gy0 + 4, stroke=INK, sw=1.0))
        p.append(stext(tx_t, gy0 + 17, tlab, size=9.0, fill=SUB, anchor="middle", family=SANS))
    # Threshold vertical dashed tick (label neatly ABOVE axis, wide gap from p=0.966)
    p.append(seg(tx_tau, gy0 - 12, tx_tau, gy0 + 10, stroke=INK, sw=1.4, dash="3,2"))
    p.append(stext(tx_tau, gy0 - 16, f"τ = {tau:.2f}", size=9.4, weight="bold", fill=INK, anchor="middle"))
    # Sample marker (solid small circle) with label cleanly ABOVE axis
    p.append(f'<circle cx="{px_val:.1f}" cy="{gy0:.1f}" r="4.0" fill="#8B1E1E" stroke="#FFFFFF" stroke-width="0.9"/>')
    p.append(stext(px_val + 2, gy0 - 16, f"p = {prob_label}", size=9.3, weight="bold", fill="#8B1E1E", anchor="end"))
    # Small region captions under axis (shifted down 4px to clear τ = 0.76)
    p.append(stext(gx0 + (tx_tau - gx0) / 2, gy0 + 40, "p &lt; τ : not flagged", size=9.5, fill=SUB, anchor="middle", italic=True))
    p.append(stext(tx_tau + (gx0 + gw0 - tx_tau) / 2, gy0 + 40, "alert", size=9.5, weight="bold", fill="#8B1E1E", anchor="middle"))
    p.append(stext(x4 + w4 / 2, gy0 + 53, "(note: unflagged ≠ guaranteed safe)", size=8.6, fill=SUB, anchor="middle", italic=True))

    # 4b. Explainability block (y=194, h=132)
    p.append(rect(x4, 194, w4, 132, fill="#FFFFFF", stroke=INK, sw=1.2, rx=2))
    p.append(rect(x4, 194, w4, 21, fill="#F3F4F6", stroke=INK, sw=0.9, rx=0))
    p.append(stext(x4 + w4 / 2, 208.5, f"Explainability Outputs ({sid_a})", size=10.6, weight="bold", fill=INK, anchor="middle"))

    # Dashed orthogonal feed from Fusion attention -> Explainability
    p.append(poly([(ax_b + aw_b, ay_b + 172), (fx + fw + 16, ay_b + 172), (fx + fw + 16, 260), (x4 - 1, 260)], stroke=RULE, sw=0.95, dash="4,3", arrow=True))
    p.append(seg(x4 + w4 / 2, 168, x4 + w4 / 2, 193, stroke=RULE, sw=0.95, dash="3,2", arrow=True))

    # Sub-panel 1: Attention share
    ax_p, ay_p, aw_p, ah_p = x4 + 10, 224, 80, 92
    p.append(rect(ax_p, ay_p, aw_p, ah_p, fill=F_BG, stroke=FAINT, sw=0.9))
    p.append(stext(ax_p + aw_p / 2, ay_p + 13, "Attention", size=9.6, weight="bold", fill=INK, anchor="middle"))
    by_base = ay_p + 68
    p.append(seg(ax_p + 10, by_base, ax_p + aw_p - 10, by_base, stroke=INK, sw=0.8))
    for i_a, (lbl_a, val_a, col_a) in enumerate((("U", au, U_FG), ("V", av, V_FG), ("M", am, M_FG))):
        bh_a = val_a * 92.0
        bx_a = ax_p + 13 + i_a * 20
        p.append(rect(bx_a, by_base - bh_a, 14, bh_a, fill=col_a, stroke=INK, sw=0.5))
        p.append(stext(bx_a + 7, by_base - bh_a - 3, f"{val_a:.2f}", size=7.2, fill=INK, anchor="middle", family=SANS))
        p.append(stext(bx_a + 7, by_base + 11, lbl_a, size=8.6, fill=INK, anchor="middle", italic=True))
    p.append(stext(ax_p + aw_p / 2, ay_p + 87, "weights α", size=7.8, fill=SUB, anchor="middle", italic=True))

    # Sub-panel 2: SHAP bars
    sx_p, sy_p, sw_p, sh_p = x4 + 98, 224, 96, 92
    p.append(rect(sx_p, sy_p, sw_p, sh_p, fill=F_BG, stroke=FAINT, sw=0.9))
    p.append(stext(sx_p + sw_p / 2, sy_p + 13, "SHAP (M)", size=9.6, weight="bold", fill=INK, anchor="middle"))
    short_names = {"host_len": "host_len", "domain_age_days": "dom_age", "domain_brand_similarity": "brand_sim", "slash_count": "slash_cnt", "cert_age_days": "cert_age"}
    max_s = max(abs(v) for _, v in shap_top) or 1.0
    for si, (sname, sval) in enumerate(shap_top[:3]):
        ry = sy_p + 25 + si * 20
        p.append(stext(sx_p + 6, ry + 7, short_names.get(sname, sname[:8]), size=7.6, fill=INK, family=SANS))
        bw_s = max(6.0, abs(sval) / max_s * 82.0)
        p.append(rect(sx_p + 6, ry + 9.5, bw_s, 5.5, fill="#8B1E1E" if sval > 0 else M_FG, stroke=INK, sw=0.4))
        p.append(stext(sx_p + sw_p - 6, ry + 7, f"{sval:+.1f}", size=7.3, fill=INK, anchor="end", family=SANS))
    p.append(stext(sx_p + sw_p / 2, sy_p + 87, "top drivers", size=7.8, fill=SUB, anchor="middle", italic=True))

    # Sub-panel 3: Grad-CAM monochrome/hatched saliency box
    cx_p, cy_p, cw_p, ch_p = x4 + 202, 224, 70, 92
    p.append(rect(cx_p, cy_p, cw_p, ch_p, fill=F_BG, stroke=FAINT, sw=0.9))
    p.append(stext(cx_p + cw_p / 2, cy_p + 13, "Grad-CAM", size=9.6, weight="bold", fill=INK, anchor="middle"))
    fg_x, fg_y, fg_w, fg_h = cx_p + 12, cy_p + 20, 46, 56
    p.append(rect(fg_x, fg_y, fg_w, fg_h, fill="#FFFFFF", stroke=INK, sw=0.8))
    p.append(seg(fg_x, fg_y + 8, fg_x + fg_w, fg_y + 8, stroke=FAINT, sw=0.8))
    p.append(rect(fg_x + 5, fg_y + 14, 24, 4, fill="#D1D5DB", stroke="none"))
    # Highlighted form + CTA region drawn cleanly with dashed box & pale tint
    p.append(rect(fg_x + 4, fg_y + 24, 38, 28, fill="#E8C9C9", stroke="#8B1E1E", sw=0.85, dash="2.5,1.5"))
    p.append(rect(fg_x + 7, fg_y + 27, 32, 6, fill="#FFFFFF", stroke=RULE, sw=0.5))
    p.append(rect(fg_x + 7, fg_y + 35, 32, 6, fill="#FFFFFF", stroke=RULE, sw=0.5))
    p.append(rect(fg_x + 12, fg_y + 43, 22, 6, fill="#8B1E1E", stroke="none"))
    p.append(stext(cx_p + cw_p / 2, cy_p + 87, "form / CTA", size=7.8, fill=SUB, anchor="middle", italic=True))

    # -----------------------------------------------------------------------
    # BOTTOM STRIP: TIERED EDGE DEPLOYMENT (plain dashed IEEE block)
    # -----------------------------------------------------------------------
    p.append(rect(22, 348, w - 44, 80, fill="#FFFFFF", stroke=RULE, sw=1.0, dash="5,3"))
    p.append(stext(34, 365, "Tiered Edge Deployment Architecture", size=10.6, weight="bold", fill=INK))
    p.append(
        stext(
            w - 34,
            365,
            "(Table VIII: x86_64 ONNX Runtime simulation; physical Pi / Android profiling pending)",
            size=8.9,
            fill=SUB,
            anchor="end",
            italic=True,
        )
    )

    tiers = [
        (36, 198, "#FFFFFF", "Wearable Device", "CGM / watch / BP cuff", "local health telemetry"),
        (
            274, 232, M_BG, "Smartphone (INT8, 2 thr.)",
            f"{ad['model_size_mb']:.2f} MB | {ad['peak_ram_mb']:.1f} MB RAM",
            f"{ad['end_to_end_latency_ms']:.1f} ms e2e | {ad['energy_per_inference_j']:.2f} J (est.)",
        ),
        (
            546, 232, U_BG, "Edge Gateway (FP32, 4 thr.)",
            f"{eg['model_size_mb']:.2f} MB | {eg['peak_ram_mb']:.1f} MB RAM",
            f"{eg['end_to_end_latency_ms']:.1f} ms e2e | {eg['energy_per_inference_j']:.2f} J (est.)",
        ),
        (818, 186, "#FFFFFF", "Hospital / Cloud", "signed model updates", "privacy-safe telemetry"),
    ]
    for i, (tx, tw, tbg, ttitle, tl1, tl2) in enumerate(tiers):
        p.append(rect(tx, 375, tw, 44, fill=tbg, stroke=INK, sw=1.0, rx=1))
        p.append(stext(tx + tw / 2, 390, ttitle, size=10.3, weight="bold", fill=INK, anchor="middle"))
        p.append(stext(tx + tw / 2, 403, tl1, size=8.9, fill=INK, anchor="middle", family=SANS))
        p.append(stext(tx + tw / 2, 414, tl2, size=8.5, fill=SUB, anchor="middle", italic=True))
        if i < len(tiers) - 1:
            nx = tiers[i + 1][0]
            p.append(seg(tx + tw, 397, nx - 1, 397, stroke=INK, sw=1.0, arrow=True))
            lbl = ("BLE", "escalate", "TLS")[i]
            p.append(stext((tx + tw + nx) / 2, 392, lbl, size=8.1, fill=SUB, anchor="middle", italic=True))

    p.append("</svg>")
    out = OUT_DIR / "fig1_architecture.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Figure 2: Train vs. Validation Loss & F1 Curves (v7, seed 42)
# ---------------------------------------------------------------------------
def build_fig2() -> Path:
    hist_path = ROOT / "results_v7" / "training_history_seed42.csv"
    rows: dict[str, list[dict[str, float]]] = {}
    with hist_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["model"], []).append(
                {k: float(v) for k, v in r.items() if k != "model"}
            )

    mpg = sorted(rows["MedPhishGuard"], key=lambda d: d["epoch"])
    static = sorted(rows["Static fusion"], key=lambda d: d["epoch"])
    best_ep = int(mpg[0]["best_epoch"])
    mpg_best = next(d for d in mpg if int(d["epoch"]) == best_ep)
    static_best_ep = int(static[0]["best_epoch"])
    static_stop_ep = int(static[-1]["epoch"])

    w, h = 960, 382
    p = svg_header(w, h)

    p.append(
        text_el(
            w / 2,
            24,
            "v7 Training vs. Validation Convergence (Seed 42, 10,000 Samples, Patience = 6)",
            size=16.5,
            weight="bold",
            fill=NAVY,
            anchor="middle",
        )
    )
    p.append(
        text_el(
            w / 2,
            43,
            f"Best MedPhishGuard checkpoint at epoch {best_ep}/{int(mpg[-1]['epoch'])}: "
            f"gap_BCE = {mpg_best['gap_bce']:+.4f}, gap_F1 = {mpg_best['gap_f1']:+.4f}  |  "
            f"Static fusion stopped at epoch {static_stop_ep} (best ep {static_best_ep})",
            size=12.4,
            fill=SLATE,
            anchor="middle",
        )
    )

    def draw_panel(
        px: float,
        py: float,
        pw: float,
        ph: float,
        title: str,
        ylabel: str,
        key_train: str,
        key_val: str,
        ymin: float,
        ymax: float,
        yticks: list[float],
        legend_pos: str,
        ann_text: str,
        ann_y_val: float,
        ann_side: str = "right",
    ) -> None:
        xmin, xmax = 0.0, 33.5

        def sx(ep: float) -> float:
            return px + (ep - xmin) / (xmax - xmin) * pw

        def sy(val: float) -> float:
            return py + ph - (val - ymin) / (ymax - ymin) * ph

        p.append(box(px, py, pw, ph, "#FFFFFF", BORDER, rx=0, sw=1.1))
        p.append(text_el(px + pw / 2, py - 11, title, size=14.8, weight="bold", fill=NAVY, anchor="middle"))

        for yt in yticks:
            yy = sy(yt)
            p.append(line(px, yy, px + pw, yy, stroke=GRID, sw=0.9))
            p.append(text_el(px - 8, yy + 4.5, f"{yt:.2f}", size=12.0, fill=SLATE, anchor="end"))

        for xt in (0, 5, 10, 15, 20, 25, 30):
            xx = sx(xt)
            p.append(line(xx, py, xx, py + ph, stroke=GRID, sw=0.8))
            p.append(text_el(xx, py + ph + 17, str(xt), size=12.0, fill=SLATE, anchor="middle"))

        p.append(text_el(px + pw / 2, py + ph + 35, "Epoch", size=13.0, weight="bold", fill=SLATE_DARK, anchor="middle"))
        p.append(
            f'<text x="{px - 48:.1f}" y="{py + ph / 2:.1f}" font-size="13.0" font-weight="bold" '
            f'fill="{SLATE_DARK}" text-anchor="middle" '
            f'transform="rotate(-90 {px - 48:.1f} {py + ph / 2:.1f})">{esc(ylabel)}</text>'
        )

        p.append(line(sx(best_ep), py, sx(best_ep), py + ph, stroke=SLATE_MID, sw=1.5, dash="5,4"))

        def poly(data: list[dict[str, float]], key: str, color: str, sw: float, dash: str = "") -> None:
            pts = " ".join(f"{sx(d['epoch']):.2f},{sy(d[key]):.2f}" for d in data)
            da = f' stroke-dasharray="{dash}"' if dash else ""
            p.append(
                f'<polyline points="{pts}" fill="none" stroke="{color}" '
                f'stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{da}/>'
            )

        poly(static, key_val, TEAL, 2.0, "6,4")
        poly(mpg, key_train, BLUE, 2.2)
        poly(mpg, key_val, AMBER, 2.2)

        p.append(f'<circle cx="{sx(best_ep):.2f}" cy="{sy(mpg_best[key_val]):.2f}" r="4.5" fill="{AMBER}" stroke="#FFFFFF" stroke-width="1.2"/>')
        p.append(f'<circle cx="{sx(best_ep):.2f}" cy="{sy(mpg_best[key_train]):.2f}" r="3.8" fill="{BLUE}" stroke="#FFFFFF" stroke-width="1.1"/>')

        ax = sx(best_ep) + 8 if ann_side == "right" else sx(best_ep) - 8
        anc = "start" if ann_side == "right" else "end"
        ay = sy(ann_y_val)
        bx_w = 132
        bx_x = ax - 2 if anc == "start" else ax - bx_w - 2
        p.append(f'<rect x="{bx_x:.1f}" y="{ay - 18:.1f}" width="{bx_w:.1f}" height="32" rx="2" fill="#FFFFFF" fill-opacity="0.94"/>')
        p.append(text_el(ax, ay - 6, f"Best ep {best_ep} / {int(mpg[-1]['epoch'])}", size=11.0, weight="bold", fill=SLATE_DARK, anchor=anc))
        p.append(text_el(ax, ay + 9, ann_text, size=10.5, fill=SLATE, anchor=anc))

        lw, lh = 194, 84
        lx = px + pw - lw - 10
        ly = py + 14 if legend_pos == "tr" else py + ph - lh - 12
        p.append(box(lx, ly, lw, lh, "#FFFFFF", BORDER, rx=2, sw=0.9))
        items = [
            (BLUE, "", "MedPhishGuard Train"),
            (AMBER, "", "MedPhishGuard Val"),
            (TEAL, "6,4", "Static Fusion Val"),
            (SLATE_MID, "5,4", f"Best Checkpoint (ep {best_ep})"),
        ]
        for idx, (col, dsh, lab) in enumerate(items):
            iy = ly + 17 + idx * 19
            p.append(line(lx + 10, iy - 3.5, lx + 34, iy - 3.5, stroke=col, sw=2.1, dash=dsh))
            p.append(text_el(lx + 41, iy, lab, size=11.0, fill=SLATE_DARK))

    draw_panel(
        px=72,
        py=82,
        pw=384,
        ph=248,
        title="(a) Binary Cross-Entropy (BCE) Loss",
        ylabel="BCE Loss",
        key_train="train_bce",
        key_val="val_bce",
        ymin=0.0,
        ymax=0.36,
        yticks=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35],
        legend_pos="tr",
        ann_text=f"val={mpg_best['val_bce']:.4f}, gap={mpg_best['gap_bce']:+.4f}",
        ann_y_val=0.145,
        ann_side="right",
    )

    draw_panel(
        px=548,
        py=82,
        pw=384,
        ph=248,
        title="(b) Clean Train vs. Validation F1-Score",
        ylabel="F1-Score",
        key_train="train_f1",
        key_val="val_f1",
        ymin=0.905,
        ymax=1.005,
        yticks=[0.91, 0.93, 0.95, 0.97, 0.99],
        legend_pos="br",
        ann_text=f"val={mpg_best['val_f1']:.4f}, gap={mpg_best['gap_f1']:+.4f}",
        ann_y_val=0.962,
        ann_side="right",
    )

    p.append("</svg>")
    out = OUT_DIR / "fig2_learning_curves_v7.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Figure 3: Modality Attention Weights (v1 vs. v4 vs. v5 + Dynamic Reweighting)
# ---------------------------------------------------------------------------
def build_fig3() -> Path:
    v1_alert = load_git_json("33ee6f3", "results/table10_alert.json")["attention_weights"]
    v5_alert = load_json(ROOT / "results_v5" / "table10_alert.json")["attention_weights"]
    v7_alert = load_json(ROOT / "results_v7" / "table10_alert.json")["attention_weights"]

    v7_rob = {r["condition"]: r["alpha_mean"] for r in load_json(ROOT / "results_v7" / "table9_multiseed_robustness.json")}
    v7_miss = {r["condition"]: r["alpha_mean"] for r in load_json(ROOT / "results_v7" / "missing_modality_multiseed.json")}

    w, h = 960, 408
    p = svg_header(w, h)
    p.append(
        text_el(
            w / 2,
            24,
            "Modality Attention Weights: Collapse Recovery (v1 vs. v5/v7) and 5-Seed Reweighting (v7)",
            size=15.8,
            weight="bold",
            fill=NAVY,
            anchor="middle",
        )
    )
    p.append(
        text_el(
            w / 2,
            43,
            "Attention weights sum to 1.0 per sample; dashed horizontal line marks uniform balance (1/3 = 0.333).",
            size=12.3,
            fill=SLATE,
            anchor="middle",
        )
    )

    def draw_grouped_bars(
        px: float,
        py: float,
        pw: float,
        ph: float,
        title: str,
        groups: list[str],
        series: list[tuple[str, str, list[float]]],
        legend_items: list[tuple[str, str]],
        note: str = "",
    ) -> None:
        ymin, ymax = 0.0, 1.06

        def sy(val: float) -> float:
            return py + ph - (val - ymin) / (ymax - ymin) * ph

        p.append(text_el(px + pw / 2, py - 30, title, size=14.3, weight="bold", fill=NAVY, anchor="middle"))

        # Legend cleanly ABOVE the plot frame (never collides with 0.954 bar)
        lx, ly = px + 6, py - 19
        item_w = pw / len(legend_items)
        for li, (col, lab) in enumerate(legend_items):
            ix = lx + li * item_w
            p.append(f'<rect x="{ix:.1f}" y="{ly:.1f}" width="12" height="10" rx="2" fill="{col}"/>')
            p.append(text_el(ix + 16, ly + 9, lab, size=11.1, weight="bold", fill=SLATE_DARK))

        p.append(box(px, py, pw, ph, "#FFFFFF", BORDER, rx=0, sw=1.2))

        for yt in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            yy = sy(yt)
            p.append(line(px, yy, px + pw, yy, stroke=GRID, sw=0.9))
            p.append(text_el(px - 8, yy + 4.5, f"{yt:.1f}", size=12.2, fill=SLATE, anchor="end"))

        # Uniform 1/3 reference line, labeled cleanly outside right edge
        p.append(line(px, sy(1 / 3), px + pw, sy(1 / 3), stroke=SLATE_MID, sw=1.2, dash="4,3"))
        p.append(text_el(px + pw + 4, sy(1 / 3) + 3.8, "1/3", size=10.2, weight="bold", fill=SLATE_MID, anchor="start"))

        p.append(
            f'<text x="{px - 44:.1f}" y="{py + ph / 2:.1f}" font-size="12.8" font-weight="bold" '
            f'fill="{SLATE_DARK}" text-anchor="middle" '
            f'transform="rotate(-90 {px - 44:.1f} {py + ph / 2:.1f})">Attention Weight (alpha)</text>'
        )

        ng = len(groups)
        ns = len(series)
        group_w = pw / ng
        bar_w = min(30.0, (group_w * 0.72) / ns)
        gap = 4.0
        cluster_w = ns * bar_w + (ns - 1) * gap

        for gi, gname in enumerate(groups):
            cx = px + (gi + 0.5) * group_w
            start_x = cx - cluster_w / 2
            for si, (_, color, vals) in enumerate(series):
                v = vals[gi]
                bx = start_x + si * (bar_w + gap)
                by = sy(v)
                bh = sy(0.0) - by
                if bh > 0:
                    p.append(f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bar_w:.2f}" height="{bh:.2f}" rx="2" fill="{color}"/>')
                lbl_y = by - 5
                # Crisp white halo behind value labels near the 1/3 dashed line
                if 0.28 <= v <= 0.39:
                    p.append(f'<rect x="{bx - 2:.2f}" y="{lbl_y - 10:.2f}" width="{bar_w + 4:.2f}" height="12.5" rx="2" fill="#FFFFFF" fill-opacity="0.92"/>')
                p.append(
                    text_el(
                        bx + bar_w / 2,
                        lbl_y,
                        f"{v:.3f}",
                        size=10.4,
                        weight="bold" if v >= 0.90 or v <= 0.02 else "normal",
                        fill=CRIMSON if (v >= 0.90 or (color == CRIMSON and v <= 0.02)) else SLATE_DARK,
                        anchor="middle",
                    )
                )
            lines = gname.split("\n")
            for li, ln in enumerate(lines):
                p.append(text_el(cx, py + ph + 17 + li * 14, ln, size=11.8, weight="bold", fill=SLATE_DARK, anchor="middle"))

        if note:
            p.append(text_el(px + pw / 2, py + ph + 48, note, size=11.0, fill=SLATE, anchor="middle"))

    draw_grouped_bars(
        px=68,
        py=104,
        pw=372,
        ph=240,
        title="(a) Example Alert: v1 vs. v5 vs. v7",
        groups=["URL / Text\n(U)", "Screenshot\n(V)", "Metadata\n(M)"],
        series=[
            ("v1", CRIMSON, [v1_alert["url_text"], v1_alert["screenshot"], v1_alert["metadata"]]),
            ("v5", AMBER, [v5_alert["url_text"], v5_alert["screenshot"], v5_alert["metadata"]]),
            ("v7", BLUE, [v7_alert["url_text"], v7_alert["screenshot"], v7_alert["metadata"]]),
        ],
        legend_items=[
            (CRIMSON, "v1 (collapsed)"),
            (AMBER, "v5 (MPG_02221)"),
            (BLUE, "v7 (MPG_07876)"),
        ],
        note="v1 collapsed 95.4% onto Screenshot; v5/v7 balance all three streams.",
    )

    draw_grouped_bars(
        px=536,
        py=104,
        pw=372,
        ph=240,
        title="(b) v7 5-Seed Mean Test Attention (N = 1,250)",
        groups=["Clean Test\n(all present)", "Screenshot\nManipulation", "Missing\nMetadata"],
        series=[
            ("URL/text", BLUE, [v7_rob["Clean test samples"][0], v7_rob["Screenshot manipulation"][0], v7_miss["Missing metadata"][0]]),
            ("Screenshot", AMBER, [v7_rob["Clean test samples"][1], v7_rob["Screenshot manipulation"][1], v7_miss["Missing metadata"][1]]),
            ("Metadata", TEAL, [v7_rob["Clean test samples"][2], v7_rob["Screenshot manipulation"][2], v7_miss["Missing metadata"][2]]),
        ],
        legend_items=[
            (BLUE, "URL / Text (U)"),
            (AMBER, "Screenshot (V)"),
            (TEAL, "Metadata (M)"),
        ],
        note=f"v7 downweights attacked V ({v7_rob['Clean test samples'][1]:.3f} → {v7_rob['Screenshot manipulation'][1]:.3f}) & masks missing M to 0.000.",
    )

    p.append("</svg>")
    out = OUT_DIR / "fig3_attention_weights.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Figure 4: Robustness Comparison Across Conditions (v1 vs. v4 vs. v5)
# ---------------------------------------------------------------------------
def build_fig4() -> Path:
    v1_rob = {r["condition"]: r["f1"] for r in load_git_json("33ee6f3", "results/table9_robustness.json")}
    v6_rob = {r["condition"]: r["f1_mean"] for r in load_json(ROOT / "results_v6" / "table9_multiseed_robustness.json")}
    v7_rob = {r["condition"]: r["f1_mean"] for r in load_json(ROOT / "results_v7" / "table9_multiseed_robustness.json")}

    # 7 conditions (shows v6 -> v7 IDN/homoglyph recovery right on the chart!)
    conds = [
        ("Clean test samples", "Clean\nTest"),
        ("URL obfuscation", "URL\nObfuscation"),
        ("IDN / homoglyph URL", "IDN /\nHomoglyph"),
        ("Text modification", "Text\nMod."),
        ("Screenshot manipulation", "Screenshot\nManip."),
        ("Combined multimodal attack", "Combined\nAttack"),
        ("Chronological unseen campaigns", "Chrono.\nUnseen"),
    ]

    w, h = 960, 404
    p = svg_header(w, h)
    p.append(
        text_el(
            w / 2,
            24,
            "Robustness F1-Score Across Attack & Shift Conditions (v1 vs. v6 vs. v7 5-Seed Mean)",
            size=15.8,
            weight="bold",
            fill=NAVY,
            anchor="middle",
        )
    )
    idn_gain_pp = (v7_rob["IDN / homoglyph URL (both cls)"] - v6_rob["IDN / homoglyph URL"]) * 100.0
    p.append(
        text_el(
            w / 2,
            43,
            f"v7 adds NFKC + punycode decoding + confusable folding + 17-d IDN flags (+{idn_gain_pp:.2f} pp on IDN / homoglyph vs. v6).",
            size=12.0,
            fill=SLATE,
            anchor="middle",
        )
    )

    px, py, pw, ph = 70, 92, 862, 240
    ymin, ymax = 0.50, 1.07

    def sy(val: float) -> float:
        return py + ph - (val - ymin) / (ymax - ymin) * ph

    legend_items = [
        (CRIMSON, "v1 Baseline (STANDARD, N=360)"),
        (AMBER, "v6 HARD_REALISTIC (10k, 5 seeds)"),
        (BLUE, "v7 HARD_REALISTIC + IDN (10k, 5 seeds)"),
    ]
    lw = 758
    lx = px + (pw - lw) / 2
    ly = 62
    for li, (col, lab) in enumerate(legend_items):
        ix = lx + li * 256
        p.append(f'<rect x="{ix:.1f}" y="{ly:.1f}" width="13" height="11" rx="1" fill="{col}"/>')
        p.append(text_el(ix + 18, ly + 10, lab, size=11.1, weight="bold", fill=SLATE_DARK))

    p.append(box(px, py, pw, ph, "#FFFFFF", BORDER, rx=0, sw=1.1))
    for yt in (0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
        yy = sy(yt)
        p.append(line(px, yy, px + pw, yy, stroke=GRID, sw=0.9))
        p.append(text_el(px - 8, yy + 4.5, f"{yt:.2f}", size=12.0, fill=SLATE, anchor="end"))

    p.append(
        f'<text x="{px - 46:.1f}" y="{py + ph / 2:.1f}" font-size="13.0" font-weight="bold" '
        f'fill="{SLATE_DARK}" text-anchor="middle" '
        f'transform="rotate(-90 {px - 46:.1f} {py + ph / 2:.1f})">F1-Score</text>'
    )

    ng = len(conds)
    group_w = pw / ng
    bar_w = 24.0
    gap = 3.5
    cluster_w = 3 * bar_w + 2 * gap

    for gi, (key, disp) in enumerate(conds):
        cx = px + (gi + 0.5) * group_w
        start_x = cx - cluster_w / 2
        if key == "IDN / homoglyph URL":
            vals = [(CRIMSON, None), (AMBER, v6_rob["IDN / homoglyph URL"]), (BLUE, v7_rob["IDN / homoglyph URL (both cls)"])]
        else:
            vals = [(CRIMSON, v1_rob[key]), (AMBER, v6_rob[key]), (BLUE, v7_rob[key])]

        if key in ("IDN / homoglyph URL", "Screenshot manipulation", "Combined multimodal attack", "Chronological unseen campaigns"):
            p.append(
                f'<rect x="{cx - group_w * 0.45:.1f}" y="{py + 28:.1f}" width="{group_w * 0.90:.1f}" '
                f'height="{ph - 29:.1f}" fill="{"#EDF2F7" if key == "IDN / homoglyph URL" else "#F5ECEC"}" fill-opacity="0.50"/>'
            )

        for si, (col, v) in enumerate(vals):
            bx = start_x + si * (bar_w + gap)
            if v is None:
                p.append(text_el(bx + bar_w / 2, sy(0.535), "n/a", size=8.6, fill=SLATE_MID, anchor="middle"))
                continue
            by = sy(v)
            bh = sy(ymin) - by
            p.append(f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bar_w:.2f}" height="{bh:.2f}" rx="1" fill="{col}"/>')
            y_off = -5 if si != 1 else -16
            if key in ("Screenshot manipulation", "Combined multimodal attack") and si == 0:
                y_off = -5
            elif key == "Chronological unseen campaigns" and si == 0:
                y_off = -5
            elif key == "IDN / homoglyph URL" and si == 1:
                y_off = -5
            p.append(
                text_el(
                    bx + bar_w / 2,
                    by + y_off,
                    f"{v:.3f}",
                    size=9.5,
                    weight="bold" if (si == 2 or v < 0.86) else "normal",
                    fill=CRIMSON if v < 0.86 else (BLUE if si == 2 else SLATE_DARK),
                    anchor="middle",
                )
            )

        if key in ("Screenshot manipulation", "Combined multimodal attack"):
            bx0 = start_x + bar_w / 2
            p.append(text_el(bx0, sy(0.585), "-30.6", size=8.8, weight="bold", fill="#FFFFFF", anchor="middle"))
            p.append(text_el(bx0, sy(0.562), "pp", size=8.4, weight="bold", fill="#FFFFFF", anchor="middle"))
        elif key == "Chronological unseen campaigns":
            bx0 = start_x + bar_w / 2
            p.append(text_el(bx0, sy(0.675), "-12.1", size=8.8, weight="bold", fill="#FFFFFF", anchor="middle"))
            p.append(text_el(bx0, sy(0.652), "pp", size=8.4, weight="bold", fill="#FFFFFF", anchor="middle"))
        elif key == "IDN / homoglyph URL":
            bx2 = start_x + 2 * (bar_w + gap) + bar_w / 2
            p.append(text_el(bx2, sy(0.755), f"+{idn_gain_pp:.1f}", size=8.8, weight="bold", fill="#FFFFFF", anchor="middle"))
            p.append(text_el(bx2, sy(0.732), "pp", size=8.4, weight="bold", fill="#FFFFFF", anchor="middle"))

        for li, ln in enumerate(disp.split("\n")):
            p.append(text_el(cx, py + ph + 17 + li * 14, ln, size=11.3, weight="bold", fill=SLATE_DARK, anchor="middle"))

    p.append(
        text_el(
            w / 2,
            h - 14,
            f"Note: Y-axis starts at 0.50. Other v7 5-seed F1: IDN phish-only {v7_rob['IDN / homoglyph (phish-only)']:.3f}, "
            f"Dark-mode {v7_rob['Dark-mode screenshot']:.3f}, Mobile crop {v7_rob['Mobile crop / viewport']:.3f}, QR/banner {v7_rob['QR / banner overlay']:.3f}.",
            size=10.6,
            fill=SLATE,
            anchor="middle",
        )
    )

    p.append("</svg>")
    out = OUT_DIR / "fig4_robustness_comparison.svg"
    out.write_text("\n".join(p), encoding="utf-8")
    return out


def main() -> None:
    paths = [build_fig1(), build_fig2(), build_fig3(), build_fig4()]
    for path in paths:
        print(f"Generated {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
