"""
Build Authentic Side-by-Side Visual Verification Proof Boards Comparing:
  1. Proof Board 1 (Layout & Typesetting):
     Published IEEE TII (SCI Q1 Top, arXiv:2405.16096 & arXiv:2412.19979) vs OUR Compiled IEEEtran LaTeX PDF (main.pdf)
  2. Proof Board 2 (Figure Style & Aesthetic Alignment):
     Published Nature Communications (SCI Q1 Top, arXiv:2202.13546), IEEE TIM (SCI Q2 Top, arXiv:2503.13883),
     and IEEE TII (SCI Q1 Top, arXiv:2405.16096) vs OUR Nature/IEEE Vector Figures (fig1, fig2, fig3)

Outputs saved cleanly to D:\YOLO_Vision_Thesis\09_thesis_deliverables\sci_latex_ieee\proofs\
"""

from __future__ import annotations

from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont

REFS_DIR = Path(r"C:\Users\PC\.gemini\antigravity\brain\15436e84-e3b0-4253-8abb-ca498b73ceae\scratch\sci_refs")
LATEX_DIR = Path(r"D:\YOLO_Vision_Thesis\09_thesis_deliverables\sci_latex_ieee")
PROOF_DIR = LATEX_DIR / "proofs"
PROOF_DIR.mkdir(parents=True, exist_ok=True)


def _font(size: int, bold: bool = False):
    candidates = (
        [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\msyhbd.ttc"]
        if bold else
        [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\msyh.ttc"]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _render_pdf_page(pdf_path: Path, page_idx: int, dpi: int = 200, clip_frac=(0.0, 0.0, 1.0, 1.0)) -> Image.Image:
    doc = fitz.open(str(pdf_path))
    page = doc[page_idx]
    r = page.rect
    clip = fitz.Rect(
        r.x0 + clip_frac[0] * r.width,
        r.y0 + clip_frac[1] * r.height,
        r.x0 + clip_frac[2] * r.width,
        r.y0 + clip_frac[3] * r.height,
    )
    pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img


def _fit_box(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    im = img.copy()
    im.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    return im


def build_proof1_layout() -> Path:
    """Side-by-side 2x2 Layout Proof: Authentic IEEE TII (SCI Q1) vs OUR Compiled IEEEtran LaTeX PDF."""
    ours_pdf = LATEX_DIR / "main.pdf"
    tii_p1 = _render_pdf_page(REFS_DIR / "tii_q1_edge_2412_19979.pdf", 0, dpi=180)
    tii_p4 = _render_pdf_page(REFS_DIR / "tii_q1_edge_2412_19979.pdf", 3, dpi=180)  # Eq + Algorithm page
    our_p1 = _render_pdf_page(ours_pdf, 0, dpi=180)
    our_p2 = _render_pdf_page(ours_pdf, 1, dpi=180)
    our_p3 = _render_pdf_page(ours_pdf, 2, dpi=180)

    W, H = 2500, 1780
    canvas = Image.new("RGB", (W, H), "#F8FAFC")
    draw = ImageDraw.Draw(canvas)
    f_title = _font(32, bold=True)
    f_sub = _font(22, bold=True)
    f_note = _font(19, bold=False)

    # Header bar
    draw.rectangle([0, 0, W, 86], fill="#1E3A5F")
    draw.text((34, 24), "FORMAT VERIFICATION: Published IEEE TII (SCI Q1 Top)  vs.  Our Compiled IEEEtran LaTeX PDF", fill="#FFFFFF", font=f_title)

    # Column headers
    cols = [
        (30, 108, 790, "Reference: Published IEEE TII (SCI Q1, arXiv:2412.19979) — Page 1", tii_p1, "#475569"),
        (855, 108, 790, "Ours: Compiled IEEEtran LaTeX (Times Roman, main.pdf) — Page 1", our_p1, "#00A087"),
        (1680, 108, 790, "Ours: Compiled IEEEtran LaTeX (main.pdf) — Page 2 (Methods + Eqs)", our_p2, "#00A087"),
    ]
    for x, y, cw, label, im, badge_col in cols:
        draw.rectangle([x, y, x + cw, y + 38], fill=badge_col)
        draw.text((x + 12, y + 7), label, fill="#FFFFFF", font=f_note)
        fitted = _fit_box(im, cw - 8, 1040)
        bx = x + (cw - fitted.width) // 2
        by = y + 48
        draw.rectangle([bx - 2, by - 2, bx + fitted.width + 2, by + fitted.height + 2], outline="#94A3B8", width=2)
        canvas.paste(fitted, (bx, by))

    # Bottom comparison strip: Reference Algorithm/Eq Page vs Our Page 3 (Tables + Fig. 2)
    b_y = 1210
    draw.rectangle([30, b_y, 1220, b_y + 38], fill="#475569")
    draw.text((42, b_y + 7), "Reference: IEEE TII (SCI Q1) — IEEE Algorithm Block Detail", fill="#FFFFFF", font=f_note)
    tii_crop = _render_pdf_page(REFS_DIR / "tii_q1_edge_2412_19979.pdf", 3, dpi=220, clip_frac=(0.51, 0.08, 0.96, 0.45))
    f_tii = _fit_box(tii_crop, 1170, 495)
    canvas.paste(f_tii, (30 + (1190 - f_tii.width) // 2, b_y + 46))
    draw.rectangle([30, b_y + 44, 1220, b_y + 548], outline="#94A3B8", width=2)

    draw.rectangle([1260, b_y, 2470, b_y + 38], fill="#00A087")
    draw.text((1272, b_y + 7), "Ours (main.pdf Page 3): Vector Fig. 1 + Algorithm 1 + Booktabs Table I", fill="#FFFFFF", font=f_note)
    our_crop = _render_pdf_page(ours_pdf, 2, dpi=220, clip_frac=(0.04, 0.04, 0.96, 0.72))
    f_our = _fit_box(our_crop, 1190, 495)
    canvas.paste(f_our, (1260 + (1210 - f_our.width) // 2, b_y + 46))
    draw.rectangle([1260, b_y + 44, 2470, b_y + 548], outline="#00A087", width=2)

    out = PROOF_DIR / "sci_proof_1_format_layout_vs_tii_q1.png"
    canvas.save(str(out), "PNG")
    print(f"[OK] Proof Board 1 -> {out}")
    return out


def build_proof2_figures() -> Path:
    """Side-by-side Figure Style Comparison: Real Nature Comms / IEEE TII / IEEE TIM vs OUR Fig. 1, 2, 3."""
    # Extract genuine published figures from our downloaded SCI Q1 & Q2 PDFs
    nat_fig1 = _render_pdf_page(REFS_DIR / "nature_comms_lodestar_2202_13546.pdf", 2, dpi=260, clip_frac=(0.08, 0.20, 0.92, 0.52))
    tim_fig7 = _render_pdf_page(REFS_DIR / "tim_q2_yolollts_2503_13883.pdf", 5, dpi=260, clip_frac=(0.07, 0.05, 0.93, 0.40))
    tii_fig6 = _render_pdf_page(REFS_DIR / "tii_q1_minet_2405_16096.pdf", 6, dpi=260, clip_frac=(0.05, 0.05, 0.95, 0.38))

    our_fig1 = Image.open(LATEX_DIR / "figures" / "fig1_sci_framework.png").convert("RGB")
    our_fig2 = Image.open(LATEX_DIR / "figures" / "fig2_sci_signal_physics_fsm.png").convert("RGB")
    our_fig3 = Image.open(LATEX_DIR / "figures" / "fig3_sci_face_openset_edge.png").convert("RGB")

    W, H = 2600, 2120
    canvas = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    f_title = _font(32, bold=True)
    f_bar = _font(20, bold=True)

    draw.rectangle([0, 0, W, 86], fill="#1E3A5F")
    draw.text((34, 24), "FIGURE STYLE COMPARISON: Published SCI Q1/Q2 & Nature Comms  vs.  Our Vector Figures (600 DPI)", fill="#FFFFFF", font=f_title)

    rows = [
        (
            108, 620,
            "Benchmark A: IEEE TIM (SCI Q2 Top, 2025, YOLO-LLTS Fig. 7) — Framework Diagram",
            tim_fig7,
            "Ours: Fig. 1 — Decoupled Physics-Guided Architecture (7.16 in, Arial, Nature/IEEE Style)",
            our_fig1,
        ),
        (
            760, 620,
            "Benchmark B: Nature Communications (SCI Q1 Top, LodeSTAR Fig. 1) — Multi-Panel Style",
            nat_fig1,
            "Ours: Fig. 2 — Signal Safety, Glare Wilson 95% CI (p=0.0016) & Analytical FSM Bound",
            our_fig2,
        ),
        (
            1412, 680,
            "Benchmark C: IEEE TII (SCI Q1 Top, 2024, MINet Fig. 6) — Quantitative Performance Plots",
            tii_fig6,
            "Ours: Fig. 3 — LFW Bootstrap 95% CI ROC, Motion Blur Stress & UHD iGPU 1–4 Stream Scaling",
            our_fig3,
        ),
    ]

    for y, rh, l_lbl, l_im, r_lbl, r_im in rows:
        # Left card
        lx, lw = 28, 1255
        draw.rectangle([lx, y, lx + lw, y + 38], fill="#475569")
        draw.text((lx + 14, y + 7), l_lbl, fill="#FFFFFF", font=f_bar)
        draw.rectangle([lx, y + 38, lx + lw, y + rh], fill="#FFFFFF", outline="#CBD5E1", width=2)
        fl = _fit_box(l_im, lw - 24, rh - 54)
        canvas.paste(fl, (lx + (lw - fl.width) // 2, y + 44 + (rh - 50 - fl.height) // 2))

        # Right card
        rx, rw = 1317, 1255
        draw.rectangle([rx, y, rx + rw, y + 38], fill="#00A087")
        draw.text((rx + 14, y + 7), r_lbl, fill="#FFFFFF", font=f_bar)
        draw.rectangle([rx, y + 38, rx + rw, y + rh], fill="#FFFFFF", outline="#00A087", width=2)
        fr = _fit_box(r_im, rw - 24, rh - 54)
        canvas.paste(fr, (rx + (rw - fr.width) // 2, y + 44 + (rh - 50 - fr.height) // 2))

    out = PROOF_DIR / "sci_proof_2_figures_vs_sci_q1_q2_nature.png"
    canvas.save(str(out), "PNG")
    print(f"[OK] Proof Board 2 -> {out}")
    return out


if __name__ == "__main__":
    build_proof1_layout()
    build_proof2_figures()
    print("[ALL PROOF BOARDS GENERATED]")
