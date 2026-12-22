"""Generate a clean, calm looping GIF illustrating the mid-thought Box-B swap in Style #1."""

from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "diagrams"

# Exact Style #1 palette (Sunlit Adobe & Espresso Ink)
RGB = {
    "canvas_top": (246, 240, 228),
    "canvas_bot": (237, 226, 204),
    "header": (239, 228, 204),
    "ink": (27, 23, 19),
    "muted": (107, 96, 82),
    "faint": (157, 145, 128),
    "rule": (216, 203, 180),
    "prussian": (22, 50, 100),
    "prussian_hi": (45, 88, 158),
    "vermilion": (191, 61, 30),
    "vermilion_hi": (224, 98, 62),
    "viridian": (22, 92, 75),
    "viridian_hi": (44, 135, 112),
    "ochre": (223, 160, 30),
    "ochre_soft": (243, 217, 153),
    "cream": (250, 245, 235),
    "muted_box": (234, 224, 204),
}


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(lerp(c1[0], c2[0], t))),
        int(round(lerp(c1[1], c2[1], t))),
        int(round(lerp(c1[2], c2[2], t))),
    )


def load_font(paths: list[str], size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    for p in paths:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size, index=index)
            except OSError:
                try:
                    return ImageFont.truetype(p, size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


def make_paper_base(w: int, h: int, scale: int = 2) -> Image.Image:
    """Pre-render sunlit desert vertical wash + very fine warm linen tooth."""
    W, H = w * scale, h * scale
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    top = np.array(RGB["canvas_top"], dtype=np.float32)[None, None, :]
    bot = np.array(RGB["canvas_bot"], dtype=np.float32)[None, None, :]
    arr = top * (1.0 - y) + bot * y

    # Header band
    hdr_h = 88 * scale
    arr[:hdr_h, :, :] = np.array(RGB["header"], dtype=np.float32)

    # Subtle paper grain
    rng = np.random.default_rng(17)
    noise = rng.normal(0.0, 2.2, size=(H, W, 1)).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB").convert("RGBA")

    draw = ImageDraw.Draw(img)
    # Ochre crown bar + clean horizon rule
    draw.rectangle([0, 0, W, 5 * scale], fill=RGB["ochre"] + (255,))
    draw.line([(0, hdr_h), (W, hdr_h)], fill=RGB["ink"] + (130,), width=max(1, int(1.3 * scale)))
    return img


def make_pigment_patch(
    w: int,
    h: int,
    base: tuple[int, int, int],
    hi: tuple[int, int, int],
    seed: int,
    scale: int = 2,
) -> Image.Image:
    """Create a rich oil-textured pigment block (RGBA) matching Style #1."""
    W, H = int(w * scale), int(h * scale)
    patch = Image.new("RGBA", (W, H), base + (255,))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    rng = random.Random(seed)
    for _ in range(14):
        sx = rng.uniform(-10, w) * scale
        sy = rng.uniform(0, h) * scale
        slen = rng.uniform(w * 0.35, w * 0.85) * scale
        sw = max(2, int(rng.uniform(2.0, 4.8) * scale))
        alpha = int(rng.uniform(22, 46))
        od.line([(sx, sy), (sx + slen, sy + rng.uniform(-1.5, 1.5) * scale)], fill=hi + (alpha,), width=sw)
    return Image.alpha_composite(patch, overlay)


def draw_bezier_progress(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    progress: float,
    color: tuple[int, int, int, int],
    width: int,
    arrow: bool = True,
    scale: int = 2,
) -> None:
    if progress <= 0.01:
        return
    steps = 44
    max_i = max(2, int(round(steps * min(1.0, progress))))
    pts = []
    for i in range(max_i + 1):
        t = i / steps
        mt = 1 - t
        x = (mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]) * scale
        y = (mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]) * scale
        pts.append((x, y))
    draw.line(pts, fill=color, width=width, joint="curve")

    if arrow and progress >= 0.85:
        ex, ey = pts[-1]
        px, py = pts[-2]
        dx, dy = ex - px, ey - py
        mag = math.hypot(dx, dy) or 1.0
        tx, ty = dx / mag, dy / mag
        nx, ny = -ty, tx
        hl = 10.5 * scale
        hw = 5.0 * scale
        bx, by = ex - tx * hl, ey - ty * hl
        poly = [
            (ex, ey),
            (bx + nx * hw, by + ny * hw),
            (bx + tx * 2.0 * scale, by + ty * 2.0 * scale),
            (bx - nx * hw, by - ny * hw),
        ]
        draw.polygon(poly, fill=color)


def draw_arrow_h(
    draw: ImageDraw.ImageDraw,
    x0: float,
    x1: float,
    y: float,
    progress: float,
    color: tuple[int, int, int, int],
    width: int,
    scale: int = 2,
) -> None:
    if progress <= 0.02:
        return
    xe = lerp(x0, x1, min(1.0, progress))
    draw.line([(x0 * scale, y * scale), (xe * scale, y * scale)], fill=color, width=width)
    if progress >= 0.85:
        ex, ey = xe * scale, y * scale
        hl, hw = 8.5 * scale, 4.2 * scale
        draw.polygon(
            [(ex, ey), (ex - hl, ey - hw), (ex - hl * 0.78, ey), (ex - hl, ey + hw)],
            fill=color,
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    W_LOG, H_LOG = 960, 404
    S = 2  # 2x supersampling for crisp anti-aliased GIF frames
    FPS = 20
    DURATION_S = 6.2
    N_FRAMES = int(round(FPS * DURATION_S))

    # Fonts (native macOS Baskerville + Menlo + Optima)
    bask = ["/System/Library/Fonts/Baskerville.ttc", "/System/Library/Fonts/Supplemental/Georgia Bold.ttf"]
    menlo = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Courier New Bold.ttf"]
    optima = ["/System/Library/Fonts/Optima.ttc", "/System/Library/Fonts/Helvetica.ttc"]

    f_title = load_font(bask, 25 * S, index=1)      # Baskerville Bold
    f_sub = load_font(bask, 14 * S, index=2)        # Baskerville Italic
    f_num = load_font(bask, 28 * S, index=1)
    f_lbl = load_font(optima, 10 * S, index=1)
    f_lane = load_font(optima, 10 * S, index=1)
    f_val = load_font(menlo, 14 * S, index=1)
    f_val_lg = load_font(menlo, 15 * S, index=1)
    f_val_sm = load_font(menlo, 12 * S, index=1)
    f_note = load_font(bask, 12.5 * S, index=2)

    base_canvas = make_paper_base(W_LOG, H_LOG, scale=S)
    bd = ImageDraw.Draw(base_canvas)
    bd.text((36 * S, 24 * S), "Swapping Box B Mid-Thought", fill=RGB["ink"], font=f_title)
    bd.text(
        (36 * S, 55 * S),
        "Watch Box B change from 15 to 47 after the model reads Box A — before it ever reads Box B",
        fill=RGB["muted"],
        font=f_sub,
    )
    # Task pill top-right
    bd.rectangle([(W_LOG - 166) * S, 28 * S, (W_LOG - 36) * S, 60 * S], fill=RGB["ink"])
    bd.text(((W_LOG - 101) * S, 44 * S), "TASK: A + B", fill=RGB["ochre_soft"], font=f_val_sm, anchor="mm")

    # Section labels cleanly tucked below header rule (zero arc collision!)
    bd.text((52 * S, 106 * S), "IMAGE ON SCREEN", fill=RGB["faint"], font=f_lane)
    bd.text((286 * S, 106 * S), "MODEL THOUGHT STREAM", fill=RGB["faint"], font=f_lane)

    # Pre-rendered textured pigment blocks
    box_a_img = make_pigment_patch(78, 92, RGB["prussian"], RGB["prussian_hi"], seed=1, scale=S)
    box_b_red = make_pigment_patch(78, 92, RGB["vermilion"], RGB["vermilion_hi"], seed=11, scale=S)
    box_b_grn = make_pigment_patch(78, 92, RGB["viridian"], RGB["viridian_hi"], seed=21, scale=S)

    pill_a_img = make_pigment_patch(116, 44, RGB["prussian"], RGB["prussian_hi"], seed=3, scale=S)
    pill_b_img = make_pigment_patch(116, 44, RGB["viridian"], RGB["viridian_hi"], seed=23, scale=S)
    out_win_img = make_pigment_patch(276, 62, RGB["viridian"], RGB["viridian_hi"], seed=31, scale=S)

    frames: list[Image.Image] = []
    keyframe_times = {0.9: "kf1_read_a.png", 2.05: "kf2_swap.png", 3.1: "kf3_read_b.png", 4.6: "kf4_result.png"}
    saved_kf: set[str] = set()

    # Coordinates
    ax0, ay0 = 52, 168
    bx0, by0 = 138, 168
    ty = 214

    for fi in range(N_FRAMES):
        t = fi / FPS
        frame = base_canvas.copy()
        ov = Image.new("RGBA", (W_LOG * S, H_LOG * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # Smooth loop-end fade out (5.6s -> 6.2s)
        global_fade = 1.0 if t < 5.65 else max(0.0, 1.0 - (t - 5.65) / 0.55)

        # ---- 1) DRAW BOX A (constant Prussian blue 26) ----
        frame.alpha_composite(box_a_img, (ax0 * S, ay0 * S))
        d.text(((ax0 + 39) * S, (ay0 + 20) * S), "BOX A", fill=RGB["ochre_soft"] + (255,), font=f_lbl, anchor="mm")
        d.text(((ax0 + 39) * S, (ay0 + 58) * S), "26", fill=RGB["cream"] + (255,), font=f_num, anchor="mm")

        # ---- 2) DRAW BOX B (smooth in-place flip/crossfade 15 -> 47 during t = 1.55..2.15) ----
        swap_p = ease_in_out_cubic((t - 1.55) / 0.60) if t >= 1.55 else 0.0
        if t >= 5.65:
            swap_p = max(0.0, 1.0 - (t - 5.65) / 0.45)

        # Horizontal squeeze flip effect around Box B center!
        if swap_p <= 0.5:
            scale_x = max(0.04, 1.0 - swap_p * 2.0)
            cur_box = box_b_red
            cur_num = "15"
        else:
            scale_x = max(0.04, (swap_p - 0.5) * 2.0)
            cur_box = box_b_grn
            cur_num = "47"

        w_cur = max(4, int(round(78 * S * scale_x)))
        x_cur = int(round((bx0 + 39) * S - w_cur / 2))
        resized_box = cur_box.resize((w_cur, 92 * S), Image.Resampling.LANCZOS)
        frame.alpha_composite(resized_box, (x_cur, by0 * S))

        if scale_x > 0.35:
            txt_a = int(255 * min(1.0, (scale_x - 0.35) / 0.45))
            d.text(((bx0 + 39) * S, (by0 + 20) * S), "BOX B", fill=RGB["cream"] + (int(txt_a * 0.9),), font=f_lbl, anchor="mm")
            d.text(((bx0 + 39) * S, (by0 + 58) * S), cur_num, fill=RGB["cream"] + (txt_a,), font=f_num, anchor="mm")

        # Subtle golden border flash during the swap beat (1.45..2.35s)
        if 1.40 <= t <= 2.45:
            flash = math.sin(min(1.0, max(0.0, (t - 1.40) / 1.05)) * math.pi)
            d.rectangle(
                [(bx0 - 3) * S, (by0 - 3) * S, (bx0 + 81) * S, (by0 + 95) * S],
                outline=RGB["ochre"] + (int(220 * flash),),
                width=3 * S,
            )

        # Clean status tag directly under the image explaining the current state
        if t < 1.45 or t >= 5.85:
            d.text(((ax0 + 82) * S, 284 * S), "Original image: 26 & 15", fill=RGB["muted"] + (255,), font=f_note, anchor="mm")
        else:
            tag_a = int(255 * min(1.0, (t - 1.45) / 0.25) * global_fade)
            d.rectangle([(bx0 - 20) * S, 272 * S, (bx0 + 98) * S, 296 * S], fill=RGB["ink"] + (tag_a,))
            d.text(((bx0 + 39) * S, 284 * S), "SWAPPED 15→47", fill=RGB["ochre"] + (tag_a,), font=f_val_sm, anchor="mm")

        # ---- 3) PHASE 1: READ BOX A (t = 0.25 .. 1.15) ----
        p_arc_a = ease_out_cubic((t - 0.20) / 0.55) * global_fade
        draw_bezier_progress(
            d,
            (ax0 + 39, ay0 - 2),
            (ax0 + 55, 138),
            (324, 138),
            (344, ty - 26),
            p_arc_a,
            RGB["prussian"] + (int(240 * global_fade),),
            width=int(3.0 * S),
            scale=S,
        )

        p_step1 = ease_out_cubic((t - 0.65) / 0.35) * global_fade
        if p_step1 > 0.02:
            a1 = int(255 * p_step1)
            p1 = pill_a_img.copy()
            p1.putalpha(a1)
            frame.alpha_composite(p1, (286 * S, (ty - 22) * S))
            d.text((344 * S, ty * S), "A is 26", fill=RGB["cream"] + (a1,), font=f_val, anchor="mm")

        # ---- 4) INTERVENTION MARKER LINE BETWEEN STEP 1 & STEP 2 (appears at t = 1.45) ----
        p_cut = ease_out_cubic((t - 1.38) / 0.35) * global_fade
        if p_cut > 0.02:
            ca = int(190 * p_cut)
            # Dashed golden-espresso cut line at x = 434
            for yy in range(148, 324, 12):
                d.line([(434 * S, yy * S), (434 * S, min(324, yy + 6) * S)], fill=RGB["ochre"] + (ca,), width=2 * S)
            d.text((434 * S, 336 * S), "swap happens here", fill=RGB["muted"] + (int(240 * p_cut),), font=f_note, anchor="mm")

        # ---- 5) PHASE 3: READ NEW BOX B = 47 (t = 2.30 .. 3.20) ----
        p_hop1 = ease_out_cubic((t - 2.25) / 0.35) * global_fade
        draw_arrow_h(d, 405, 462, ty, p_hop1, RGB["muted"] + (int(220 * global_fade),), width=int(1.8 * S), scale=S)

        p_arc_b = ease_out_cubic((t - 2.40) / 0.60) * global_fade
        draw_bezier_progress(
            d,
            (bx0 + 39, by0 - 2),
            (bx0 + 95, 130),
            (490, 130),
            (524, ty - 26),
            p_arc_b,
            RGB["viridian"] + (int(245 * global_fade),),
            width=int(3.2 * S),
            scale=S,
        )

        p_step2 = ease_out_cubic((t - 2.85) / 0.35) * global_fade
        if p_step2 > 0.02:
            a2 = int(255 * p_step2)
            p2 = pill_b_img.copy()
            p2.putalpha(a2)
            frame.alpha_composite(p2, (466 * S, (ty - 22) * S))
            d.text((524 * S, ty * S), "B is 47", fill=RGB["cream"] + (a2,), font=f_val, anchor="mm")

        # ---- 6) PHASE 4: FINAL ANSWER 26 + 47 = 73 (t = 3.30 .. 5.65) ----
        p_hop2 = ease_out_cubic((t - 3.25) / 0.35) * global_fade
        draw_arrow_h(d, 585, 640, ty, p_hop2, RGB["viridian"] + (int(240 * global_fade),), width=int(2.4 * S), scale=S)

        p_win = ease_out_cubic((t - 3.45) / 0.40) * global_fade
        if p_win > 0.02:
            aw = int(255 * p_win)
            wbox = out_win_img.copy()
            wbox.putalpha(aw)
            frame.alpha_composite(wbox, (648 * S, (ty - 31) * S))
            d.rectangle([648 * S, (ty - 31) * S, 654 * S, (ty + 31) * S], fill=RGB["ochre"] + (aw,))
            d.text((736 * S, ty * S), "26 + 47 = 73", fill=RGB["cream"] + (aw,), font=f_val_lg, anchor="mm")
            d.line([(818 * S, (ty - 18) * S), (818 * S, (ty + 18) * S)], fill=RGB["ochre_soft"] + (int(aw * 0.55),), width=S)
            d.text((871 * S, (ty - 9) * S), "5 / 5", fill=RGB["ochre_soft"] + (aw,), font=f_val, anchor="mm")
            d.text((871 * S, (ty + 11) * S), "looked live", fill=RGB["cream"] + (aw,), font=f_note, anchor="mm")

        # Quiet ghost comparison below ("26 + 15 = 41 | 0/5 kept old 15")
        p_ghost = ease_out_cubic((t - 3.75) / 0.40) * global_fade
        if p_ghost > 0.02:
            ag = int(225 * p_ghost)
            d.rectangle([648 * S, 266 * S, 924 * S, 310 * S], fill=RGB["muted_box"] + (ag,))
            d.text((736 * S, 288 * S), "26 + 15 = 41", fill=RGB["muted"] + (ag,), font=f_val_sm, anchor="mm")
            d.line([(818 * S, 275 * S), (818 * S, 301 * S)], fill=RGB["rule"] + (ag,), width=S)
            d.text((871 * S, 281 * S), "0 / 5", fill=RGB["muted"] + (ag,), font=f_val_sm, anchor="mm")
            d.text((871 * S, 297 * S), "kept old 15", fill=RGB["muted"] + (ag,), font=f_note, anchor="mm")

        composed = Image.alpha_composite(frame, ov).convert("RGB")
        down = composed.resize((W_LOG, H_LOG), Image.Resampling.LANCZOS)
        frames.append(down)

        # Save keyframes for visual inspection
        for kt, kname in keyframe_times.items():
            if kname not in saved_kf and t >= kt:
                down.save(Path("/tmp") / kname)
                saved_kf.add(kname)

    # Shared master palette built from early (vermilion) + final (viridian/ochre) frames -> tiny, shimmer-free GIF!
    gif_path = OUT_DIR / "02_mid_thought_swap.gif"
    sample_strip = Image.new("RGB", (W_LOG, H_LOG * 2))
    sample_strip.paste(frames[min(18, len(frames) - 1)], (0, 0))
    sample_strip.paste(frames[min(92, len(frames) - 1)], (0, H_LOG))
    master_pal = sample_strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT)

    pal_frames = [f.quantize(palette=master_pal, dither=Image.Dither.NONE) for f in frames]
    pal_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=int(round(1000 / FPS)),
        loop=0,
        optimize=True,
    )
    size_kb = gif_path.stat().st_size / 1024
    print(f"Wrote {gif_path} ({len(frames)} frames, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
