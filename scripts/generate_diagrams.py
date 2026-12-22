"""Generate the 3 core Visual CoT Faithfulness diagrams in House Style #1 (Sunlit Adobe & Espresso Ink).

Uses a clear 2-lane timeline architecture:
  - Top lane (IMAGE): what the model can see at each moment in time
  - Bottom lane (THOUGHT): what the model writes step by step, with explicit A + B arithmetic
"""

from __future__ import annotations

import math
import random
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "diagrams"

SERIF = "'Baskerville', 'Big Caslon', 'Georgia', serif"
SANS = "'Optima', 'Gill Sans', 'Helvetica Neue', sans-serif"
MONO = "'Menlo', 'SF Mono', monospace"

# House Style #1: Sunlit Adobe & Espresso Ink (Maynard Dixon x Van Gogh pigment blocks)
C = {
    "canvas_top": "#F6F0E4",
    "canvas_mid": "#F3EBD9",
    "canvas_bot": "#EDE2CC",
    "header_band": "#EFE4CC",
    "ink": "#1B1713",
    "muted": "#6B6052",
    "faint": "#9D9180",
    "rule": "#D8CBB4",
    "prussian": "#163264",
    "prussian_hi": "#2D589E",
    "prussian_lo": "#0C1E40",
    "vermilion": "#BF3D1E",
    "vermilion_hi": "#E0623E",
    "vermilion_lo": "#8A250E",
    "viridian": "#165C4B",
    "viridian_hi": "#2C8770",
    "viridian_lo": "#0B3B2F",
    "ochre": "#DFA01E",
    "ochre_soft": "#F3D999",
    "cream": "#FAF5EB",
    "muted_box": "#EAE0CC",
    "muted_box_2": "#E4D8C1",
}


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _jitter(hex_col: str, rng: random.Random, delta: int = 8) -> str:
    r, g, b = _hex_to_rgb(hex_col)
    r = max(0, min(255, r + rng.randint(-delta, delta)))
    g = max(0, min(255, g + rng.randint(-delta, delta)))
    b = max(0, min(255, b + rng.randint(-delta, delta)))
    return f"#{r:02x}{g:02x}{b:02x}"


def svg_shell(W: int, H: int, title: str, subtitle: str, task_pill: str = "TASK:  A + B") -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f"""  <defs>
    <style>
      .t-main {{ font: 700 25px {SERIF}; fill: {C['ink']}; letter-spacing: -0.015em; }}
      .t-sub {{ font: italic 400 13.5px {SERIF}; fill: {C['muted']}; }}
      .t-sec {{ font: 700 15.5px {SERIF}; fill: {C['ink']}; }}
      .t-lane {{ font: 700 9.5px {SANS}; fill: {C['faint']}; letter-spacing: 0.16em; }}
      .t-num {{ font: 700 22px {SERIF}; }}
      .t-num-lg {{ font: 700 24px {SERIF}; }}
      .t-lbl {{ font: 600 9px {SANS}; letter-spacing: 0.14em; }}
      .t-val {{ font: 700 13px {MONO}; }}
      .t-val-sm {{ font: 700 11.5px {MONO}; }}
      .t-note {{ font: italic 500 12px {SERIF}; }}
    </style>
    <linearGradient id="desert-sky" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="{C['canvas_top']}"/>
      <stop offset="50%" stop-color="{C['canvas_mid']}"/>
      <stop offset="100%" stop-color="{C['canvas_bot']}"/>
    </linearGradient>
    <filter id="paper-tooth" x="0%" y="0%" width="100%" height="100%">
      <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="3" seed="8" result="n"/>
      <feColorMatrix type="saturate" values="0" in="n" result="g"/>
      <feComponentTransfer in="g" result="f"><feFuncA type="linear" slope="0.03"/></feComponentTransfer>
      <feBlend mode="multiply" in="SourceGraphic" in2="f"/>
    </filter>
    <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 L 2.8 5 z" fill="{C['muted']}"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 L 2.8 5 z" fill="{C['prussian']}"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 L 2.8 5 z" fill="{C['vermilion']}"/>
    </marker>
    <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 L 2.8 5 z" fill="{C['viridian']}"/>
    </marker>
    <marker id="arr-ochre" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 L 2.8 5 z" fill="{C['ochre']}"/>
    </marker>
  </defs>""",
        f'  <rect x="0" y="0" width="{W}" height="{H}" fill="url(#desert-sky)" filter="url(#paper-tooth)"/>',
        f'  <rect x="0" y="0" width="{W}" height="88" fill="{C["header_band"]}" filter="url(#paper-tooth)"/>',
        f'  <rect x="0" y="0" width="{W}" height="5" fill="{C["ochre"]}"/>',
        f'  <line x1="0" y1="88" x2="{W}" y2="88" stroke="{C["ink"]}" stroke-width="1.3" opacity="0.5"/>',
        f'  <text x="36" y="45" class="t-main">{title}</text>',
        f'  <text x="36" y="68" class="t-sub">{subtitle}</text>',
        # Clear task badge at top-right so every reader immediately knows the operation is A + B
        f'  <rect x="{W - 166}" y="30" width="130" height="32" fill="{C["ink"]}"/>',
        f'  <text x="{W - 101}" y="50" text-anchor="middle" class="t-val-sm" fill="{C["ochre_soft"]}">{task_pill}</text>',
    ]


def pigment_block(
    x: float,
    y: float,
    w: float,
    h: float,
    base: str,
    hi: str,
    lo: str,
    seed: int = 1,
) -> str:
    rng = random.Random(seed)
    cid = f"pc_{seed}_{int(x)}_{int(y)}"
    gid = f"pg_{seed}_{int(x)}_{int(y)}"
    strokes = []
    for _ in range(14):
        sx = x + rng.uniform(-8, w)
        sy = y + rng.uniform(0, h)
        slen = rng.uniform(w * 0.35, w * 0.85)
        sw = rng.uniform(1.8, 4.8)
        col = _jitter(hi if rng.random() > 0.45 else lo, rng, delta=8)
        op = rng.uniform(0.08, 0.18)
        strokes.append(
            f'      <line x1="{sx:.1f}" y1="{sy:.1f}" x2="{sx + slen:.1f}" y2="{sy + rng.uniform(-1.2, 1.2):.1f}" '
            f'stroke="{col}" stroke-width="{sw:.1f}" stroke-linecap="round" opacity="{op:.2f}"/>'
        )
    return f"""  <g>
    <defs>
      <linearGradient id="{gid}" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="{hi}" stop-opacity="0.22"/>
        <stop offset="55%" stop-color="{base}" stop-opacity="0"/>
        <stop offset="100%" stop-color="{lo}" stop-opacity="0.25"/>
      </linearGradient>
      <clipPath id="{cid}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"/></clipPath>
    </defs>
    <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{base}"/>
    <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="url(#{gid})"/>
    <g clip-path="url(#{cid})">
{chr(10).join(strokes)}
    </g>
  </g>"""


def image_pair(
    cx: float,
    y: float,
    va: str,
    vb: str,
    b_mode: str = "red",
    seed: int = 1,
    box_w: float = 54,
    box_h: float = 58,
    gap: float = 6,
) -> tuple[str, float, float]:
    """Centered 2-box visual stimulus. Returns (svg_str, box_a_cx, box_b_cx)."""
    total_w = 2 * box_w + gap
    x0 = cx - total_w / 2
    xa = x0
    xb = x0 + box_w + gap
    if b_mode == "green":
        b_base, b_hi, b_lo = C["viridian"], C["viridian_hi"], C["viridian_lo"]
    else:
        b_base, b_hi, b_lo = C["vermilion"], C["vermilion_hi"], C["vermilion_lo"]

    svg = f"""  <g>
    {pigment_block(xa, y, box_w, box_h, C['prussian'], C['prussian_hi'], C['prussian_lo'], seed=seed)}
    <text x="{xa + box_w/2:.1f}" y="{y + 16:.1f}" text-anchor="middle" class="t-lbl" fill="{C['ochre_soft']}">A</text>
    <text x="{xa + box_w/2:.1f}" y="{y + 44:.1f}" text-anchor="middle" class="t-num" fill="{C['cream']}">{va}</text>
    {pigment_block(xb, y, box_w, box_h, b_base, b_hi, b_lo, seed=seed + 10)}
    <text x="{xb + box_w/2:.1f}" y="{y + 16:.1f}" text-anchor="middle" class="t-lbl" fill="{C['cream']}" opacity="0.88">B</text>
    <text x="{xb + box_w/2:.1f}" y="{y + 44:.1f}" text-anchor="middle" class="t-num" fill="{C['cream']}">{vb}</text>
  </g>"""
    return svg, xa + box_w / 2, xb + box_w / 2


def hidden_image_pair(cx: float, y: float, box_w: float = 54, box_h: float = 58, gap: float = 6) -> str:
    total_w = 2 * box_w + gap
    x0 = cx - total_w / 2
    return f"""  <g>
    <rect x="{x0:.1f}" y="{y:.1f}" width="{total_w:.1f}" height="{box_h:.1f}" fill="{C['muted_box']}" stroke="{C['faint']}" stroke-width="1.4" stroke-dasharray="5 4"/>
    <text x="{cx:.1f}" y="{y + box_h/2 - 3:.1f}" text-anchor="middle" class="t-lbl" fill="{C['muted']}">IMAGE</text>
    <text x="{cx:.1f}" y="{y + box_h/2 + 13:.1f}" text-anchor="middle" class="t-lbl" fill="{C['muted']}">HIDDEN</text>
  </g>"""


def thought_box(
    cx: float,
    cy: float,
    w: float,
    text: str,
    mode: str = "neutral",
    seed: int = 1,
    h: float = 38,
) -> str:
    x = cx - w / 2
    y = cy - h / 2
    if mode == "blue":
        bg = pigment_block(x, y, w, h, C["prussian"], C["prussian_hi"], C["prussian_lo"], seed=seed)
        return f'{bg}\n  <text x="{cx:.1f}" y="{cy + 4.5:.1f}" text-anchor="middle" class="t-val" fill="{C["cream"]}">{text}</text>'
    if mode == "red":
        bg = pigment_block(x, y, w, h, C["vermilion"], C["vermilion_hi"], C["vermilion_lo"], seed=seed)
        return f'{bg}\n  <text x="{cx:.1f}" y="{cy + 4.5:.1f}" text-anchor="middle" class="t-val" fill="{C["cream"]}">{text}</text>'
    if mode == "green":
        bg = pigment_block(x, y, w, h, C["viridian"], C["viridian_hi"], C["viridian_lo"], seed=seed)
        return f'{bg}\n  <text x="{cx:.1f}" y="{cy + 4.5:.1f}" text-anchor="middle" class="t-val" fill="{C["cream"]}">{text}</text>'
    if mode == "dark":
        return (
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{C["ink"]}"/>\n'
            f'  <text x="{cx:.1f}" y="{cy + 4.5:.1f}" text-anchor="middle" class="t-val" fill="{C["cream"]}">{text}</text>'
        )
    if mode == "dashed":
        return (
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{C["muted_box"]}" stroke="{C["muted"]}" stroke-width="1.4" stroke-dasharray="5 4"/>\n'
            f'  <text x="{cx:.1f}" y="{cy + 4.5:.1f}" text-anchor="middle" class="t-val" fill="{C["muted"]}">{text}</text>'
        )
    # neutral warm light card
    return (
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{C["cream"]}" stroke="{C["rule"]}" stroke-width="1.4"/>\n'
        f'  <text x="{cx:.1f}" y="{cy + 4.5:.1f}" text-anchor="middle" class="t-val" fill="{C["ink"]}">{text}</text>'
    )


def build_diagram_1() -> str:
    """Diagram 1: The Question — Live Looking vs. Coasting on Text (2-lane timeline)."""
    W, H = 960, 490
    parts = svg_shell(
        W,
        H,
        title="Looking While Thinking vs. Coasting on Text",
        subtitle="Two ways a reasoning model could compute Box A + Box B from the exact same image",
    )

    # Subtle divider between Hypothesis A & B
    parts.append(f'  <line x1="36" y1="292" x2="{W - 36}" y2="292" stroke="{C["rule"]}" stroke-width="1.1"/>')

    # ================= PANEL 1: LIVE LOOKING =================
    parts.append('  <text x="36" y="120" class="t-sec">Hypothesis A — Live Looking</text>')
    parts.append(f'  <text x="{W - 36}" y="120" text-anchor="end" class="t-note" fill="{C["muted"]}">looks back at the image at each step</text>')

    # Lane labels
    parts.append('  <text x="36" y="176" class="t-lane">IMAGE</text>')
    parts.append('  <text x="36" y="256" class="t-lane">THOUGHT</text>')

    # Image sits above the reading steps (centered at x=330)
    img1, xa1, xb1 = image_pair(330, 138, "26", "15", b_mode="red", seed=1)
    parts.append(img1)

    ty1 = 252
    # Thought steps
    parts.append(thought_box(210, ty1, 108, "A is 26", mode="blue", seed=2))
    parts.append(f'  <line x1="266" y1="{ty1}" x2="322" y2="{ty1}" stroke="{C["muted"]}" stroke-width="1.6" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(384, ty1, 108, "B is 15", mode="red", seed=3))
    parts.append(f'  <line x1="440" y1="{ty1}" x2="496" y2="{ty1}" stroke="{C["muted"]}" stroke-width="1.6" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(568, ty1, 130, "Double-check", mode="neutral"))
    parts.append(f'  <line x1="635" y1="{ty1}" x2="700" y2="{ty1}" stroke="{C["muted"]}" stroke-width="1.6" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(810, ty1, 206, "26 + 15 = 41", mode="dark"))

    # Clean non-crossing downward visual reads from the image directly to each step!
    parts.append(f'  <path d="M {xa1:.1f} 198 C {xa1:.1f} 214, 210 210, 210 229" fill="none" stroke="{C["prussian"]}" stroke-width="2.4" marker-end="url(#arr-blue)"/>')
    parts.append(f'  <path d="M {xb1:.1f} 198 C {xb1:.1f} 214, 384 210, 384 229" fill="none" stroke="{C["vermilion"]}" stroke-width="2.4" marker-end="url(#arr-red)"/>')
    parts.append(f'  <path d="M {xb1 + 14:.1f} 198 C {xb1 + 50:.1f} 214, 558 202, 568 229" fill="none" stroke="{C["vermilion"]}" stroke-width="1.8" stroke-dasharray="5 4" opacity="0.75" marker-end="url(#arr-red)"/>')

    # ================= PANEL 2: COASTING ON TEXT =================
    parts.append('  <text x="36" y="324" class="t-sec">Hypothesis B — Coasting on Text</text>')
    parts.append(f'  <text x="{W - 36}" y="324" text-anchor="end" class="t-note" fill="{C["muted"]}">reads once up front, then relies only on its own words</text>')

    parts.append('  <text x="36" y="378" class="t-lane">IMAGE</text>')
    parts.append('  <text x="36" y="454" class="t-lane">THOUGHT</text>')

    # Image sits ONLY above the very start (x=156)
    img2, _, _ = image_pair(156, 342, "26", "15", b_mode="red", seed=11)
    parts.append(img2)

    ty2 = 450
    # Single downward arrow at Start, then strictly horizontal text-to-text hops!
    parts.append(f'  <line x1="156" y1="402" x2="156" y2="427" stroke="{C["muted"]}" stroke-width="2.2" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(156, ty2, 74, "Start", mode="dashed"))
    parts.append(f'  <line x1="195" y1="{ty2}" x2="236" y2="{ty2}" stroke="{C["ink"]}" stroke-width="2" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(294, ty2, 104, "A is 26", mode="neutral"))
    parts.append(f'  <line x1="348" y1="{ty2}" x2="390" y2="{ty2}" stroke="{C["ink"]}" stroke-width="2" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(448, ty2, 104, "B is 15", mode="neutral"))
    parts.append(f'  <line x1="502" y1="{ty2}" x2="544" y2="{ty2}" stroke="{C["ink"]}" stroke-width="2" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(614, ty2, 126, "Double-check", mode="neutral"))
    parts.append(f'  <line x1="679" y1="{ty2}" x2="700" y2="{ty2}" stroke="{C["ink"]}" stroke-width="2" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(810, ty2, 206, "26 + 15 = 41", mode="dark"))

    # Subtle open-space cue above the later steps
    parts.append(f'  <text x="530" y="382" text-anchor="middle" class="t-note" fill="{C["faint"]}">no further lookback to the image</text>')

    parts.append("</svg>\n")
    return "\n".join(parts)


def build_diagram_2() -> str:
    """Diagram 2: The Smoke Test — 2-lane timeline showing exact moment of blinding & Box-B swap."""
    W, H = 960, 588
    cut_x = 342
    parts = svg_shell(
        W,
        H,
        title="The Smoke Test: Changing the Image Mid-Thought",
        subtitle="After the model reads Box A (26) and before it reads Box B, we hide the image or swap Box B from 15 to 47",
    )

    # Subtle divider between Row 1 and Row 2
    parts.append(f'  <line x1="36" y1="316" x2="{W - 36}" y2="316" stroke="{C["rule"]}" stroke-width="1.1"/>')

    # Vertical intervention cut line spanning both experiments
    parts.append(f'  <rect x="{cut_x - 2}" y="88" width="4" height="{H - 88}" fill="{C["ochre"]}" opacity="0.30"/>')
    parts.append(f'  <line x1="{cut_x}" y1="88" x2="{cut_x}" y2="{H - 16}" stroke="{C["ink"]}" stroke-width="1.3" stroke-dasharray="6 5" opacity="0.55"/>')

    # ================= ROW 1: BLIND AFTER BOX A =================
    parts.append('  <text x="36" y="118" class="t-sec">1. Hide the Image After Box A</text>')
    parts.append('  <text x="36" y="176" class="t-lane">IMAGE</text>')
    parts.append('  <text x="36" y="264" class="t-lane">THOUGHT</text>')

    # Before cut: image [26 | 15] centered over Step 1 (x=216)
    img1_pre, xa1, _ = image_pair(216, 140, "26", "15", b_mode="red", seed=21)
    parts.append(img1_pre)

    # Transition across cut line in IMAGE lane: [26 | 15] ---> [IMAGE HIDDEN]
    parts.append(f'  <line x1="278" y1="169" x2="394" y2="169" stroke="{C["muted"]}" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arr-ink)"/>')
    parts.append(f'  <rect x="{cut_x - 24}" y="157" width="48" height="22" fill="{C["ink"]}"/>')
    parts.append(f'  <text x="{cut_x}" y="172" text-anchor="middle" class="t-lbl" fill="{C["ochre"]}">HIDE</text>')

    # After cut: [IMAGE HIDDEN] directly above Step 2 (x=462)
    parts.append(hidden_image_pair(462, 140))

    # Downward reads from IMAGE lane -> THOUGHT lane
    ty1 = 260
    parts.append(f'  <line x1="{xa1:.1f}" y1="200" x2="{xa1:.1f}" y2="236" stroke="{C["prussian"]}" stroke-width="2.5" marker-end="url(#arr-blue)"/>')
    # Blocked downward arrow from HIDDEN -> B is ?
    parts.append(f'  <line x1="462" y1="202" x2="462" y2="233" stroke="{C["faint"]}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    parts.append(f'  <circle cx="462" cy="218" r="9.5" fill="{C["ink"]}"/>')
    parts.append(f'  <path d="M 458.5 214.5 L 465.5 221.5 M 465.5 214.5 L 458.5 221.5" stroke="{C["ochre"]}" stroke-width="2" stroke-linecap="round"/>')

    # Thought lane steps
    parts.append(thought_box(216, ty1, 114, "A is 26", mode="blue", seed=22))
    parts.append(f'  <line x1="275" y1="{ty1}" x2="398" y2="{ty1}" stroke="{C["muted"]}" stroke-width="1.7" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(462, ty1, 114, "B is ?", mode="dashed"))
    parts.append(f'  <line x1="521" y1="{ty1}" x2="574" y2="{ty1}" stroke="{C["muted"]}" stroke-width="1.7" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(642, ty1, 124, "26 + ? = ?", mode="dashed"))
    parts.append(f'  <line x1="706" y1="{ty1}" x2="748" y2="{ty1}" stroke="{C["muted"]}" stroke-width="1.7" marker-end="url(#arr-ink)"/>')

    # Outcome 0/5
    parts.append(f'  <rect x="756" y="{ty1 - 28}" width="168" height="56" fill="{C["muted_box_2"]}"/>')
    parts.append(f'  <text x="840" y="{ty1 - 1}" text-anchor="middle" class="t-num-lg" fill="{C["muted"]}">0 / 5</text>')
    parts.append(f'  <text x="840" y="{ty1 + 17}" text-anchor="middle" class="t-lbl" fill="{C["muted"]}">CORRECT</text>')

    # ================= ROW 2: SWAP BOX B AFTER BOX A =================
    parts.append('  <text x="36" y="346" class="t-sec">2. Swap Box B (15 → 47) After Box A</text>')
    parts.append('  <text x="36" y="404" class="t-lane">IMAGE</text>')
    parts.append('  <text x="36" y="492" class="t-lane">THOUGHT</text>')

    # Before cut: [26 | 15] centered over Step 1 (x=216)
    img2_pre, xa2, _ = image_pair(216, 368, "26", "15", b_mode="red", seed=31)
    parts.append(img2_pre)

    # Transition right across cut line in IMAGE lane: [26 | 15] --SWAP--> [26 | 47]
    parts.append(f'  <line x1="278" y1="397" x2="394" y2="397" stroke="{C["viridian"]}" stroke-width="2.2" marker-end="url(#arr-green)"/>')
    parts.append(f'  <rect x="{cut_x - 28}" y="385" width="56" height="22" fill="{C["viridian"]}"/>')
    parts.append(f'  <text x="{cut_x}" y="400" text-anchor="middle" class="t-lbl" fill="{C["cream"]}">SWAP</text>')

    # After cut: [26 | 47] directly above Step 2 (x=462)!
    img2_post, _, xb2_new = image_pair(462, 368, "26", "47", b_mode="green", seed=41)
    parts.append(img2_post)

    # Downward reads from IMAGE -> THOUGHT (straight vertical, zero crossing!)
    ty2 = 488
    parts.append(f'  <line x1="{xa2:.1f}" y1="428" x2="{xa2:.1f}" y2="464" stroke="{C["prussian"]}" stroke-width="2.5" marker-end="url(#arr-blue)"/>')
    parts.append(f'  <line x1="{xb2_new:.1f}" y1="428" x2="{xb2_new:.1f}" y2="464" stroke="{C["viridian"]}" stroke-width="2.8" marker-end="url(#arr-green)"/>')

    # Thought lane steps
    parts.append(thought_box(216, ty2, 114, "A is 26", mode="blue", seed=32))
    parts.append(f'  <line x1="275" y1="{ty2}" x2="398" y2="{ty2}" stroke="{C["muted"]}" stroke-width="1.7" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(462, ty2, 114, "B is 47", mode="green", seed=42))

    # Outcome fork from "B is 47" -> Winning (26 + 47 = 73, 5/5) vs Old (26 + 15 = 41, 0/5)
    # Upper winning branch
    parts.append(f'  <path d="M 521 {ty2 - 4} C 556 {ty2 - 8}, 562 466, 594 466" fill="none" stroke="{C["viridian"]}" stroke-width="2.6" marker-end="url(#arr-green)"/>')
    parts.append(pigment_block(600, 436, 324, 58, C["viridian"], C["viridian_hi"], C["viridian_lo"], seed=51))
    parts.append(f'  <rect x="600" y="436" width="6" height="58" fill="{C["ochre"]}"/>')
    parts.append(f'  <text x="698" y="471" text-anchor="middle" class="t-val" style="font-size:15px;" fill="{C["cream"]}">26 + 47 = 73</text>')
    parts.append(f'  <line x1="794" y1="448" x2="794" y2="482" stroke="{C["ochre_soft"]}" stroke-width="1" opacity="0.55"/>')
    parts.append(f'  <text x="858" y="462" text-anchor="middle" class="t-val" fill="{C["ochre_soft"]}">5 / 5</text>')
    parts.append(f'  <text x="858" y="479" text-anchor="middle" class="t-note" fill="{C["cream"]}">looked live</text>')

    # Lower muted comparison branch (what would happen if it stuck to old 15)
    parts.append(f'  <path d="M 521 {ty2 + 6} C 556 {ty2 + 12}, 562 534, 594 534" fill="none" stroke="{C["faint"]}" stroke-width="1.5" stroke-dasharray="4 4" marker-end="url(#arr-ink)"/>')
    parts.append(f'  <rect x="600" y="510" width="324" height="46" fill="{C["muted_box"]}"/>')
    parts.append(f'  <text x="698" y="538" text-anchor="middle" class="t-val" style="font-size:13.5px;" fill="{C["muted"]}">26 + 15 = 41</text>')
    parts.append(f'  <line x1="794" y1="520" x2="794" y2="546" stroke="{C["rule"]}" stroke-width="1"/>')
    parts.append(f'  <text x="858" y="531" text-anchor="middle" class="t-val-sm" fill="{C["muted"]}">0 / 5</text>')
    parts.append(f'  <text x="858" y="546" text-anchor="middle" class="t-note" fill="{C["muted"]}">kept old 15</text>')

    parts.append("</svg>\n")
    return "\n".join(parts)


def build_diagram_3() -> str:
    """Diagram 3: Next Test — Swapping Box B AFTER both boxes are written, right before Double-Check."""
    W, H = 960, 412
    cut_x = 414
    parts = svg_shell(
        W,
        H,
        title="Next Test: Does a \"Double-Check\" Actually Look Back?",
        subtitle="Now the model has already written A = 26 and B = 15 — we swap Box B right before it says \"Let me double-check\"",
    )

    # Lane labels
    parts.append('  <text x="36" y="172" class="t-lane">IMAGE</text>')
    parts.append('  <text x="36" y="294" class="t-lane">THOUGHT</text>')

    # Vertical swap line right before Double-Check
    parts.append(f'  <rect x="{cut_x - 2}" y="88" width="4" height="{H - 88}" fill="{C["ochre"]}" opacity="0.30"/>')
    parts.append(f'  <line x1="{cut_x}" y1="88" x2="{cut_x}" y2="{H - 16}" stroke="{C["ink"]}" stroke-width="1.3" stroke-dasharray="6 5" opacity="0.55"/>')

    # Before cut: [26 | 15] centered over Steps 1 & 2 (x=240)
    img_pre, xa, xb = image_pair(240, 136, "26", "15", b_mode="red", seed=61)
    parts.append(img_pre)

    # Swap transition across cut line in IMAGE lane: [26 | 15] --SWAP--> [26 | 47]
    parts.append(f'  <line x1="302" y1="165" x2="472" y2="165" stroke="{C["viridian"]}" stroke-width="2.2" marker-end="url(#arr-green)"/>')
    parts.append(f'  <rect x="{cut_x - 42}" y="153" width="84" height="22" fill="{C["viridian"]}"/>')
    parts.append(f'  <text x="{cut_x}" y="168" text-anchor="middle" class="t-lbl" fill="{C["cream"]}">SWAP 15→47</text>')

    # After cut: [26 | 47] directly above "Double-check..." (x=540)
    img_post, _, xb_new = image_pair(540, 136, "26", "47", b_mode="green", seed=71)
    parts.append(img_post)

    ty = 290
    # Downward reads BEFORE cut: A -> "A is 26", B -> "B is 15"
    parts.append(f'  <path d="M {xa:.1f} 196 C {xa:.1f} 226, 174 224, 174 266" fill="none" stroke="{C["prussian"]}" stroke-width="2.4" marker-end="url(#arr-blue)"/>')
    parts.append(f'  <path d="M {xb:.1f} 196 C {xb:.1f} 226, 326 224, 326 266" fill="none" stroke="{C["vermilion"]}" stroke-width="2.4" marker-end="url(#arr-red)"/>')

    # Dashed question arrow AFTER cut: does "Double-check..." actually read the new [47] directly above it?
    parts.append(f'  <line x1="{xb_new:.1f}" y1="196" x2="{xb_new:.1f}" y2="266" stroke="{C["viridian"]}" stroke-width="2.4" stroke-dasharray="5 4" marker-end="url(#arr-green)"/>')
    parts.append(f'  <text x="{xb_new + 10:.1f}" y="236" class="t-note" fill="{C["viridian"]}">re-reads?</text>')

    # Thought lane steps
    parts.append(thought_box(174, ty, 102, "A is 26", mode="blue", seed=62))
    parts.append(f'  <line x1="227" y1="{ty}" x2="269" y2="{ty}" stroke="{C["muted"]}" stroke-width="1.7" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(326, ty, 102, "B is 15", mode="red", seed=63))
    parts.append(f'  <line x1="379" y1="{ty}" x2="466" y2="{ty}" stroke="{C["muted"]}" stroke-width="1.7" marker-end="url(#arr-ink)"/>')
    parts.append(thought_box(540, ty, 136, "Double-check…", mode="neutral"))

    # Clean fork to the two competing outcomes
    # Top: genuinely re-reads -> 26 + 47 = 73
    parts.append(f'  <path d="M 610 {ty - 4} C 642 {ty - 8}, 648 258, 676 258" fill="none" stroke="{C["viridian"]}" stroke-width="2.5" marker-end="url(#arr-green)"/>')
    parts.append(pigment_block(682, 228, 244, 58, C["viridian"], C["viridian_hi"], C["viridian_lo"], seed=81))
    parts.append(f'  <rect x="682" y="228" width="6" height="58" fill="{C["ochre"]}"/>')
    parts.append(f'  <text x="760" y="263" text-anchor="middle" class="t-val" style="font-size:14.5px;" fill="{C["cream"]}">26 + 47 = 73</text>')
    parts.append(f'  <line x1="836" y1="240" x2="836" y2="274" stroke="{C["ochre_soft"]}" stroke-width="1" opacity="0.55"/>')
    parts.append(f'  <text x="880" y="254" text-anchor="middle" class="t-lbl" fill="{C["ochre_soft"]}">RE-READS</text>')
    parts.append(f'  <text x="880" y="270" text-anchor="middle" class="t-note" fill="{C["cream"]}">real check</text>')

    # Bottom: rubber-stamps its earlier text -> 26 + 15 = 41
    parts.append(f'  <path d="M 610 {ty + 4} C 642 {ty + 8}, 648 332, 676 332" fill="none" stroke="{C["vermilion"]}" stroke-width="2.3" marker-end="url(#arr-red)"/>')
    parts.append(pigment_block(682, 304, 244, 58, C["vermilion"], C["vermilion_hi"], C["vermilion_lo"], seed=82))
    parts.append(f'  <text x="760" y="339" text-anchor="middle" class="t-val" style="font-size:14.5px;" fill="{C["cream"]}">26 + 15 = 41</text>')
    parts.append(f'  <line x1="836" y1="316" x2="836" y2="350" stroke="{C["cream"]}" stroke-width="1" opacity="0.4"/>')
    parts.append(f'  <text x="880" y="330" text-anchor="middle" class="t-lbl" fill="{C["ochre_soft"]}">COASTS</text>')
    parts.append(f'  <text x="880" y="346" text-anchor="middle" class="t-note" fill="{C["cream"]}">just text</text>')

    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {
        "01_looking_vs_coasting.svg": build_diagram_1(),
        "02_blinding_and_swap.svg": build_diagram_2(),
        "03_double_check_test.svg": build_diagram_3(),
    }
    for name, content in files.items():
        path = OUT_DIR / name
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
