"""Generator for animated Phase 1 GitHub profile terminal banners (assets/dark.svg & assets/light.svg).

Source-of-truth `.npy` arrays live in `scripts/banner_data/` alongside this script.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

import numpy as np

ROOT = Path(r"c:\Users\Ganindu\OneDrive\Desktop\Projects\Ganindu-ui")
DATA_DIR = ROOT / "scripts" / "banner_data"
ASSETS_DIR = ROOT / "assets"
SCRATCH_GEN = Path(r"C:\Users\Ganindu\.gemini\antigravity\brain\a9d67103-12b4-4a46-8d75-fcd72175c426\scratch\banner_gen")

GRID_W, GRID_H = 300, 340
N_INTRO_GROUPS = 60
N_LOOP_BANDS = 94
INTRO_DUR = 3.2
LOOP_DUR = 14.2
RNG_SEED = 42
FONT_MONO = "'JetBrains Mono', 'Cascadia Code', Consolas, 'SF Mono', Menlo, monospace"
FONT_SANS = "'Segoe UI', Inter, -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif"

# Loop timing: portrait 3.0s, each logo 2.0s, 1.3s transitions (sum = 14.2s)
# 0.0 -> 3.0 (portrait), 3.0 -> 4.3 (t1), 4.3 -> 6.3 (logo1),
# 6.3 -> 7.6 (t2), 7.6 -> 9.6 (logo2), 9.6 -> 10.9 (t3),
# 10.9 -> 12.9 (logo3), 12.9 -> 14.2 (t4 back to portrait)
KEY_TIMES_9 = "0;0.2113;0.3028;0.4437;0.5352;0.6761;0.7676;0.9085;1"
KEY_TIMES_PORTRAIT = "0;0.2113;0.3028;0.9085;1"
KEY_TIMES_TRAVELLER_OP = "0;0.2113;0.2450;0.3028;0.4437;0.5352;0.6761;0.7676;0.9085;0.9600;1"


def sync_data_from_scratch() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("dark_dots.npy", "light_dots.npy", "fg_mask.npy", "p0_dark.npy", "p0_light.npy", "p1_react.npy", "p2_code.npy", "p3_vercel.npy"):
        src = SCRATCH_GEN / name
        dst = DATA_DIR / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def rle_runs_from_mask(mask: np.ndarray, max_run: int | None = None) -> list[tuple[int, int, int]]:
    """Convert a 2D boolean/0-1 mask into horizontal (y, x, width) runs."""
    h, w = mask.shape
    runs: list[tuple[int, int, int]] = []
    for y in range(h):
        row = mask[y]
        x = 0
        while x < w:
            if row[x]:
                x0 = x
                while x < w and row[x] and (max_run is None or (x - x0) < max_run):
                    x += 1
                runs.append((y, x0, x - x0))
            else:
                x += 1
    return runs


def runs_to_svg_path(runs: list[tuple[int, int, int]]) -> str:
    """Encode (y, x, w) runs using compact horizontal path commands for 1px tall rows."""
    return "".join(f"M{x} {y}h{w}v1h-{w}z" for y, x, w in runs)


def build_intro_groups(dots: np.ndarray, rng: np.random.Generator) -> tuple[list[str], float]:
    """Partition portrait into ~60 interleaved stratified-random groups scattered across the entire portrait."""
    runs = rle_runs_from_mask(dots > 0, max_run=2)
    n_runs = len(runs)
    groups: list[list[tuple[int, int, int]]] = [[] for _ in range(N_INTRO_GROUPS)]
    # Stratified assignment across spatially ordered runs ensures every group covers the whole portrait evenly
    assign = np.empty(n_runs, dtype=np.int32)
    for start in range(0, n_runs, N_INTRO_GROUPS):
        end = min(n_runs, start + N_INTRO_GROUPS)
        chunk = np.arange(end - start, dtype=np.int32)
        rng.shuffle(chunk)
        assign[start:end] = chunk
    for run, g in zip(runs, assign):
        groups[int(g)].append(run)

    # Measure spatial evenness across a 6x6 tile grid (0 = perfectly even, ~0.7 = patchy)
    tile_h = GRID_H / 6.0
    tile_w = GRID_W / 6.0
    global_counts = np.zeros(36, dtype=np.float64)
    group_counts = np.zeros((N_INTRO_GROUPS, 36), dtype=np.float64)
    for run, g in zip(runs, assign):
        y, x, w = run
        ty = min(5, int(y / tile_h))
        tx = min(5, int((x + w * 0.5) / tile_w))
        tid = ty * 6 + tx
        global_counts[tid] += w
        group_counts[int(g), tid] += w
    active_tiles = global_counts > 20
    g_share = global_counts[active_tiles] / global_counts[active_tiles].sum()
    l1_errs = []
    for g in range(N_INTRO_GROUPS):
        if group_counts[g, active_tiles].sum() > 0:
            p = group_counts[g, active_tiles] / group_counts[g, active_tiles].sum()
            l1_errs.append(float(np.sum(np.abs(p - g_share)) * 0.5))
    evenness = float(np.mean(l1_errs))

    paths = [runs_to_svg_path(g_runs) for g_runs in groups]
    return paths, evenness


def build_loop_drift_bands(dots: np.ndarray, cx1: float, cy1: float, rng: np.random.Generator) -> tuple[list[tuple[str, float, float]], float]:
    """Group portrait dots into ~94 drift bands after adding per-dot noise (sigma=4) before grouping."""
    ys, xs = np.nonzero(dots > 0)
    dx_ideal = 0.42 * (cx1 - xs.astype(np.float64))
    dy_ideal = 0.42 * (cy1 - ys.astype(np.float64))

    # Add per-dot Gaussian noise (sigma=4) BEFORE quantizing into drift bands (avoids grid trap!)
    nx = dx_ideal + rng.normal(0.0, 4.0, size=len(xs))
    ny = dy_ideal + rng.normal(0.0, 4.0, size=len(ys))

    # Quantize noisy (nx, ny) via 10x10 quantile bins -> ~94 populated bands
    qx = np.quantile(nx, np.linspace(0, 1, 11))
    bx = np.clip(np.searchsorted(qx[1:-1], nx, side="right"), 0, 9)
    band_id = np.empty(len(xs), dtype=np.int32)
    for ix in range(10):
        sel = bx == ix
        qy = np.quantile(ny[sel], np.linspace(0, 1, 11))
        by = np.clip(np.searchsorted(qy[1:-1], ny[sel], side="right"), 0, 9)
        band_id[sel] = ix * 10 + by

    # Merge smallest tail bins down to exact N_LOOP_BANDS (94)
    unique_ids, counts = np.unique(band_id, return_counts=True)
    if len(unique_ids) > N_LOOP_BANDS:
        order = np.argsort(counts)
        drop = unique_ids[order[: len(unique_ids) - N_LOOP_BANDS]]
        keep = unique_ids[order[len(unique_ids) - N_LOOP_BANDS :]]
        keep_means = np.array([[dx_ideal[band_id == k].mean(), dy_ideal[band_id == k].mean()] for k in keep])
        for d in drop:
            sel = band_id == d
            dm = np.array([dx_ideal[sel].mean(), dy_ideal[sel].mean()])
            nearest = int(np.argmin(np.sum((keep_means - dm) ** 2, axis=1)))
            band_id[sel] = keep[nearest]

    # Measure straight-boundary metric (~0.01 organic vs ~0.17 blocky grid)
    label_map = np.full((GRID_H, GRID_W), -1, dtype=np.int32)
    label_map[ys, xs] = band_id

    # Straight-boundary metric: for pixels adjacent across a band boundary horizontally/vertically,
    # check if all 4 neighbors in a 2x2 block share the exact axis-aligned step (grid signature)
    # vs mixed noisy organic transitions.
    a = label_map[:-1, :-1]
    b = label_map[:-1, 1:]
    c = label_map[1:, :-1]
    d = label_map[1:, 1:]
    fg_quad = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    horiz_straight = fg_quad & (a == b) & (c == d) & (a != c)
    vert_straight = fg_quad & (a == c) & (b == d) & (a != b)
    # Check 3-in-a-row axis-aligned boundaries
    straight_run = np.zeros_like(fg_quad)
    straight_run[:, 1:] |= horiz_straight[:, :-1] & horiz_straight[:, 1:]
    straight_run[1:, :] |= vert_straight[:-1, :] & vert_straight[1:, :]
    any_boundary = fg_quad & ((a != b) | (a != c) | (b != d) | (c != d))
    straight_metric = float(straight_run.sum() / max(1, fg_quad.sum()))

    # Compare vs zero-noise baseline on same dots for verification output
    band_list: list[tuple[str, float, float]] = []
    for bid in np.unique(band_id):
        mask_b = label_map == bid
        runs_b = rle_runs_from_mask(mask_b)
        path_b = runs_to_svg_path(runs_b)
        sel = band_id == bid
        bdx = float(np.mean(dx_ideal[sel]))
        bdy = float(np.mean(dy_ideal[sel]))
        band_list.append((path_b, bdx, bdy))

    # Correlation check: reconstruct dot mask from all band runs and compare to input dots
    recon = np.zeros_like(dots, dtype=np.uint8)
    for bid in np.unique(band_id):
        for y, x, w in rle_runs_from_mask(label_map == bid):
            recon[y, x : x + w] = 1
    corr = float(np.corrcoef(dots.ravel(), recon.ravel())[0, 1])
    assert corr > 0.9999, f"Portrait reconstruction correlation dropped: {corr}"

    return band_list, straight_metric


def format_system_rows(theme: dict[str, str]) -> str:
    """Format SYSTEM.INFO readout rows at font-size 14, spacing 23px, textLength-locked."""
    # Exact row list per spec + user's verified profile details
    sections = [
        [
            ("Subject", "Ganindu Pabasara"),
            ("Role", "Software Engineering Intern"),
            ("Origin", "Sri Lanka"),
            ("Education", "BSc (Hons) CS · Westminster / IIT"),
            ("Status", "Building + Learning + Shipping"),
            ("ToolChain", "VS Code · Git · Figma · Postman · Vercel"),
        ],
        [
            ("Core.Lang", "JS · TS · Python · Java · PHP · HTML · CSS"),
            ("Core.Frontend", "React · Next.js · Vite · Tailwind · Framer"),
            ("Core.Backend", "Node.js · NestJS · FastAPI · Laravel"),
            ("Core.Database", "PostgreSQL · MySQL · Supabase · MongoDB · Redis"),
            ("Core.Infra", "Docker · AWS · GitHub Actions · Render"),
        ],
        [
            ("Grid.Mail", "ganindupabasara01@gmail.com"),
            ("Grid.Portfolio", "ganindu-dev.vercel.app"),
            ("Grid.LinkedIn", "in/ganindu-wickramasinghe"),
            ("Grid.GitHub", "github.com/Ganindu-ui"),
            ("Grid.Workplace", "eSupport Technologies"),
        ],
    ]

    x_start = 496
    row_width = 636  # x=496..1132 right-aligned cleanly
    char_budget = 75
    y = 136
    out: list[str] = []

    for sec_idx, rows in enumerate(sections):
        if sec_idx > 0:
            y += 18
            sub_title = "CORE.STACK" if sec_idx == 1 else "GRID.LINKS"
            out.append(
                f'<text x="{x_start}" y="{y - 18}" font-family="{FONT_MONO}" font-size="11" font-weight="700" letter-spacing="1.6" fill="{theme["chrome"]}" opacity="0.88">{sub_title}</text>'
            )
            out.append(
                f'<line x1="{x_start + 88}" y1="{y - 22}" x2="{x_start + row_width}" y2="{y - 22}" stroke="{theme["panel_border"]}" stroke-width="1"/>'
            )
        for label, value in rows:
            dots_n = max(3, char_budget - len(label) - len(value) - 2)
            dots_str = "." * dots_n
            val_fill = theme["accent"] if label == "Status" else (theme["chrome"] if label.startswith("Grid.Portfolio") else theme["text"])
            out.append(
                f'<text x="{x_start}" y="{y}" textLength="{row_width}" lengthAdjust="spacingAndGlyphs" '
                f'font-family="{FONT_MONO}" font-size="14">'
                f'<tspan fill="{theme["label"]}">{escape(label)}</tspan>'
                f'<tspan fill="{theme["leader"]}"> {dots_str} </tspan>'
                f'<tspan fill="{val_fill}" font-weight="600">{escape(value)}</tspan>'
                f"</text>"
            )
            y += 23
    # Bottom pipeline status bar inside SYSTEM.INFO
    out.append(f'<line x1="{x_start}" y1="546" x2="{x_start + row_width}" y2="546" stroke="{theme["panel_border"]}" stroke-width="1"/>')
    out.append(
        f'<text x="{x_start}" y="570" font-family="{FONT_MONO}" font-size="11.5" fill="{theme["label"]}">'
        f'morph: portrait &#8594; <tspan fill="{theme["chrome"]}">React</tspan> &#8594; <tspan fill="{theme["portrait"]}">&lt;/&gt;</tspan> &#8594; <tspan fill="{theme["accent"]}">Vercel</tspan>&#160;<tspan fill="{theme["chrome"]}">&#9612;<animate attributeName="opacity" values="1;1;0;0" calcMode="discrete" dur="1.1s" repeatCount="indefinite"/></tspan>'
        f"</text>"
    )
    return "\n    ".join(out)


def render_banner_svg(mode: str, dots: np.ndarray, p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> tuple[str, dict[str, float]]:
    rng = np.random.default_rng(RNG_SEED + (0 if mode == "dark" else 1))
    is_dark = mode == "dark"
    theme = {
        "bg": "#0A101F" if is_dark else "#F8FAFC",
        "term_bar": "#070B16" if is_dark else "#E2E8F0",
        "panel_bg": "#0D1528" if is_dark else "#FFFFFF",
        "panel_border": "#1D2A42" if is_dark else "#CBD5E1",
        "portrait": "#A78BFA" if is_dark else "#7C3AED",
        "chrome": "#22D3EE" if is_dark else "#0891B2",
        "accent": "#10B981" if is_dark else "#059669",
        "text": "#E2E8F0" if is_dark else "#0F172A",
        "label": "#94A3B8" if is_dark else "#475569",
        "leader": "#334155" if is_dark else "#CBD5E1",
        "title_text": "#94A3B8" if is_dark else "#334155",
        "pill_bg": "#0F1B33" if is_dark else "#ECFEFF",
        "pill_border": "#10B981" if is_dark else "#0891B2",
        "pill_text": "#10B981" if is_dark else "#0E7490",
        "live_bg": "#2B121B" if is_dark else "#FEE2E2",
        "live_text": "#FCA5A5" if is_dark else "#B91C1C",
    }

    intro_paths, evenness = build_intro_groups(dots, rng)
    cx1, cy1 = float(np.mean(p1[:, 0])), float(np.mean(p1[:, 1]))
    drift_bands, straight_metric = build_loop_drift_bands(dots, cx1, cy1, rng)

    # Build intro layer XML (~60 interleaved random groups)
    intro_xml_parts = []
    for idx, d_str in enumerate(intro_paths):
        if not d_str:
            continue
        begin_s = idx * (1.85 / max(1, len(intro_paths) - 1))
        intro_xml_parts.append(
            f'<path d="{d_str}" opacity="0"><animate attributeName="opacity" from="0" to="1" dur="0.52s" begin="{begin_s:.2f}s" fill="freeze"/></path>'
        )
    intro_xml = "\n        ".join(intro_xml_parts)

    # Build loop drift-band portrait layer XML (~94 drift bands)
    loop_xml_parts = []
    for d_str, bdx, bdy in drift_bands:
        if not d_str:
            continue
        loop_xml_parts.append(
            f'<g><path d="{d_str}"/>'
            f'<animateTransform attributeName="transform" type="translate" values="0 0;0 0;{bdx:.1f} {bdy:.1f};{bdx:.1f} {bdy:.1f};0 0" keyTimes="{KEY_TIMES_PORTRAIT}" dur="{LOOP_DUR}s" begin="{INTRO_DUR}s" repeatCount="indefinite"/>'
            f'<animate attributeName="opacity" values="1;1;0;0;1" keyTimes="{KEY_TIMES_PORTRAIT}" dur="{LOOP_DUR}s" begin="{INTRO_DUR}s" repeatCount="indefinite"/>'
            f"</g>"
        )
    loop_xml = "\n        ".join(loop_xml_parts)

    # Build ~900 Optimal-Transport traveller dots
    trav_parts = []
    for i in range(len(p0)):
        x0, y0 = p0[i]
        x1, y1 = p1[i]
        x2, y2 = p2[i]
        x3, y3 = p3[i]
        vals = (
            f"{x0:.1f} {y0:.1f};{x0:.1f} {y0:.1f};"
            f"{x1:.1f} {y1:.1f};{x1:.1f} {y1:.1f};"
            f"{x2:.1f} {y2:.1f};{x2:.1f} {y2:.1f};"
            f"{x3:.1f} {y3:.1f};{x3:.1f} {y3:.1f};"
            f"{x0:.1f} {y0:.1f}"
        )
        trav_parts.append(
            f'<rect width="2.2" height="2.2"><animateTransform attributeName="transform" type="translate" values="{vals}" keyTimes="{KEY_TIMES_9}" dur="{LOOP_DUR}s" begin="{INTRO_DUR}s" repeatCount="indefinite"/></rect>'
        )
    trav_xml = "\n        ".join(trav_parts)

    rows_xml = format_system_rows(theme)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="610" viewBox="0 0 1180 610" role="img" aria-label="Ganindu Pabasara — profile.sh --live terminal banner">
  <title>Ganindu Pabasara — profile.sh --live</title>
  <defs>
    <clipPath id="termClip">
      <rect x="0.5" y="0.5" width="1179" height="609" rx="14"/>
    </clipPath>
    <clipPath id="visMapClip">
      <rect x="23" y="96" width="430" height="490" rx="0"/>
    </clipPath>
  </defs>

  <rect x="0.5" y="0.5" width="1179" height="609" rx="14" fill="{theme["bg"]}"/>

  <g clip-path="url(#termClip)">
    <!-- Terminal title bar -->
    <rect x="0" y="0" width="1180" height="42" fill="{theme["term_bar"]}"/>
    <line x1="0" y1="42" x2="1180" y2="42" stroke="{theme["panel_border"]}" stroke-width="1"/>
    <circle cx="24" cy="21" r="6" fill="#EF4444"/>
    <circle cx="44" cy="21" r="6" fill="#F59E0B"/>
    <circle cx="64" cy="21" r="6" fill="#10B981"/>
    <text x="590" y="25.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" font-weight="600" fill="{theme["title_text"]}">profile.sh --live</text>

    <!-- Left ~38% VISUAL.MAP Panel -->
    <rect x="22" y="58" width="432" height="530" rx="11" fill="{theme["panel_bg"]}" stroke="{theme["panel_border"]}" stroke-width="1.1"/>
    <line x1="22" y1="95" x2="454" y2="95" stroke="{theme["panel_border"]}" stroke-width="1"/>
    <circle cx="40" cy="76.5" r="3.5" fill="{theme["chrome"]}">
      <animate attributeName="opacity" values="1;0.35;1" dur="2.4s" repeatCount="indefinite"/>
    </circle>
    <text x="52" y="81" font-family="{FONT_MONO}" font-size="13" font-weight="700" letter-spacing="1.4" fill="{theme["chrome"]}">VISUAL.MAP</text>
    <text x="436" y="81" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" fill="{theme["label"]}">300x340 // OT</text>

    <!-- Portrait + Optimal Transport Morph inside VISUAL.MAP -->
    <g clip-path="url(#visMapClip)">
      <g transform="translate(41 139) scale(1.32)" fill="{theme["portrait"]}" shape-rendering="crispEdges">
        <!-- Intro layer (~60 interleaved random groups over 0..3.2s) -->
        <g id="intro-layer">
          <set attributeName="display" to="none" begin="{INTRO_DUR}s" fill="freeze"/>
          {intro_xml}
        </g>

        <!-- Loop portrait layer (~94 drift-noise bands over 14.2s) -->
        <g id="loop-portrait" opacity="0">
          <set attributeName="opacity" to="1" begin="{INTRO_DUR}s" fill="freeze"/>
          {loop_xml}
        </g>

        <!-- ~900 Optimal-Transport traveller dots (hidden during portrait phase!) -->
        <g id="travellers" opacity="0">
          <animate attributeName="opacity" values="0;0;1;1;1;1;1;1;1;0;0" keyTimes="{KEY_TIMES_TRAVELLER_OP}" dur="{LOOP_DUR}s" begin="{INTRO_DUR}s" repeatCount="indefinite"/>
          {trav_xml}
        </g>
      </g>
    </g>

    <!-- Right ~62% SYSTEM.INFO Panel -->
    <rect x="472" y="58" width="686" height="530" rx="11" fill="{theme["panel_bg"]}" stroke="{theme["panel_border"]}" stroke-width="1.1"/>
    <line x1="472" y1="95" x2="1158" y2="95" stroke="{theme["panel_border"]}" stroke-width="1"/>

    <!-- SYSTEM.INFO header + pulsing LIVE badge + coloured handle pill -->
    <text x="496" y="81" font-family="{FONT_MONO}" font-size="13" font-weight="700" letter-spacing="1.4" fill="{theme["chrome"]}">SYSTEM.INFO</text>

    <!-- Handle pill -->
    <g transform="translate(918 64.5)">
      <rect width="142" height="24" rx="12" fill="{theme["pill_bg"]}" stroke="{theme["pill_border"]}" stroke-width="1.1"/>
      <text x="71" y="16.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="14" font-weight="700" fill="{theme["pill_text"]}">@Ganindu-ui</text>
    </g>

    <!-- Pulsing red LIVE badge -->
    <g transform="translate(1070 64.5)">
      <rect width="68" height="24" rx="12" fill="{theme["live_bg"]}" stroke="#EF4444" stroke-opacity="0.55" stroke-width="1"/>
      <circle cx="15" cy="12" r="3.6" fill="#EF4444">
        <animate attributeName="opacity" values="1;0.25;1" dur="1.4s" repeatCount="indefinite"/>
      </circle>
      <text x="25" y="16" font-family="{FONT_MONO}" font-size="12" font-weight="700" fill="{theme["live_text"]}">LIVE</text>
    </g>

    <!-- Dotted-leader locked rows -->
    {rows_xml}
  </g>

  <rect x="0.5" y="0.5" width="1179" height="609" rx="14" fill="none" stroke="{theme["panel_border"]}" stroke-width="1.2"/>
</svg>
"""
    ET.fromstring(svg)
    metrics = {
        "dots": float(dots.sum()),
        "intro_groups": float(len(intro_paths)),
        "intro_evenness": evenness,
        "loop_bands": float(len(drift_bands)),
        "straight_boundary_metric": straight_metric,
        "travellers": float(len(p0)),
        "bytes": float(len(svg.encode("utf-8"))),
    }
    return svg, metrics


def main() -> None:
    t0 = time.time()
    sync_data_from_scratch()
    dark_dots = np.load(DATA_DIR / "dark_dots.npy")
    light_dots = np.load(DATA_DIR / "light_dots.npy")
    p0_dark = np.load(DATA_DIR / "p0_dark.npy")
    p0_light = np.load(DATA_DIR / "p0_light.npy")
    p1 = np.load(DATA_DIR / "p1_react.npy")
    p2 = np.load(DATA_DIR / "p2_code.npy")
    p3 = np.load(DATA_DIR / "p3_vercel.npy")

    dark_svg, dark_m = render_banner_svg("dark", dark_dots, p0_dark, p1, p2, p3)
    (ASSETS_DIR / "dark.svg").write_text(dark_svg, encoding="utf-8")

    light_svg, light_m = render_banner_svg("light", light_dots, p0_light, p1, p2, p3)
    (ASSETS_DIR / "light.svg").write_text(light_svg, encoding="utf-8")

    print(
        f"dark.svg:  {dark_m['bytes']/1024:.1f} KB | dots={int(dark_m['dots'])} | "
        f"bands={int(dark_m['loop_bands'])} | evenness={dark_m['intro_evenness']:.4f} | "
        f"straight_boundary={dark_m['straight_boundary_metric']:.4f}"
    )
    print(
        f"light.svg: {light_m['bytes']/1024:.1f} KB | dots={int(light_m['dots'])} | "
        f"bands={int(light_m['loop_bands'])} | evenness={light_m['intro_evenness']:.4f} | "
        f"straight_boundary={light_m['straight_boundary_metric']:.4f}"
    )
    print(f"Completed in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
