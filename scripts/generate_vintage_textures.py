"""
Vintage PBR Albedo Texture Generator for Utility Pole & Fence (Blender Python + NumPy)
Generates 512x512 weathered, painterly-realistic vintage textures and saves them into textures/.

Usage:
  blender --background --python scripts/generate_vintage_textures.py
"""

import os
import numpy as np
import bpy


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
TEXTURE_DIR = os.path.join(PROJECT_DIR, "textures")
os.makedirs(TEXTURE_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Fast Seamless Value Noise & fBM Helpers (NumPy)
# ---------------------------------------------------------------------------
def value_noise_2d(h, w, grid_y, grid_x, seed=0):
    """Tileable bilinear/smoothstep 2D value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    grid = rng.random((grid_y, grid_x), dtype=np.float32)

    y = np.linspace(0, grid_y, h, endpoint=False, dtype=np.float32)
    x = np.linspace(0, grid_x, w, endpoint=False, dtype=np.float32)

    y0 = np.floor(y).astype(np.int32) % grid_y
    x0 = np.floor(x).astype(np.int32) % grid_x
    y1 = (y0 + 1) % grid_y
    x1 = (x0 + 1) % grid_x

    fy = y - np.floor(y)
    fx = x - np.floor(x)
    # Smoothstep
    sy = fy * fy * (3.0 - 2.0 * fy)
    sx = fx * fx * (3.0 - 2.0 * fx)

    v00 = grid[np.ix_(y0, x0)]
    v10 = grid[np.ix_(y1, x0)]
    v01 = grid[np.ix_(y0, x1)]
    v11 = grid[np.ix_(y1, x1)]

    top = v00 * (1.0 - sx[None, :]) + v01 * sx[None, :]
    bot = v10 * (1.0 - sx[None, :]) + v11 * sx[None, :]
    return top * (1.0 - sy[:, None]) + bot * sy[:, None]


def fbm_2d(h, w, octaves, seed=0):
    """octaves: list of (grid_y, grid_x, weight)"""
    acc = np.zeros((h, w), dtype=np.float32)
    total_w = 0.0
    for idx, (gy, gx, weight) in enumerate(octaves):
        acc += value_noise_2d(h, w, gy, gx, seed=seed + idx * 97) * weight
        total_w += weight
    return acc / max(total_w, 1e-6)


def save_png(filename, rgb_array):
    """Save (H, W, 3) float32 array in [0, 1] as PNG via Blender's image writer."""
    h, w, _ = rgb_array.shape
    rgb = np.clip(rgb_array, 0.0, 1.0)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb

    img = bpy.data.images.new(name=filename, width=w, height=h, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    out_path = os.path.join(TEXTURE_DIR, filename)
    img.filepath_raw = out_path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    print(f"[TEXTURE] Saved {out_path} ({w}x{h})")
    return out_path


def lerp_color(c0, c1, mask):
    m = np.clip(mask, 0.0, 1.0)[:, :, None]
    return c0 * (1.0 - m) + c1 * m


# ---------------------------------------------------------------------------
# 1. Vintage Utility Pole Concrete (전봇대 빈티지 콘크리트)
# ---------------------------------------------------------------------------
def gen_pole_vintage_concrete(size=512):
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    # Base concrete mottling
    mottle = fbm_2d(size, size, [(4, 4, 0.45), (10, 10, 0.30), (24, 24, 0.15), (64, 64, 0.10)], seed=11)
    # Vertical rain streaks
    streaks = fbm_2d(size, size, [(3, 18, 0.55), (6, 42, 0.30), (12, 84, 0.15)], seed=23)
    # Fine concrete aggregate grain
    grain = value_noise_2d(size, size, 128, 128, seed=37)

    c_light = np.array([0.62, 0.60, 0.56], dtype=np.float32)
    c_mid = np.array([0.46, 0.45, 0.42], dtype=np.float32)
    c_grime = np.array([0.27, 0.26, 0.23], dtype=np.float32)
    c_moss = np.array([0.24, 0.28, 0.17], dtype=np.float32)
    c_rust_drip = np.array([0.42, 0.24, 0.14], dtype=np.float32)

    img = lerp_color(c_mid, c_light, mottle)
    # Rain grime streaks
    streak_mask = np.clip((streaks - 0.52) * 2.2, 0.0, 0.65)
    img = lerp_color(img, c_grime, streak_mask)

    # Subtle rust stains dripping near upper/mid hardware zones
    rust_n = fbm_2d(size, size, [(4, 14, 0.6), (12, 32, 0.4)], seed=41)
    rust_mask = np.clip((rust_n - 0.66) * 3.0, 0.0, 0.55) * (0.4 + 0.6 * v)
    img = lerp_color(img, c_rust_drip, rust_mask)

    # Moss & splashback grime near base (v near 0)
    base_grad = np.clip((0.28 - v) / 0.28, 0.0, 1.0)
    moss_mask = base_grad * np.clip((mottle + streaks) * 0.65, 0.0, 0.85)
    img = lerp_color(img, c_moss, moss_mask * 0.65)
    img = lerp_color(img, c_grime, base_grad * 0.35)

    # Fine aggregate speckle
    img *= (0.93 + 0.14 * grain[:, :, None])

    return save_png("pole_vintage_concrete.png", img)


# ---------------------------------------------------------------------------
# 2. Vintage Utility Pole Rusted Steel / Transformer Metal
# ---------------------------------------------------------------------------
def gen_pole_vintage_metal(size=512):
    mottle = fbm_2d(size, size, [(6, 6, 0.45), (16, 16, 0.30), (40, 40, 0.25)], seed=53)
    rust_n = fbm_2d(size, size, [(5, 8, 0.50), (14, 20, 0.30), (36, 48, 0.20)], seed=67)
    streaks = fbm_2d(size, size, [(3, 24, 0.65), (8, 56, 0.35)], seed=79)

    c_steel = np.array([0.42, 0.45, 0.46], dtype=np.float32)
    c_steel_dark = np.array([0.26, 0.28, 0.30], dtype=np.float32)
    c_rust_a = np.array([0.48, 0.22, 0.11], dtype=np.float32)
    c_rust_b = np.array([0.30, 0.14, 0.08], dtype=np.float32)

    img = lerp_color(c_steel_dark, c_steel, mottle)
    rust_mask = np.clip((rust_n - 0.50) * 2.6, 0.0, 0.85)
    img = lerp_color(img, c_rust_a, rust_mask * 0.72)
    deep_rust = np.clip((rust_n - 0.66) * 3.5, 0.0, 0.85)
    img = lerp_color(img, c_rust_b, deep_rust * 0.75)

    # Vertical oil/rain streaks
    img *= (0.86 + 0.22 * streaks[:, :, None])
    return save_png("pole_vintage_metal.png", img)


# ---------------------------------------------------------------------------
# 3. Vintage Faded Hazard Yellow/Black Paint
# ---------------------------------------------------------------------------
def gen_pole_vintage_hazard(size=512):
    wear = fbm_2d(size, size, [(6, 6, 0.45), (18, 18, 0.35), (48, 48, 0.20)], seed=89)
    scuff = fbm_2d(size, size, [(4, 24, 0.6), (12, 64, 0.4)], seed=103)

    c_yellow = np.array([0.86, 0.66, 0.12], dtype=np.float32)
    c_faded = np.array([0.66, 0.55, 0.28], dtype=np.float32)
    c_grime = np.array([0.28, 0.25, 0.20], dtype=np.float32)

    img = lerp_color(c_faded, c_yellow, wear)
    scuff_mask = np.clip((scuff - 0.58) * 2.4, 0.0, 0.65)
    img = lerp_color(img, c_grime, scuff_mask)
    return save_png("pole_vintage_hazard.png", img)


# ---------------------------------------------------------------------------
# 4. Vintage Fence Weathered Cedar Wood (울타리 빈티지 목재)
# ---------------------------------------------------------------------------
def gen_fence_vintage_wood(size=512):
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    # Warp vertical coordinate slightly for natural wood grain waves
    warp = fbm_2d(size, size, [(4, 4, 0.6), (10, 8, 0.4)], seed=127)
    ring_coord = (v * 14.0 + warp * 2.4) * np.pi * 2.0
    rings = 0.5 + 0.5 * np.sin(ring_coord)

    # Fine horizontal wood fibers
    fibers = fbm_2d(size, size, [(32, 4, 0.55), (72, 8, 0.30), (140, 16, 0.15)], seed=139)
    # Sun-bleached weathered grey patches
    bleach = fbm_2d(size, size, [(5, 5, 0.55), (14, 14, 0.45)], seed=151)

    c_wood_warm = np.array([0.50, 0.31, 0.16], dtype=np.float32)
    c_wood_dark = np.array([0.28, 0.16, 0.08], dtype=np.float32)
    c_bleached = np.array([0.49, 0.44, 0.37], dtype=np.float32)
    c_moss_edge = np.array([0.22, 0.26, 0.15], dtype=np.float32)

    grain_mix = np.clip(rings * 0.45 + fibers * 0.55, 0.0, 1.0)
    img = lerp_color(c_wood_dark, c_wood_warm, grain_mix)

    # Vintage sun-bleaching & weathered patina
    bleach_mask = np.clip((bleach - 0.52) * 2.0, 0.0, 0.58)
    img = lerp_color(img, c_bleached, bleach_mask)

    # Subtle darkened dampness at top & bottom plank edges
    edge_damp = np.clip(np.maximum((0.12 - v) / 0.12, (v - 0.88) / 0.12), 0.0, 1.0)
    img = lerp_color(img, c_wood_dark, edge_damp * 0.42)
    img = lerp_color(img, c_moss_edge, np.clip((0.16 - v) / 0.16, 0.0, 1.0) * bleach_mask * 0.55)

    # Subtle vertical plank end-weathering
    end_wear = np.clip(np.maximum((0.06 - u) / 0.06, (u - 0.94) / 0.06), 0.0, 1.0)
    img = lerp_color(img, c_wood_dark, end_wear * 0.28)

    return save_png("fence_vintage_wood.png", img)


# ---------------------------------------------------------------------------
# 5. Vintage Fence Rusted Dark Iron (울타리 빈티지 철재)
# ---------------------------------------------------------------------------
def gen_fence_vintage_iron(size=512):
    mottle = fbm_2d(size, size, [(6, 6, 0.45), (18, 18, 0.35), (48, 48, 0.20)], seed=173)
    rust = fbm_2d(size, size, [(5, 5, 0.50), (16, 16, 0.30), (42, 42, 0.20)], seed=191)

    c_iron = np.array([0.13, 0.14, 0.16], dtype=np.float32)
    c_iron_worn = np.array([0.23, 0.24, 0.25], dtype=np.float32)
    c_rust = np.array([0.40, 0.18, 0.09], dtype=np.float32)

    img = lerp_color(c_iron, c_iron_worn, mottle * 0.65)
    rust_mask = np.clip((rust - 0.56) * 2.8, 0.0, 0.72)
    img = lerp_color(img, c_rust, rust_mask * 0.75)
    return save_png("fence_vintage_iron.png", img)


# ---------------------------------------------------------------------------
# 6. Vintage Fence Mossy Stone Plinth (울타리 하단 석재)
# ---------------------------------------------------------------------------
def gen_fence_vintage_stone(size=512):
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    stone = fbm_2d(size, size, [(5, 5, 0.40), (14, 14, 0.35), (36, 36, 0.25)], seed=211)
    speck = value_noise_2d(size, size, 128, 128, seed=223)

    c_stone_a = np.array([0.50, 0.49, 0.46], dtype=np.float32)
    c_stone_b = np.array([0.36, 0.35, 0.33], dtype=np.float32)
    c_moss = np.array([0.22, 0.29, 0.15], dtype=np.float32)

    img = lerp_color(c_stone_b, c_stone_a, stone)
    moss_mask = np.clip((0.45 - v) / 0.45, 0.0, 1.0) * np.clip((stone - 0.35) * 1.8, 0.0, 0.75)
    img = lerp_color(img, c_moss, moss_mask * 0.65)
    img *= (0.92 + 0.16 * speck[:, :, None])
    return save_png("fence_vintage_stone.png", img)


# ---------------------------------------------------------------------------
# 7. Vintage Vehicle & Prop Textures
# ---------------------------------------------------------------------------
def gen_weathered_paint(filename, base_rgb, faded_rgb, rust_rgb, grime_rgb, seed=300, stripe_band=None):
    size = 512
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    mottle = fbm_2d(size, size, [(5, 5, 0.45), (14, 14, 0.35), (36, 36, 0.20)], seed=seed)
    rust_n = fbm_2d(size, size, [(6, 6, 0.50), (18, 18, 0.30), (48, 48, 0.20)], seed=seed + 17)
    streaks = fbm_2d(size, size, [(3, 22, 0.65), (8, 54, 0.35)], seed=seed + 31)

    c_base = np.array(base_rgb, dtype=np.float32)
    c_fade = np.array(faded_rgb, dtype=np.float32)
    c_rust = np.array(rust_rgb, dtype=np.float32)
    c_grime = np.array(grime_rgb, dtype=np.float32)

    img = lerp_color(c_fade, c_base, 0.35 + 0.65 * mottle)

    # Optional vintage horizontal livery stripe (e.g. fuel tanker hazard band)
    if stripe_band is not None:
        v0, v1, stripe_rgb = stripe_band
        band_mask = ((v >= v0) & (v <= v1)).astype(np.float32)
        c_stripe = np.array(stripe_rgb, dtype=np.float32)
        img = lerp_color(img, c_stripe, band_mask * (0.85 + 0.15 * mottle))

    # Rust speckles & weathered edge patches
    rust_mask = np.clip((rust_n - 0.60) * 2.8, 0.0, 0.72)
    img = lerp_color(img, c_rust, rust_mask * 0.65)

    # Lower road-dust / splashback grime
    low_grime = np.clip((0.26 - v) / 0.26, 0.0, 1.0) * (0.45 + 0.55 * streaks)
    img = lerp_color(img, c_grime, low_grime * 0.62)

    # Subtle vertical rain streaks
    img *= (0.91 + 0.14 * streaks[:, :, None])
    return save_png(filename, img)


def gen_vehicle_tire_rubber(size=512):
    mottle = fbm_2d(size, size, [(8, 8, 0.5), (24, 24, 0.3), (64, 64, 0.2)], seed=401)
    dust = fbm_2d(size, size, [(5, 5, 0.6), (16, 16, 0.4)], seed=419)
    c_rubber = np.array([0.07, 0.07, 0.075], dtype=np.float32)
    c_dust = np.array([0.22, 0.20, 0.17], dtype=np.float32)
    img = lerp_color(c_rubber, c_dust, np.clip((dust - 0.45) * 1.4, 0.0, 0.55) * mottle)
    return save_png("vehicle_tire_rubber.png", img)


def gen_road_vintage_asphalt(size=512):
    """Weathered urban asphalt with aggregate grit, tire tracks, and subtle dark tar patches."""
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    mottle = fbm_2d(size, size, [(4, 4, 0.45), (12, 12, 0.30), (32, 32, 0.25)], seed=503)
    grit = value_noise_2d(size, size, 192, 192, seed=521)
    tar = fbm_2d(size, size, [(6, 6, 0.55), (18, 18, 0.45)], seed=541)

    c_asph_a = np.array([0.16, 0.165, 0.175], dtype=np.float32)
    c_asph_b = np.array([0.23, 0.23, 0.235], dtype=np.float32)
    c_tar = np.array([0.09, 0.095, 0.10], dtype=np.float32)
    c_dust = np.array([0.30, 0.28, 0.25], dtype=np.float32)

    img = lerp_color(c_asph_a, c_asph_b, mottle)
    # Dark tar patches
    tar_mask = np.clip((tar - 0.64) * 3.0, 0.0, 0.55)
    img = lerp_color(img, c_tar, tar_mask)
    # Subtle dusty road edges along Y
    edge_dust = np.clip(np.maximum((0.14 - v) / 0.14, (v - 0.86) / 0.14), 0.0, 1.0)
    img = lerp_color(img, c_dust, edge_dust * 0.42 * mottle)
    # Fine asphalt stone aggregate
    img *= (0.86 + 0.28 * grit[:, :, None])
    return save_png("road_vintage_asphalt.png", img)


def gen_sidewalk_vintage_paver(size=512):
    """Weathered sidewalk concrete paver texture with grain, subtle stains, and warm dust."""
    mottle = fbm_2d(size, size, [(5, 5, 0.45), (14, 14, 0.35), (36, 36, 0.20)], seed=601)
    grit = value_noise_2d(size, size, 160, 160, seed=617)
    stain = fbm_2d(size, size, [(6, 6, 0.6), (18, 18, 0.4)], seed=631)

    c_light = np.array([0.66, 0.62, 0.56], dtype=np.float32)
    c_mid = np.array([0.52, 0.49, 0.44], dtype=np.float32)
    c_grime = np.array([0.33, 0.31, 0.27], dtype=np.float32)

    img = lerp_color(c_mid, c_light, mottle)
    stain_mask = np.clip((stain - 0.58) * 2.2, 0.0, 0.55)
    img = lerp_color(img, c_grime, stain_mask)
    img *= (0.91 + 0.18 * grit[:, :, None])
    return save_png("sidewalk_vintage_paver.png", img)


def gen_pot_vintage_terracotta(size=512):
    """Weathered clay terracotta pot with mineral white efflorescence and soil smudges."""
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    mottle = fbm_2d(size, size, [(5, 5, 0.5), (14, 14, 0.3), (36, 36, 0.2)], seed=701)
    mineral = fbm_2d(size, size, [(6, 8, 0.55), (16, 20, 0.45)], seed=719)
    grit = value_noise_2d(size, size, 128, 128, seed=733)

    c_clay = np.array([0.68, 0.34, 0.20], dtype=np.float32)
    c_dark = np.array([0.46, 0.21, 0.12], dtype=np.float32)
    c_mineral = np.array([0.74, 0.68, 0.60], dtype=np.float32)

    img = lerp_color(c_dark, c_clay, 0.3 + 0.7 * mottle)
    # Mineral chalky white salt stains near upper/mid pot
    min_mask = np.clip((mineral - 0.58) * 2.4, 0.0, 0.55) * (0.3 + 0.7 * v)
    img = lerp_color(img, c_mineral, min_mask)
    # Dark soil dampness near bottom
    low_damp = np.clip((0.28 - v) / 0.28, 0.0, 1.0)
    img = lerp_color(img, c_dark, low_damp * 0.55)
    img *= (0.93 + 0.14 * grit[:, :, None])
    return save_png("pot_vintage_terracotta.png", img)


def main():
    print("=" * 64)
    print(f"Generating vintage textures into: {TEXTURE_DIR}")
    print("=" * 64)
    gen_pole_vintage_concrete()
    gen_pole_vintage_metal()
    gen_pole_vintage_hazard()
    gen_fence_vintage_wood()
    gen_fence_vintage_iron()
    gen_fence_vintage_stone()

    # Vehicles & additional street props
    gen_weathered_paint(
        "vehicle_sedan_vintage.png",
        base_rgb=(0.30, 0.46, 0.44),     # Retro sage-teal sedan
        faded_rgb=(0.42, 0.52, 0.48),
        rust_rgb=(0.45, 0.21, 0.11),
        grime_rgb=(0.24, 0.22, 0.19),
        seed=301,
    )
    gen_weathered_paint(
        "vehicle_blue_truck.png",
        base_rgb=(0.13, 0.36, 0.68),     # Classic Korean 1-ton blue truck
        faded_rgb=(0.24, 0.46, 0.72),
        rust_rgb=(0.46, 0.20, 0.10),
        grime_rgb=(0.22, 0.21, 0.19),
        seed=313,
    )
    gen_weathered_paint(
        "vehicle_tanker_red.png",
        base_rgb=(0.68, 0.16, 0.13),     # Vintage fuel truck red cab
        faded_rgb=(0.74, 0.28, 0.22),
        rust_rgb=(0.38, 0.14, 0.07),
        grime_rgb=(0.20, 0.18, 0.16),
        seed=331,
    )
    gen_weathered_paint(
        "vehicle_tanker_tank.png",
        base_rgb=(0.74, 0.72, 0.66),     # Aged cream-silver fuel tank with vintage red stripe
        faded_rgb=(0.62, 0.60, 0.55),
        rust_rgb=(0.46, 0.22, 0.11),
        grime_rgb=(0.26, 0.24, 0.21),
        seed=347,
        stripe_band=(0.43, 0.57, (0.76, 0.22, 0.12)),
    )
    gen_vehicle_tire_rubber()
    gen_weathered_paint(
        "prop_hydrant_red.png",
        base_rgb=(0.72, 0.14, 0.12),     # Vintage chipped red hydrant / vending body
        faded_rgb=(0.78, 0.28, 0.22),
        rust_rgb=(0.42, 0.17, 0.08),
        grime_rgb=(0.22, 0.20, 0.18),
        seed=367,
    )
    gen_weathered_paint(
        "prop_bus_sign_blue.png",
        base_rgb=(0.14, 0.34, 0.62),     # Vintage Korean bus stop enamel blue
        faded_rgb=(0.26, 0.44, 0.66),
        rust_rgb=(0.44, 0.20, 0.10),
        grime_rgb=(0.24, 0.23, 0.21),
        seed=383,
    )
    gen_weathered_paint(
        "prop_vending_cream.png",
        base_rgb=(0.82, 0.79, 0.72),     # Vintage off-white vending machine panel
        faded_rgb=(0.72, 0.69, 0.62),
        rust_rgb=(0.46, 0.22, 0.11),
        grime_rgb=(0.28, 0.26, 0.23),
        seed=397,
    )
    gen_weathered_paint(
        "trash_vintage_body.png",
        base_rgb=(0.34, 0.42, 0.44),     # Weathered municipal steel trash bin body
        faded_rgb=(0.44, 0.48, 0.48),
        rust_rgb=(0.46, 0.21, 0.10),
        grime_rgb=(0.20, 0.19, 0.17),
        seed=433,
    )
    gen_road_vintage_asphalt()
    gen_sidewalk_vintage_paver()
    gen_pot_vintage_terracotta()
    print("=" * 64)
    print("Done generating vintage textures!")
    print("=" * 64)


if __name__ == "__main__":
    main()
