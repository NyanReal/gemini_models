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
    print("=" * 64)
    print("Done generating vintage textures!")
    print("=" * 64)


if __name__ == "__main__":
    main()
