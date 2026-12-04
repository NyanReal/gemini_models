"""
Game-Ready Korean Yangnyeom Chicken Drumstick Generator & Standalone Showcase (Blender 4.5+ / 5.x)
Pipeline:
  1. Synthesizes high-detail 1024x1024 Korean Yangnyeom glaze source maps (albedo, bump, roughness)
     featuring deep glossy gochujang red glaze, caramelized crevices, crispy golden crust ridges,
     toasted white sesame seeds, and crushed peanut/scallion flecks.
  2. Sculpts an organic chicken drumstick (plump meaty body + realistic exposed bone knuckle handle)
     and applies 3 stacked Displacement modifiers masked to the batter zone (High-Poly ~20k tris).
  3. Decimates to game-ready Low-Poly (~1,500 tris) via Collapse Decimate + Smart UV unwrap.
  4. Cycles High-Poly -> Low-Poly 1024x1024 PBR Baking:
       - textures/yangnyeom_chicken_albedo.png
       - textures/yangnyeom_chicken_normal.png
       - textures/yangnyeom_chicken_roughness.png
  5. Exports game-ready GLB: exports/yangnyeom_chicken.glb
  6. Saves standalone food-showcase scene: scenes/yangnyeom_chicken_scene.blend
  7. Renders standalone preview: renders/yangnyeom_chicken_preview.png

Usage:
  blender --background --python scripts/generate_yangnyeom_chicken.py
"""

import os
import math
import numpy as np
import bpy
import bmesh
from mathutils import Vector, Matrix


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
EXPORT_DIR = os.path.join(PROJECT_DIR, "exports")
TEXTURE_DIR = os.path.join(PROJECT_DIR, "textures")
SCENE_DIR = os.path.join(PROJECT_DIR, "scenes")
RENDER_DIR = os.path.join(PROJECT_DIR, "renders")

for d in (EXPORT_DIR, TEXTURE_DIR, SCENE_DIR, RENDER_DIR):
    os.makedirs(d, exist_ok=True)

GLB_PATH = os.path.join(EXPORT_DIR, "yangnyeom_chicken.glb")
BLEND_PATH = os.path.join(SCENE_DIR, "yangnyeom_chicken_scene.blend")
PREVIEW_PATH = os.path.join(RENDER_DIR, "yangnyeom_chicken_preview.png")

SRC_ALBEDO_PATH = os.path.join(TEXTURE_DIR, "yangnyeom_chicken_source_albedo.png")
SRC_ROUGH_PATH = os.path.join(TEXTURE_DIR, "yangnyeom_chicken_source_roughness.png")
SRC_BUMP_PATH = os.path.join(TEXTURE_DIR, "yangnyeom_chicken_source_bump.png")

ALBEDO_PATH = os.path.join(TEXTURE_DIR, "yangnyeom_chicken_albedo.png")
NORMAL_PATH = os.path.join(TEXTURE_DIR, "yangnyeom_chicken_normal.png")
ROUGH_PATH = os.path.join(TEXTURE_DIR, "yangnyeom_chicken_roughness.png")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------------------------------------------------------------------------
# 1. High-Detail 1024x1024 Yangnyeom Chicken Glaze Source Texture Synthesis
# ---------------------------------------------------------------------------
def value_noise_2d(h, w, grid_y, grid_x, seed=0):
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
    acc = np.zeros((h, w), dtype=np.float32)
    total_w = 0.0
    for idx, (gy, gx, weight) in enumerate(octaves):
        acc += value_noise_2d(h, w, gy, gx, seed=seed + idx * 83) * weight
        total_w += weight
    return acc / max(total_w, 1e-6)


def save_np_png(path, rgb_array, is_color=True):
    h, w = rgb_array.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    if rgb_array.ndim == 2:
        g = np.clip(rgb_array, 0.0, 1.0)
        rgba[:, :, 0] = g
        rgba[:, :, 1] = g
        rgba[:, :, 2] = g
    else:
        rgba[:, :, :3] = np.clip(rgb_array, 0.0, 1.0)

    img = bpy.data.images.new(name=os.path.basename(path), width=w, height=h, alpha=False)
    img.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    print(f"[SOURCE TEX] Saved {path} ({w}x{h})")


def lerp_c(c0, c1, m):
    m_c = np.clip(m, 0.0, 1.0)[:, :, None]
    return c0 * (1.0 - m_c) + c1 * m_c


def generate_yangnyeom_source_textures(size=1024):
    # Multi-scale crispy fried batter relief heightfield
    crust_macro = fbm_2d(size, size, [(8, 8, 0.45), (18, 18, 0.35), (40, 40, 0.20)], seed=101)
    crust_flakes = fbm_2d(size, size, [(24, 24, 0.45), (56, 56, 0.35), (128, 128, 0.20)], seed=211)
    # Sharp ridged flakes: 1 - |2*n - 1|
    ridges = 1.0 - np.abs(2.0 * crust_flakes - 1.0)
    ridges = np.power(ridges, 1.6)

    sauce_pool = fbm_2d(size, size, [(6, 6, 0.55), (16, 16, 0.45)], seed=307)
    height = np.clip(crust_macro * 0.52 + ridges * 0.48, 0.0, 1.0)

    # Rich Korean Yangnyeom glaze color ramp
    c_deep_crevice = np.array([0.20, 0.022, 0.010], dtype=np.float32)   # Caramelized dark gochujang crevice
    c_glaze_red = np.array([0.56, 0.065, 0.022], dtype=np.float32)      # Rich crimson Yangnyeom sauce
    c_glaze_bright = np.array([0.74, 0.14, 0.032], dtype=np.float32)    # Glossy chili-red highlight
    c_crispy_gold = np.array([0.76, 0.36, 0.09], dtype=np.float32)      # Golden fried batter peeking on sharp tips

    albedo = lerp_c(c_deep_crevice, c_glaze_red, np.clip((height - 0.15) * 1.8, 0.0, 1.0))
    albedo = lerp_c(albedo, c_glaze_bright, np.clip((height - 0.52) * 2.4, 0.0, 1.0))
    # Subtle golden-fried crispy crust peeking on highest sharp ridges where sauce is thinner
    gold_mask = np.clip((height - 0.78) * 4.5, 0.0, 0.65) * np.clip(1.15 - sauce_pool, 0.2, 1.0)
    albedo = lerp_c(albedo, c_crispy_gold, gold_mask)

    # Wet glossy sticky sauce roughness: 0.15 in pooled crevices, 0.28 on ridges
    roughness = 0.15 + 0.16 * np.clip(height, 0.0, 1.0) + 0.08 * gold_mask

    # Sprinkle toasted white/golden sesame seeds, crushed roasted peanuts, and tiny scallion flecks
    rng = np.random.default_rng(777)
    yy, xx = np.mgrid[0:size, 0:size]

    # 1. Toasted Sesame Seeds (~190 seeds)
    c_sesame = np.array([0.92, 0.84, 0.64], dtype=np.float32)
    c_sesame_edge = np.array([0.58, 0.38, 0.16], dtype=np.float32)
    for _ in range(190):
        cx = int(rng.integers(16, size - 16))
        cy = int(rng.integers(16, size - 16))
        ang = float(rng.uniform(0.0, math.pi))
        rx = float(rng.uniform(4.2, 6.2))
        ry = float(rng.uniform(2.1, 3.0))

        # Local bounding patch for fast stamping
        r_pad = int(math.ceil(rx + 3))
        y0, y1 = max(0, cy - r_pad), min(size, cy + r_pad + 1)
        x0, x1 = max(0, cx - r_pad), min(size, cx + r_pad + 1)
        dy = (yy[y0:y1, x0:x1] - cy).astype(np.float32)
        dx = (xx[y0:y1, x0:x1] - cx).astype(np.float32)
        ca, sa = math.cos(ang), math.sin(ang)
        lx = dx * ca + dy * sa
        ly = -dx * sa + dy * ca
        dist = (lx / rx) ** 2 + (ly / ry) ** 2

        seed_mask = np.clip((1.0 - dist) * 3.5, 0.0, 1.0)
        if np.any(seed_mask > 0.01):
            center_mask = np.clip((0.75 - dist) * 3.0, 0.0, 1.0)
            seed_col = lerp_c(c_sesame_edge, c_sesame, center_mask)
            albedo[y0:y1, x0:x1] = albedo[y0:y1, x0:x1] * (1.0 - seed_mask[:, :, None]) + seed_col * seed_mask[:, :, None]
            roughness[y0:y1, x0:x1] = roughness[y0:y1, x0:x1] * (1.0 - seed_mask) + 0.58 * seed_mask
            height[y0:y1, x0:x1] = np.maximum(height[y0:y1, x0:x1], height[y0:y1, x0:x1] * (1.0 - seed_mask) + 0.95 * seed_mask)

    # 2. Crushed Roasted Peanut Crumbs (~85 bits)
    c_peanut = np.array([0.82, 0.65, 0.40], dtype=np.float32)
    for _ in range(85):
        cx = int(rng.integers(16, size - 16))
        cy = int(rng.integers(16, size - 16))
        ang = float(rng.uniform(0.0, math.pi))
        rx = float(rng.uniform(4.5, 8.0))
        ry = float(rng.uniform(3.2, 5.5))
        r_pad = int(math.ceil(rx + 3))
        y0, y1 = max(0, cy - r_pad), min(size, cy + r_pad + 1)
        x0, x1 = max(0, cx - r_pad), min(size, cx + r_pad + 1)
        dy = (yy[y0:y1, x0:x1] - cy).astype(np.float32)
        dx = (xx[y0:y1, x0:x1] - cx).astype(np.float32)
        ca, sa = math.cos(ang), math.sin(ang)
        lx = dx * ca + dy * sa
        ly = -dx * sa + dy * ca
        dist = (lx / rx) ** 2 + (ly / ry) ** 2
        pmask = np.clip((1.0 - dist) * 2.8, 0.0, 1.0)
        if np.any(pmask > 0.01):
            shade = rng.uniform(0.85, 1.08)
            albedo[y0:y1, x0:x1] = albedo[y0:y1, x0:x1] * (1.0 - pmask[:, :, None]) + (c_peanut * shade) * pmask[:, :, None]
            roughness[y0:y1, x0:x1] = roughness[y0:y1, x0:x1] * (1.0 - pmask) + 0.68 * pmask
            height[y0:y1, x0:x1] = np.maximum(height[y0:y1, x0:x1], height[y0:y1, x0:x1] * (1.0 - pmask) + 0.92 * pmask)

    # 3. Subtle chopped green onion flecks (~24 tiny fresh green accents)
    c_scallion = np.array([0.16, 0.44, 0.12], dtype=np.float32)
    for _ in range(24):
        cx = int(rng.integers(16, size - 16))
        cy = int(rng.integers(16, size - 16))
        ang = float(rng.uniform(0.0, math.pi))
        rx = float(rng.uniform(5.0, 8.5))
        ry = float(rng.uniform(2.5, 4.0))
        r_pad = int(math.ceil(rx + 3))
        y0, y1 = max(0, cy - r_pad), min(size, cy + r_pad + 1)
        x0, x1 = max(0, cx - r_pad), min(size, cx + r_pad + 1)
        dy = (yy[y0:y1, x0:x1] - cy).astype(np.float32)
        dx = (xx[y0:y1, x0:x1] - cx).astype(np.float32)
        ca, sa = math.cos(ang), math.sin(ang)
        lx = dx * ca + dy * sa
        ly = -dx * sa + dy * ca
        dist = (lx / rx) ** 2 + (ly / ry) ** 2
        gmask = np.clip((1.0 - dist) * 3.0, 0.0, 1.0)
        if np.any(gmask > 0.01):
            albedo[y0:y1, x0:x1] = albedo[y0:y1, x0:x1] * (1.0 - gmask[:, :, None]) + c_scallion * gmask[:, :, None]
            roughness[y0:y1, x0:x1] = roughness[y0:y1, x0:x1] * (1.0 - gmask) + 0.35 * gmask

    save_np_png(SRC_ALBEDO_PATH, albedo, is_color=True)
    save_np_png(SRC_ROUGH_PATH, roughness, is_color=False)
    save_np_png(SRC_BUMP_PATH, height, is_color=False)


# ---------------------------------------------------------------------------
# 2. Build High-Poly Displaced Chicken Drumstick (닭다리)
# ---------------------------------------------------------------------------
def build_highpoly_drumstick():
    """
    Create a plump, natural chicken drumstick (~0.19m long along X):
      - Meaty round upper head on -X side (X: -0.095 to +0.045)
      - Tapering neck transitioning to exposed bone handle (+0.045 to +0.095)
      - Iconic twin-knuckle bone end at +X tip
    Applies 3 stacked Displacement modifiers masked to the meaty batter Vertex Group.
    """
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1.0)

    # Shape unit sphere into a realistic drumstick along X (-1..+1 -> -0.095..+0.095m)
    for v in bm.verts:
        nx, ny, nz = v.co.x, v.co.y, v.co.z
        # Map nx in [-1, 1] -> t in [0, 1] (0 = plump meaty end, 1 = bone knuckle tip)
        t = 0.5 * (nx + 1.0)
        x = (t - 0.5) * 0.195

        # Radial profile along drumstick length (realistic Korean fried chicken drumstick)
        if t < 0.78:
            # Elongated plump teardrop drumstick body peaking around t=0.26 and tapering smoothly
            u = t / 0.78
            r = 0.044 * math.pow(math.sin(u * math.pi * 0.86 + 0.14), 0.85) + 0.011 * (1.0 - u)
            r_y = r * (1.0 + 0.06 * math.sin(t * 6.5))
            r_z = r * (0.90 + 0.08 * max(nz, 0.0))
        elif t < 0.90:
            # Short roasted tendon/bone ankle just before knuckle
            u = (t - 0.78) / 0.12
            r_start = 0.044 * math.pow(math.sin(0.86 * math.pi + 0.14), 0.85)
            r_mid = 0.0135
            s = u * u * (3.0 - 2.0 * u)
            r = r_start * (1.0 - s) + r_mid * s
            r_y = r
            r_z = r * 0.92
        else:
            # Compact realistic rounded knuckle tip
            u = (t - 0.90) / 0.10
            knuckle = math.sin(u * math.pi)
            r_base = 0.0135 + 0.0045 * knuckle
            condyle = 1.0 + 0.22 * (ny * ny) * knuckle
            r_y = r_base * condyle
            r_z = r_base * 0.86

        # Normalize radial direction (ny, nz) on unit sphere cross-section
        rad_len = math.sqrt(ny * ny + nz * nz)
        if rad_len > 1e-6:
            cy = (ny / rad_len) * r_y * rad_len
            cz = (nz / rad_len) * r_z * rad_len
        else:
            cy, cz = 0.0, 0.0

        # Gentle natural curve along the drumstick
        cz += 0.006 * math.sin(t * math.pi)
        v.co = Vector((x, cy, cz))

    mesh = bpy.data.meshes.new("YangnyeomChicken_HighPoly_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("YangnyeomChicken_HighPoly", mesh)
    bpy.context.collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    # Vertex Group for crispy batter displacement (covers meaty leg up to x=0.068, smooth fade to knuckle)
    vg = obj.vertex_groups.new(name="Batter_Area")
    for v in obj.data.vertices:
        if v.co.x <= 0.056:
            w = 1.0
        elif v.co.x >= 0.076:
            w = 0.0
        else:
            w = (0.076 - v.co.x) / 0.020
            w = w * w * (3.0 - 2.0 * w)
        vg.add([v.index], w, "REPLACE")

    # 3D Texture Coordinate Empty for displacement
    tex_empty = bpy.data.objects.new("Chicken_Displace_Coords", None)
    tex_empty.location = (0.12, -0.08, 0.05)
    tex_empty.rotation_euler = (0.35, 0.60, 0.20)
    bpy.context.collection.objects.link(tex_empty)

    # Displace Layer 1: Plump bumpy fried-chicken crust lobes (Hard Clouds)
    tex1 = bpy.data.textures.new("Chicken_CrustMacro", type="CLOUDS")
    tex1.noise_type = "HARD_NOISE"
    tex1.noise_scale = 0.024
    tex1.noise_depth = 3
    mod1 = obj.modifiers.new("Displace_CrustMacro", type="DISPLACE")
    mod1.texture = tex1
    mod1.texture_coords = "OBJECT"
    mod1.texture_coords_object = tex_empty
    mod1.vertex_group = "Batter_Area"
    mod1.strength = 0.011
    mod1.mid_level = 0.50

    # Displace Layer 2: Crisp angular fried batter flakes (Voronoi)
    tex2 = bpy.data.textures.new("Chicken_CrispyFlakes", type="VORONOI")
    tex2.noise_scale = 0.014
    tex2.distance_metric = "DISTANCE"
    mod2 = obj.modifiers.new("Displace_CrispyFlakes", type="DISPLACE")
    mod2.texture = tex2
    mod2.texture_coords = "OBJECT"
    mod2.texture_coords_object = tex_empty
    mod2.vertex_group = "Batter_Area"
    mod2.strength = 0.0075
    mod2.mid_level = 0.50

    # Displace Layer 3: Micro crunchy breading crumbs (Stucci)
    tex3 = bpy.data.textures.new("Chicken_Crumbs", type="STUCCI")
    tex3.noise_scale = 0.0065
    mod3 = obj.modifiers.new("Displace_Crumbs", type="DISPLACE")
    mod3.texture = tex3
    mod3.texture_coords = "OBJECT"
    mod3.texture_coords_object = tex_empty
    mod3.vertex_group = "Batter_Area"
    mod3.strength = 0.0032
    mod3.mid_level = 0.50

    # Gentle relaxation so high->low bake has zero fold pinches
    mod_sm = obj.modifiers.new("Relax_Pinches", type="SMOOTH")
    mod_sm.factor = 0.40
    mod_sm.iterations = 2

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.data.objects.remove(tex_empty, do_unlink=True)

    # Rest cleanly on Z = 0.0 and center XY
    verts = obj.data.vertices
    min_z = min(v.co.z for v in verts)
    cx = 0.5 * (min(v.co.x for v in verts) + max(v.co.x for v in verts))
    cy = 0.5 * (min(v.co.y for v in verts) + max(v.co.y for v in verts))
    for v in verts:
        v.co.x -= cx
        v.co.y -= cy
        v.co.z -= min_z
    obj.data.update()

    hp_tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    print(f"[HIGH-POLY] Yangnyeom drumstick: {hp_tris} tris, dim={tuple(round(d, 3) for d in obj.dimensions)}")
    return obj


# ---------------------------------------------------------------------------
# 3. High-Poly Glaze + Exposed Bone Material (Driven by Generated Source Maps)
# ---------------------------------------------------------------------------
def assign_yangnyeom_bake_material(obj):
    mat = bpy.data.materials.new("YangnyeomChicken_BakeSource")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Object coordinates scaled for crisp triplanar BOX projection of our 1024x1024 glaze maps
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (7.5, 7.5, 7.5)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Object"], sep_p.inputs["Vector"])

    # Load generated source textures with BOX projection + soft blend (seamless around 3D drumstick!)
    def make_box_tex(path, colorspace):
        n = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(path, check_existing=True)
        img.colorspace_settings.name = colorspace
        n.image = img
        n.projection = "BOX"
        n.projection_blend = 0.25
        nt.links.new(mapping.outputs["Vector"], n.inputs["Vector"])
        return n

    tex_alb = make_box_tex(SRC_ALBEDO_PATH, "sRGB")
    tex_rgh = make_box_tex(SRC_ROUGH_PATH, "Non-Color")
    tex_bmp = make_box_tex(SRC_BUMP_PATH, "Non-Color")

    # Ambient Occlusion to deepen caramelized Yangnyeom sauce pooled inside crispy batter crevices
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.018

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.60
    nt.links.new(tex_alb.outputs["Color"], mix_ao.inputs[6])
    nt.links.new(ao.outputs["Color"], mix_ao.inputs[7])

    # Bone transition mask along X (bone handle starts around X > 0.036m)
    noise_edge = nt.nodes.new("ShaderNodeTexNoise")
    noise_edge.inputs["Scale"].default_value = 35.0
    noise_edge.inputs["Detail"].default_value = 5.0
    nt.links.new(tex_coord.outputs["Object"], noise_edge.inputs["Vector"])

    math_jitter = nt.nodes.new("ShaderNodeMath")
    math_jitter.operation = "MULTIPLY_ADD"
    math_jitter.inputs[1].default_value = 0.012
    nt.links.new(noise_edge.outputs["Fac"], math_jitter.inputs[0])
    nt.links.new(sep_p.outputs["X"], math_jitter.inputs[2])

    bone_mask = nt.nodes.new("ShaderNodeValToRGB")
    bone_mask.color_ramp.elements[0].position = 0.064
    bone_mask.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    bone_mask.color_ramp.elements[1].position = 0.078
    bone_mask.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(math_jitter.outputs["Value"], bone_mask.inputs["Fac"])

    # Fried/roasted golden-brown bone knuckle tip (authentic fried chicken bone color, not pure white)
    bone_ramp = nt.nodes.new("ShaderNodeValToRGB")
    bone_ramp.color_ramp.elements[0].position = 0.20
    bone_ramp.color_ramp.elements[0].color = (0.38, 0.19, 0.09, 1.0)
    bone_ramp.color_ramp.elements[1].position = 0.78
    bone_ramp.color_ramp.elements[1].color = (0.64, 0.48, 0.32, 1.0)
    nt.links.new(noise_edge.outputs["Fac"], bone_ramp.inputs["Fac"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MIX"
    nt.links.new(bone_mask.outputs["Color"], mix_col.inputs["Factor"])
    nt.links.new(mix_ao.outputs[2], mix_col.inputs[6])
    nt.links.new(bone_ramp.outputs["Color"], mix_col.inputs[7])
    nt.links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])

    # Roughness: sticky glossy sauce (~0.16-0.28) on meat, semi-matte (~0.62) on exposed bone
    mix_rgh = nt.nodes.new("ShaderNodeMix")
    mix_rgh.data_type = "FLOAT"
    mix_rgh.inputs[3].default_value = 0.62
    nt.links.new(bone_mask.outputs["Color"], mix_rgh.inputs["Factor"])
    nt.links.new(tex_rgh.outputs["Color"], mix_rgh.inputs[2])
    nt.links.new(mix_rgh.outputs[0], bsdf.inputs["Roughness"])

    # Micro-bump from crispy glaze & sesame seeds baked into Normal map
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.003
    nt.links.new(tex_bmp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


# ---------------------------------------------------------------------------
# 4. Decimate to Game-Ready Low-Poly & Bake PBR Maps
# ---------------------------------------------------------------------------
def create_lowpoly_and_bake(highpoly_obj, target_ratio=0.075, tex_size=1024):
    lp_obj = highpoly_obj.copy()
    lp_obj.data = highpoly_obj.data.copy()
    lp_obj.name = "yangnyeom_chicken"
    lp_obj.data.name = "yangnyeom_chicken_Mesh"
    bpy.context.collection.objects.link(lp_obj)

    bpy.ops.object.select_all(action="DESELECT")
    lp_obj.select_set(True)
    bpy.context.view_layer.objects.active = lp_obj

    dec = lp_obj.modifiers.new("Decimate_GameLP", type="DECIMATE")
    dec.decimate_type = "COLLAPSE"
    dec.ratio = target_ratio
    dec.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=dec.name)

    for p in lp_obj.data.polygons:
        p.use_smooth = True

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.025)
    bpy.ops.object.mode_set(mode="OBJECT")

    lp_tris = sum(len(p.vertices) - 2 for p in lp_obj.data.polygons)
    print(f"[LOW-POLY] Yangnyeom drumstick: {lp_tris} tris (ratio={target_ratio})")

    # Cycles High-to-Low PBR Bake
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False

    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = 0.022
    scene.render.bake.max_ray_distance = 0.0
    scene.render.bake.margin = 14

    bake_mat = bpy.data.materials.new("YangnyeomChicken_GameMat")
    bake_mat.use_nodes = True
    nt = bake_mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    lp_obj.data.materials.clear()
    lp_obj.data.materials.append(bake_mat)

    def run_bake(img_name, out_path, bake_type, colorspace):
        img = bpy.data.images.new(name=img_name, width=tex_size, height=tex_size, alpha=False)
        img.colorspace_settings.name = colorspace

        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = img
        for n in nt.nodes:
            n.select = False
        tex_node.select = True
        nt.nodes.active = tex_node

        bpy.ops.object.select_all(action="DESELECT")
        highpoly_obj.select_set(True)
        lp_obj.select_set(True)
        bpy.context.view_layer.objects.active = lp_obj

        if bake_type == "DIFFUSE":
            scene.render.bake.use_pass_direct = False
            scene.render.bake.use_pass_indirect = False
            scene.render.bake.use_pass_color = True
            bpy.ops.object.bake(type="DIFFUSE")
        elif bake_type == "NORMAL":
            scene.render.bake.normal_space = "TANGENT"
            bpy.ops.object.bake(type="NORMAL")
        elif bake_type == "ROUGHNESS":
            bpy.ops.object.bake(type="ROUGHNESS")

        img.filepath_raw = out_path
        img.file_format = "PNG"
        img.save()
        img.pack()
        print(f"[BAKED] {bake_type} -> {out_path} ({tex_size}x{tex_size})")
        return tex_node

    node_alb = run_bake("yangnyeom_chicken_albedo", ALBEDO_PATH, "DIFFUSE", "sRGB")
    node_nrm = run_bake("yangnyeom_chicken_normal", NORMAL_PATH, "NORMAL", "Non-Color")
    node_rgh = run_bake("yangnyeom_chicken_roughness", ROUGH_PATH, "ROUGHNESS", "Non-Color")

    node_alb.location = (-560, 320)
    node_rgh.location = (-560, 20)
    node_nrm.location = (-560, -280)

    normal_map = nt.nodes.new("ShaderNodeNormalMap")
    normal_map.inputs["Strength"].default_value = 1.0
    normal_map.location = (-260, -260)

    nt.links.new(node_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(node_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(node_nrm.outputs["Color"], normal_map.inputs["Color"])
    nt.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

    # Slight coat gloss for authentic wet sticky Yangnyeom sauce sheen
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.35
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.12

    return lp_obj


# ---------------------------------------------------------------------------
# 5. Export GLB & Build Appetizing Standalone Food-Studio Showcase Scene
# ---------------------------------------------------------------------------
def export_and_showcase(highpoly_obj, lowpoly_obj):
    bpy.data.objects.remove(highpoly_obj, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    lowpoly_obj.select_set(True)
    bpy.context.view_layer.objects.active = lowpoly_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
    )
    print(f"[EXPORTED GLB] {GLB_PATH}")

    # Lift drumstick slightly to sit cleanly on a matte ceramic showcase plate (plate top at Z = 0.012)
    lowpoly_obj.location = Vector((-0.005, 0.0, 0.011))
    lowpoly_obj.rotation_euler = (0.0, 0.0, math.radians(-18.0))

    # Matte charcoal-cream ceramic plate
    bm_p = bmesh.new()
    bmesh.ops.create_cone(bm_p, cap_ends=True, segments=48, radius1=0.145, radius2=0.165, depth=0.012, matrix=Matrix.Translation((0, 0, 0.006)))
    p_mesh = bpy.data.meshes.new("CeramicPlate_Mesh")
    bm_p.to_mesh(p_mesh)
    bm_p.free()
    p_obj = bpy.data.objects.new("CeramicPlate", p_mesh)
    bpy.context.collection.objects.link(p_obj)
    for poly in p_obj.data.polygons:
        poly.use_smooth = True

    p_mat = bpy.data.materials.new("CeramicPlate_Mat")
    p_mat.use_nodes = True
    p_bsdf = p_mat.node_tree.nodes.get("Principled BSDF")
    p_bsdf.inputs["Base Color"].default_value = (0.14, 0.14, 0.15, 1.0)
    p_bsdf.inputs["Roughness"].default_value = 0.42
    p_obj.data.materials.append(p_mat)

    # Warm wooden table surface under the plate
    bm_t = bmesh.new()
    bmesh.ops.create_cube(bm_t, size=1.0, matrix=Matrix.Translation((0, 0, -0.02)) @ Matrix.Diagonal((1.6, 1.6, 0.04, 1.0)))
    t_mesh = bpy.data.meshes.new("TableTop_Mesh")
    bm_t.to_mesh(t_mesh)
    bm_t.free()
    t_obj = bpy.data.objects.new("TableTop", t_mesh)
    bpy.context.collection.objects.link(t_obj)

    t_mat = bpy.data.materials.new("TableTop_Mat")
    t_mat.use_nodes = True
    t_bsdf = t_mat.node_tree.nodes.get("Principled BSDF")
    t_bsdf.inputs["Base Color"].default_value = (0.28, 0.19, 0.12, 1.0)
    t_bsdf.inputs["Roughness"].default_value = 0.68
    t_obj.data.materials.append(t_mat)

    # Warm appetizing food-studio lighting (soft warm ambient + key softbox + crisp specular rim light)
    world = bpy.data.worlds.new("Chicken_Studio_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.18, 0.16, 0.14, 1.0)
    bg.inputs["Strength"].default_value = 0.6

    # Key softbox light (warm studio)
    key_d = bpy.data.lights.new("Food_KeyLight", type="AREA")
    key_d.energy = 18.0
    key_d.size = 0.55
    key_d.color = (1.0, 0.94, 0.86)
    key_o = bpy.data.objects.new("Food_KeyLight", key_d)
    key_o.location = Vector((-0.38, -0.35, 0.48))
    key_o.rotation_euler = (Vector((0, 0, 0.04)) - key_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(key_o)

    # Back-top specular rim light (controlled so glossy red glaze gleams without blowing out)
    rim_d = bpy.data.lights.new("Food_RimLight", type="AREA")
    rim_d.energy = 12.5
    rim_d.size = 0.45
    rim_d.color = (1.0, 0.96, 0.90)
    rim_o = bpy.data.objects.new("Food_RimLight", rim_d)
    rim_o.location = Vector((0.18, 0.42, 0.36))
    rim_o.rotation_euler = (Vector((0, 0, 0.04)) - rim_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(rim_o)

    # Soft fill light on front-right
    fill_d = bpy.data.lights.new("Food_FillLight", type="AREA")
    fill_d.energy = 6.5
    fill_d.size = 0.65
    fill_d.color = (0.90, 0.94, 1.0)
    fill_o = bpy.data.objects.new("Food_FillLight", fill_d)
    fill_o.location = Vector((0.45, -0.30, 0.25))
    fill_o.rotation_euler = (Vector((0, 0, 0.04)) - fill_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(fill_o)

    # Close-up hero food-photography camera cleanly framing entire drumstick on plate
    cam_d = bpy.data.cameras.new("Chicken_Hero_Camera")
    cam_d.lens = 58.0
    cam_d.clip_start = 0.01
    cam_o = bpy.data.objects.new("Chicken_Hero_Camera", cam_d)
    cam_o.location = Vector((0.02, -0.40, 0.24))
    cam_o.rotation_euler = (Vector((0.0, 0.0, 0.048)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam_o)
    bpy.context.scene.camera = cam_o

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"[SAVED SCENE] {BLEND_PATH}")

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = PREVIEW_PATH
    scene.view_settings.view_transform = "AgX"
    bpy.ops.render.render(write_still=True)
    print(f"[RENDERED PREVIEW] {PREVIEW_PATH}")


def main():
    clear_scene()
    generate_yangnyeom_source_textures(size=1024)
    hp = build_highpoly_drumstick()
    assign_yangnyeom_bake_material(hp)
    lp = create_lowpoly_and_bake(hp, target_ratio=0.075, tex_size=1024)
    export_and_showcase(hp, lp)


if __name__ == "__main__":
    main()
