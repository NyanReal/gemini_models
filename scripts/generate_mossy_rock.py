"""
Game-Ready Mossy Rock 3-Variation Set Generator & Standalone Showcase (Blender 4.5+ / 5.x)
Generates 3 distinct displaced -> decimated -> PBR-baked mossy rocks:
  1. mossy_rock_01_boulder.glb  - Wide forest boulder with lush mossy crown (~1,400 tris)
  2. mossy_rock_02_crag.glb     - Tall angular cliff crag with patchy ledge moss (~1,300 tris)
  3. mossy_rock_03_flat.glb     - Low wide weathered slab rock with broad mossy top (~1,100 tris)

Each rock gets its own 1024x1024 baked Albedo, Normal, and Roughness maps in textures/,
an individual self-contained GLB in exports/, and all 3 are showcased together in
scenes/mossy_rock_scene.blend + renders/mossy_rock_preview.png.

Usage:
  blender --background --python scripts/generate_mossy_rock.py
"""

import os
import math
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

BLEND_PATH = os.path.join(SCENE_DIR, "mossy_rock_scene.blend")
PREVIEW_PATH = os.path.join(RENDER_DIR, "mossy_rock_preview.png")


ROCK_SPECS = [
    {
        "name": "mossy_rock_01_boulder",
        "scale_xyz": (1.18, 0.94, 0.72),
        "taper": 0.18,
        "wave_phase": 0.4,
        "coord_loc": (0.37, -0.52, 0.21),
        "coord_rot": (0.40, 0.70, 0.25),
        "macro_scale": 1.20,
        "macro_strength": 0.34,
        "crag_scale": 0.52,
        "crag_strength": 0.15,
        "micro_strength": 0.04,
        "decimate_ratio": 0.070,
        "moss_thresh": (0.63, 0.78),
        "showcase_loc": (-1.75, 0.35, 0.0),
        "showcase_rot_z": 0.25,
    },
    {
        "name": "mossy_rock_02_crag",
        "scale_xyz": (0.88, 0.78, 1.15),
        "taper": 0.36,
        "wave_phase": 1.9,
        "coord_loc": (-1.42, 0.88, -0.65),
        "coord_rot": (0.95, 0.25, 1.15),
        "macro_scale": 0.95,
        "macro_strength": 0.36,
        "crag_scale": 0.46,
        "crag_strength": 0.16,
        "micro_strength": 0.045,
        "decimate_ratio": 0.065,
        "moss_thresh": (0.68, 0.83),
        "showcase_loc": (0.85, 0.95, 0.0),
        "showcase_rot_z": -0.55,
    },
    {
        "name": "mossy_rock_03_flat",
        "scale_xyz": (1.15, 0.96, 0.46),
        "taper": 0.12,
        "wave_phase": 3.4,
        "coord_loc": (2.15, 1.35, 0.92),
        "coord_rot": (0.20, 1.30, 0.65),
        "macro_scale": 1.35,
        "macro_strength": 0.26,
        "crag_scale": 0.58,
        "crag_strength": 0.12,
        "micro_strength": 0.035,
        "decimate_ratio": 0.055,
        "moss_thresh": (0.58, 0.73),
        "showcase_loc": (0.75, -1.35, 0.0),
        "showcase_rot_z": 1.10,
    },
]


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------------------------------------------------------------------------
# 1. Build High-Poly Rock via Layered Displacement Modifiers
# ---------------------------------------------------------------------------
def build_highpoly_displaced_rock(spec):
    name = spec["name"]
    sx, sy, sz = spec["scale_xyz"]
    taper_amt = spec["taper"]
    ph = spec["wave_phase"]

    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1.0)

    for v in bm.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        taper = 1.0 - taper_amt * max(z, 0.0)
        x = x * sx * taper + 0.14 * math.sin(y * 2.1 + ph)
        y = y * sy * taper + 0.11 * math.cos(x * 1.8 - ph * 0.7)
        z = z * sz + 0.08 * math.sin(x * 1.6 + ph) * math.cos(y * 1.5)
        v.co = Vector((x, y, z))

    mesh = bpy.data.meshes.new(f"{name}_HighPoly_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(f"{name}_HighPoly", mesh)
    bpy.context.collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    tex_empty = bpy.data.objects.new(f"{name}_Coords", None)
    tex_empty.location = spec["coord_loc"]
    tex_empty.rotation_euler = spec["coord_rot"]
    bpy.context.collection.objects.link(tex_empty)

    # Displace Layer 1: Broad angular geological planes
    tex_macro = bpy.data.textures.new(f"{name}_Macro", type="VORONOI")
    tex_macro.noise_scale = spec["macro_scale"]
    tex_macro.distance_metric = "DISTANCE"
    mod1 = obj.modifiers.new("Displace_Macro", type="DISPLACE")
    mod1.texture = tex_macro
    mod1.texture_coords = "OBJECT"
    mod1.texture_coords_object = tex_empty
    mod1.strength = spec["macro_strength"]
    mod1.mid_level = 0.50

    # Displace Layer 2: Medium crags & fractured ledges
    tex_crags = bpy.data.textures.new(f"{name}_Crags", type="CLOUDS")
    tex_crags.noise_type = "HARD_NOISE"
    tex_crags.noise_scale = spec["crag_scale"]
    tex_crags.noise_depth = 4
    mod2 = obj.modifiers.new("Displace_Crags", type="DISPLACE")
    mod2.texture = tex_crags
    mod2.texture_coords = "OBJECT"
    mod2.texture_coords_object = tex_empty
    mod2.strength = spec["crag_strength"]
    mod2.mid_level = 0.50

    # Displace Layer 3: Micro surface chiseling
    tex_micro = bpy.data.textures.new(f"{name}_Micro", type="STUCCI")
    tex_micro.noise_scale = 0.18
    mod3 = obj.modifiers.new("Displace_Micro", type="DISPLACE")
    mod3.texture = tex_micro
    mod3.texture_coords = "OBJECT"
    mod3.texture_coords_object = tex_empty
    mod3.strength = spec["micro_strength"]
    mod3.mid_level = 0.50

    # Gentle relaxation to eliminate self-intersecting fold pinches
    mod_sm = obj.modifiers.new("Relax_Pinches", type="SMOOTH")
    mod_sm.factor = 0.40
    mod_sm.iterations = 2

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)

    bpy.data.objects.remove(tex_empty, do_unlink=True)

    # Seat rock naturally on Z = 0.0
    verts = obj.data.vertices
    min_z = min(v.co.z for v in verts)
    max_z = max(v.co.z for v in verts)
    span_z = max(max_z - min_z, 1e-5)
    cut_z = min_z + span_z * 0.14
    for v in verts:
        if v.co.z < cut_z:
            v.co.z = cut_z - (cut_z - v.co.z) * 0.12

    new_min_z = min(v.co.z for v in verts)
    cx = 0.5 * (min(v.co.x for v in verts) + max(v.co.x for v in verts))
    cy = 0.5 * (min(v.co.y for v in verts) + max(v.co.y for v in verts))
    for v in verts:
        v.co.x -= cx
        v.co.y -= cy
        v.co.z -= new_min_z
    obj.data.update()

    hp_tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    print(f"[HIGH-POLY] {name}: {hp_tris} tris, dim={tuple(round(d, 2) for d in obj.dimensions)}")
    return obj


# ---------------------------------------------------------------------------
# 2. Procedural Game-Style Mossy Rock Material (High-Poly Bake Source)
# ---------------------------------------------------------------------------
def assign_procedural_mossy_rock_material(obj, spec):
    name = spec["name"]
    m_low, m_high = spec["moss_thresh"]

    mat = bpy.data.materials.new(f"{name}_BakeSource")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], sep_p.inputs["Vector"])

    # Offset object coordinates per variation so each rock has unique texture patterns
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Location"].default_value = spec["coord_loc"]
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.35

    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 3.2
    noise_macro.inputs["Detail"].default_value = 8.0
    noise_macro.inputs["Roughness"].default_value = 0.62
    nt.links.new(mapping.outputs["Vector"], noise_macro.inputs["Vector"])

    noise_fine = nt.nodes.new("ShaderNodeTexNoise")
    noise_fine.inputs["Scale"].default_value = 18.0
    noise_fine.inputs["Detail"].default_value = 10.0
    noise_fine.inputs["Roughness"].default_value = 0.68
    nt.links.new(mapping.outputs["Vector"], noise_fine.inputs["Vector"])

    warp_mix = nt.nodes.new("ShaderNodeMix")
    warp_mix.data_type = "VECTOR"
    warp_mix.inputs["Factor"].default_value = 0.28
    nt.links.new(mapping.outputs["Vector"], warp_mix.inputs[4])
    nt.links.new(noise_macro.outputs["Color"], warp_mix.inputs[5])

    voronoi_crack = nt.nodes.new("ShaderNodeTexVoronoi")
    voronoi_crack.feature = "DISTANCE_TO_EDGE"
    voronoi_crack.inputs["Scale"].default_value = 3.2
    nt.links.new(warp_mix.outputs[1], voronoi_crack.inputs["Vector"])

    # Base Rock Color
    rock_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rock_ramp.color_ramp.elements[0].position = 0.22
    rock_ramp.color_ramp.elements[0].color = (0.09, 0.095, 0.10, 1.0)
    e1 = rock_ramp.color_ramp.elements.new(0.50)
    e1.color = (0.22, 0.215, 0.20, 1.0)
    rock_ramp.color_ramp.elements[-1].position = 0.80
    rock_ramp.color_ramp.elements[-1].color = (0.36, 0.34, 0.31, 1.0)
    nt.links.new(noise_macro.outputs["Fac"], rock_ramp.inputs["Fac"])

    grain_ramp = nt.nodes.new("ShaderNodeValToRGB")
    grain_ramp.color_ramp.elements[0].position = 0.30
    grain_ramp.color_ramp.elements[0].color = (0.68, 0.67, 0.65, 1.0)
    grain_ramp.color_ramp.elements[1].position = 0.72
    grain_ramp.color_ramp.elements[1].color = (1.15, 1.13, 1.08, 1.0)
    nt.links.new(noise_fine.outputs["Fac"], grain_ramp.inputs["Fac"])

    mix_grain = nt.nodes.new("ShaderNodeMix")
    mix_grain.data_type = "RGBA"
    mix_grain.blend_type = "MULTIPLY"
    mix_grain.inputs["Factor"].default_value = 0.85
    nt.links.new(rock_ramp.outputs["Color"], mix_grain.inputs[6])
    nt.links.new(grain_ramp.outputs["Color"], mix_grain.inputs[7])

    crack_ramp = nt.nodes.new("ShaderNodeValToRGB")
    crack_ramp.color_ramp.elements[0].position = 0.0
    crack_ramp.color_ramp.elements[0].color = (0.28, 0.27, 0.25, 1.0)
    crack_ramp.color_ramp.elements[1].position = 0.14
    crack_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(voronoi_crack.outputs["Distance"], crack_ramp.inputs["Fac"])

    mix_crack = nt.nodes.new("ShaderNodeMix")
    mix_crack.data_type = "RGBA"
    mix_crack.blend_type = "MULTIPLY"
    mix_crack.inputs["Factor"].default_value = 0.78
    nt.links.new(mix_grain.outputs[2], mix_crack.inputs[6])
    nt.links.new(crack_ramp.outputs["Color"], mix_crack.inputs[7])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.70
    nt.links.new(mix_crack.outputs[2], mix_ao.inputs[6])
    nt.links.new(ao.outputs["Color"], mix_ao.inputs[7])

    # Damp soil near bottom
    base_ramp = nt.nodes.new("ShaderNodeValToRGB")
    base_ramp.color_ramp.elements[0].position = 0.0
    base_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    base_ramp.color_ramp.elements[1].position = 0.22
    base_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(sep_p.outputs["Z"], base_ramp.inputs["Fac"])

    mix_base_dirt = nt.nodes.new("ShaderNodeMix")
    mix_base_dirt.data_type = "RGBA"
    mix_base_dirt.blend_type = "MIX"
    mix_base_dirt.inputs[7].default_value = (0.14, 0.11, 0.08, 1.0)
    nt.links.new(base_ramp.outputs["Color"], mix_base_dirt.inputs["Factor"])
    nt.links.new(mix_ao.outputs[2], mix_base_dirt.inputs[6])

    # Top-Facing Organic Moss Mask
    noise_moss_edge = nt.nodes.new("ShaderNodeTexNoise")
    noise_moss_edge.inputs["Scale"].default_value = 4.2
    noise_moss_edge.inputs["Detail"].default_value = 9.0
    noise_moss_edge.inputs["Roughness"].default_value = 0.65
    nt.links.new(mapping.outputs["Vector"], noise_moss_edge.inputs["Vector"])

    math_nz = nt.nodes.new("ShaderNodeMath")
    math_nz.operation = "MULTIPLY"
    math_nz.inputs[1].default_value = 0.78
    nt.links.new(sep_n.outputs["Z"], math_nz.inputs[0])

    math_ne = nt.nodes.new("ShaderNodeMath")
    math_ne.operation = "MULTIPLY"
    math_ne.inputs[1].default_value = 0.55
    nt.links.new(noise_moss_edge.outputs["Fac"], math_ne.inputs[0])

    math_sum = nt.nodes.new("ShaderNodeMath")
    math_sum.operation = "ADD"
    nt.links.new(math_nz.outputs["Value"], math_sum.inputs[0])
    nt.links.new(math_ne.outputs["Value"], math_sum.inputs[1])

    moss_mask_ramp = nt.nodes.new("ShaderNodeValToRGB")
    moss_mask_ramp.color_ramp.elements[0].position = m_low
    moss_mask_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    moss_mask_ramp.color_ramp.elements[1].position = m_high
    moss_mask_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(math_sum.outputs["Value"], moss_mask_ramp.inputs["Fac"])

    moss_color_ramp = nt.nodes.new("ShaderNodeValToRGB")
    moss_color_ramp.color_ramp.elements[0].position = 0.22
    moss_color_ramp.color_ramp.elements[0].color = (0.05, 0.14, 0.03, 1.0)
    me = moss_color_ramp.color_ramp.elements.new(0.55)
    me.color = (0.12, 0.25, 0.06, 1.0)
    moss_color_ramp.color_ramp.elements[-1].position = 0.85
    moss_color_ramp.color_ramp.elements[-1].color = (0.22, 0.35, 0.09, 1.0)
    nt.links.new(noise_fine.outputs["Fac"], moss_color_ramp.inputs["Fac"])

    mix_final = nt.nodes.new("ShaderNodeMix")
    mix_final.data_type = "RGBA"
    mix_final.blend_type = "MIX"
    nt.links.new(moss_mask_ramp.outputs["Color"], mix_final.inputs["Factor"])
    nt.links.new(mix_base_dirt.outputs[2], mix_final.inputs[6])
    nt.links.new(moss_color_ramp.outputs["Color"], mix_final.inputs[7])
    nt.links.new(mix_final.outputs[2], bsdf.inputs["Base Color"])

    bump_mix = nt.nodes.new("ShaderNodeMath")
    bump_mix.operation = "MULTIPLY_ADD"
    bump_mix.inputs[1].default_value = 0.65
    nt.links.new(noise_fine.outputs["Fac"], bump_mix.inputs[0])
    nt.links.new(voronoi_crack.outputs["Distance"], bump_mix.inputs[2])

    bump_node = nt.nodes.new("ShaderNodeBump")
    bump_node.inputs["Strength"].default_value = 0.55
    bump_node.inputs["Distance"].default_value = 0.04
    nt.links.new(bump_mix.outputs["Value"], bump_node.inputs["Height"])
    nt.links.new(bump_node.outputs["Normal"], bsdf.inputs["Normal"])

    rough_mix = nt.nodes.new("ShaderNodeMapRange")
    rough_mix.inputs["From Min"].default_value = 0.0
    rough_mix.inputs["From Max"].default_value = 1.0
    rough_mix.inputs["To Min"].default_value = 0.74
    rough_mix.inputs["To Max"].default_value = 0.95
    nt.links.new(moss_mask_ramp.outputs["Color"], rough_mix.inputs["Value"])
    nt.links.new(rough_mix.outputs["Result"], bsdf.inputs["Roughness"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


# ---------------------------------------------------------------------------
# 3. Decimate to Game-Ready Low-Poly & Unwrap UVs
# ---------------------------------------------------------------------------
def create_decimated_lowpoly_rock(highpoly_obj, spec):
    name = spec["name"]
    lp_obj = highpoly_obj.copy()
    lp_obj.data = highpoly_obj.data.copy()
    lp_obj.name = name
    lp_obj.data.name = f"{name}_Mesh"
    bpy.context.collection.objects.link(lp_obj)

    bpy.ops.object.select_all(action="DESELECT")
    lp_obj.select_set(True)
    bpy.context.view_layer.objects.active = lp_obj

    dec = lp_obj.modifiers.new("Decimate_GameLP", type="DECIMATE")
    dec.decimate_type = "COLLAPSE"
    dec.ratio = spec["decimate_ratio"]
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
    print(f"[LOW-POLY] {name}: {lp_tris} tris (ratio={spec['decimate_ratio']})")
    return lp_obj


# ---------------------------------------------------------------------------
# 4. Bake Albedo, Normal, and Roughness Maps (High-Poly -> Low-Poly)
# ---------------------------------------------------------------------------
def bake_maps(highpoly_obj, lowpoly_obj, spec, tex_size=1024):
    name = spec["name"]
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False

    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = 0.38
    scene.render.bake.max_ray_distance = 0.0
    scene.render.bake.margin = 14

    bake_mat = bpy.data.materials.new(f"{name}_GameMat")
    bake_mat.use_nodes = True
    nt = bake_mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    lowpoly_obj.data.materials.clear()
    lowpoly_obj.data.materials.append(bake_mat)

    def run_bake(suffix, bake_type, colorspace):
        out_path = os.path.join(TEXTURE_DIR, f"{name}_{suffix}.png")
        img = bpy.data.images.new(name=f"{name}_{suffix}", width=tex_size, height=tex_size, alpha=False)
        img.colorspace_settings.name = colorspace

        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = img
        for n in nt.nodes:
            n.select = False
        tex_node.select = True
        nt.nodes.active = tex_node

        bpy.ops.object.select_all(action="DESELECT")
        highpoly_obj.select_set(True)
        lowpoly_obj.select_set(True)
        bpy.context.view_layer.objects.active = lowpoly_obj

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
        print(f"[BAKED] {name} {bake_type} -> {out_path}")
        return tex_node

    node_albedo = run_bake("albedo", "DIFFUSE", "sRGB")
    node_normal = run_bake("normal", "NORMAL", "Non-Color")
    node_rough = run_bake("roughness", "ROUGHNESS", "Non-Color")

    node_albedo.location = (-560, 320)
    node_rough.location = (-560, 20)
    node_normal.location = (-560, -280)

    normal_map = nt.nodes.new("ShaderNodeNormalMap")
    normal_map.inputs["Strength"].default_value = 1.0
    normal_map.location = (-260, -260)

    nt.links.new(node_albedo.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(node_rough.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(node_normal.outputs["Color"], normal_map.inputs["Color"])
    nt.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])


# ---------------------------------------------------------------------------
# 5. Export Individual GLB & Build 3-Variation Showcase Scene
# ---------------------------------------------------------------------------
def export_single_rock(spec):
    clear_scene()
    hp = build_highpoly_displaced_rock(spec)
    assign_procedural_mossy_rock_material(hp, spec)
    lp = create_decimated_lowpoly_rock(hp, spec)
    bake_maps(hp, lp, spec, tex_size=1024)

    bpy.data.objects.remove(hp, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    lp.select_set(True)
    bpy.context.view_layer.objects.active = lp
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    glb_path = os.path.join(EXPORT_DIR, f"{spec['name']}.glb")
    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
    )
    print(f"[EXPORTED GLB] {glb_path}")
    return glb_path


def build_showcase_scene():
    clear_scene()

    # Import all 3 exported GLBs into one clean standalone showcase scene
    for spec in ROCK_SPECS:
        glb_path = os.path.join(EXPORT_DIR, f"{spec['name']}.glb")
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=glb_path)
        new_objs = [o for o in (set(bpy.data.objects) - before) if o.type == "MESH"]
        for o in new_objs:
            o.name = spec["name"]
            o.location = Vector(spec["showcase_loc"])
            o.rotation_euler = (0.0, 0.0, spec["showcase_rot_z"])

    # Showcase turntable ground disc
    bm_g = bmesh.new()
    bmesh.ops.create_cone(
        bm_g,
        cap_ends=True,
        segments=64,
        radius1=6.5,
        radius2=6.5,
        depth=0.08,
        matrix=Matrix.Translation((0, 0, -0.04)),
    )
    g_mesh = bpy.data.meshes.new("Showcase_Ground_Mesh")
    bm_g.to_mesh(g_mesh)
    bm_g.free()
    g_obj = bpy.data.objects.new("Showcase_Ground", g_mesh)
    bpy.context.collection.objects.link(g_obj)

    g_mat = bpy.data.materials.new("Showcase_GroundMat")
    g_mat.use_nodes = True
    g_bsdf = g_mat.node_tree.nodes.get("Principled BSDF")
    g_bsdf.inputs["Base Color"].default_value = (0.24, 0.23, 0.21, 1.0)
    g_bsdf.inputs["Roughness"].default_value = 0.90
    g_obj.data.materials.append(g_mat)

    # Sky + Sun + Rim lighting
    world = bpy.data.worlds.new("Rock_Showcase_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputWorld")
    bg_n = nt.nodes.new("ShaderNodeBackground")
    sky_n = nt.nodes.new("ShaderNodeTexSky")
    sky_n.sky_type = "NISHITA"
    sky_n.sun_disc = False
    sky_n.sun_elevation = math.radians(32.0)
    sky_n.sun_rotation = math.radians(120.0)
    bg_n.inputs["Strength"].default_value = 0.16
    nt.links.new(sky_n.outputs["Color"], bg_n.inputs["Color"])
    nt.links.new(bg_n.outputs["Background"], out_n.inputs["Surface"])

    sun_data = bpy.data.lights.new("Showcase_Sun", type="SUN")
    sun_data.energy = 2.8
    sun_data.angle = math.radians(2.0)
    sun_data.color = (1.0, 0.96, 0.89)
    sun_obj = bpy.data.objects.new("Showcase_Sun", sun_data)
    sun_obj.location = (0, 0, 10)
    sun_obj.rotation_euler = (math.radians(48.0), math.radians(10.0), math.radians(-35.0))
    bpy.context.collection.objects.link(sun_obj)

    rim_data = bpy.data.lights.new("Showcase_RimLight", type="AREA")
    rim_data.energy = 120.0
    rim_data.size = 3.5
    rim_data.color = (0.78, 0.88, 1.0)
    rim_obj = bpy.data.objects.new("Showcase_RimLight", rim_data)
    rim_obj.location = Vector((-3.8, 4.2, 3.2))
    rim_dir = Vector((0.0, 0.0, 0.75)) - rim_obj.location
    rim_obj.rotation_euler = rim_dir.to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(rim_obj)

    # Hero camera framing all 3 variations side-by-side
    cam_data = bpy.data.cameras.new("RockSet_Hero_Camera")
    cam_data.lens = 38.0
    cam_obj = bpy.data.objects.new("RockSet_Hero_Camera", cam_data)
    cam_obj.location = Vector((0.0, -6.2, 3.1))
    cam_dir = Vector((-0.15, 0.15, 0.72)) - cam_obj.location
    cam_obj.rotation_euler = cam_dir.to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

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
    for spec in ROCK_SPECS:
        export_single_rock(spec)
    build_showcase_scene()


if __name__ == "__main__":
    main()
