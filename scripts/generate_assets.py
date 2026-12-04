"""
Game-Ready Urban Street Asset Generator (Blender 4.5+ / 5.x)
Generates 10 modular stylized-realistic street assets and exports each as an individual GLB file.

Assets generated (in exports/):
  1. sidewalk_block.glb  - 2m x 2m interlocking paved sidewalk block (top at Z=0.16m)
  2. road_segment.glb    - 4m x 6m 2-lane asphalt road segment with lane markings (top at Z=0.0m)
  3. curbstone.glb       - 2m granite street curbstone (height Z=0.0 to 0.16m)
  4. flower_pot.glb      - Street planter pot with soil, leaves, and stylized flowers
  5. fence.glb           - 2m modular wood-and-iron street/park fence
  6. lawn_patch.glb      - 2m x 2m grass lawn base (top at Z=0.16m) with 3D grass tufts & wildflowers
  7. utility_pole.glb    - 7.2m concrete utility pole with crossarms, insulators, transformer & streetlamp
  8. street_tree.glb     - Urban street tree with protective grate, branching trunk & layered foliage
  9. mailbox.glb         - Iconic red Korean street postbox on pedestal
 10. trash_can.glb       - Municipal urban street trash bin with rain hood

Usage:
  blender --background --python scripts/generate_assets.py
"""

import os
import math
import random
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler


# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
EXPORT_DIR = os.path.join(PROJECT_DIR, "exports")
TEXTURE_DIR = os.path.join(PROJECT_DIR, "textures")
os.makedirs(EXPORT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Scene & Material Utilities
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(name, color, roughness=0.7, metallic=0.0, emission=None, emission_strength=0.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (emission[0], emission[1], emission[2], 1.0)
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_textured_material(name, texture_filename, roughness=0.75, metallic=0.0, tint=None):
    """Create a glTF-ready Principled BSDF material driven by an image texture in textures/."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    tex_path = os.path.join(TEXTURE_DIR, texture_filename)
    if not os.path.isfile(tex_path):
        raise FileNotFoundError(f"Missing texture: {tex_path}. Run scripts/generate_vintage_textures.py first.")

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tex_node = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(tex_path, check_existing=True)
    try:
        img.pack()
    except Exception:
        pass
    tex_node.image = img
    tex_node.location = (-520, 300)

    if tint is not None:
        mix_node = nt.nodes.new("ShaderNodeMix")
        mix_node.data_type = "RGBA"
        mix_node.blend_type = "MULTIPLY"
        mix_node.inputs["Factor"].default_value = 1.0
        mix_node.inputs[7].default_value = (tint[0], tint[1], tint[2], 1.0)
        mix_node.location = (-240, 300)
        nt.links.new(tex_node.outputs["Color"], mix_node.inputs[6])
        nt.links.new(mix_node.outputs[2], bsdf.inputs["Base Color"])
    else:
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def apply_box_uv(obj, scale_u=1.0, scale_v=1.0, z_range=None):
    """Triplanar box UV projection in world space so textures align cleanly without distortion."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop_idx in poly.loop_indices:
            co = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
            if az >= ax and az >= ay:
                u, v = co.x * scale_u, co.y * scale_v
            elif ay >= ax:
                u = co.x * scale_u
                v = ((co.z - z_range[0]) / max(z_range[1] - z_range[0], 1e-5)) if z_range else (co.z * scale_v)
            else:
                u = co.y * scale_u
                v = ((co.z - z_range[0]) / max(z_range[1] - z_range[0], 1e-5)) if z_range else (co.z * scale_v)
            uv_layer[loop_idx].uv = (u, v)


def apply_cylindrical_uv(obj, z_min=0.0, z_max=7.2, u_tiles=2.0):
    """Cylindrical UV mapping around Z axis so concrete rain streaks & bottom moss map naturally."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    z_span = max(z_max - z_min, 1e-5)
    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            co = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
            ang = math.atan2(co.y, co.x)
            u = ((ang / (2.0 * math.pi)) + 0.5) * u_tiles
            v = (co.z - z_min) / z_span
            uv_layer[loop_idx].uv = (u, v)


def create_mesh_object(name, bm, material=None, smooth=False):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if material is not None:
        obj.data.materials.append(material)
    if smooth:
        for poly in obj.data.polygons:
            poly.use_smooth = True
    return obj


def add_box(bm, size, center=(0, 0, 0), rot=(0, 0, 0), bevel_width=0.0, bevel_segments=1):
    mat = (
        Matrix.Translation(Vector(center))
        @ Euler(rot, "XYZ").to_matrix().to_4x4()
        @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    )
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    if bevel_width > 0.0:
        verts = ret["verts"]
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(
            bm,
            geom=edges,
            offset=bevel_width,
            segments=bevel_segments,
            affect="EDGES",
            clamp_overlap=True,
        )
    return ret


def add_cylinder(bm, radius1, radius2, depth, segments=16, center=(0, 0, 0), rot=(0, 0, 0), cap_ends=True):
    mat = Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
    return bmesh.ops.create_cone(
        bm,
        cap_ends=cap_ends,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
        matrix=mat,
    )


def add_icosphere(bm, radius, subdivisions=2, center=(0, 0, 0), scale=(1, 1, 1), jitter=0.0, seed=0):
    mat = (
        Matrix.Translation(Vector(center))
        @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
    )
    ret = bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius, matrix=mat)
    if jitter > 0.0:
        rng = random.Random(seed)
        c = Vector(center)
        for v in ret["verts"]:
            d = v.co - c
            v.co = c + d * (1.0 + rng.uniform(-jitter, jitter))
    return ret


def finalize_and_export(parts, asset_name, preserve_uvs=False):
    """Join all part objects into one game-ready mesh at origin (0,0,0), UV unwrap, and export GLB."""
    bpy.ops.object.select_all(action="DESELECT")
    valid_parts = [p for p in parts if p is not None]
    for p in valid_parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = valid_parts[0]

    if len(valid_parts) > 1:
        bpy.ops.object.join()

    obj = bpy.context.view_layer.objects.active
    obj.name = asset_name
    obj.data.name = f"{asset_name}_Mesh"

    # Apply transforms so origin stays at world (0,0,0) with unit scale & zero rotation
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Recalculate normals & simple box UV projection for lightmaps / engine compatibility
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    if not preserve_uvs:
        try:
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        except Exception:
            pass
    bpy.ops.object.mode_set(mode="OBJECT")

    # Export GLB
    out_path = os.path.join(EXPORT_DIR, f"{asset_name}.glb")
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
    )
    tri_count = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    print(f"[EXPORTED] {asset_name}.glb  |  tris={tri_count}  |  mats={len(obj.data.materials)}  |  {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# 1. Sidewalk Block (보도 블럭) - 2m x 2m, top surface at Z = 0.16m
# ---------------------------------------------------------------------------
def build_sidewalk_block():
    clear_scene()
    parts = []

    mat_grout = make_material("Sidewalk_Grout", (0.24, 0.23, 0.21), roughness=0.94)
    mat_base = make_textured_material("Sidewalk_ConcreteBase", "fence_vintage_stone.png", roughness=0.90)
    mat_tile_a = make_textured_material("Sidewalk_Tile_A", "sidewalk_vintage_paver.png", roughness=0.86)
    mat_tile_b = make_textured_material("Sidewalk_Tile_B", "sidewalk_vintage_paver.png", roughness=0.88, tint=(0.90, 0.89, 0.87))
    mat_tile_c = make_textured_material("Sidewalk_Tile_C", "sidewalk_vintage_paver.png", roughness=0.84, tint=(1.04, 1.01, 0.96))
    mat_border = make_textured_material("Sidewalk_BorderTile", "sidewalk_vintage_paver.png", roughness=0.86, tint=(0.88, 0.72, 0.64))

    # Solid concrete sub-base (Z: 0.0 to 0.135)
    bm = bmesh.new()
    add_box(bm, (2.0, 2.0, 0.135), center=(0, 0, 0.0675))
    parts.append(create_mesh_object("SW_Base", bm, mat_base))

    # Grout bed layer (Z: 0.135 to 0.152)
    bm = bmesh.new()
    add_box(bm, (1.996, 1.996, 0.017), center=(0, 0, 0.1435))
    parts.append(create_mesh_object("SW_Grout", bm, mat_grout))

    # Interlocking running-bond paver bricks (top at Z = 0.160)
    # 8 rows along Y (each 0.25m), 4 bricks per row along X (each 0.50m)
    rng = random.Random(101)
    tile_bms = [bmesh.new(), bmesh.new(), bmesh.new(), bmesh.new()]
    tile_mats = [mat_tile_a, mat_tile_b, mat_tile_c, mat_border]

    rows = 8
    cols = 4
    row_h = 2.0 / rows
    col_w = 2.0 / cols
    gap = 0.010

    for r in range(rows):
        y_center = -1.0 + (r + 0.5) * row_h
        is_border = (r == 0 or r == rows - 1)
        stagger = (r % 2 == 1) and not is_border

        if stagger:
            # Half brick on left, 3 full bricks, half brick on right
            spans = [(-1.0, -0.75), (-0.75, -0.25), (-0.25, 0.25), (0.25, 0.75), (0.75, 1.0)]
        else:
            spans = [(-1.0 + c * col_w, -1.0 + (c + 1) * col_w) for c in range(cols)]

        for x0, x1 in spans:
            w = (x1 - x0) - gap
            d = row_h - gap
            xc = 0.5 * (x0 + x1)
            h_jitter = rng.uniform(-0.0015, 0.0015)
            mat_idx = 3 if is_border else rng.randint(0, 2)
            add_box(
                tile_bms[mat_idx],
                (w, d, 0.022 + h_jitter),
                center=(xc, y_center, 0.149 + h_jitter * 0.5),
                bevel_width=0.004,
                bevel_segments=1,
            )

    for idx, bm_t in enumerate(tile_bms):
        if len(bm_t.verts) > 0:
            tobj = create_mesh_object(f"SW_Tiles_{idx}", bm_t, tile_mats[idx])
            apply_box_uv(tobj, scale_u=0.5, scale_v=0.5)
            parts.append(tobj)
        else:
            bm_t.free()

    for p in parts[:2]:
        apply_box_uv(p, scale_u=0.5, scale_v=0.5)

    return finalize_and_export(parts, "sidewalk_block", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 2. Road Segment (차도) - 4m (X) x 6m (Y), top surface at Z = 0.0m
# ---------------------------------------------------------------------------
def build_road_segment():
    clear_scene()
    parts = []

    mat_asphalt = make_textured_material("Road_VintageAsphalt", "road_vintage_asphalt.png", roughness=0.92)
    mat_asphalt_edge = make_textured_material("Road_VintageGutter", "fence_vintage_stone.png", roughness=0.90, tint=(0.62, 0.62, 0.60))
    mat_yellow = make_textured_material("Road_Line_Yellow", "pole_vintage_hazard.png", roughness=0.68)
    mat_white = make_textured_material("Road_Line_White", "prop_vending_cream.png", roughness=0.68)

    # Main asphalt deck (Z: -0.12 to 0.0)
    bm = bmesh.new()
    add_box(bm, (4.0, 5.4, 0.12), center=(0, 0, -0.06))
    deck_obj = create_mesh_object("Road_AsphaltDeck", bm, mat_asphalt)
    apply_box_uv(deck_obj, scale_u=0.25, scale_v=1.0 / 5.4)
    parts.append(deck_obj)

    # Concrete gutter strips along both road edges (Y: +/- 2.7 to +/- 3.0)
    bm = bmesh.new()
    add_box(bm, (4.0, 0.30, 0.12), center=(0, 2.85, -0.06))
    add_box(bm, (4.0, 0.30, 0.12), center=(0, -2.85, -0.06))
    g_obj = create_mesh_object("Road_Gutters", bm, mat_asphalt_edge)
    apply_box_uv(g_obj, scale_u=0.5, scale_v=0.5)
    parts.append(g_obj)

    # Double yellow center line (Z = 0.003)
    bm = bmesh.new()
    add_box(bm, (4.0, 0.09, 0.006), center=(0, 0.09, 0.003))
    add_box(bm, (4.0, 0.09, 0.006), center=(0, -0.09, 0.003))
    y_obj = create_mesh_object("Road_CenterYellow", bm, mat_yellow)
    apply_box_uv(y_obj, scale_u=0.5, scale_v=1.0)
    parts.append(y_obj)

    # White solid edge lines
    bm = bmesh.new()
    add_box(bm, (4.0, 0.10, 0.006), center=(0, 2.55, 0.003))
    add_box(bm, (4.0, 0.10, 0.006), center=(0, -2.55, 0.003))
    w_obj = create_mesh_object("Road_EdgeWhite", bm, mat_white)
    apply_box_uv(w_obj, scale_u=0.5, scale_v=1.0)
    parts.append(w_obj)

    return finalize_and_export(parts, "road_segment", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 3. Curbstone (경석 / 경계석) - 2m (X) x 0.20m (Y) x 0.16m (Z)
# ---------------------------------------------------------------------------
def build_curbstone():
    clear_scene()
    parts = []

    mat_granite_a = make_textured_material("Curb_Granite_Light", "fence_vintage_stone.png", roughness=0.84, tint=(1.08, 1.08, 1.05))
    mat_granite_b = make_textured_material("Curb_Granite_Mid", "fence_vintage_stone.png", roughness=0.86, tint=(0.94, 0.94, 0.92))
    mat_mortar = make_material("Curb_Mortar", (0.26, 0.26, 0.24), roughness=0.94)

    # 2 granite blocks per 2m segment (each 0.99m long) with a beveled road-facing chamfer
    for idx, xc in enumerate([-0.50, 0.50]):
        bm = bmesh.new()
        # Custom profile extruded along X so road-facing (-Y) top edge has a classic street curb slope
        # Profile in YZ plane:
        # (-0.10, 0.0), (0.10, 0.0), (0.10, 0.16), (-0.06, 0.16), (-0.10, 0.11)
        x0 = xc - 0.495
        x1 = xc + 0.495
        profile = [
            (-0.10, 0.00),
            (0.10, 0.00),
            (0.10, 0.16),
            (-0.065, 0.16),
            (-0.10, 0.115),
        ]
        v_left = [bm.verts.new((x0, y, z)) for (y, z) in profile]
        v_right = [bm.verts.new((x1, y, z)) for (y, z) in profile]
        bm.faces.new(list(reversed(v_left)))
        bm.faces.new(v_right)
        n = len(profile)
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new([v_left[i], v_left[ni], v_right[ni], v_right[i]])
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.006, segments=1, affect="EDGES", clamp_overlap=True)
        parts.append(create_mesh_object(f"Curb_Block_{idx}", bm, mat_granite_a if idx == 0 else mat_granite_b))

    # Thin mortar joint in center
    bm = bmesh.new()
    add_box(bm, (0.014, 0.19, 0.152), center=(0.0, 0.0, 0.076))
    parts.append(create_mesh_object("Curb_Mortar", bm, mat_mortar))

    for p in parts:
        apply_box_uv(p, scale_u=0.8, scale_v=1.0, z_range=(0.0, 0.16))

    return finalize_and_export(parts, "curbstone", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 4. Flower Pot (꽃 화분) - Stylized street planter with blooming flowers
# ---------------------------------------------------------------------------
def build_flower_pot():
    clear_scene()
    parts = []

    mat_pot = make_textured_material("Pot_Terracotta", "pot_vintage_terracotta.png", roughness=0.78)
    mat_pot_rim = make_textured_material("Pot_Terracotta_Rim", "pot_vintage_terracotta.png", roughness=0.74, tint=(1.06, 1.04, 1.02))
    mat_soil = make_material("Pot_Soil", (0.16, 0.11, 0.07), roughness=0.96)
    mat_stem = make_material("Flower_Stem", (0.17, 0.42, 0.15), roughness=0.68)
    mat_leaf = make_material("Flower_Leaf", (0.20, 0.50, 0.17), roughness=0.62)
    mat_petal_a = make_material("Flower_Petal_Coral", (0.92, 0.28, 0.30), roughness=0.52)
    mat_petal_b = make_material("Flower_Petal_Yellow", (0.96, 0.76, 0.14), roughness=0.52)
    mat_petal_c = make_material("Flower_Petal_Pink", (0.94, 0.46, 0.62), roughness=0.52)
    mat_center = make_material("Flower_Center", (0.95, 0.62, 0.08), roughness=0.65)

    # Tapered octagonal terracotta pot body (Z: 0.0 to 0.36)
    bm = bmesh.new()
    add_cylinder(bm, radius1=0.19, radius2=0.26, depth=0.35, segments=12, center=(0, 0, 0.175))
    # Foot ring
    add_cylinder(bm, radius1=0.205, radius2=0.20, depth=0.035, segments=12, center=(0, 0, 0.0175))
    parts.append(create_mesh_object("Pot_Body", bm, mat_pot, smooth=False))

    # Decorative flared rim (Z: 0.34 to 0.41)
    bm = bmesh.new()
    add_cylinder(bm, radius1=0.275, radius2=0.295, depth=0.07, segments=12, center=(0, 0, 0.375))
    parts.append(create_mesh_object("Pot_Rim", bm, mat_pot_rim, smooth=False))

    # Soil mound inside pot
    bm = bmesh.new()
    add_icosphere(bm, radius=0.245, subdivisions=2, center=(0, 0, 0.355), scale=(1.0, 1.0, 0.28), jitter=0.06, seed=7)
    parts.append(create_mesh_object("Pot_Soil", bm, mat_soil, smooth=False))

    # Flowers: 5 stems with leaves and multi-petal blossoms
    flower_specs = [
        ((0.00, 0.00), 0.30, (0.04, -0.03), mat_petal_a),
        ((-0.11, 0.07), 0.25, (-0.22, 0.15), mat_petal_b),
        ((0.11, 0.08), 0.24, (0.20, 0.18), mat_petal_c),
        ((-0.09, -0.10), 0.22, (-0.18, -0.22), mat_petal_c),
        ((0.10, -0.09), 0.26, (0.22, -0.16), mat_petal_b),
    ]

    bm_stems = bmesh.new()
    bm_leaves = bmesh.new()
    bm_centers = bmesh.new()
    petal_bms = {mat_petal_a: bmesh.new(), mat_petal_b: bmesh.new(), mat_petal_c: bmesh.new()}

    for i, ((bx, by), height, (tilt_x, tilt_y), pmat) in enumerate(flower_specs):
        base_z = 0.37
        top_x = bx + math.sin(tilt_x) * height
        top_y = by + math.sin(tilt_y) * height
        top_z = base_z + height * math.cos(max(abs(tilt_x), abs(tilt_y)))

        mid = ((bx + top_x) * 0.5, (by + top_y) * 0.5, (base_z + top_z) * 0.5)
        add_cylinder(
            bm_stems,
            radius1=0.011,
            radius2=0.008,
            depth=height,
            segments=6,
            center=mid,
            rot=(-tilt_y, tilt_x, 0.0),
        )

        # Leaves along stem
        for li in range(2):
            ang = i * 1.4 + li * math.pi + 0.5
            lz = base_z + height * (0.35 + li * 0.22)
            lx = bx + math.cos(ang) * 0.055
            ly = by + math.sin(ang) * 0.055
            add_icosphere(
                bm_leaves,
                radius=0.055,
                subdivisions=1,
                center=(lx, ly, lz),
                scale=(1.35, 0.55, 0.25),
            )

        # Blossom head: 6 petals around a golden center
        add_icosphere(bm_centers, radius=0.032, subdivisions=1, center=(top_x, top_y, top_z), scale=(1.0, 1.0, 0.65))
        pbm = petal_bms[pmat]
        for p in range(6):
            pang = p * (2.0 * math.pi / 6.0) + i * 0.3
            px = top_x + math.cos(pang) * 0.052
            py = top_y + math.sin(pang) * 0.052
            pz = top_z + 0.005
            mat_p = (
                Matrix.Translation((px, py, pz))
                @ Euler((0.18 * math.sin(pang), -0.18 * math.cos(pang), pang), "XYZ").to_matrix().to_4x4()
                @ Matrix.Diagonal((0.048, 0.032, 0.014, 1.0))
            )
            bmesh.ops.create_icosphere(pbm, subdivisions=1, radius=1.0, matrix=mat_p)

    # Extra bush foliage leaves near soil base
    for k in range(8):
        ang = k * (2.0 * math.pi / 8.0)
        add_icosphere(
            bm_leaves,
            radius=0.065,
            subdivisions=1,
            center=(math.cos(ang) * 0.14, math.sin(ang) * 0.14, 0.42),
            scale=(1.2, 0.7, 0.35),
        )

    parts.append(create_mesh_object("Flower_Stems", bm_stems, mat_stem, smooth=True))
    parts.append(create_mesh_object("Flower_Leaves", bm_leaves, mat_leaf, smooth=False))
    parts.append(create_mesh_object("Flower_Centers", bm_centers, mat_center, smooth=True))
    for idx, (pmat, pbm) in enumerate(petal_bms.items()):
        if len(pbm.verts) > 0:
            parts.append(create_mesh_object(f"Flower_Petals_{idx}", pbm, pmat, smooth=True))
        else:
            pbm.free()

    return finalize_and_export(parts, "flower_pot")


# ---------------------------------------------------------------------------
# 5. Fence (울타리) - 2m modular vintage wood-and-iron park/sidewalk fence
# ---------------------------------------------------------------------------
def build_fence():
    clear_scene()
    parts = []

    mat_metal = make_textured_material("Fence_VintageIron", "fence_vintage_iron.png", roughness=0.58, metallic=0.68)
    mat_wood = make_textured_material("Fence_VintageWood_A", "fence_vintage_wood.png", roughness=0.84)
    mat_wood_alt = make_textured_material(
        "Fence_VintageWood_B", "fence_vintage_wood.png", roughness=0.86, tint=(0.86, 0.82, 0.78)
    )
    mat_plinth = make_textured_material("Fence_VintageStone", "fence_vintage_stone.png", roughness=0.90)

    # Stone base curb under fence (Z: 0.0 to 0.08)
    bm = bmesh.new()
    add_box(bm, (2.0, 0.14, 0.08), center=(0, 0, 0.04), bevel_width=0.006)
    plinth_obj = create_mesh_object("Fence_Plinth", bm, mat_plinth)
    apply_box_uv(plinth_obj, scale_u=0.75, scale_v=1.0, z_range=(0.0, 0.08))
    parts.append(plinth_obj)

    # Left & Right square metal posts at X = -0.96 and +0.96 (modularly meets neighbor at +/-1.0)
    bm = bmesh.new()
    for px in (-0.96, 0.96):
        add_box(bm, (0.08, 0.08, 0.96), center=(px, 0, 0.48), bevel_width=0.005)
        add_box(bm, (0.105, 0.105, 0.03), center=(px, 0, 0.975), bevel_width=0.005)
        add_box(bm, (0.12, 0.12, 0.025), center=(px, 0, 0.092))
    # Top & bottom metal horizontal frame rails
    add_box(bm, (1.88, 0.045, 0.04), center=(0, 0, 0.88), bevel_width=0.003)
    add_box(bm, (1.88, 0.045, 0.04), center=(0, 0, 0.22), bevel_width=0.003)
    metal_obj = create_mesh_object("Fence_MetalFrame", bm, mat_metal)
    apply_box_uv(metal_obj, scale_u=1.2, scale_v=1.2)
    parts.append(metal_obj)

    # Horizontal weathered cedar wood slats (4 clean slats, each mapped individually so grain & edge wear fit!)
    slat_zs = [0.34, 0.49, 0.64, 0.79]
    for i, sz in enumerate(slat_zs):
        bm_s = bmesh.new()
        add_box(bm_s, (1.86, 0.028, 0.11), center=(0, 0, sz), bevel_width=0.004)
        slat_obj = create_mesh_object(f"Fence_Wood_{i}", bm_s, mat_wood if i % 2 == 0 else mat_wood_alt)
        apply_box_uv(slat_obj, scale_u=0.54, scale_v=1.0, z_range=(sz - 0.055, sz + 0.055))
        parts.append(slat_obj)

    return finalize_and_export(parts, "fence", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 6. Lawn Patch (잔디밭) - 2m x 2m grass ground (top Z=0.16m) + 3D grass tufts
# ---------------------------------------------------------------------------
def build_lawn_patch():
    clear_scene()
    parts = []

    mat_earth = make_material("Lawn_EarthEdge", (0.26, 0.19, 0.12), roughness=0.94)
    mat_grass_base = make_material("Lawn_GrassBase", (0.22, 0.46, 0.16), roughness=0.88)
    mat_blade_a = make_material("Lawn_Blade_Fresh", (0.28, 0.58, 0.18), roughness=0.72)
    mat_blade_b = make_material("Lawn_Blade_Deep", (0.18, 0.42, 0.13), roughness=0.76)
    mat_clover = make_material("Lawn_Wildflower", (0.95, 0.92, 0.65), roughness=0.60)

    # Soil base (Z: 0.0 to 0.13)
    bm = bmesh.new()
    add_box(bm, (2.0, 2.0, 0.13), center=(0, 0, 0.065))
    parts.append(create_mesh_object("Lawn_Earth", bm, mat_earth))

    # Grass turf cap (Z: 0.13 to 0.16)
    bm = bmesh.new()
    add_box(bm, (2.0, 2.0, 0.032), center=(0, 0, 0.144))
    parts.append(create_mesh_object("Lawn_Turf", bm, mat_grass_base))

    # Stylized 3D grass tufts scattered naturally across the 2m x 2m patch
    rng = random.Random(2026)
    bm_a = bmesh.new()
    bm_b = bmesh.new()
    bm_fl = bmesh.new()

    num_tufts = 42
    for t in range(num_tufts):
        tx = rng.uniform(-0.90, 0.90)
        ty = rng.uniform(-0.90, 0.90)
        target_bm = bm_a if t % 2 == 0 else bm_b
        blades = rng.randint(3, 5)
        for b in range(blades):
            ang = (b / blades) * 2.0 * math.pi + rng.uniform(-0.3, 0.3)
            h = rng.uniform(0.08, 0.16)
            w = rng.uniform(0.016, 0.024)
            lean = rng.uniform(0.02, 0.05)

            # Simple 4-vert tapered triangular blade
            dx = math.cos(ang)
            dy = math.sin(ang)
            px = -dy * w * 0.5
            py = dx * w * 0.5
            z0 = 0.155
            v0 = target_bm.verts.new((tx - px, ty - py, z0))
            v1 = target_bm.verts.new((tx + px, ty + py, z0))
            v2 = target_bm.verts.new((tx + dx * lean, ty + dy * lean, z0 + h))
            target_bm.faces.new([v0, v1, v2])

        # Occasional tiny wildflower bud
        if t % 7 == 0:
            add_icosphere(bm_fl, radius=0.016, subdivisions=1, center=(tx, ty, 0.16 + rng.uniform(0.06, 0.11)))

    parts.append(create_mesh_object("Lawn_Blades_A", bm_a, mat_blade_a))
    parts.append(create_mesh_object("Lawn_Blades_B", bm_b, mat_blade_b))
    parts.append(create_mesh_object("Lawn_Wildflowers", bm_fl, mat_clover))

    return finalize_and_export(parts, "lawn_patch")


# ---------------------------------------------------------------------------
# 7. Utility Pole (전봇대) - 7.2m vintage Korean concrete utility pole + transformer + lamp
# ---------------------------------------------------------------------------
def build_utility_pole():
    clear_scene()
    parts = []

    mat_concrete = make_textured_material("Pole_VintageConcrete", "pole_vintage_concrete.png", roughness=0.90)
    mat_steel = make_textured_material("Pole_VintageSteel", "pole_vintage_metal.png", roughness=0.55, metallic=0.70)
    mat_dark_metal = make_textured_material("Pole_VintageDarkMetal", "fence_vintage_iron.png", roughness=0.52, metallic=0.72)
    mat_insulator = make_material("Pole_InsulatorCeramic", (0.42, 0.18, 0.12), roughness=0.28, metallic=0.05)
    mat_transformer = make_textured_material(
        "Pole_VintageTransformer", "pole_vintage_metal.png", roughness=0.60, metallic=0.50, tint=(0.94, 0.96, 0.95)
    )
    mat_hazard_y = make_textured_material("Pole_VintageHazardY", "pole_vintage_hazard.png", roughness=0.68)
    mat_hazard_b = make_textured_material("Pole_VintageHazardB", "fence_vintage_iron.png", roughness=0.72, metallic=0.10)
    mat_lamp_glow = make_material(
        "Pole_LampGlow",
        (1.0, 0.92, 0.72),
        roughness=0.2,
        emission=(1.0, 0.88, 0.58),
        emission_strength=4.5,
    )

    # Main tapered concrete pole (Z: 0.0 to 7.2m) with cylindrical UV for vertical rain streaks & base moss
    bm = bmesh.new()
    add_cylinder(bm, radius1=0.20, radius2=0.115, depth=7.2, segments=16, center=(0, 0, 3.6))
    shaft_obj = create_mesh_object("Pole_ConcreteShaft", bm, mat_concrete, smooth=True)
    apply_cylindrical_uv(shaft_obj, z_min=0.0, z_max=7.2, u_tiles=2.0)
    parts.append(shaft_obj)

    # Yellow-black weathered safety bands near base (Z: 0.75 to 1.45)
    bm_y = bmesh.new()
    bm_b = bmesh.new()
    for i in range(6):
        bz = 0.80 + i * 0.11
        r = 0.20 - (bz / 7.2) * (0.20 - 0.115) + 0.004
        add_cylinder(bm_y if i % 2 == 0 else bm_b, radius1=r, radius2=r - 0.001, depth=0.108, segments=16, center=(0, 0, bz))
    hy_obj = create_mesh_object("Pole_HazardY", bm_y, mat_hazard_y, smooth=True)
    apply_cylindrical_uv(hy_obj, z_min=0.70, z_max=1.50, u_tiles=2.0)
    hb_obj = create_mesh_object("Pole_HazardB", bm_b, mat_hazard_b, smooth=True)
    apply_cylindrical_uv(hb_obj, z_min=0.70, z_max=1.50, u_tiles=2.0)
    parts.append(hy_obj)
    parts.append(hb_obj)

    # Steel crossarms (완철) at Z=6.3m and Z=6.85m (aligned along Y, perpendicular to street X)
    bm_steel = bmesh.new()
    bm_ins = bmesh.new()

    for arm_z, arm_len in [(6.30, 1.50), (6.85, 1.75)]:
        add_box(bm_steel, (0.075, arm_len, 0.075), center=(0.0, 0.0, arm_z))
        add_cylinder(bm_steel, radius1=0.145, radius2=0.145, depth=0.12, segments=12, center=(0, 0, arm_z))
        for side in (-1, 1):
            add_box(
                bm_steel,
                (0.03, 0.62, 0.03),
                center=(0.0, side * 0.27, arm_z - 0.20),
                rot=(side * 0.62, 0, 0),
            )
        for iy in (-arm_len * 0.42, 0.0, arm_len * 0.42):
            add_cylinder(bm_steel, radius1=0.015, radius2=0.015, depth=0.10, segments=8, center=(0.0, iy, arm_z + 0.08))
            add_cylinder(bm_ins, radius1=0.045, radius2=0.038, depth=0.05, segments=10, center=(0.0, iy, arm_z + 0.14))
            add_cylinder(bm_ins, radius1=0.038, radius2=0.025, depth=0.045, segments=10, center=(0.0, iy, arm_z + 0.185))

    # Climbing step bolts alternating along +X / -X
    for step_i in range(10):
        sz = 2.0 + step_i * 0.36
        side = 1 if step_i % 2 == 0 else -1
        add_cylinder(
            bm_steel,
            radius1=0.012,
            radius2=0.012,
            depth=0.22,
            segments=6,
            center=(side * 0.19, 0.0, sz),
            rot=(0, math.pi * 0.5, 0),
        )

    # Streetlamp curved arm extending toward -Y (toward the road) at Z = 5.45m
    add_cylinder(bm_steel, radius1=0.155, radius2=0.155, depth=0.14, segments=12, center=(0, 0, 5.40))
    add_cylinder(
        bm_steel,
        radius1=0.032,
        radius2=0.026,
        depth=1.25,
        segments=10,
        center=(0.0, -0.62, 5.65),
        rot=(1.22, 0, 0),
    )
    steel_obj = create_mesh_object("Pole_SteelHardware", bm_steel, mat_steel, smooth=True)
    apply_box_uv(steel_obj, scale_u=1.0, scale_v=1.0)
    ins_obj = create_mesh_object("Pole_Insulators", bm_ins, mat_insulator, smooth=True)
    apply_box_uv(ins_obj, scale_u=2.0, scale_v=2.0)
    parts.append(steel_obj)
    parts.append(ins_obj)

    # Streetlamp luminaire housing & emissive LED lens
    bm_lamp = bmesh.new()
    add_box(bm_lamp, (0.24, 0.44, 0.09), center=(0.0, -1.24, 5.86), bevel_width=0.02, bevel_segments=2)
    lamp_obj = create_mesh_object("Pole_LampHousing", bm_lamp, mat_dark_metal, smooth=True)
    apply_box_uv(lamp_obj, scale_u=1.5, scale_v=1.5)
    parts.append(lamp_obj)

    bm_glow = bmesh.new()
    add_box(bm_glow, (0.18, 0.34, 0.025), center=(0.0, -1.24, 5.81))
    glow_obj = create_mesh_object("Pole_LampLens", bm_glow, mat_lamp_glow)
    apply_box_uv(glow_obj, scale_u=2.0, scale_v=2.0)
    parts.append(glow_obj)

    # Pole-mounted cylindrical transformer (변압기) on +X side at Z = 4.95m
    bm_tx = bmesh.new()
    add_cylinder(bm_tx, radius1=0.24, radius2=0.24, depth=0.76, segments=16, center=(0.40, 0.0, 4.95))
    add_cylinder(bm_tx, radius1=0.255, radius2=0.255, depth=0.04, segments=16, center=(0.40, 0.0, 5.34))
    for f in range(6):
        ang = f * (2.0 * math.pi / 6.0)
        add_box(
            bm_tx,
            (0.08, 0.025, 0.56),
            center=(0.40 + math.cos(ang) * 0.25, math.sin(ang) * 0.25, 4.95),
            rot=(0, 0, ang),
        )
    add_box(bm_tx, (0.28, 0.10, 0.05), center=(0.18, 0.0, 5.20))
    add_box(bm_tx, (0.28, 0.10, 0.05), center=(0.18, 0.0, 4.70))
    tx_obj = create_mesh_object("Pole_Transformer", bm_tx, mat_transformer, smooth=True)
    apply_box_uv(tx_obj, scale_u=1.2, scale_v=1.2)
    parts.append(tx_obj)

    # Transformer top ceramic bushings
    bm_tb = bmesh.new()
    for by in (-0.09, 0.09):
        add_cylinder(bm_tb, radius1=0.032, radius2=0.022, depth=0.16, segments=8, center=(0.40, by, 5.44))
    tb_obj = create_mesh_object("Pole_TxBushings", bm_tb, mat_insulator, smooth=True)
    apply_box_uv(tb_obj, scale_u=2.0, scale_v=2.0)
    parts.append(tb_obj)

    return finalize_and_export(parts, "utility_pole", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 8. Street Tree (가로수) - Tree grate + branching trunk + stylized layered canopy
# ---------------------------------------------------------------------------
def build_street_tree():
    clear_scene()
    parts = []

    mat_grate = make_material("Tree_CastIronGrate", (0.22, 0.23, 0.24), roughness=0.58, metallic=0.65)
    mat_soil = make_material("Tree_SoilPit", (0.18, 0.13, 0.08), roughness=0.95)
    mat_bark = make_material("Tree_Bark", (0.31, 0.21, 0.13), roughness=0.90)
    mat_leaf_a = make_material("Tree_Foliage_Light", (0.24, 0.56, 0.20), roughness=0.74)
    mat_leaf_b = make_material("Tree_Foliage_Mid", (0.17, 0.45, 0.16), roughness=0.78)
    mat_leaf_c = make_material("Tree_Foliage_Deep", (0.12, 0.36, 0.13), roughness=0.80)

    # Decorative square tree grate (1.10m x 1.10m, height 0.03m)
    bm_grate = bmesh.new()
    # Outer frame bars
    add_box(bm_grate, (1.10, 0.08, 0.032), center=(0, 0.51, 0.016), bevel_width=0.004)
    add_box(bm_grate, (1.10, 0.08, 0.032), center=(0, -0.51, 0.016), bevel_width=0.004)
    add_box(bm_grate, (0.08, 0.94, 0.032), center=(0.51, 0, 0.016), bevel_width=0.004)
    add_box(bm_grate, (0.08, 0.94, 0.032), center=(-0.51, 0, 0.016), bevel_width=0.004)
    # Inner decorative ribs
    for offset in (-0.34, 0.34):
        add_box(bm_grate, (0.96, 0.035, 0.024), center=(0, offset, 0.014))
        add_box(bm_grate, (0.035, 0.96, 0.024), center=(offset, 0, 0.014))
    parts.append(create_mesh_object("Tree_Grate", bm_grate, mat_grate))

    # Soil pit underneath grate
    bm_soil = bmesh.new()
    add_box(bm_soil, (0.98, 0.98, 0.018), center=(0, 0, 0.009))
    parts.append(create_mesh_object("Tree_Soil", bm_soil, mat_soil))

    # Organic tapering trunk & 4 main limbs growing cleanly from the trunk crown
    bm_bark = bmesh.new()
    # Continuous tapered trunk (Z: 0.0 to 2.55)
    add_cylinder(bm_bark, radius1=0.22, radius2=0.145, depth=1.40, segments=12, center=(0, 0, 0.70))
    add_cylinder(bm_bark, radius1=0.15, radius2=0.11, depth=1.20, segments=12, center=(0.02, -0.01, 1.95))

    # 4 primary branches anchored directly inside the trunk top at (0.02, -0.01, 2.30)
    trunk_fork = Vector((0.02, -0.01, 2.28))
    branch_tips = [
        (Vector((0.68, 0.36, 3.30)), 0.090, 0.042),
        (Vector((-0.64, 0.44, 3.25)), 0.088, 0.040),
        (Vector((-0.52, -0.60, 3.32)), 0.085, 0.038),
        (Vector((0.56, -0.52, 3.20)), 0.085, 0.038),
    ]
    for tip, r1, r2 in branch_tips:
        vec = tip - trunk_fork
        length = vec.length
        mid = (trunk_fork + tip) * 0.5
        rot_eul = vec.normalized().to_track_quat("Z", "Y").to_euler("XYZ")
        add_cylinder(bm_bark, radius1=r1, radius2=r2, depth=length, segments=8, center=mid, rot=rot_eul)
    parts.append(create_mesh_object("Tree_Trunk", bm_bark, mat_bark, smooth=True))

    # Layered stylized low-poly foliage canopy clusters (3 green tones for rich depth)
    clusters = [
        # (center, radius, scale, material_index, seed)
        ((0.00, 0.00, 3.85), 1.05, (1.15, 1.10, 0.92), 0, 11),
        ((0.75, 0.35, 3.35), 0.82, (1.10, 1.00, 0.85), 1, 12),
        ((-0.72, 0.42, 3.30), 0.85, (1.05, 1.08, 0.88), 2, 13),
        ((-0.55, -0.68, 3.40), 0.80, (1.08, 1.02, 0.85), 1, 14),
        ((0.62, -0.62, 3.25), 0.78, (1.05, 1.05, 0.82), 2, 15),
        ((0.15, 0.65, 3.65), 0.74, (1.05, 0.95, 0.90), 0, 16),
        ((-0.20, -0.15, 4.35), 0.72, (1.12, 1.05, 0.82), 0, 17),
        ((0.35, -0.15, 4.10), 0.65, (1.00, 1.00, 0.85), 1, 18),
        ((-0.82, -0.10, 3.10), 0.62, (1.00, 0.95, 0.80), 2, 19),
    ]
    leaf_bms = [bmesh.new(), bmesh.new(), bmesh.new()]
    leaf_mats = [mat_leaf_a, mat_leaf_b, mat_leaf_c]
    for pos, rad, scl, midx, seed in clusters:
        add_icosphere(leaf_bms[midx], radius=rad, subdivisions=2, center=pos, scale=scl, jitter=0.14, seed=seed)

    for idx, lbm in enumerate(leaf_bms):
        parts.append(create_mesh_object(f"Tree_Canopy_{idx}", lbm, leaf_mats[idx], smooth=False))

    return finalize_and_export(parts, "street_tree")


# ---------------------------------------------------------------------------
# 9. Mailbox (우체통) - Iconic Korean red postbox on steel stand
# ---------------------------------------------------------------------------
def build_mailbox():
    clear_scene()
    parts = []

    mat_red = make_material("Mailbox_Red", (0.78, 0.10, 0.09), roughness=0.34, metallic=0.18)
    mat_red_dark = make_material("Mailbox_RedDark", (0.52, 0.06, 0.06), roughness=0.45, metallic=0.20)
    mat_stand = make_material("Mailbox_DarkSteel", (0.18, 0.19, 0.21), roughness=0.48, metallic=0.75)
    mat_plaque = make_material("Mailbox_PlaqueWhite", (0.92, 0.92, 0.90), roughness=0.40)
    mat_slot = make_material("Mailbox_SlotInterior", (0.04, 0.04, 0.04), roughness=0.90)

    # Base anchor plate & pedestal leg (Z: 0.0 to 0.52)
    bm_stand = bmesh.new()
    add_box(bm_stand, (0.34, 0.30, 0.03), center=(0, 0, 0.015), bevel_width=0.005)
    add_cylinder(bm_stand, radius1=0.055, radius2=0.055, depth=0.50, segments=14, center=(0, 0, 0.27))
    add_box(bm_stand, (0.38, 0.32, 0.035), center=(0, 0, 0.52), bevel_width=0.005)
    parts.append(create_mesh_object("Mailbox_Stand", bm_stand, mat_stand, smooth=True))

    # Main red pillar box body (Z: 0.535 to 1.18) + rounded arch roof
    bm_red = bmesh.new()
    add_box(bm_red, (0.42, 0.34, 0.64), center=(0, 0, 0.855), bevel_width=0.015, bevel_segments=2)
    # Rounded arch top (cylinder along Y)
    add_cylinder(
        bm_red,
        radius1=0.21,
        radius2=0.21,
        depth=0.34,
        segments=18,
        center=(0, 0, 1.17),
        rot=(math.pi * 0.5, 0, 0),
    )
    # Front mail-slot rain hood (faces -Y)
    add_box(bm_red, (0.30, 0.075, 0.07), center=(0, -0.195, 1.08), rot=(0.28, 0, 0), bevel_width=0.008)
    parts.append(create_mesh_object("Mailbox_Body", bm_red, mat_red, smooth=True))

    # Recessed dark mail slot opening
    bm_slot = bmesh.new()
    add_box(bm_slot, (0.25, 0.03, 0.045), center=(0, -0.168, 1.055))
    parts.append(create_mesh_object("Mailbox_Slot", bm_slot, mat_slot))

    # Decorative front trim / door seam
    bm_trim = bmesh.new()
    add_box(bm_trim, (0.36, 0.012, 0.34), center=(0, -0.172, 0.74), bevel_width=0.003)
    parts.append(create_mesh_object("Mailbox_DoorTrim", bm_trim, mat_red_dark))

    # White collection schedule plaque & emblem bar on front (-Y)
    bm_plaque = bmesh.new()
    add_box(bm_plaque, (0.20, 0.012, 0.14), center=(0, -0.178, 0.80))
    add_box(bm_plaque, (0.28, 0.012, 0.025), center=(0, -0.174, 1.15))
    parts.append(create_mesh_object("Mailbox_Plaque", bm_plaque, mat_plaque))

    return finalize_and_export(parts, "mailbox")


# ---------------------------------------------------------------------------
# 10. Trash Can (쓰레기통) - Urban municipal street bin with rain hood
# ---------------------------------------------------------------------------
def build_trash_can():
    clear_scene()
    parts = []

    mat_frame = make_textured_material("Trash_DarkFrame", "fence_vintage_iron.png", roughness=0.56, metallic=0.68)
    mat_body = make_textured_material("Trash_SteelBody", "trash_vintage_body.png", roughness=0.55, metallic=0.52)
    mat_accent = make_textured_material("Trash_AccentGreen", "trash_vintage_body.png", roughness=0.55, metallic=0.15, tint=(0.45, 1.15, 0.85))
    mat_interior = make_material("Trash_Interior", (0.05, 0.05, 0.06), roughness=0.92)

    # Base plinth & corner support frame (Z: 0.0 to 0.90)
    bm_frame = bmesh.new()
    add_box(bm_frame, (0.46, 0.42, 0.045), center=(0, 0, 0.0225), bevel_width=0.006)
    # 4 corner pillars
    for sx in (-0.20, 0.20):
        for sy in (-0.18, 0.18):
            add_box(bm_frame, (0.04, 0.04, 0.84), center=(sx, sy, 0.46), bevel_width=0.004)
    # Rain hood roof (slightly domed/slanted top, Z: 0.84 to 0.94)
    add_box(bm_frame, (0.48, 0.44, 0.06), center=(0, 0, 0.90), bevel_width=0.018, bevel_segments=2)
    add_box(bm_frame, (0.42, 0.38, 0.04), center=(0, 0, 0.94), bevel_width=0.012, bevel_segments=2)
    # Mid rim below throw-in opening
    add_box(bm_frame, (0.45, 0.41, 0.04), center=(0, 0, 0.67), bevel_width=0.005)
    parts.append(create_mesh_object("Trash_Frame", bm_frame, mat_frame))

    # Main metallic bin body (Z: 0.06 to 0.66)
    bm_body = bmesh.new()
    add_box(bm_body, (0.40, 0.36, 0.60), center=(0, 0, 0.36), bevel_width=0.008)
    # Decorative vertical ribs on front & back
    for rx in (-0.12, -0.04, 0.04, 0.12):
        add_box(bm_body, (0.022, 0.375, 0.46), center=(rx, 0, 0.36))
    parts.append(create_mesh_object("Trash_Body", bm_body, mat_body))

    # Green municipal accent band & badge on front (-Y)
    bm_acc = bmesh.new()
    add_box(bm_acc, (0.415, 0.372, 0.075), center=(0, 0, 0.60))
    add_box(bm_acc, (0.16, 0.015, 0.10), center=(0, -0.186, 0.42))
    parts.append(create_mesh_object("Trash_Accent", bm_acc, mat_accent))

    # Dark inner cavity visible through the upper throw-in opening (Z: 0.67 to 0.86)
    bm_int = bmesh.new()
    add_box(bm_int, (0.34, 0.30, 0.19), center=(0, 0, 0.765))
    parts.append(create_mesh_object("Trash_Interior", bm_int, mat_interior))

    for p in parts:
        apply_box_uv(p, scale_u=1.5, scale_v=1.0, z_range=(0.0, 0.96))

    return finalize_and_export(parts, "trash_can", preserve_uvs=True)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main():
    builders = [
        ("sidewalk_block", build_sidewalk_block),
        ("road_segment", build_road_segment),
        ("curbstone", build_curbstone),
        ("flower_pot", build_flower_pot),
        ("fence", build_fence),
        ("lawn_patch", build_lawn_patch),
        ("utility_pole", build_utility_pole),
        ("street_tree", build_street_tree),
        ("mailbox", build_mailbox),
        ("trash_can", build_trash_can),
    ]

    print("=" * 64)
    print(f"Generating {len(builders)} game-ready GLB assets into: {EXPORT_DIR}")
    print("=" * 64)

    exported = []
    for name, fn in builders:
        path = fn()
        exported.append(path)

    print("=" * 64)
    print(f"Done! Successfully exported {len(exported)} GLB files.")
    print("=" * 64)


if __name__ == "__main__":
    main()
