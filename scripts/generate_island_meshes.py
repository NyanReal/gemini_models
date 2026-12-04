import math
import os
import bmesh
import bpy
from mathutils import Vector, noise

# Ensure deterministic noise
noise.seed_set(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(REPO_ROOT, "ue", "IslandBeach", "SourceArt")
os.makedirs(OUT_DIR, exist_ok=True)


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)


def smoothstep(edge0, edge1, x):
    if edge1 == edge0:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def shoreline_radius(theta):
    return 22.0 + 3.0 * math.sin(3.0 * theta + 0.5) + 1.5 * math.sin(5.0 * theta + 1.3)


def terrain_height(x, y):
    r = math.hypot(x, y)
    theta = math.atan2(y, x)
    R = shoreline_radius(theta)
    d = r / R

    # Base height profile using smoothstep segments
    if d < 0.55:
        base_h = 1.2 + 4.5 * ((1.0 - d / 0.55) ** 1.5)
    elif d < 0.75:
        t = smoothstep(0.55, 0.75, d)
        base_h = lerp(1.2, 0.6, t)
    elif d < 1.0:
        t = smoothstep(0.75, 1.0, d)
        base_h = lerp(0.6, 0.0, t)
    elif d < 1.25:
        t = smoothstep(1.0, 1.25, d)
        base_h = lerp(0.0, -1.5, t)
    elif d < 1.8:
        t = smoothstep(1.25, 1.8, d)
        base_h = lerp(-1.5, -6.0, t)
    elif d < 3.0:
        t = smoothstep(1.8, 3.0, d)
        base_h = lerp(-6.0, -14.0, t)
    else:
        # Transition smoothly from -14 at d=3.0 toward -20 at outer edges
        t = smoothstep(3.0, 4.2, d)
        base_h = lerp(-14.0, -20.0, t)

    # Also pull down very near the 160x160 grid edges to -20m
    edge_dist = max(abs(x), abs(y)) / 80.0
    if edge_dist > 0.88:
        t_edge = smoothstep(0.88, 1.0, edge_dist)
        base_h = lerp(base_h, -20.0, t_edge)

    # Noise amplitude blending across inland, beach, seabed
    if d <= 0.65:
        amp = 0.30
    elif d < 0.75:
        amp = lerp(0.30, 0.08, smoothstep(0.65, 0.75, d))
    elif d <= 1.25:
        amp = 0.08
    elif d < 1.45:
        amp = lerp(0.08, 0.50, smoothstep(1.25, 1.45, d))
    else:
        amp = 0.50

    n_val = noise.fractal(Vector((x * 0.06, y * 0.06, 1.7)), 0.5, 2.0, 4)
    # Taper noise slightly near exact shoreline d=1.0 and outer edge
    if edge_dist > 0.92:
        amp *= (1.0 - smoothstep(0.92, 1.0, edge_dist))

    return base_h + amp * n_val


def export_fbx(obj, filename):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    out_path = os.path.join(OUT_DIR, filename)
    bpy.ops.export_scene.fbx(
        filepath=out_path,
        use_selection=True,
        apply_unit_scale=True,
        global_scale=1.0,
        apply_scale_options='FBX_SCALE_NONE',
        axis_forward='-Z',
        axis_up='Y',
        object_types={'MESH'},
        use_mesh_modifiers=True,
        mesh_smooth_type='FACE',
        colors_type='SRGB',
        bake_space_transform=False,
    )
    print(f"[GenerateIsland] Exported {out_path}")


def create_island_terrain():
    clear_scene()
    grid_size = 160.0
    subdivs = 320
    half = grid_size * 0.5
    step = grid_size / subdivs

    bm = bmesh.new()
    verts_grid = []
    heights = []

    for iy in range(subdivs + 1):
        row_v = []
        row_h = []
        y = -half + iy * step
        for ix in range(subdivs + 1):
            x = -half + ix * step
            z = terrain_height(x, y)
            v = bm.verts.new((x, y, z))
            row_v.append(v)
            row_h.append(z)
        verts_grid.append(row_v)
        heights.append(row_h)

    bm.verts.ensure_lookup_table()

    for iy in range(subdivs):
        for ix in range(subdivs):
            v0 = verts_grid[iy][ix]
            v1 = verts_grid[iy][ix + 1]
            v2 = verts_grid[iy + 1][ix + 1]
            v3 = verts_grid[iy + 1][ix]
            f = bm.faces.new((v0, v1, v2, v3))
            f.smooth = True

    bm.normal_update()

    # Compute per-vertex slope & vertex colors
    # Slope is 1 - normal.z (or |grad|). Using 1 - normal.z or horizontal gradient:
    # Let's compute slope = sqrt(1 - nz^2) / max(nz, 1e-4) = tan(angle), or 1 - nz.
    # For terrain slopes: tan(31 deg) ~ 0.60, whereas 1 - cos(66 deg) ~ 0.60.
    # Using tan(angle) = hypot(nx, ny) / max(nz, 1e-4) gives natural cliff slope > 0.6 (~31 deg).
    uv_layer = bm.loops.layers.uv.new("UVMap")
    color_layer = bm.loops.layers.color.new("Col")

    for face in bm.faces:
        for loop in face.loops:
            v = loop.vert
            x, y, h = v.co.x, v.co.y, v.co.z
            n = v.normal
            nz = max(n.z, 1e-4)
            slope = math.hypot(n.x, n.y) / nz

            # UV tiled across terrain
            loop[uv_layer].uv = (x * 0.05 + 0.5, y * 0.05 + 0.5)

            # Grass (R): h > 1.4 and low slope, noisy boundary
            boundary_noise = noise.fractal(Vector((x * 0.18, y * 0.18, 5.2)), 0.5, 2.0, 3) * 0.35
            h_grass = h + boundary_noise
            r_mask = smoothstep(1.2, 1.7, h_grass) * (1.0 - smoothstep(0.38, 0.58, slope))

            # Wet sand (G): -0.3 < h < 0.35 -> 1.0; underwater (h < -0.3) -> 0.5
            if h >= -0.3:
                g_mask = 1.0 - smoothstep(0.25, 0.45, h)
            else:
                g_mask = lerp(1.0, 0.5, smoothstep(-0.3, -0.55, h))

            # Rock (B): slope > 0.6 or h > 4.5
            rock_slope = smoothstep(0.50, 0.72, slope)
            rock_high = smoothstep(4.2, 4.9, h + boundary_noise * 0.5)
            b_mask = max(rock_slope, rock_high)

            # Keep grass suppressed where rock dominates
            r_mask = r_mask * (1.0 - b_mask)
            # Suppress wet sand where grass or rock dominates
            g_mask = g_mask * (1.0 - max(r_mask, b_mask))

            loop[color_layer] = (
                max(0.0, min(1.0, r_mask)),
                max(0.0, min(1.0, g_mask)),
                max(0.0, min(1.0, b_mask)),
                1.0,
            )

    mesh = bpy.data.meshes.new("SM_IslandTerrain")
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.new(name="M_IslandTerrain")
    mesh.materials.append(mat)

    obj = bpy.data.objects.new("SM_IslandTerrain", mesh)
    bpy.context.collection.objects.link(obj)
    export_fbx(obj, "SM_IslandTerrain.fbx")


def create_palm_tree():
    clear_scene()
    bm = bmesh.new()

    # Material slots: 0 = Trunk, 1 = Leaves
    mat_trunk = bpy.data.materials.new(name="Trunk")
    mat_leaves = bpy.data.materials.new(name="Leaves")

    # Trunk: curved cylinder, height 6m, 8 radial segments, tapering upward
    radial_segs = 8
    height_segs = 14
    total_h = 6.0
    rings = []

    for iz in range(height_segs + 1):
        t = iz / height_segs
        z = t * total_h
        # Gentle organic curve
        cx = 0.75 * math.sin(t * math.pi * 0.65)
        cy = 0.25 * (t ** 1.5)
        radius = lerp(0.24, 0.09, t ** 0.85)
        # Subtle ring ridges for palm bark silhouette
        if 0 < iz < height_segs:
            radius *= (1.0 + 0.06 * ((iz % 2) * 2 - 1))

        # Tangent direction for ring tilt
        dz = total_h / height_segs
        dx = 0.75 * math.pi * 0.65 * math.cos(t * math.pi * 0.65) * (1.0 / height_segs)
        tangent = Vector((dx, 0.25 * 1.5 * (t ** 0.5) / height_segs, dz)).normalized()
        up_ref = Vector((0.0, 1.0, 0.0))
        binorm = tangent.cross(up_ref).normalized()
        norm = binorm.cross(tangent).normalized()

        ring = []
        for ir in range(radial_segs):
            ang = 2.0 * math.pi * ir / radial_segs
            offset = (binorm * math.cos(ang) + norm * math.sin(ang)) * radius
            v = bm.verts.new(Vector((cx, cy, z)) + offset)
            ring.append(v)
        rings.append(ring)

    uv_layer = bm.loops.layers.uv.new("UVMap")

    for iz in range(height_segs):
        for ir in range(radial_segs):
            ir_next = (ir + 1) % radial_segs
            v0 = rings[iz][ir]
            v1 = rings[iz][ir_next]
            v2 = rings[iz + 1][ir_next]
            v3 = rings[iz + 1][ir]
            f = bm.faces.new((v0, v1, v2, v3))
            f.material_index = 0
            f.smooth = True
            u0 = ir / radial_segs
            u1 = (ir + 1) / radial_segs
            vt0 = iz / height_segs * 4.0
            vt1 = (iz + 1) / height_segs * 4.0
            f.loops[0][uv_layer].uv = (u0, vt0)
            f.loops[1][uv_layer].uv = (u1, vt0)
            f.loops[2][uv_layer].uv = (u1, vt1)
            f.loops[3][uv_layer].uv = (u0, vt1)

    # Top cap for trunk
    top_center = Vector((0.75 * math.sin(math.pi * 0.65), 0.25, total_h))
    v_top = bm.verts.new(top_center + Vector((0.0, 0.0, 0.05)))
    for ir in range(radial_segs):
        ir_next = (ir + 1) % radial_segs
        f = bm.faces.new((rings[-1][ir], rings[-1][ir_next], v_top))
        f.material_index = 0
        f.smooth = True

    # 8 drooping palm fronds at the crown
    num_fronds = 8
    frond_segs = 8
    frond_len = 2.6
    for i in range(num_fronds):
        az = (2.0 * math.pi * i / num_fronds) + (0.18 if i % 2 == 0 else -0.1)
        dir_xy = Vector((math.cos(az), math.sin(az), 0.0))
        side = Vector((-math.sin(az), math.cos(az), 0.0))
        pitch_boost = 0.15 if i % 2 == 0 else -0.05

        frond_rows = []
        for s in range(frond_segs + 1):
            ft = s / frond_segs
            reach = ft * frond_len
            # Arches up slightly at base, then droops down
            z_arch = 0.55 * math.sin(ft * math.pi * 0.7) - 1.35 * (ft ** 2.1) + pitch_boost * ft
            center_pt = top_center + dir_xy * reach + Vector((0.0, 0.0, z_arch))
            # Leaf blade width tapers at base and tip
            half_w = 0.36 * math.sin(max(0.08, ft) * math.pi * 0.92) * (1.0 - 0.15 * ft)
            # Slight V-fold along midrib
            v_left = bm.verts.new(center_pt - side * half_w + Vector((0.0, 0.0, -0.04 * half_w)))
            v_mid = bm.verts.new(center_pt + Vector((0.0, 0.0, 0.02)))
            v_right = bm.verts.new(center_pt + side * half_w + Vector((0.0, 0.0, -0.04 * half_w)))
            frond_rows.append((v_left, v_mid, v_right))

        for s in range(frond_segs):
            l0, m0, r0 = frond_rows[s]
            l1, m1, r1 = frond_rows[s + 1]
            ft0 = s / frond_segs
            ft1 = (s + 1) / frond_segs
            f1 = bm.faces.new((l0, m0, m1, l1))
            f1.material_index = 1
            f1.smooth = True
            f1.loops[0][uv_layer].uv = (0.0, ft0)
            f1.loops[1][uv_layer].uv = (0.5, ft0)
            f1.loops[2][uv_layer].uv = (0.5, ft1)
            f1.loops[3][uv_layer].uv = (0.0, ft1)

            f2 = bm.faces.new((m0, r0, r1, m1))
            f2.material_index = 1
            f2.smooth = True
            f2.loops[0][uv_layer].uv = (0.5, ft0)
            f2.loops[1][uv_layer].uv = (1.0, ft0)
            f2.loops[2][uv_layer].uv = (1.0, ft1)
            f2.loops[3][uv_layer].uv = (0.5, ft1)

    bm.normal_update()
    mesh = bpy.data.meshes.new("SM_PalmTree")
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat_trunk)
    mesh.materials.append(mat_leaves)

    obj = bpy.data.objects.new("SM_PalmTree", mesh)
    bpy.context.collection.objects.link(obj)
    export_fbx(obj, "SM_PalmTree.fbx")


def create_rock():
    clear_scene()
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.75)

    for v in bm.verts:
        p = v.co.copy()
        n1 = noise.fractal(p * 1.4 + Vector((3.1, 1.7, 2.4)), 0.5, 2.0, 4)
        n2 = noise.noise(p * 3.2 + Vector((7.0, 2.0, 5.0)))
        disp = 1.0 + 0.28 * n1 + 0.08 * n2
        v.co.x *= disp * 1.12
        v.co.y *= disp * 0.95
        v.co.z *= disp * 0.72

    for f in bm.faces:
        f.smooth = True

    bm.normal_update()
    mesh = bpy.data.meshes.new("SM_Rock")
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.new(name="M_Rock")
    mesh.materials.append(mat)

    obj = bpy.data.objects.new("SM_Rock", mesh)
    bpy.context.collection.objects.link(obj)
    export_fbx(obj, "SM_Rock.fbx")


def create_shore_foam():
    clear_scene()
    ang_divs = 256
    rad_divs = 4
    d_start = 0.93
    d_end = 1.12

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    rings = []
    for ir in range(rad_divs + 1):
        v_coord = ir / rad_divs
        d = lerp(d_start, d_end, v_coord)
        ring = []
        for ia in range(ang_divs):
            theta = (2.0 * math.pi * ia) / ang_divs
            R = shoreline_radius(theta)
            r = d * R
            x = r * math.cos(theta)
            y = r * math.sin(theta)
            h_terr = terrain_height(x, y)
            z = max(h_terr, 0.0) + 0.03
            v = bm.verts.new((x, y, z))
            ring.append(v)
        rings.append(ring)

    for ir in range(rad_divs):
        v0_uv = ir / rad_divs
        v1_uv = (ir + 1) / rad_divs
        for ia in range(ang_divs):
            ia_next = (ia + 1) % ang_divs
            u0_uv = (ia / ang_divs) * 20.0
            u1_uv = ((ia + 1) / ang_divs) * 20.0

            vert0 = rings[ir][ia]
            vert1 = rings[ir][ia_next]
            vert2 = rings[ir + 1][ia_next]
            vert3 = rings[ir + 1][ia]
            f = bm.faces.new((vert0, vert1, vert2, vert3))
            f.smooth = True
            f.loops[0][uv_layer].uv = (u0_uv, v0_uv)
            f.loops[1][uv_layer].uv = (u1_uv, v0_uv)
            f.loops[2][uv_layer].uv = (u1_uv, v1_uv)
            f.loops[3][uv_layer].uv = (u0_uv, v1_uv)

    bm.normal_update()
    mesh = bpy.data.meshes.new("SM_ShoreFoam")
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.new(name="M_ShoreFoam")
    mesh.materials.append(mat)

    obj = bpy.data.objects.new("SM_ShoreFoam", mesh)
    bpy.context.collection.objects.link(obj)
    export_fbx(obj, "SM_ShoreFoam.fbx")


if __name__ == "__main__":
    create_island_terrain()
    create_palm_tree()
    create_rock()
    create_shore_foam()
    print("[GenerateIsland] All 4 FBX meshes generated successfully.")
