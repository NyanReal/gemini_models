"""
Blender Street Scene Assembler (Blender 4.5+ / 5.x)
Imports all 10 individual GLB game assets from exports/, organizes them into clean
Blender collections, builds a complete modular urban street diorama with overhead
power lines, daylight sky lighting, and camera, saves scenes/street_scene.blend,
and renders a preview image to renders/street_scene_preview.png.

Usage (CLI):
  blender --background --python scripts/assemble_scene.py

Usage (Inside Blender Scripting Workspace):
  Open this script in Blender's Text Editor and click Run Script.
"""

import os
import math
import bpy
from mathutils import Vector, Matrix


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def resolve_project_dir():
    # Works both when executed via CLI (--python) and inside Blender Text Editor
    if "__file__" in globals():
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if bpy.data.filepath:
        return os.path.dirname(os.path.dirname(os.path.abspath(bpy.data.filepath)))
    return os.getcwd()


PROJECT_DIR = resolve_project_dir()
EXPORT_DIR = os.path.join(PROJECT_DIR, "exports")
SCENE_DIR = os.path.join(PROJECT_DIR, "scenes")
RENDER_DIR = os.path.join(PROJECT_DIR, "renders")
os.makedirs(SCENE_DIR, exist_ok=True)
os.makedirs(RENDER_DIR, exist_ok=True)

SCENE_BLEND_PATH = os.path.join(SCENE_DIR, "street_scene.blend")
PREVIEW_PNG_PATH = os.path.join(RENDER_DIR, "street_scene_preview.png")


# ---------------------------------------------------------------------------
# Collection & GLB Import Helpers
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name, parent=None):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def import_glb_mesh(asset_name):
    """Import a GLB from exports/<asset_name>.glb (supporting multi-mesh hierarchies)
    and return a single joined, instancable mesh data-block with transforms applied."""
    glb_path = os.path.join(EXPORT_DIR, f"{asset_name}.glb")
    if not os.path.isfile(glb_path):
        raise FileNotFoundError(f"Missing GLB file: {glb_path}. Run scripts/generate_assets.py first.")

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    after = set(bpy.data.objects)
    imported_objs = list(after - before)

    mesh_objs = [obj for obj in imported_objs if obj.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"No mesh object found in {glb_path}")

    # Clear parent while keeping world transform, apply transforms, and join multi-part GLBs
    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    if len(mesh_objs) > 1:
        bpy.ops.object.join()

    joined_obj = bpy.context.view_layer.objects.active
    mesh_data = joined_obj.data
    mesh_data.name = f"{asset_name}_GLB_Mesh"

    # Remove all temporary imported objects (meshes + empty roots) from scene
    for obj in list(set(bpy.data.objects) - before):
        bpy.data.objects.remove(obj, do_unlink=True)

    return mesh_data


def place_instance(name, mesh_data, collection, location=(0, 0, 0), rotation_z=0.0, scale=1.0):
    obj = bpy.data.objects.new(name, mesh_data)
    obj.location = Vector(location)
    obj.rotation_euler = (0.0, 0.0, rotation_z)
    if isinstance(scale, (int, float)):
        obj.scale = (scale, scale, scale)
    else:
        obj.scale = scale
    collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Overhead Power Wires (connecting utility poles)
# ---------------------------------------------------------------------------
def add_catenary_wire(name, p0, p1, sag, collection, material, radius=0.012, steps=14):
    curve_data = bpy.data.curves.new(name=f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = 2

    spline = curve_data.splines.new("POLY")
    spline.points.add(steps)
    v0 = Vector(p0)
    v1 = Vector(p1)
    for i in range(steps + 1):
        t = i / steps
        pos = v0.lerp(v1, t)
        # Parabolic sag peaking at midpoint t=0.5
        pos.z -= sag * 4.0 * t * (1.0 - t)
        spline.points[i].co = (pos.x, pos.y, pos.z, 1.0)

    obj = bpy.data.objects.new(name, curve_data)
    obj.data.materials.append(material)
    collection.objects.link(obj)
    return obj


def make_wire_material():
    mat = bpy.data.materials.new("PowerWire_Black")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.04, 0.04, 0.045, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.6
    return mat


# ---------------------------------------------------------------------------
# Lighting, World Sky & Camera
# ---------------------------------------------------------------------------
def setup_lighting_and_camera(col_lc):
    # Sky World (Nishita physical sky for crisp daylight)
    world = bpy.data.worlds.new("Street_Daylight_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    bg_node = nt.nodes.new("ShaderNodeBackground")
    sky_node = nt.nodes.new("ShaderNodeTexSky")
    sky_node.sky_type = "NISHITA"
    sky_node.sun_disc = False
    sky_node.sun_elevation = math.radians(34.0)
    sky_node.sun_rotation = math.radians(135.0)
    sky_node.air_density = 1.2
    sky_node.dust_density = 1.0
    bg_node.inputs["Strength"].default_value = 0.16

    nt.links.new(sky_node.outputs["Color"], bg_node.inputs["Color"])
    nt.links.new(bg_node.outputs["Background"], out_node.inputs["Surface"])

    # Warm Sun Lamp aligned with sky direction for crisp shadows
    sun_data = bpy.data.lights.new("Street_Sun", type="SUN")
    sun_data.energy = 2.6
    sun_data.angle = math.radians(1.5)
    sun_data.color = (1.0, 0.95, 0.86)
    sun_obj = bpy.data.objects.new("Street_Sun", sun_data)
    sun_obj.location = (0, 0, 15)
    sun_obj.rotation_euler = (math.radians(52.0), math.radians(12.0), math.radians(-38.0))
    col_lc.objects.link(sun_obj)

    # Hero Camera: unobstructed 3/4 street view framing all 3 vehicles & all sidewalk props
    cam_data = bpy.data.cameras.new("Street_Hero_Camera")
    cam_data.lens = 26.0
    cam_data.clip_end = 200.0
    cam_obj = bpy.data.objects.new("Street_Hero_Camera", cam_data)
    cam_obj.location = Vector((-10.8, -2.6, 3.7))

    target = Vector((1.6, 3.0, 1.65))
    direction = target - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    col_lc.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj


def add_crosswalk(col_road, x_center=10.2):
    """Add weathered white crosswalk zebra stripes across the 2-lane road."""
    mat = bpy.data.materials.new("Crosswalk_VintageWhite")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    tex_path = os.path.join(PROJECT_DIR, "textures", "prop_vending_cream.png")
    if os.path.isfile(tex_path):
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(tex_path, check_existing=True)
        try:
            tex.image.pack()
        except Exception:
            pass
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.85, 0.84, 0.80, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72

    import bmesh
    bm = bmesh.new()
    for sy in [-2.10, -1.40, -0.70, 0.0, 0.70, 1.40, 2.10]:
        mat_m = Matrix.Translation((x_center, sy, 0.005)) @ Matrix.Diagonal((2.20, 0.38, 0.008, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat_m)
    mesh = bpy.data.meshes.new("Crosswalk_Stripes_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Crosswalk_Stripes", mesh)
    obj.data.materials.append(mat)
    col_road.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Assemble Full Modular Street Scene
# ---------------------------------------------------------------------------
def build_street_scene():
    clear_scene()

    # Load all GLB asset meshes (street base, vintage props, and 3 vintage vehicles)
    asset_names = [
        "road_segment",
        "curbstone",
        "sidewalk_block",
        "lawn_patch",
        "fence",
        "flower_pot",
        "utility_pole",
        "stylized_broadleaf_tree",
        "korean_vintage_postbox",
        "trash_can",
        "vintage_sedan",
        "vintage_blue_truck",
        "vintage_fuel_tanker",
        "park_bench",
        "traffic_light",
        "fire_hydrant",
        "bollard",
        "bus_stop",
        "vending_machine",
    ]
    meshes = {name: import_glb_mesh(name) for name in asset_names}

    # Create organized collections
    col_road = get_or_create_collection("01_Road")
    col_curbs = get_or_create_collection("02_Curbs")
    col_sidewalk = get_or_create_collection("03_Sidewalk")
    col_lawn = get_or_create_collection("04_Lawn")
    col_fences = get_or_create_collection("05_Fences")
    col_trees_poles = get_or_create_collection("06_Trees_And_Poles")
    col_props = get_or_create_collection("07_Street_Props")
    col_wires = get_or_create_collection("08_Overhead_Wires")
    col_vehicles = get_or_create_collection("09_Vehicles")
    col_lc = get_or_create_collection("10_Lighting_And_Camera")

    # 1. Road: 6 x 4m segments along X = -10..+10 (total 24m road, Y in [-3, +3]) + Crosswalk
    for i, x in enumerate([-10.0, -6.0, -2.0, 2.0, 6.0, 10.0]):
        place_instance(f"Road_{i:02d}", meshes["road_segment"], col_road, location=(x, 0.0, 0.0))
    add_crosswalk(col_road, x_center=10.2)

    # 2. Curbstones: 12 x 2m segments on North (+Y=3.10) and South (-Y=-3.10)
    x_2m = [-11.0 + 2.0 * i for i in range(12)]
    for i, x in enumerate(x_2m):
        place_instance(f"Curb_North_{i:02d}", meshes["curbstone"], col_curbs, location=(x, 3.10, 0.0), rotation_z=0.0)
        place_instance(f"Curb_South_{i:02d}", meshes["curbstone"], col_curbs, location=(x, -3.10, 0.0), rotation_z=math.pi)

    # 3. Sidewalk Blocks: 2 rows on North (Y=4.20, 6.20), 1 row on South (Y=-4.20)
    for i, x in enumerate(x_2m):
        place_instance(f"Sidewalk_N1_{i:02d}", meshes["sidewalk_block"], col_sidewalk, location=(x, 4.20, 0.0))
        place_instance(f"Sidewalk_N2_{i:02d}", meshes["sidewalk_block"], col_sidewalk, location=(x, 6.20, 0.0))
        place_instance(f"Sidewalk_S1_{i:02d}", meshes["sidewalk_block"], col_sidewalk, location=(x, -4.20, 0.0))

    # 4. Lawn Patches: 2 rows behind North fence (Y=8.20, 10.20), 1 row behind South fence (Y=-6.20)
    for i, x in enumerate(x_2m):
        rot_a = (i % 4) * (math.pi * 0.5)
        rot_b = ((i + 2) % 4) * (math.pi * 0.5)
        place_instance(f"Lawn_N1_{i:02d}", meshes["lawn_patch"], col_lawn, location=(x, 8.20, 0.0), rotation_z=rot_a)
        place_instance(f"Lawn_N2_{i:02d}", meshes["lawn_patch"], col_lawn, location=(x, 10.20, 0.0), rotation_z=rot_b)
        place_instance(f"Lawn_S1_{i:02d}", meshes["lawn_patch"], col_lawn, location=(x, -6.20, 0.0), rotation_z=rot_b)

    # 5. Fences: along Y=7.20 (North) with a 2m garden walkway opening at X=1.0, and along Y=-5.20 (South)
    for i, x in enumerate(x_2m):
        if abs(x - 1.0) > 0.1:
            place_instance(f"Fence_North_{i:02d}", meshes["fence"], col_fences, location=(x, 7.20, 0.16))
        place_instance(f"Fence_South_{i:02d}", meshes["fence"], col_fences, location=(x, -5.20, 0.16), rotation_z=math.pi)

    # 6. Utility Poles (Y=3.55, Z=0.16) + Overhead Power Lines
    pole_xs = [-8.0, 0.0, 8.0]
    for i, px in enumerate(pole_xs):
        place_instance(f"UtilityPole_{i:02d}", meshes["utility_pole"], col_trees_poles, location=(px, 3.55, 0.16))

    wire_mat = make_wire_material()
    # Connect upper crossarm (Z=6.85+0.16+0.19=7.20, Y offsets +/-0.735, 0) & lower crossarm (Z=6.30+0.16+0.19=6.65)
    for p_idx in range(len(pole_xs) - 1):
        x0, x1 = pole_xs[p_idx], pole_xs[p_idx + 1]
        for wi, dy in enumerate([-0.735, 0.0, 0.735]):
            add_catenary_wire(
                f"Wire_Top_{p_idx}_{wi}",
                (x0, 3.55 + dy, 7.20),
                (x1, 3.55 + dy, 7.20),
                sag=0.35,
                collection=col_wires,
                material=wire_mat,
            )
        for wi, dy in enumerate([-0.63, 0.63]):
            add_catenary_wire(
                f"Wire_Mid_{p_idx}_{wi}",
                (x0, 3.55 + dy, 6.65),
                (x1, 3.55 + dy, 6.65),
                sag=0.42,
                collection=col_wires,
                material=wire_mat,
            )

    # 7. Stylized Broadleaf Trees along North/South sidewalks and park lawn
    north_trees = [(-11.0, 0.78, 0.4), (-4.0, 0.84, 1.8), (4.0, 0.80, 3.1), (11.0, 0.86, 5.0)]
    for i, (tx, scl, rz) in enumerate(north_trees):
        place_instance(
            f"BroadleafTree_N_{i:02d}",
            meshes["stylized_broadleaf_tree"],
            col_trees_poles,
            location=(tx, 4.15, 0.16),
            rotation_z=rz,
            scale=scl,
        )

    south_trees = [(-11.2, 0.82, 2.2), (2.2, 0.76, 0.9), (9.0, 0.84, 4.1)]
    for i, (tx, scl, rz) in enumerate(south_trees):
        place_instance(
            f"BroadleafTree_S_{i:02d}",
            meshes["stylized_broadleaf_tree"],
            col_trees_poles,
            location=(tx, -4.15, 0.16),
            rotation_z=rz,
            scale=scl,
        )

    # Extra larger park tree on the lawn behind the fence for depth
    place_instance(
        "BroadleafTree_Park_00",
        meshes["stylized_broadleaf_tree"],
        col_trees_poles,
        location=(6.2, 9.4, 0.16),
        rotation_z=2.5,
        scale=1.02,
    )

    # 8. Street Props: Postbox, Trash Cans, Flower Pots, Benches, Vending Machine, Bus Stop, Hydrant, Bollards, Traffic Light
    place_instance(
        "KoreanVintagePostbox_Main",
        meshes["korean_vintage_postbox"],
        col_props,
        location=(-1.55, 3.95, 0.16),
        rotation_z=0.0,
    )

    place_instance("TrashCan_North_01", meshes["trash_can"], col_props, location=(1.45, 3.95, 0.16), rotation_z=0.0)
    place_instance("TrashCan_South_01", meshes["trash_can"], col_props, location=(-5.8, -3.95, 0.16), rotation_z=math.pi)

    # Park Benches along the fence sidewalk
    place_instance("ParkBench_01", meshes["park_bench"], col_props, location=(-5.8, 6.42, 0.16), rotation_z=0.0)
    place_instance("ParkBench_02", meshes["park_bench"], col_props, location=(4.2, 6.42, 0.16), rotation_z=0.0)

    # Retro Beverage Vending Machine neatly beside the park entrance
    place_instance("VendingMachine_Main", meshes["vending_machine"], col_props, location=(-1.45, 6.62, 0.16), rotation_z=0.0)

    # Bus Stop Signpost near sidewalk curb
    place_instance("BusStop_Main", meshes["bus_stop"], col_props, location=(2.65, 3.72, 0.16), rotation_z=0.0)

    # Fire Hydrant & Corner Bollards near curbstone
    place_instance("FireHydrant_Main", meshes["fire_hydrant"], col_props, location=(-6.25, 3.55, 0.16), rotation_z=0.0)
    for bi, bx in enumerate([6.8, 7.8, 8.8]):
        place_instance(f"Bollard_{bi:02d}", meshes["bollard"], col_props, location=(bx, 3.45, 0.16))

    # Traffic Light at the crosswalk
    place_instance("TrafficLight_Main", meshes["traffic_light"], col_props, location=(9.15, 3.60, 0.16), rotation_z=0.0)

    flower_pot_spots = [
        # Flanking the park fence entrance at X = 1.0
        (-0.35, 6.72, 0.0, 1.05),
        (2.35, 6.72, 1.2, 1.05),
        # Accent planters along the fence
        (-3.60, 6.72, 2.1, 1.00),
        (6.40, 6.72, 1.7, 0.95),
    ]
    for i, (fx, fy, rz, scl) in enumerate(flower_pot_spots):
        place_instance(f"FlowerPot_{i:02d}", meshes["flower_pot"], col_props, location=(fx, fy, 0.16), rotation_z=rz, scale=scl)

    # 9. Vintage Vehicles on the 2-lane road (Z = 0.0)
    # Vintage Sedan heading -X in North lane
    place_instance("VintageSedan_01", meshes["vintage_sedan"], col_vehicles, location=(-3.4, 1.45, 0.0), rotation_z=math.pi)
    # Korean 1-Ton Blue Truck heading +X in South lane
    place_instance("VintageBlueTruck_01", meshes["vintage_blue_truck"], col_vehicles, location=(-0.6, -1.42, 0.0), rotation_z=0.0)
    # Vintage Fuel Tanker Truck heading -X in North lane behind the sedan
    place_instance("VintageFuelTanker_01", meshes["vintage_fuel_tanker"], col_vehicles, location=(4.8, 1.42, 0.0), rotation_z=math.pi)

    # 10. Lighting & Camera
    setup_lighting_and_camera(col_lc)

    # Save .blend file
    bpy.ops.wm.save_as_mainfile(filepath=SCENE_BLEND_PATH)
    print(f"[SAVED SCENE] {SCENE_BLEND_PATH}")


def render_preview():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = PREVIEW_PNG_PATH
    scene.view_settings.view_transform = "AgX"
    bpy.ops.render.render(write_still=True)
    print(f"[RENDERED PREVIEW] {PREVIEW_PNG_PATH}")


def main():
    build_street_scene()
    if bpy.app.background:
        render_preview()


if __name__ == "__main__":
    main()
