"""
Vintage Game-Ready Vehicles & Additional Street Props Generator (Blender 4.5+ / 5.x)
Generates 3 vintage vehicles and 6 vintage street props, exporting each as an individual GLB in exports/.

Assets generated:
  Vehicles (front facing +X, tires resting at Z=0.0):
    1. vintage_sedan.glb        - Retro weathered compact sedan
    2. vintage_blue_truck.glb   - Classic Korean 1-ton blue flatbed truck with cargo crates
    3. vintage_fuel_tanker.glb  - Vintage fuel tanker truck with cylindrical tank, hatches & ladder
  Street Props (bottom at Z=0.0, front facing -Y):
    4. park_bench.glb           - Vintage cast-iron & weathered cedar wood park bench
    5. traffic_light.glb        - Vintage cantilevered street traffic signal + pedestrian light
    6. fire_hydrant.glb         - Weathered chipped-red street fire hydrant
    7. bollard.glb              - Weathered iron sidewalk bollard with faded hazard stripe
    8. bus_stop.glb             - Vintage Korean neighborhood bus stop signpost & route board
    9. vending_machine.glb      - Retro street drink vending machine with backlit cans

Usage:
  blender --background --python scripts/generate_vehicles_and_props.py
"""

import os
import sys
import math
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from generate_assets import (
    EXPORT_DIR,
    clear_scene,
    make_material,
    make_textured_material,
    create_mesh_object,
    add_box,
    add_cylinder,
    add_icosphere,
    apply_box_uv,
    apply_cylindrical_uv,
    finalize_and_export,
)


# ---------------------------------------------------------------------------
# Vehicle Helper: Wheels & Sloped Cabin
# ---------------------------------------------------------------------------
def add_wheel_set(parts, positions, radius, width, mat_tire, mat_rim):
    bm_tire = bmesh.new()
    bm_rim = bmesh.new()
    for (wx, wy) in positions:
        add_cylinder(
            bm_tire,
            radius1=radius,
            radius2=radius,
            depth=width,
            segments=18,
            center=(wx, wy, radius),
            rot=(math.pi * 0.5, 0, 0),
        )
        add_cylinder(
            bm_rim,
            radius1=radius * 0.58,
            radius2=radius * 0.58,
            depth=width + 0.015,
            segments=12,
            center=(wx, wy, radius),
            rot=(math.pi * 0.5, 0, 0),
        )
    t_obj = create_mesh_object("Wheels_Tires", bm_tire, mat_tire, smooth=True)
    r_obj = create_mesh_object("Wheels_Rims", bm_rim, mat_rim, smooth=True)
    apply_box_uv(t_obj, scale_u=1.5, scale_v=1.5)
    apply_box_uv(r_obj, scale_u=1.5, scale_v=1.5)
    parts.extend([t_obj, r_obj])


def add_extruded_profile_y(bm, xz_profile, y_width, y_center=0.0):
    """Extrude a 2D (x, z) polygon symmetrically along Y to create sleek car/cab profiles."""
    y0 = y_center - y_width * 0.5
    y1 = y_center + y_width * 0.5
    v_front = [bm.verts.new((x, y0, z)) for (x, z) in xz_profile]
    v_back = [bm.verts.new((x, y1, z)) for (x, z) in xz_profile]
    bm.faces.new(v_front)
    bm.faces.new(list(reversed(v_back)))
    n = len(xz_profile)
    for i in range(n):
        ni = (i + 1) % n
        bm.faces.new([v_front[ni], v_front[i], v_back[i], v_back[ni]])


# ---------------------------------------------------------------------------
# 1. Vintage Sedan (빈티지 세단) - 4.2m x 1.74m x 1.44m
# ---------------------------------------------------------------------------
def build_vintage_sedan():
    clear_scene()
    parts = []

    mat_paint = make_textured_material("Sedan_VintagePaint", "vehicle_sedan_vintage.png", roughness=0.46, metallic=0.22)
    mat_chrome = make_textured_material("Sedan_AgedChrome", "pole_vintage_metal.png", roughness=0.38, metallic=0.78)
    mat_iron = make_textured_material("Sedan_DarkTrim", "fence_vintage_iron.png", roughness=0.58, metallic=0.65)
    mat_tire = make_textured_material("Sedan_Tire", "vehicle_tire_rubber.png", roughness=0.88)
    mat_glass = make_material("Sedan_Glass", (0.10, 0.14, 0.16), roughness=0.12, metallic=0.25)
    mat_headlight = make_material("Sedan_Headlight", (1.0, 0.94, 0.78), roughness=0.15, emission=(1.0, 0.92, 0.72), emission_strength=2.2)
    mat_taillight = make_material("Sedan_Taillight", (0.85, 0.10, 0.08), roughness=0.25, emission=(0.85, 0.08, 0.05), emission_strength=1.4)
    mat_plate = make_textured_material("Sedan_Plate", "prop_vending_cream.png", roughness=0.55)

    # Lower car body silhouette along X (-2.05 to +2.05)
    bm_body = bmesh.new()
    lower_profile = [
        (-2.05, 0.28),
        (2.05, 0.28),
        (2.08, 0.56),
        (1.98, 0.80),
        (0.95, 0.86),
        (-1.15, 0.86),
        (-2.02, 0.80),
        (-2.08, 0.54),
    ]
    add_extruded_profile_y(bm_body, lower_profile, y_width=1.70)

    # Upper greenhouse cabin (trapezoidal roof with raked windshield & rear window)
    cabin_profile = [
        (-1.22, 0.84),
        (0.96, 0.84),
        (0.56, 1.42),
        (-0.82, 1.42),
    ]
    add_extruded_profile_y(bm_body, cabin_profile, y_width=1.48)
    bmesh.ops.bevel(bm_body, geom=bm_body.edges[:], offset=0.035, segments=1, affect="EDGES", clamp_overlap=True)
    body_obj = create_mesh_object("Sedan_Body", bm_body, mat_paint, smooth=False)
    apply_box_uv(body_obj, scale_u=0.35, scale_v=1.0, z_range=(0.24, 1.44))
    parts.append(body_obj)

    # Glass windows (windshield, rear window, left & right side windows)
    bm_glass = bmesh.new()
    # Slightly inset cabin glass block
    glass_profile = [
        (-1.14, 0.89),
        (0.88, 0.89),
        (0.54, 1.36),
        (-0.78, 1.36),
    ]
    add_extruded_profile_y(bm_glass, glass_profile, y_width=1.505)
    # Front/rear glass slightly proud along X so windshield & rear window show cleanly
    glass_fb = [
        (-1.25, 0.90),
        (0.99, 0.90),
        (0.61, 1.37),
        (-0.85, 1.37),
    ]
    add_extruded_profile_y(bm_glass, glass_fb, y_width=1.34)
    parts.append(create_mesh_object("Sedan_Glass", bm_glass, mat_glass, smooth=False))

    # Bumpers, grille, window pillars, side mirrors, underbody
    bm_trim = bmesh.new()
    add_box(bm_trim, (0.14, 1.74, 0.14), center=(2.10, 0, 0.38), bevel_width=0.02)
    add_box(bm_trim, (0.14, 1.74, 0.14), center=(-2.10, 0, 0.38), bevel_width=0.02)
    add_box(bm_trim, (0.06, 0.88, 0.22), center=(2.05, 0, 0.64))
    # B-pillars on sides
    for sy in (-0.755, 0.755):
        add_box(bm_trim, (0.09, 0.03, 0.50), center=(-0.10, sy, 1.13))
        # Side mirrors
        add_box(bm_trim, (0.12, 0.16, 0.10), center=(0.68, sy * 1.16, 0.96), bevel_width=0.015)
    trim_obj = create_mesh_object("Sedan_Trim", bm_trim, mat_iron)
    apply_box_uv(trim_obj, scale_u=1.0, scale_v=1.0)
    parts.append(trim_obj)

    # Headlights & Taillights
    bm_hl = bmesh.new()
    for sy in (-0.60, 0.60):
        add_box(bm_hl, (0.06, 0.26, 0.16), center=(2.04, sy, 0.66), bevel_width=0.01)
    parts.append(create_mesh_object("Sedan_Headlights", bm_hl, mat_headlight))

    bm_tl = bmesh.new()
    for sy in (-0.60, 0.60):
        add_box(bm_tl, (0.06, 0.30, 0.15), center=(-2.04, sy, 0.67), bevel_width=0.01)
    parts.append(create_mesh_object("Sedan_Taillights", bm_tl, mat_taillight))

    # License plates
    bm_pl = bmesh.new()
    add_box(bm_pl, (0.02, 0.38, 0.11), center=(2.17, 0, 0.42))
    add_box(bm_pl, (0.02, 0.38, 0.11), center=(-2.17, 0, 0.42))
    pl_obj = create_mesh_object("Sedan_Plates", bm_pl, mat_plate)
    apply_box_uv(pl_obj, scale_u=2.0, scale_v=2.0)
    parts.append(pl_obj)

    # 4 Wheels resting at Z = 0.0
    add_wheel_set(
        parts,
        positions=[(1.28, 0.80), (1.28, -0.80), (-1.28, 0.80), (-1.28, -0.80)],
        radius=0.31,
        width=0.22,
        mat_tire=mat_tire,
        mat_rim=mat_chrome,
    )

    return finalize_and_export(parts, "vintage_sedan", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 2. Vintage Korean 1-Ton Blue Truck (블루 트럭) - 4.8m x 1.76m x 1.98m
# ---------------------------------------------------------------------------
def build_vintage_blue_truck():
    clear_scene()
    parts = []

    mat_blue = make_textured_material("BlueTruck_Paint", "vehicle_blue_truck.png", roughness=0.52, metallic=0.18)
    mat_wood = make_textured_material("BlueTruck_WoodBed", "fence_vintage_wood.png", roughness=0.86)
    mat_crate = make_textured_material("BlueTruck_Crate", "fence_vintage_wood.png", roughness=0.84, tint=(1.15, 1.05, 0.88))
    mat_iron = make_textured_material("BlueTruck_Frame", "fence_vintage_iron.png", roughness=0.58, metallic=0.68)
    mat_rim = make_textured_material("BlueTruck_Rim", "pole_vintage_metal.png", roughness=0.45, metallic=0.72)
    mat_tire = make_textured_material("BlueTruck_Tire", "vehicle_tire_rubber.png", roughness=0.88)
    mat_glass = make_material("BlueTruck_Glass", (0.10, 0.14, 0.17), roughness=0.12, metallic=0.22)
    mat_headlight = make_material("BlueTruck_HL", (1.0, 0.94, 0.78), roughness=0.15, emission=(1.0, 0.92, 0.70), emission_strength=2.2)
    mat_taillight = make_material("BlueTruck_TL", (0.85, 0.10, 0.08), roughness=0.25, emission=(0.85, 0.08, 0.05), emission_strength=1.4)

    # Cab-over front cabin (X: +0.78 to +2.35, Z: 0.42 to 1.98)
    bm_cab = bmesh.new()
    cab_profile = [
        (0.78, 0.44),
        (2.34, 0.44),
        (2.38, 1.12),
        (2.14, 1.96),
        (0.78, 1.96),
    ]
    add_extruded_profile_y(bm_cab, cab_profile, y_width=1.70)
    bmesh.ops.bevel(bm_cab, geom=bm_cab.edges[:], offset=0.035, segments=1, affect="EDGES", clamp_overlap=True)

    # Flatbed blue dropside walls (X: -2.35 to +0.68, Z: 0.76 to 1.24)
    add_box(bm_cab, (3.04, 0.07, 0.44), center=(-0.84, 0.85, 1.02), bevel_width=0.01)
    add_box(bm_cab, (3.04, 0.07, 0.44), center=(-0.84, -0.85, 1.02), bevel_width=0.01)
    add_box(bm_cab, (0.07, 1.76, 0.44), center=(-2.33, 0.0, 1.02), bevel_width=0.01)
    add_box(bm_cab, (0.07, 1.76, 0.44), center=(0.65, 0.0, 1.02), bevel_width=0.01)
    cab_obj = create_mesh_object("BlueTruck_Body", bm_cab, mat_blue)
    apply_box_uv(cab_obj, scale_u=0.45, scale_v=1.0, z_range=(0.40, 1.98))
    parts.append(cab_obj)

    # Windshield & side cab windows (front windshield proud of cab face)
    bm_glass = bmesh.new()
    ws_profile = [
        (0.95, 1.24),
        (2.41, 1.24),
        (2.20, 1.88),
        (0.95, 1.88),
    ]
    add_extruded_profile_y(bm_glass, ws_profile, y_width=1.50)
    # Side window inset
    side_win = [
        (1.00, 1.22),
        (2.18, 1.22),
        (2.04, 1.84),
        (1.00, 1.84),
    ]
    add_extruded_profile_y(bm_glass, side_win, y_width=1.72)
    parts.append(create_mesh_object("BlueTruck_Glass", bm_glass, mat_glass))

    # Wooden cargo bed floor
    bm_bed = bmesh.new()
    add_box(bm_bed, (2.94, 1.66, 0.08), center=(-0.84, 0.0, 0.80))
    bed_obj = create_mesh_object("BlueTruck_BedFloor", bm_bed, mat_wood)
    apply_box_uv(bed_obj, scale_u=0.5, scale_v=0.5)
    parts.append(bed_obj)

    # Vintage wooden cargo crates sitting in the flatbed
    bm_crates = bmesh.new()
    add_box(bm_crates, (0.85, 0.72, 0.62), center=(-0.10, 0.34, 1.15), rot=(0, 0, 0.08), bevel_width=0.015)
    add_box(bm_crates, (0.72, 0.65, 0.52), center=(-0.95, -0.28, 1.10), rot=(0, 0, -0.14), bevel_width=0.015)
    add_box(bm_crates, (0.56, 0.52, 0.44), center=(-0.15, 0.30, 1.68), rot=(0, 0, -0.22), bevel_width=0.012)
    cr_obj = create_mesh_object("BlueTruck_Crates", bm_crates, mat_crate)
    apply_box_uv(cr_obj, scale_u=1.0, scale_v=1.0)
    parts.append(cr_obj)

    # Chassis rails, front/rear bumpers, cab-guard rack, grille, side mirrors
    bm_iron = bmesh.new()
    add_box(bm_iron, (4.35, 1.10, 0.24), center=(-0.10, 0, 0.60))
    add_box(bm_iron, (0.16, 1.76, 0.20), center=(2.38, 0, 0.48), bevel_width=0.02)
    add_box(bm_iron, (0.14, 1.72, 0.16), center=(-2.36, 0, 0.62), bevel_width=0.015)
    add_box(bm_iron, (0.06, 1.05, 0.26), center=(2.37, 0, 0.86))
    # Cab-guard rack behind cab (X = 0.66)
    for sy in (-0.82, 0.82):
        add_box(bm_iron, (0.05, 0.05, 0.82), center=(0.66, sy, 1.62))
        # Side mirrors
        add_box(bm_iron, (0.12, 0.14, 0.24), center=(2.18, sy * 1.18, 1.48), bevel_width=0.01)
    add_box(bm_iron, (0.05, 1.68, 0.05), center=(0.66, 0, 2.00))
    add_box(bm_iron, (0.05, 1.68, 0.04), center=(0.66, 0, 1.65))
    iron_obj = create_mesh_object("BlueTruck_Chassis", bm_iron, mat_iron)
    apply_box_uv(iron_obj, scale_u=1.0, scale_v=1.0)
    parts.append(iron_obj)

    # Headlights & Taillights
    bm_hl = bmesh.new()
    for sy in (-0.64, 0.64):
        add_box(bm_hl, (0.06, 0.26, 0.18), center=(2.36, sy, 0.84))
    parts.append(create_mesh_object("BlueTruck_HL", bm_hl, mat_headlight))

    bm_tl = bmesh.new()
    for sy in (-0.66, 0.66):
        add_box(bm_tl, (0.06, 0.26, 0.14), center=(-2.37, sy, 0.70))
    parts.append(create_mesh_object("BlueTruck_TL", bm_tl, mat_taillight))

    # 4 Wheels
    add_wheel_set(
        parts,
        positions=[(1.52, 0.82), (1.52, -0.82), (-1.25, 0.82), (-1.25, -0.82)],
        radius=0.33,
        width=0.24,
        mat_tire=mat_tire,
        mat_rim=mat_rim,
    )

    return finalize_and_export(parts, "vintage_blue_truck", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 3. Vintage Fuel Tanker Truck (기름 운반 탱크차량) - 6.6m x 2.22m x 2.68m
# ---------------------------------------------------------------------------
def build_vintage_fuel_tanker():
    clear_scene()
    parts = []

    mat_cab = make_textured_material("Tanker_RedCab", "vehicle_tanker_red.png", roughness=0.50, metallic=0.20)
    mat_tank = make_textured_material("Tanker_TankBody", "vehicle_tanker_tank.png", roughness=0.42, metallic=0.45)
    mat_iron = make_textured_material("Tanker_Chassis", "fence_vintage_iron.png", roughness=0.58, metallic=0.70)
    mat_metal = make_textured_material("Tanker_MetalTrim", "pole_vintage_metal.png", roughness=0.40, metallic=0.78)
    mat_tire = make_textured_material("Tanker_Tire", "vehicle_tire_rubber.png", roughness=0.88)
    mat_glass = make_material("Tanker_Glass", (0.09, 0.13, 0.16), roughness=0.12, metallic=0.25)
    mat_headlight = make_material("Tanker_HL", (1.0, 0.94, 0.78), roughness=0.15, emission=(1.0, 0.92, 0.70), emission_strength=2.2)
    mat_taillight = make_material("Tanker_TL", (0.85, 0.10, 0.08), roughness=0.25, emission=(0.85, 0.08, 0.05), emission_strength=1.4)
    mat_hazard = make_textured_material("Tanker_Hazard", "pole_vintage_hazard.png", roughness=0.65)

    # Heavy crimson cab (X: +1.45 to +3.18, Z: 0.56 to 2.48)
    bm_cab = bmesh.new()
    cab_profile = [
        (1.45, 0.56),
        (3.16, 0.56),
        (3.20, 1.48),
        (3.00, 2.46),
        (1.45, 2.46),
    ]
    add_extruded_profile_y(bm_cab, cab_profile, y_width=2.12)
    bmesh.ops.bevel(bm_cab, geom=bm_cab.edges[:], offset=0.05, segments=1, affect="EDGES", clamp_overlap=True)
    cab_obj = create_mesh_object("Tanker_Cab", bm_cab, mat_cab)
    apply_box_uv(cab_obj, scale_u=0.45, scale_v=1.0, z_range=(0.56, 2.48))
    parts.append(cab_obj)

    # Cab glass windows (front windshield proud of cab face)
    bm_glass = bmesh.new()
    ws_profile = [
        (1.62, 1.56),
        (3.24, 1.56),
        (3.06, 2.34),
        (1.62, 2.34),
    ]
    add_extruded_profile_y(bm_glass, ws_profile, y_width=1.90)
    sw_profile = [
        (1.68, 1.54),
        (2.96, 1.54),
        (2.86, 2.30),
        (1.68, 2.30),
    ]
    add_extruded_profile_y(bm_glass, sw_profile, y_width=2.15)
    parts.append(create_mesh_object("Tanker_Glass", bm_glass, mat_glass))

    # Main Cylindrical Fuel Tank (aligned along X: -3.05 to +1.15, center Z=1.74, radius=0.90)
    bm_tank = bmesh.new()
    add_cylinder(
        bm_tank,
        radius1=0.90,
        radius2=0.90,
        depth=4.10,
        segments=24,
        center=(-0.95, 0.0, 1.76),
        rot=(0, math.pi * 0.5, 0),
    )
    # Domed front & rear tank end-caps
    add_icosphere(bm_tank, radius=0.89, subdivisions=2, center=(-3.00, 0.0, 1.76), scale=(0.24, 1.0, 1.0))
    add_icosphere(bm_tank, radius=0.89, subdivisions=2, center=(1.10, 0.0, 1.76), scale=(0.24, 1.0, 1.0))
    tank_obj = create_mesh_object("Tanker_Tank", bm_tank, mat_tank, smooth=True)
    # Map U along X length and V along Z height so the vintage red hazard band wraps horizontally around the tank!
    apply_box_uv(tank_obj, scale_u=0.25, scale_v=1.0, z_range=(0.86, 2.66))
    parts.append(tank_obj)

    # Steel chassis, saddle cradles, rear bumper, side storage box, catwalk & ladder
    bm_iron = bmesh.new()
    add_box(bm_iron, (6.20, 1.35, 0.28), center=(-0.05, 0.0, 0.74))
    # Front & rear heavy bumpers
    add_box(bm_iron, (0.20, 2.20, 0.28), center=(3.22, 0.0, 0.62), bevel_width=0.02)
    add_box(bm_iron, (0.20, 2.16, 0.24), center=(-3.20, 0.0, 0.68), bevel_width=0.02)
    # Tank support saddles
    for sx in (-2.40, -0.95, 0.55):
        add_box(bm_iron, (0.26, 1.64, 0.42), center=(sx, 0.0, 0.96))
    # Front grille
    add_box(bm_iron, (0.08, 1.38, 0.48), center=(3.19, 0.0, 1.12))
    # Side mirrors
    for sy in (-1.22, 1.22):
        add_box(bm_iron, (0.14, 0.14, 0.36), center=(2.95, sy, 1.88), bevel_width=0.015)
    # Side discharge toolbox on -Y side
    add_box(bm_iron, (1.10, 0.36, 0.46), center=(0.05, -0.88, 0.80), bevel_width=0.015)
    iron_obj = create_mesh_object("Tanker_Chassis", bm_iron, mat_iron)
    apply_box_uv(iron_obj, scale_u=0.8, scale_v=0.8)
    parts.append(iron_obj)

    # Metal top hatches, catwalk railing, rear ladder, and vertical exhaust stack
    bm_met = bmesh.new()
    for hx in (-2.10, -0.95, 0.20):
        add_cylinder(bm_met, radius1=0.22, radius2=0.22, depth=0.14, segments=12, center=(hx, 0.0, 2.69))
    # Top safety guardrails along tank roof
    for sy in (-0.42, 0.42):
        add_box(bm_met, (3.40, 0.04, 0.04), center=(-0.95, sy, 2.74))
    # Rear ladder
    for sy in (-0.22, 0.22):
        add_box(bm_met, (0.04, 0.04, 1.85), center=(-3.24, sy, 1.72))
    for rz in [0.95, 1.25, 1.55, 1.85, 2.15, 2.45]:
        add_box(bm_met, (0.03, 0.46, 0.03), center=(-3.24, 0.0, rz))
    # Exhaust stack behind cab
    add_cylinder(bm_met, radius1=0.055, radius2=0.055, depth=1.95, segments=10, center=(1.32, 0.98, 1.82))
    met_obj = create_mesh_object("Tanker_Hardware", bm_met, mat_metal, smooth=True)
    apply_box_uv(met_obj, scale_u=1.2, scale_v=1.2)
    parts.append(met_obj)

    # Rear yellow/black hazard warning placard
    bm_hz = bmesh.new()
    add_box(bm_hz, (0.04, 0.65, 0.32), center=(-3.22, 0.0, 1.76))
    hz_obj = create_mesh_object("Tanker_HazardSign", bm_hz, mat_hazard)
    apply_box_uv(hz_obj, scale_u=1.5, scale_v=1.5)
    parts.append(hz_obj)

    # Headlights & Taillights
    bm_hl = bmesh.new()
    for sy in (-0.82, 0.82):
        add_box(bm_hl, (0.06, 0.30, 0.20), center=(3.19, sy, 1.02))
    parts.append(create_mesh_object("Tanker_HL", bm_hl, mat_headlight))

    bm_tl = bmesh.new()
    for sy in (-0.82, 0.82):
        add_box(bm_tl, (0.06, 0.32, 0.16), center=(-3.28, sy, 0.72))
    parts.append(create_mesh_object("Tanker_TL", bm_tl, mat_taillight))

    # 6 Heavy Truck Wheels (front axle + tandem rear axles)
    add_wheel_set(
        parts,
        positions=[
            (2.20, 0.98), (2.20, -0.98),
            (-1.35, 0.98), (-1.35, -0.98),
            (-2.35, 0.98), (-2.35, -0.98),
        ],
        radius=0.42,
        width=0.30,
        mat_tire=mat_tire,
        mat_rim=mat_metal,
    )

    return finalize_and_export(parts, "vintage_fuel_tanker", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 4. Vintage Park Bench (공원 벤치) - 1.60m x 0.62m x 0.82m
# ---------------------------------------------------------------------------
def build_park_bench():
    clear_scene()
    parts = []

    mat_iron = make_textured_material("Bench_VintageIron", "fence_vintage_iron.png", roughness=0.56, metallic=0.70)
    mat_wood = make_textured_material("Bench_VintageWood", "fence_vintage_wood.png", roughness=0.84)

    # Cast-iron legs, seat support & armrests
    bm_iron = bmesh.new()
    for sx in (-0.68, 0.68):
        # Front & back legs
        add_box(bm_iron, (0.055, 0.06, 0.44), center=(sx, -0.22, 0.22), bevel_width=0.005)
        add_box(bm_iron, (0.055, 0.06, 0.80), center=(sx, 0.22, 0.40), rot=(-0.12, 0, 0), bevel_width=0.005)
        # Seat rail & armrest
        add_box(bm_iron, (0.055, 0.52, 0.05), center=(sx, 0.0, 0.41), bevel_width=0.004)
        add_box(bm_iron, (0.065, 0.48, 0.045), center=(sx, -0.02, 0.61), bevel_width=0.006)
        add_box(bm_iron, (0.045, 0.045, 0.20), center=(sx, -0.22, 0.51))
    # Under-seat stretcher bar
    add_box(bm_iron, (1.36, 0.04, 0.04), center=(0.0, 0.0, 0.26))
    iron_obj = create_mesh_object("Bench_IronFrame", bm_iron, mat_iron)
    apply_box_uv(iron_obj, scale_u=1.2, scale_v=1.2)
    parts.append(iron_obj)

    # 3 Seat wood planks + 3 Backrest wood planks
    for idx, sy in enumerate([-0.18, -0.03, 0.12]):
        bm_w = bmesh.new()
        add_box(bm_w, (1.58, 0.125, 0.035), center=(0.0, sy, 0.45), bevel_width=0.005)
        w_obj = create_mesh_object(f"Bench_Seat_{idx}", bm_w, mat_wood)
        apply_box_uv(w_obj, scale_u=0.62, scale_v=1.0)
        parts.append(w_obj)

    for idx, (sy, sz) in enumerate([(0.20, 0.57), (0.22, 0.70), (0.24, 0.82)]):
        bm_w = bmesh.new()
        add_box(bm_w, (1.58, 0.032, 0.105), center=(0.0, sy, sz), rot=(-0.15, 0, 0), bevel_width=0.005)
        w_obj = create_mesh_object(f"Bench_Back_{idx}", bm_w, mat_wood)
        apply_box_uv(w_obj, scale_u=0.62, scale_v=1.0, z_range=(sz - 0.055, sz + 0.055))
        parts.append(w_obj)

    return finalize_and_export(parts, "park_bench", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 5. Vintage Traffic Light (신호등) - 5.5m tall, arm extending toward -Y
# ---------------------------------------------------------------------------
def build_traffic_light():
    clear_scene()
    parts = []

    mat_pole = make_textured_material("Traffic_PoleMetal", "pole_vintage_metal.png", roughness=0.52, metallic=0.72)
    mat_box = make_textured_material("Traffic_SignalBox", "fence_vintage_iron.png", roughness=0.56, metallic=0.65)
    mat_red = make_material("Traffic_Red", (0.35, 0.05, 0.04), roughness=0.25)
    mat_amber = make_material("Traffic_Amber", (0.40, 0.25, 0.04), roughness=0.25)
    mat_green = make_material("Traffic_GreenGlow", (0.12, 0.92, 0.36), roughness=0.18, emission=(0.12, 0.95, 0.38), emission_strength=4.0)
    mat_ped_red = make_material("Traffic_PedRed", (0.95, 0.14, 0.10), roughness=0.20, emission=(0.95, 0.14, 0.10), emission_strength=3.0)

    # Vertical main pole & cantilevered road arm (-Y)
    bm_pole = bmesh.new()
    add_cylinder(bm_pole, radius1=0.17, radius2=0.16, depth=0.12, segments=14, center=(0, 0, 0.06))
    add_cylinder(bm_pole, radius1=0.115, radius2=0.085, depth=5.45, segments=14, center=(0, 0, 2.75))
    # Horizontal arm extending toward -Y (over the road)
    add_cylinder(
        bm_pole,
        radius1=0.075,
        radius2=0.055,
        depth=2.85,
        segments=12,
        center=(0, -1.42, 5.15),
        rot=(math.pi * 0.5, 0, 0),
    )
    # Angled strut brace
    add_cylinder(
        bm_pole,
        radius1=0.032,
        radius2=0.032,
        depth=1.10,
        segments=8,
        center=(0, -0.45, 4.78),
        rot=(0.82, 0, 0),
    )
    pole_obj = create_mesh_object("Traffic_Pole", bm_pole, mat_pole, smooth=True)
    apply_cylindrical_uv(pole_obj, z_min=0.0, z_max=5.5, u_tiles=2.0)
    parts.append(pole_obj)

    # Horizontal 3-aspect vehicle signal housing facing -X (toward oncoming lane)
    bm_box = bmesh.new()
    add_box(bm_box, (0.28, 1.15, 0.36), center=(0.0, -2.05, 5.15), bevel_width=0.02)
    # Visor hoods on -X side
    for ly in (-2.38, -2.05, -1.72):
        add_box(bm_box, (0.18, 0.24, 0.04), center=(-0.20, ly, 5.27))
    # Lower pedestrian signal box at Z=2.65 facing -Y
    add_box(bm_box, (0.30, 0.24, 0.58), center=(0.0, -0.20, 2.65), bevel_width=0.015)
    box_obj = create_mesh_object("Traffic_Housing", bm_box, mat_box)
    apply_box_uv(box_obj, scale_u=1.2, scale_v=1.2)
    parts.append(box_obj)

    # Vehicle lenses (facing -X)
    for name, ly, mat_l in [("Red", -2.38, mat_red), ("Amber", -2.05, mat_amber), ("Green", -1.72, mat_green)]:
        bm_l = bmesh.new()
        add_cylinder(bm_l, radius1=0.10, radius2=0.10, depth=0.04, segments=14, center=(-0.145, ly, 5.15), rot=(0, math.pi * 0.5, 0))
        parts.append(create_mesh_object(f"Traffic_Lens_{name}", bm_l, mat_l, smooth=True))

    # Pedestrian signal lenses (facing -Y)
    bm_pr = bmesh.new()
    add_box(bm_pr, (0.18, 0.03, 0.18), center=(0.0, -0.325, 2.78))
    parts.append(create_mesh_object("Traffic_PedRed", bm_pr, mat_ped_red))

    bm_pg = bmesh.new()
    add_box(bm_pg, (0.18, 0.03, 0.18), center=(0.0, -0.325, 2.52))
    parts.append(create_mesh_object("Traffic_PedGreenOff", bm_pg, mat_red))

    return finalize_and_export(parts, "traffic_light", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 6. Vintage Fire Hydrant (소화전) - 0.78m tall
# ---------------------------------------------------------------------------
def build_fire_hydrant():
    clear_scene()
    parts = []

    mat_red = make_textured_material("Hydrant_VintageRed", "prop_hydrant_red.png", roughness=0.58, metallic=0.25)
    mat_iron = make_textured_material("Hydrant_ChainsCaps", "fence_vintage_iron.png", roughness=0.55, metallic=0.72)

    bm = bmesh.new()
    # Base flange
    add_cylinder(bm, radius1=0.18, radius2=0.17, depth=0.06, segments=12, center=(0, 0, 0.03))
    # Main barrel
    add_cylinder(bm, radius1=0.125, radius2=0.115, depth=0.56, segments=14, center=(0, 0, 0.34))
    # Upper collar & domed bonnet
    add_cylinder(bm, radius1=0.145, radius2=0.145, depth=0.05, segments=14, center=(0, 0, 0.62))
    add_icosphere(bm, radius=0.125, subdivisions=2, center=(0, 0, 0.65), scale=(1.0, 1.0, 0.78))
    # Side hose outlets (+/- X) & front steamer outlet (-Y)
    add_cylinder(bm, radius1=0.055, radius2=0.055, depth=0.34, segments=10, center=(0, 0, 0.48), rot=(0, math.pi * 0.5, 0))
    add_cylinder(bm, radius1=0.068, radius2=0.068, depth=0.18, segments=10, center=(0, -0.09, 0.44), rot=(math.pi * 0.5, 0, 0))
    h_obj = create_mesh_object("Hydrant_Body", bm, mat_red, smooth=True)
    apply_cylindrical_uv(h_obj, z_min=0.0, z_max=0.78, u_tiles=2.0)
    parts.append(h_obj)

    # Top pentagon operating nut & nozzle caps
    bm_cap = bmesh.new()
    add_cylinder(bm_cap, radius1=0.032, radius2=0.030, depth=0.06, segments=5, center=(0, 0, 0.75))
    for sx in (-0.18, 0.18):
        add_cylinder(bm_cap, radius1=0.062, radius2=0.058, depth=0.04, segments=8, center=(sx, 0, 0.48), rot=(0, math.pi * 0.5, 0))
    add_cylinder(bm_cap, radius1=0.075, radius2=0.070, depth=0.04, segments=8, center=(0, -0.18, 0.44), rot=(math.pi * 0.5, 0, 0))
    c_obj = create_mesh_object("Hydrant_Caps", bm_cap, mat_iron)
    apply_box_uv(c_obj, scale_u=2.0, scale_v=2.0)
    parts.append(c_obj)

    return finalize_and_export(parts, "fire_hydrant", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 7. Vintage Bollard (볼라드) - 0.80m tall
# ---------------------------------------------------------------------------
def build_bollard():
    clear_scene()
    parts = []

    mat_iron = make_textured_material("Bollard_VintageIron", "fence_vintage_iron.png", roughness=0.55, metallic=0.68)
    mat_hazard = make_textured_material("Bollard_VintageStripe", "pole_vintage_hazard.png", roughness=0.62)
    mat_stone = make_textured_material("Bollard_BaseStone", "fence_vintage_stone.png", roughness=0.88)

    bm_base = bmesh.new()
    add_cylinder(bm_base, radius1=0.13, radius2=0.12, depth=0.06, segments=14, center=(0, 0, 0.03))
    b_obj = create_mesh_object("Bollard_Base", bm_base, mat_stone)
    apply_box_uv(b_obj, scale_u=2.0, scale_v=2.0)
    parts.append(b_obj)

    bm_body = bmesh.new()
    add_cylinder(bm_body, radius1=0.082, radius2=0.078, depth=0.70, segments=16, center=(0, 0, 0.40))
    add_icosphere(bm_body, radius=0.078, subdivisions=2, center=(0, 0, 0.75), scale=(1.0, 1.0, 0.65))
    body_obj = create_mesh_object("Bollard_Body", bm_body, mat_iron, smooth=True)
    apply_cylindrical_uv(body_obj, z_min=0.0, z_max=0.80, u_tiles=1.5)
    parts.append(body_obj)

    bm_band = bmesh.new()
    add_cylinder(bm_band, radius1=0.083, radius2=0.083, depth=0.09, segments=16, center=(0, 0, 0.62))
    band_obj = create_mesh_object("Bollard_Band", bm_band, mat_hazard, smooth=True)
    apply_cylindrical_uv(band_obj, z_min=0.56, z_max=0.68, u_tiles=1.5)
    parts.append(band_obj)

    return finalize_and_export(parts, "bollard", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 8. Vintage Bus Stop Signpost (버스 정류장 표지판) - 2.55m tall
# ---------------------------------------------------------------------------
def build_bus_stop():
    clear_scene()
    parts = []

    mat_stone = make_textured_material("BusStop_Stone", "fence_vintage_stone.png", roughness=0.90)
    mat_pole = make_textured_material("BusStop_Pole", "pole_vintage_metal.png", roughness=0.52, metallic=0.72)
    mat_blue = make_textured_material("BusStop_BlueSign", "prop_bus_sign_blue.png", roughness=0.48, metallic=0.18)
    mat_cream = make_textured_material("BusStop_RouteBoard", "prop_vending_cream.png", roughness=0.58)
    mat_iron = make_textured_material("BusStop_Frame", "fence_vintage_iron.png", roughness=0.58, metallic=0.68)

    # Stone pedestal base
    bm_st = bmesh.new()
    add_box(bm_st, (0.34, 0.34, 0.14), center=(0, 0, 0.07), bevel_width=0.01)
    st_obj = create_mesh_object("BusStop_Base", bm_st, mat_stone)
    apply_box_uv(st_obj, scale_u=1.5, scale_v=1.5, z_range=(0.0, 0.14))
    parts.append(st_obj)

    # Vertical steel signpost
    bm_p = bmesh.new()
    add_cylinder(bm_p, radius1=0.042, radius2=0.038, depth=2.35, segments=12, center=(0, 0, 1.30))
    p_obj = create_mesh_object("BusStop_Pole", bm_p, mat_pole, smooth=True)
    apply_cylindrical_uv(p_obj, z_min=0.14, z_max=2.50, u_tiles=1.5)
    parts.append(p_obj)

    # Circular vintage blue bus sign at top (Z=2.32, facing -Y / +Y)
    bm_sign = bmesh.new()
    add_cylinder(bm_sign, radius1=0.26, radius2=0.26, depth=0.045, segments=20, center=(0, 0, 2.32), rot=(math.pi * 0.5, 0, 0))
    s_obj = create_mesh_object("BusStop_TopSign", bm_sign, mat_blue, smooth=True)
    apply_box_uv(s_obj, scale_u=1.8, scale_v=1.8)
    parts.append(s_obj)

    # Cream center bus icon plate on top sign + route timetable board at Z=1.45
    bm_cr = bmesh.new()
    add_box(bm_cr, (0.26, 0.052, 0.16), center=(0, 0, 2.32))
    add_box(bm_cr, (0.36, 0.058, 0.48), center=(0, 0, 1.45))
    cr_obj = create_mesh_object("BusStop_Panels", bm_cr, mat_cream)
    apply_box_uv(cr_obj, scale_u=1.8, scale_v=1.8)
    parts.append(cr_obj)

    # Rusted dark iron frame around timetable board
    bm_fr = bmesh.new()
    add_box(bm_fr, (0.42, 0.048, 0.54), center=(0, 0, 1.45), bevel_width=0.008)
    fr_obj = create_mesh_object("BusStop_BoardFrame", bm_fr, mat_iron)
    apply_box_uv(fr_obj, scale_u=1.5, scale_v=1.5)
    parts.append(fr_obj)

    return finalize_and_export(parts, "bus_stop", preserve_uvs=True)


# ---------------------------------------------------------------------------
# 9. Vintage Vending Machine (빈티지 자판기) - 1.05m x 0.72m x 1.85m
# ---------------------------------------------------------------------------
def build_vending_machine():
    clear_scene()
    parts = []

    mat_red = make_textured_material("Vending_VintageRed", "prop_hydrant_red.png", roughness=0.46, metallic=0.25)
    mat_cream = make_textured_material("Vending_VintageCream", "prop_vending_cream.png", roughness=0.52)
    mat_iron = make_textured_material("Vending_DarkIron", "fence_vintage_iron.png", roughness=0.56, metallic=0.68)
    mat_backlit = make_material("Vending_Backlit", (0.96, 0.94, 0.86), roughness=0.25, emission=(0.98, 0.94, 0.82), emission_strength=1.6)
    mat_can_a = make_material("Vending_CanRed", (0.85, 0.15, 0.14), roughness=0.32, metallic=0.4)
    mat_can_b = make_material("Vending_CanBlue", (0.14, 0.42, 0.82), roughness=0.32, metallic=0.4)
    mat_can_c = make_material("Vending_CanYellow", (0.92, 0.74, 0.14), roughness=0.32, metallic=0.4)
    mat_can_d = make_material("Vending_CanGreen", (0.16, 0.64, 0.30), roughness=0.32, metallic=0.4)

    # Main cabinet body (Z: 0.06 to 1.85)
    bm_cab = bmesh.new()
    add_box(bm_cab, (1.04, 0.70, 1.79), center=(0, 0, 0.955), bevel_width=0.018)
    cab_obj = create_mesh_object("Vending_Cabinet", bm_cab, mat_red)
    apply_box_uv(cab_obj, scale_u=0.75, scale_v=1.0, z_range=(0.06, 1.85))
    parts.append(cab_obj)

    # Base feet & front recessed chute / coin panel frame
    bm_iron = bmesh.new()
    for sx in (-0.42, 0.42):
        for sy in (-0.26, 0.26):
            add_box(bm_iron, (0.12, 0.12, 0.06), center=(sx, sy, 0.03))
    # Pickup dispenser chute cavity on front (-Y)
    add_box(bm_iron, (0.64, 0.06, 0.24), center=(-0.10, -0.34, 0.36), bevel_width=0.008)
    # Showcase window frame
    add_box(bm_iron, (0.88, 0.04, 0.68), center=(0.0, -0.345, 1.36))
    # Coin/bill slot bezel
    add_box(bm_iron, (0.20, 0.04, 0.30), center=(0.35, -0.345, 0.80))
    iron_obj = create_mesh_object("Vending_Trim", bm_iron, mat_iron)
    apply_box_uv(iron_obj, scale_u=1.5, scale_v=1.5)
    parts.append(iron_obj)

    # Cream retro front header & middle button panel
    bm_cr = bmesh.new()
    add_box(bm_cr, (0.94, 0.03, 0.14), center=(0.0, -0.35, 1.76))
    add_box(bm_cr, (0.64, 0.03, 0.22), center=(-0.10, -0.35, 0.84))
    cr_obj = create_mesh_object("Vending_CreamPanels", bm_cr, mat_cream)
    apply_box_uv(cr_obj, scale_u=1.4, scale_v=1.4)
    parts.append(cr_obj)

    # Backlit showcase display backing
    bm_bl = bmesh.new()
    add_box(bm_bl, (0.82, 0.02, 0.62), center=(0.0, -0.36, 1.36))
    parts.append(create_mesh_object("Vending_Backlit", bm_bl, mat_backlit))

    # 3 rows of colorful beverage cans inside showcase window
    can_mats = [mat_can_a, mat_can_b, mat_can_c, mat_can_d]
    can_bms = [bmesh.new() for _ in can_mats]
    for r_idx, cz in enumerate([1.15, 1.36, 1.56]):
        for c_idx in range(6):
            cx = -0.32 + c_idx * 0.128
            m_i = (r_idx * 2 + c_idx) % len(can_mats)
            add_cylinder(can_bms[m_i], radius1=0.034, radius2=0.034, depth=0.11, segments=10, center=(cx, -0.372, cz))
    for idx, cbm in enumerate(can_bms):
        parts.append(create_mesh_object(f"Vending_Cans_{idx}", cbm, can_mats[idx], smooth=True))

    return finalize_and_export(parts, "vending_machine", preserve_uvs=True)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main():
    builders = [
        ("vintage_sedan", build_vintage_sedan),
        ("vintage_blue_truck", build_vintage_blue_truck),
        ("vintage_fuel_tanker", build_vintage_fuel_tanker),
        ("park_bench", build_park_bench),
        ("traffic_light", build_traffic_light),
        ("fire_hydrant", build_fire_hydrant),
        ("bollard", build_bollard),
        ("bus_stop", build_bus_stop),
        ("vending_machine", build_vending_machine),
    ]

    print("=" * 64)
    print(f"Generating {len(builders)} vintage vehicles & street props into: {EXPORT_DIR}")
    print("=" * 64)

    for name, fn in builders:
        fn()

    print("=" * 64)
    print(f"Done! Successfully exported {len(builders)} new GLB files.")
    print("=" * 64)


if __name__ == "__main__":
    main()
