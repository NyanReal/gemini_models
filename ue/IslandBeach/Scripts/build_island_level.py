import math
import os
import random
import unreal

PROJECT_DIR = unreal.Paths.project_dir()
SOURCE_ART_DIR = os.path.normpath(os.path.join(PROJECT_DIR, "SourceArt"))

MESHES_PKG = "/Game/Island/Meshes"
MATS_PKG = "/Game/Island/Materials"
WATER_PKG = "/Game/Water"
MAPS_PKG = "/Game/Maps"
LEVEL_PATH = "/Game/Maps/L_Island"

LOG_PREFIX = "[IslandBuild]"


def log(msg):
    unreal.log(f"{LOG_PREFIX} {msg}")


def log_warn(msg):
    unreal.log_warning(f"{LOG_PREFIX} {msg}")


# ---------------------------------------------------------------------------
# Terrain math matching scripts/generate_island_meshes.py (meters -> cm)
# ---------------------------------------------------------------------------
def smoothstep(edge0, edge1, x):
    if edge1 == edge0:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def shoreline_radius_m(theta):
    return 22.0 + 3.0 * math.sin(3.0 * theta + 0.5) + 1.5 * math.sin(5.0 * theta + 1.3)


def approx_terrain_height_cm(x_cm, y_cm):
    x = x_cm / 100.0
    y = y_cm / 100.0
    r = math.hypot(x, y)
    theta = math.atan2(y, x)
    R = shoreline_radius_m(theta)
    d = r / R
    if d < 0.55:
        h = 1.2 + 4.5 * ((1.0 - d / 0.55) ** 1.5)
    elif d < 0.75:
        h = lerp(1.2, 0.6, smoothstep(0.55, 0.75, d))
    elif d < 1.0:
        h = lerp(0.6, 0.0, smoothstep(0.75, 1.0, d))
    elif d < 1.25:
        h = lerp(0.0, -1.5, smoothstep(1.0, 1.25, d))
    elif d < 1.8:
        h = lerp(-1.5, -6.0, smoothstep(1.25, 1.8, d))
    else:
        h = lerp(-6.0, -14.0, smoothstep(1.8, 3.0, d))
    return h * 100.0


def line_trace_terrain_z(world, x_cm, y_cm, ignored_actors=None):
    start = unreal.Vector(x_cm, y_cm, 5000.0)
    end = unreal.Vector(x_cm, y_cm, -5000.0)
    trace_channel = getattr(unreal.TraceTypeQuery, "ECC_VISIBILITY", unreal.TraceTypeQuery.TRACE_TYPE_QUERY1)
    hit = unreal.SystemLibrary.line_trace_single(
        world,
        start,
        end,
        trace_channel,
        True,
        ignored_actors or [],
        unreal.DrawDebugTrace.NONE,
        True,
    )
    if hit is not None:
        try:
            res = hit.to_tuple()
            if res[0]:
                return res[5].z
        except Exception:
            pass
    return approx_terrain_height_cm(x_cm, y_cm)


def look_at_rotator(from_loc, to_loc):
    return unreal.MathLibrary.find_look_at_rotation(from_loc, to_loc)


# ---------------------------------------------------------------------------
# 3a. Import FBX Meshes
# ---------------------------------------------------------------------------
def import_fbx_meshes():
    log("Step 3a: Importing FBX meshes...")
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    fbx_names = [
        "SM_IslandTerrain.fbx",
        "SM_PalmTree.fbx",
        "SM_Rock.fbx",
        "SM_ShoreFoam.fbx",
    ]
    tasks = []
    for fname in fbx_names:
        fpath = os.path.join(SOURCE_ART_DIR, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing FBX file: {fpath}")

        options = unreal.FbxImportUI()
        options.set_editor_property("import_mesh", True)
        options.set_editor_property("import_textures", False)
        options.set_editor_property("import_materials", False)
        options.set_editor_property("import_as_skeletal", False)
        options.set_editor_property("automated_import_should_detect_type", False)
        options.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_STATIC_MESH)

        sm_data = options.static_mesh_import_data
        sm_data.set_editor_property("combine_meshes", True)
        sm_data.set_editor_property("vertex_color_import_option", unreal.VertexColorImportOption.REPLACE)
        for prop_name in ("generate_lightmap_u_vs", "generate_lightmap_uvs"):
            try:
                sm_data.set_editor_property(prop_name, False)
                break
            except Exception:
                pass
        try:
            sm_data.set_editor_property("auto_generate_collision", True)
        except Exception:
            pass

        task = unreal.AssetImportTask()
        task.set_editor_property("filename", fpath)
        task.set_editor_property("destination_path", MESHES_PKG)
        task.set_editor_property("automated", True)
        task.set_editor_property("save", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("options", options)
        tasks.append(task)

    asset_tools.import_asset_tasks(tasks)

    imported = {}
    for fname in fbx_names:
        asset_name = os.path.splitext(fname)[0]
        asset_path = f"{MESHES_PKG}/{asset_name}"
        mesh = unreal.EditorAssetLibrary.load_asset(asset_path)
        if mesh is None:
            raise RuntimeError(f"Failed to load imported mesh: {asset_path}")
        bounds = mesh.get_bounds()
        origin = bounds.origin
        ext = bounds.box_extent
        log(f"  Loaded {asset_path} | Bounds Origin=({origin.x:.1f},{origin.y:.1f},{origin.z:.1f}) Extent=({ext.x:.1f},{ext.y:.1f},{ext.z:.1f})")
        if asset_name == "SM_IslandTerrain":
            try:
                body_setup = mesh.get_editor_property("body_setup")
                if body_setup is not None:
                    body_setup.set_editor_property(
                        "collision_trace_flag",
                        unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE,
                    )
                    log("  Enabled CTF_USE_COMPLEX_AS_SIMPLE on SM_IslandTerrain")
            except Exception as e:
                log_warn(f"  SM_IslandTerrain complex collision note: {e}")
        imported[asset_name] = mesh

    return imported


# ---------------------------------------------------------------------------
# 3b. Create Materials
# ---------------------------------------------------------------------------
def get_or_create_material(asset_name):
    asset_path = f"{MATS_PKG}/{asset_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        mat = unreal.EditorAssetLibrary.load_asset(asset_path)
        unreal.MaterialEditingLibrary.delete_all_material_expressions(mat)
    else:
        asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
        mat = asset_tools.create_asset(
            asset_name,
            MATS_PKG,
            unreal.Material,
            unreal.MaterialFactoryNew(),
        )
    return mat


def make_const3(mat, r, g, b, x, y):
    node = unreal.MaterialEditingLibrary.create_material_expression(
        mat, unreal.MaterialExpressionConstant3Vector, x, y
    )
    node.set_editor_property("constant", unreal.LinearColor(r, g, b, 1.0))
    return node


def make_const1(mat, val, x, y):
    node = unreal.MaterialEditingLibrary.create_material_expression(
        mat, unreal.MaterialExpressionConstant, x, y
    )
    node.set_editor_property("r", float(val))
    return node


def make_lerp(mat, a_node, b_node, alpha_node, alpha_out, x, y):
    lerp_node = unreal.MaterialEditingLibrary.create_material_expression(
        mat, unreal.MaterialExpressionLinearInterpolate, x, y
    )
    unreal.MaterialEditingLibrary.connect_material_expressions(a_node, "", lerp_node, "A")
    unreal.MaterialEditingLibrary.connect_material_expressions(b_node, "", lerp_node, "B")
    unreal.MaterialEditingLibrary.connect_material_expressions(alpha_node, alpha_out, lerp_node, "Alpha")
    return lerp_node


def make_mul(mat, a_node, a_out, b_node, b_out, x, y):
    mul = unreal.MaterialEditingLibrary.create_material_expression(
        mat, unreal.MaterialExpressionMultiply, x, y
    )
    unreal.MaterialEditingLibrary.connect_material_expressions(a_node, a_out, mul, "A")
    unreal.MaterialEditingLibrary.connect_material_expressions(b_node, b_out, mul, "B")
    return mul


def make_add(mat, a_node, a_out, b_node, b_out, x, y):
    add = unreal.MaterialEditingLibrary.create_material_expression(
        mat, unreal.MaterialExpressionAdd, x, y
    )
    unreal.MaterialEditingLibrary.connect_material_expressions(a_node, a_out, add, "A")
    unreal.MaterialEditingLibrary.connect_material_expressions(b_node, b_out, add, "B")
    return add


def create_materials(meshes):
    log("Step 3b: Creating materials...")
    mel = unreal.MaterialEditingLibrary

    # 1. M_IslandTerrain
    m_terrain = get_or_create_material("M_IslandTerrain")
    vcolor = mel.create_material_expression(m_terrain, unreal.MaterialExpressionVertexColor, -900, 0)

    c_dry_sand = make_const3(m_terrain, 0.76, 0.64, 0.45, -700, -400)
    c_wet_sand = make_const3(m_terrain, 0.40, 0.33, 0.24, -700, -250)
    c_grass = make_const3(m_terrain, 0.16, 0.32, 0.07, -700, -100)
    c_rock = make_const3(m_terrain, 0.30, 0.28, 0.26, -700, 50)

    l1 = make_lerp(m_terrain, c_dry_sand, c_wet_sand, vcolor, "G", -450, -300)
    l2 = make_lerp(m_terrain, l1, c_grass, vcolor, "R", -250, -200)
    l3 = make_lerp(m_terrain, l2, c_rock, vcolor, "B", -50, -150)

    # World-space noise variation (+/- 10%)
    wpos = mel.create_material_expression(m_terrain, unreal.MaterialExpressionWorldPosition, -700, 260)
    noise_node = mel.create_material_expression(m_terrain, unreal.MaterialExpressionNoise, -480, 260)
    try:
        noise_node.set_editor_property("scale", 0.02)
        noise_node.set_editor_property("levels", 3)
        noise_node.set_editor_property("output_min", 0.90)
        noise_node.set_editor_property("output_max", 1.10)
    except Exception as e:
        log_warn(f"Noise property set note: {e}")
    mel.connect_material_expressions(wpos, "", noise_node, "Position")

    color_varied = make_mul(m_terrain, l3, "", noise_node, "", 160, -100)
    mel.connect_material_property(color_varied, "", unreal.MaterialProperty.MP_BASE_COLOR)

    # Roughness blend: dry 0.9 -> wet 0.35 -> grass 0.8 -> rock 0.7
    r_dry = make_const1(m_terrain, 0.90, -700, 450)
    r_wet = make_const1(m_terrain, 0.35, -700, 530)
    r_grass = make_const1(m_terrain, 0.80, -700, 610)
    r_rock = make_const1(m_terrain, 0.70, -700, 690)

    rl1 = make_lerp(m_terrain, r_dry, r_wet, vcolor, "G", -450, 480)
    rl2 = make_lerp(m_terrain, rl1, r_grass, vcolor, "R", -250, 530)
    rl3 = make_lerp(m_terrain, rl2, r_rock, vcolor, "B", -50, 580)
    mel.connect_material_property(rl3, "", unreal.MaterialProperty.MP_ROUGHNESS)

    mel.recompile_material(m_terrain)
    unreal.EditorAssetLibrary.save_loaded_asset(m_terrain)

    # 2. M_PalmTrunk
    m_trunk = get_or_create_material("M_PalmTrunk")
    mel.connect_material_property(make_const3(m_trunk, 0.25, 0.17, 0.10, -300, -50), "", unreal.MaterialProperty.MP_BASE_COLOR)
    mel.connect_material_property(make_const1(m_trunk, 0.85, -300, 100), "", unreal.MaterialProperty.MP_ROUGHNESS)
    mel.recompile_material(m_trunk)
    unreal.EditorAssetLibrary.save_loaded_asset(m_trunk)

    # 3. M_PalmLeaves
    m_leaves = get_or_create_material("M_PalmLeaves")
    m_leaves.set_editor_property("two_sided", True)
    mel.connect_material_property(make_const3(m_leaves, 0.10, 0.30, 0.05, -300, -50), "", unreal.MaterialProperty.MP_BASE_COLOR)
    mel.connect_material_property(make_const1(m_leaves, 0.55, -300, 100), "", unreal.MaterialProperty.MP_ROUGHNESS)
    mel.recompile_material(m_leaves)
    unreal.EditorAssetLibrary.save_loaded_asset(m_leaves)

    # 4. M_Rock
    m_rock = get_or_create_material("M_Rock")
    mel.connect_material_property(make_const3(m_rock, 0.30, 0.29, 0.27, -300, -50), "", unreal.MaterialProperty.MP_BASE_COLOR)
    mel.connect_material_property(make_const1(m_rock, 0.78, -300, 100), "", unreal.MaterialProperty.MP_ROUGHNESS)
    mel.recompile_material(m_rock)
    unreal.EditorAssetLibrary.save_loaded_asset(m_rock)

    # 5. M_ShoreFoam (Translucent, Surface TranslucencyVolume)
    m_foam = get_or_create_material("M_ShoreFoam")
    m_foam.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
    try:
        m_foam.set_editor_property("translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_SURFACE)
    except Exception as e:
        log_warn(f"Translucency mode note: {e} | available={dir(unreal.TranslucencyLightingMode)}")

    mel.connect_material_property(make_const3(m_foam, 0.95, 0.97, 1.0, -300, -350), "", unreal.MaterialProperty.MP_BASE_COLOR)
    mel.connect_material_property(make_const1(m_foam, 0.45, -300, -200), "", unreal.MaterialProperty.MP_ROUGHNESS)

    # Two panners + Noise for organic panning foam
    texcoord = mel.create_material_expression(m_foam, unreal.MaterialExpressionTextureCoordinate, -1100, 0)
    panner1 = mel.create_material_expression(m_foam, unreal.MaterialExpressionPanner, -900, -80)
    panner1.set_editor_property("speed_x", 0.05)
    panner1.set_editor_property("speed_y", 0.14)
    mel.connect_material_expressions(texcoord, "", panner1, "Coordinate")

    panner2 = mel.create_material_expression(m_foam, unreal.MaterialExpressionPanner, -900, 120)
    panner2.set_editor_property("speed_x", -0.04)
    panner2.set_editor_property("speed_y", -0.10)
    mel.connect_material_expressions(texcoord, "", panner2, "Coordinate")

    zero_c = make_const1(m_foam, 0.0, -900, 260)
    app1 = mel.create_material_expression(m_foam, unreal.MaterialExpressionAppendVector, -720, -80)
    mel.connect_material_expressions(panner1, "", app1, "A")
    mel.connect_material_expressions(zero_c, "", app1, "B")

    app2 = mel.create_material_expression(m_foam, unreal.MaterialExpressionAppendVector, -720, 120)
    mel.connect_material_expressions(panner2, "", app2, "A")
    mel.connect_material_expressions(zero_c, "", app2, "B")

    n1 = mel.create_material_expression(m_foam, unreal.MaterialExpressionNoise, -540, -80)
    n1.set_editor_property("scale", 6.0)
    n1.set_editor_property("levels", 3)
    n1.set_editor_property("output_min", 0.0)
    n1.set_editor_property("output_max", 1.0)
    mel.connect_material_expressions(app1, "", n1, "Position")

    n2 = mel.create_material_expression(m_foam, unreal.MaterialExpressionNoise, -540, 120)
    n2.set_editor_property("scale", 11.0)
    n2.set_editor_property("levels", 2)
    n2.set_editor_property("output_min", 0.0)
    n2.set_editor_property("output_max", 1.0)
    mel.connect_material_expressions(app2, "", n2, "Position")

    noise_mul = make_mul(m_foam, n1, "", n2, "", -360, 20)

    # Band fade: sin(pi * V)
    mask_v = mel.create_material_expression(m_foam, unreal.MaterialExpressionComponentMask, -900, 380)
    mask_v.set_editor_property("r", False)
    mask_v.set_editor_property("g", True)
    mask_v.set_editor_property("b", False)
    mask_v.set_editor_property("a", False)
    mel.connect_material_expressions(texcoord, "", mask_v, "Input")

    c_pi = make_const1(m_foam, math.pi, -900, 500)
    v_pi = make_mul(m_foam, mask_v, "", c_pi, "", -720, 420)
    sin_band = mel.create_material_expression(m_foam, unreal.MaterialExpressionSine, -540, 420)
    try:
        sin_band.set_editor_property("period", 2.0 * math.pi)
    except Exception:
        pass
    mel.connect_material_expressions(v_pi, "", sin_band, "Input")

    # DepthFade(30)
    dfade = mel.create_material_expression(m_foam, unreal.MaterialExpressionDepthFade, -540, 580)
    c_df_dist = make_const1(m_foam, 30.0, -720, 620)
    mel.connect_material_expressions(c_df_dist, "", dfade, "FadeDistance")

    op1 = make_mul(m_foam, noise_mul, "", sin_band, "", -200, 180)
    op2 = make_mul(m_foam, op1, "", dfade, "", -40, 280)
    op_final = make_mul(m_foam, op2, "", make_const1(m_foam, 0.8, -200, 360), "", 120, 280)
    mel.connect_material_property(op_final, "", unreal.MaterialProperty.MP_OPACITY)

    # WPO: Z = sin(Time * 0.8 + V * 3) * 4cm
    time_node = mel.create_material_expression(m_foam, unreal.MaterialExpressionTime, -900, 740)
    t_mul = make_mul(m_foam, time_node, "", make_const1(m_foam, 0.8, -900, 840), "", -720, 760)
    v_mul3 = make_mul(m_foam, mask_v, "", make_const1(m_foam, 3.0, -900, 920), "", -720, 880)
    phase = make_add(m_foam, t_mul, "", v_mul3, "", -540, 800)

    sin_wpo = mel.create_material_expression(m_foam, unreal.MaterialExpressionSine, -380, 800)
    try:
        sin_wpo.set_editor_property("period", 2.0 * math.pi)
    except Exception:
        pass
    mel.connect_material_expressions(phase, "", sin_wpo, "Input")

    z_off = make_mul(m_foam, sin_wpo, "", make_const1(m_foam, 4.0, -380, 900), "", -220, 820)
    app_xy = mel.create_material_expression(m_foam, unreal.MaterialExpressionAppendVector, -220, 700)
    c_zero_xy = make_const1(m_foam, 0.0, -380, 700)
    mel.connect_material_expressions(c_zero_xy, "", app_xy, "A")
    mel.connect_material_expressions(c_zero_xy, "", app_xy, "B")

    app_xyz = mel.create_material_expression(m_foam, unreal.MaterialExpressionAppendVector, -40, 760)
    mel.connect_material_expressions(app_xy, "", app_xyz, "A")
    mel.connect_material_expressions(z_off, "", app_xyz, "B")
    mel.connect_material_property(app_xyz, "", unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)

    mel.recompile_material(m_foam)
    unreal.EditorAssetLibrary.save_loaded_asset(m_foam)

    # Assign materials to mesh slots
    assign_mesh_materials(meshes["SM_IslandTerrain"], {"M_IslandTerrain": m_terrain}, default_mat=m_terrain)
    assign_mesh_materials(meshes["SM_PalmTree"], {"Trunk": m_trunk, "Leaves": m_leaves})
    assign_mesh_materials(meshes["SM_Rock"], {"M_Rock": m_rock}, default_mat=m_rock)
    assign_mesh_materials(meshes["SM_ShoreFoam"], {"M_ShoreFoam": m_foam}, default_mat=m_foam)

    return {
        "terrain": m_terrain,
        "trunk": m_trunk,
        "leaves": m_leaves,
        "rock": m_rock,
        "foam": m_foam,
    }


def assign_mesh_materials(mesh, slot_map, default_mat=None):
    mats = mesh.get_editor_property("static_materials")
    for i, sm_mat in enumerate(mats):
        slot_name = str(sm_mat.material_slot_name)
        chosen = None
        for k, v in slot_map.items():
            if k.lower() in slot_name.lower():
                chosen = v
                break
        if chosen is None and default_mat is not None:
            chosen = default_mat
        if chosen is not None:
            mesh.set_material(i, chosen)
            log(f"  Assigned {chosen.get_name()} to {mesh.get_name()} slot[{i}] ({slot_name})")
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)


# ---------------------------------------------------------------------------
# 3c. Water Assets & Tropical Ocean Setup
# ---------------------------------------------------------------------------
def setup_water_assets():
    log("Step 3c: Creating MI_Ocean_Tropical and GW_Tropical...")
    mel = unreal.MaterialEditingLibrary
    eal = unreal.EditorAssetLibrary
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()

    # 1. Material Instance from /Water/Materials/WaterSurface/Water_Material_Ocean
    parent_ocean_mat = eal.load_asset("/Water/Materials/WaterSurface/Water_Material_Ocean")
    if parent_ocean_mat is None:
        raise RuntimeError("Could not load /Water/Materials/WaterSurface/Water_Material_Ocean")

    mi_path = f"{WATER_PKG}/MI_Ocean_Tropical"
    if eal.does_asset_exist(mi_path):
        mi_ocean = eal.load_asset(mi_path)
    else:
        mi_factory = unreal.MaterialInstanceConstantFactoryNew()
        mi_ocean = asset_tools.create_asset(
            "MI_Ocean_Tropical", WATER_PKG, unreal.MaterialInstanceConstant, mi_factory
        )
    mel.set_material_instance_parent(mi_ocean, parent_ocean_mat)

    scalar_names = [str(n) for n in mel.get_scalar_parameter_names(parent_ocean_mat)]
    vector_names = [str(n) for n in mel.get_vector_parameter_names(parent_ocean_mat)]
    log(f"  Water_Material_Ocean scalar params ({len(scalar_names)}): {scalar_names}")
    log(f"  Water_Material_Ocean vector params ({len(vector_names)}): {vector_names}")

    # Log defaults and tune only matching keywords
    for pname in vector_names:
        lname = pname.lower()
        try:
            default_val = mel.get_material_instance_vector_parameter_value(mi_ocean, pname)
            log(f"    Vector param '{pname}' default = ({default_val.r:.4f}, {default_val.g:.4f}, {default_val.b:.4f}, {default_val.a:.4f})")
        except Exception:
            default_val = None

        if "absorption" in lname:
            # UE5 Water Absorption RGB = absorption distance (cm), A = falloff/scale.
            # Short red distance, long green/blue -> clear tropical turquoise shallows, deep blue ocean.
            val = unreal.LinearColor(28.0, 340.0, 640.0, 4.5)
            mel.set_material_instance_vector_parameter_value(mi_ocean, pname, val)
            log(f"    -> Tuned vector '{pname}' = {val}")
        elif "scattering" in lname and "foam" not in lname:
            val = unreal.LinearColor(0.0, 0.35, 0.30, 0.55)
            mel.set_material_instance_vector_parameter_value(mi_ocean, pname, val)
            log(f"    -> Tuned vector '{pname}' = {val}")
        elif "foam scattering" in lname:
            val = unreal.LinearColor(0.92, 0.98, 1.0, 5.0)
            mel.set_material_instance_vector_parameter_value(mi_ocean, pname, val)
            log(f"    -> Tuned vector '{pname}' = {val}")

    for pname in scalar_names:
        lname = pname.lower()
        try:
            default_val = mel.get_material_instance_scalar_parameter_value(mi_ocean, pname)
            log(f"    Scalar param '{pname}' default = {default_val:.4f}")
        except Exception:
            default_val = None

        if "water" in lname and "roughness" in lname:
            new_val = 0.05 if "fresnel" in lname else 0.025
            mel.set_material_instance_scalar_parameter_value(mi_ocean, pname, new_val)
            log(f"    -> Tuned scalar '{pname}' = {new_val}")
        elif "water" in lname and "specular" in lname:
            new_val = 0.65
            mel.set_material_instance_scalar_parameter_value(mi_ocean, pname, new_val)
            log(f"    -> Tuned scalar '{pname}' = {new_val}")
        elif lname in ("foam opacity", "foam boost"):
            base = default_val if (default_val is not None and default_val > 0.0) else 1.0
            new_val = min(base * 1.35, base + 0.35)
            mel.set_material_instance_scalar_parameter_value(mi_ocean, pname, new_val)
            log(f"    -> Tuned scalar '{pname}' = {new_val}")

    mel.update_material_instance(mi_ocean)
    eal.save_loaded_asset(mi_ocean)

    # 2. Gerstner Waves duplicate /Water/Waves/GerstnerWaves_Ocean -> /Game/Water/GW_Tropical
    gw_path = f"{WATER_PKG}/GW_Tropical"
    if eal.does_asset_exist(gw_path):
        eal.delete_asset(gw_path)
    gw_asset = eal.duplicate_asset("/Water/Waves/GerstnerWaves_Ocean", gw_path)
    if gw_asset is None:
        raise RuntimeError("Failed to duplicate /Water/Waves/GerstnerWaves_Ocean")

    try:
        inner_waves = unreal.find_object(gw_asset, "GerstnerWaterWaves_0")
        log(f"  GW_Tropical subobject = {inner_waves}")
        if inner_waves is not None:
            # Create a fresh generator object so assigning it triggers RecomputeWaves
            gen = unreal.new_object(unreal.GerstnerWaterWaveGeneratorSimple, outer=inner_waves)
            wave_props = {
                "num_waves": 16,
                "min_wavelength": 300.0,
                "max_wavelength": 3500.0,
                "wavelength_falloff": 2.0,
                "min_amplitude": 1.0,
                "max_amplitude": 12.0,
                "amplitude_falloff": 3.0,
                "wind_angle_deg": 45.0,
                "direction_angular_spread_deg": 60.0,
                "small_wave_steepness": 0.4,
                "large_wave_steepness": 0.2,
                "steepness_falloff": 1.0,
            }
            for k, v in wave_props.items():
                try:
                    gen.set_editor_property(k, v)
                    log(f"    Set generator.{k} = {v}")
                except Exception as ex:
                    log_warn(f"    Could not set generator.{k}: {ex}")
            inner_waves.set_editor_property("gerstner_wave_generator", gen)
            log(f"  GW_Tropical max_wave_height={inner_waves.get_editor_property('max_wave_height'):.1f}cm")
    except Exception as ex:
        log_warn(f"  Gerstner wave generator setup note: {ex}")

    eal.save_loaded_asset(gw_asset)
    return mi_ocean, gw_asset


# ---------------------------------------------------------------------------
# 3c/3d. Spawn Actors & Lighting
# ---------------------------------------------------------------------------
def build_level(meshes, mi_ocean, gw_asset):
    log("Step 3e-1: Preparing clean non-partitioned level L_Island...")
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    ues = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    eal = unreal.EditorAssetLibrary

    cur_world = ues.get_editor_world()
    if eal.does_asset_exist(LEVEL_PATH):
        if cur_world is None or cur_world.get_name() != "L_Island":
            les.load_level(LEVEL_PATH)
        else:
            log("  L_Island already active; skipping load_level")
        removed = 0
        for act in list(eas.get_all_level_actors()):
            cname = act.get_class().get_name()
            if cname in ("WorldSettings", "Brush", "AbstractNavData", "RecastNavMesh"):
                continue
            eas.destroy_actor(act)
            removed += 1
        log(f"  Cleared {removed} existing actors in {LEVEL_PATH}")
    else:
        try:
            created = les.new_level(LEVEL_PATH, is_partitioned_world=False)
        except TypeError:
            created = les.new_level(LEVEL_PATH)
        log(f"  new_level returned {created}")

    # 1. WaterZone
    log("Step 3c-1: Spawning WaterZone...")
    water_zone = eas.spawn_actor_from_class(unreal.WaterZone, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    try:
        water_zone.set_editor_property("zone_extent", unreal.Vector2D(60000.0, 60000.0))
        log("  Set WaterZone.zone_extent = (60000, 60000)")
    except Exception as e:
        log_warn(f"  WaterZone.zone_extent note: {e}")
    try:
        water_mesh = water_zone.get_editor_property("water_mesh")
        if water_mesh is not None:
            water_mesh.set_editor_property("far_distance_mesh_extent", 400000.0)
            far_mat = unreal.EditorAssetLibrary.load_asset("/Water/Materials/WaterSurface/Water_FarMesh")
            if far_mat is not None:
                water_mesh.set_editor_property("far_distance_material", far_mat)
            log("  Configured WaterMesh far_distance_mesh_extent=400000 and Water_FarMesh material")
    except Exception as e:
        log_warn(f"  WaterZone.water_mesh note: {e}")

    # 2. WaterBodyOcean
    log("Step 3c-2: Spawning WaterBodyOcean...")
    ocean = eas.spawn_actor_from_class(unreal.WaterBodyOcean, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))

    # Spline: 8 points on circle radius 3500cm, closed loop
    try:
        spline = ocean.get_water_spline()
        spline.clear_spline_points(False)
        num_pts = 8
        radius_cm = 3500.0
        for i in range(num_pts):
            ang = 2.0 * math.pi * i / num_pts
            px = radius_cm * math.cos(ang)
            py = radius_cm * math.sin(ang)
            spline.add_spline_point(unreal.Vector(px, py, 0.0), unreal.SplineCoordinateSpace.WORLD, False)
        spline.set_closed_loop(True, False)
        spline.update_spline()
        log("  Configured WaterBodyOcean spline (8 pts, R=3500cm, closed loop)")
    except Exception as e:
        log_warn(f"  WaterBodyOcean spline note: {e}")

    # Set waves using GerstnerWaterWaves owned by WaterBodyOcean, matching GW_Tropical settings
    try:
        gw_inst = unreal.new_object(unreal.GerstnerWaterWaves, outer=ocean)
        src_waves = unreal.find_object(gw_asset, "GerstnerWaterWaves_0")
        src_gen = src_waves.get_editor_property("gerstner_wave_generator") if src_waves else None
        gen_inst = unreal.new_object(unreal.GerstnerWaterWaveGeneratorSimple, outer=gw_inst)
        copy_props = [
            "num_waves", "seed", "randomness",
            "min_wavelength", "max_wavelength", "wavelength_falloff",
            "min_amplitude", "max_amplitude", "amplitude_falloff",
            "wind_angle_deg", "direction_angular_spread_deg",
            "small_wave_steepness", "large_wave_steepness", "steepness_falloff",
        ]
        for k in copy_props:
            try:
                if src_gen is not None:
                    gen_inst.set_editor_property(k, src_gen.get_editor_property(k))
            except Exception:
                pass
        gw_inst.set_editor_property("gerstner_wave_generator", gen_inst)
        ocean.set_water_waves(gw_inst)
        log(f"  Assigned GerstnerWaterWaves to WaterBodyOcean (max_wave_height={gw_inst.get_editor_property('max_wave_height'):.1f}cm)")
    except Exception as e:
        log_warn(f"  GerstnerWaterWaves assignment note: {e}")

    # Set extents & water material on WaterBodyOceanComponent
    try:
        wb_comp = ocean.get_water_body_component()
        wb_comp.set_editor_property("ocean_extents", unreal.Vector2D(60000.0, 60000.0))
        wb_comp.set_editor_property("collision_extents", unreal.Vector(60000.0, 60000.0, 2000.0))
        wb_comp.set_water_material(mi_ocean)
        log("  Configured WaterBodyOceanComponent extents (60000x60000) and MI_Ocean_Tropical")
    except Exception as e:
        log_warn(f"  WaterBodyOceanComponent note: {e}")

    try:
        ocean.on_water_body_changed(True, True)
    except Exception:
        pass

    # 3. Island Static Meshes
    log("Step 3c-3: Spawning Island Terrain, ShoreFoam, Palms, Rocks...")
    sm_terrain = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    sm_terrain.static_mesh_component.set_static_mesh(meshes["SM_IslandTerrain"])
    sm_terrain.set_actor_label("IslandTerrain")

    sm_foam = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    sm_foam.static_mesh_component.set_static_mesh(meshes["SM_ShoreFoam"])
    sm_foam.static_mesh_component.set_cast_shadow(False)
    sm_foam.set_actor_label("ShoreFoam")

    ues = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    world = ues.get_editor_world() if hasattr(ues, "get_editor_world") else unreal.EditorLevelLibrary.get_editor_world()
    rng = random.Random(2026)

    ignored = [ocean, water_zone, sm_foam]

    # 6 Palm trees around d ~ 0.6..0.8 (radius ~1400..1800cm)
    palm_angles = [0.3, 1.35, 2.35, 3.4, 4.45, 5.45]
    for idx, theta in enumerate(palm_angles):
        d = rng.uniform(0.60, 0.78)
        r_cm = d * shoreline_radius_m(theta) * 100.0
        px = r_cm * math.cos(theta)
        py = r_cm * math.sin(theta)
        pz = line_trace_terrain_z(world, px, py, ignored_actors=ignored) - 10.0
        rot = unreal.Rotator(
            pitch=rng.uniform(-6.0, 6.0),
            yaw=rng.uniform(0.0, 360.0),
            roll=rng.uniform(-6.0, 6.0),
        )
        sc = rng.uniform(0.85, 1.18)
        palm = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(px, py, pz), rot)
        palm.static_mesh_component.set_static_mesh(meshes["SM_PalmTree"])
        palm.set_actor_scale3d(unreal.Vector(sc, sc, sc))
        palm.set_actor_label(f"PalmTree_{idx+1}")
        log(f"  Spawned PalmTree_{idx+1} at ({px:.0f}, {py:.0f}, {pz:.0f}) scale={sc:.2f}")

    # 10 Rocks: some near shoreline / half submerged, some inland
    rock_specs = [
        (0.98, 0.8),
        (1.06, 1.6),
        (1.02, 2.5),
        (1.10, 3.7),
        (0.95, 4.8),
        (1.04, 5.7),
        (0.45, 0.4),
        (0.55, 2.1),
        (0.35, 3.9),
        (0.62, 5.1),
    ]
    for idx, (d_val, theta) in enumerate(rock_specs):
        r_cm = d_val * shoreline_radius_m(theta) * 100.0
        rx = r_cm * math.cos(theta)
        ry = r_cm * math.sin(theta)
        rz = line_trace_terrain_z(world, rx, ry, ignored_actors=ignored) - 15.0
        rot = unreal.Rotator(
            pitch=rng.uniform(-15.0, 15.0),
            yaw=rng.uniform(0.0, 360.0),
            roll=rng.uniform(-15.0, 15.0),
        )
        sc_xy = rng.uniform(0.9, 2.2)
        sc_z = sc_xy * rng.uniform(0.65, 1.1)
        rock = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(rx, ry, rz), rot)
        rock.static_mesh_component.set_static_mesh(meshes["SM_Rock"])
        rock.set_actor_scale3d(unreal.Vector(sc_xy, sc_xy, sc_z))
        rock.set_actor_label(f"IslandRock_{idx+1}")

    # 4. Step 3d: Lighting & Atmosphere
    log("Step 3d: Spawning Lighting, Sky, Fog, PostProcess, Cameras...")
    sun = eas.spawn_actor_from_class(
        unreal.DirectionalLight,
        unreal.Vector(0, 0, 2000),
        unreal.Rotator(pitch=-35.0, yaw=135.0, roll=0.0),
    )
    sun.set_actor_label("SunLight")
    sun_comp = sun.light_component
    sun_comp.set_editor_property("intensity", 10.0)
    try:
        sun_comp.set_editor_property("atmosphere_sun_light", True)
    except Exception:
        pass

    sky_atmo = eas.spawn_actor_from_class(unreal.SkyAtmosphere, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    sky_atmo.set_actor_label("SkyAtmosphere")

    sky_light = eas.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0, 0, 1500), unreal.Rotator(0, 0, 0))
    sky_light.set_actor_label("SkyLight")
    try:
        sky_light.light_component.set_editor_property("real_time_capture", True)
    except Exception as e:
        log_warn(f"SkyLight real_time_capture note: {e}")

    cloud = eas.spawn_actor_from_class(unreal.VolumetricCloud, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    cloud.set_actor_label("VolumetricCloud")

    fog = eas.spawn_actor_from_class(unreal.ExponentialHeightFog, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    fog.set_actor_label("HeightFog")
    try:
        fog.component.set_editor_property("fog_density", 0.005)
    except Exception as e:
        log_warn(f"Fog density note: {e}")

    ppv = eas.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    ppv.set_actor_label("GlobalPostProcess")
    ppv.set_editor_property("unbound", True)
    try:
        pp_settings = ppv.get_editor_property("settings")
        pp_settings.set_editor_property("override_auto_exposure_bias", True)
        pp_settings.set_editor_property("auto_exposure_bias", 0.2)
        pp_settings.set_editor_property("override_bloom_intensity", True)
        pp_settings.set_editor_property("bloom_intensity", 0.35)
        ppv.set_editor_property("settings", pp_settings)
    except Exception as e:
        log_warn(f"PostProcess settings note: {e}")

    # PlayerStart near beach looking at island and water
    ps_loc = unreal.Vector(-2600.0, 0.0, 100.0)
    ps_rot = look_at_rotator(ps_loc, unreal.Vector(0.0, 0.0, 150.0))
    pstart = eas.spawn_actor_from_class(unreal.PlayerStart, ps_loc, ps_rot)
    pstart.set_actor_label("PlayerStart")

    # CineCameraActor "ShowcaseCam" at low beach angle (~1.5m above water) looking obliquely at shoreline & island
    cam_loc = unreal.Vector(-2850.0, -1500.0, 160.0)
    cam_rot = look_at_rotator(cam_loc, unreal.Vector(-400.0, 150.0, 120.0))
    cam = eas.spawn_actor_from_class(unreal.CineCameraActor, cam_loc, cam_rot)
    cam.set_actor_label("ShowcaseCam")

    # Save level and all assets
    log("Step 3e-2: Saving level and /Game directory...")
    les.save_current_level()
    unreal.EditorAssetLibrary.save_directory("/Game", only_if_is_dirty=False, recursive=True)
    log("Build complete!")


def main():
    try:
        meshes = import_fbx_meshes()
        create_materials(meshes)
        mi_ocean, gw_asset = setup_water_assets()
        build_level(meshes, mi_ocean, gw_asset)
    except Exception as exc:
        unreal.log_error(f"{LOG_PREFIX} Fatal error: {exc}")
        import traceback
        unreal.log_error(traceback.format_exc())
    finally:
        log("Requesting editor quit...")
        unreal.SystemLibrary.quit_editor()


if __name__ == "__main__":
    main()
