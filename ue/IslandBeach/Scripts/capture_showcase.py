import os
import time
import unreal

LOG_PREFIX = "[IslandCapture]"
MAX_WAIT_SECONDS = 1200.0  # 20 minutes max
LEVEL_PATH = "/Game/Maps/L_Island"


def log(msg):
    unreal.log(f"{LOG_PREFIX} {msg}")


def look_at(from_vec, to_vec):
    return unreal.MathLibrary.find_look_at_rotation(from_vec, to_vec)


def is_shader_compiling_in_log(log_path):
    """Heuristic: check recent tail of IslandBeach.log for active shader compilation."""
    if not os.path.exists(log_path):
        return False
    try:
        size = os.path.getsize(log_path)
        read_bytes = min(size, 16384)
        with open(log_path, "rb") as f:
            if size > read_bytes:
                f.seek(-read_bytes, os.SEEK_END)
            tail = f.read().decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        recent = lines[-30:]
        for ln in reversed(recent):
            low = ln.lower()
            if "finished compiling" in low or "0 shaders remaining" in low:
                return False
            if "shader" in low and ("compiling" in low or "remaining" in low or "jobs" in low):
                return True
    except Exception:
        pass
    return False


def main():
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    ues = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)

    log(f"Loading level {LEVEL_PATH}...")
    les.load_level(LEVEL_PATH)

    log_dir = unreal.Paths.project_log_dir()
    log_path = os.path.join(log_dir, "IslandBeach.log")

    # Camera shots: (name, trigger_sec, loc, target)
    shots = [
        (
            "beach_low",
            90.0,
            unreal.Vector(-2850.0, -1500.0, 160.0),
            unreal.Vector(-400.0, 150.0, 120.0),
        ),
        (
            "aerial",
            180.0,
            unreal.Vector(-5000.0, -5000.0, 3000.0),
            unreal.Vector(0.0, 0.0, 100.0),
        ),
        (
            "underwater",
            270.0,
            unreal.Vector(-3000.0, 0.0, -150.0),
            unreal.Vector(0.0, 0.0, -50.0),
        ),
    ]

    state = {
        "start_time": time.monotonic(),
        "shot_index": 0,
        "phase": "scheduled",  # scheduled -> wait_shaders -> final_shot -> quitting -> done
        "last_log_check": 0.0,
        "final_shot_time": 0.0,
        "handle": None,
        "saw_compiling": False,
        "pending_final_shots": [],
    }

    def take_shot(name, loc, target):
        rot = look_at(loc, target)
        ues.set_level_viewport_camera_info(loc, rot)
        world = ues.get_editor_world()
        unreal.SystemLibrary.execute_console_command(world, "HighResShot 1920x1080")
        log(f"Triggered HighResShot '{name}' at loc=({loc.x:.0f},{loc.y:.0f},{loc.z:.0f}) rot=({rot.pitch:.1f},{rot.yaw:.1f},{rot.roll:.1f})")

    def on_tick(delta_time):
        now = time.monotonic()
        elapsed = now - state["start_time"]

        if state["phase"] == "done":
            return

        if state["phase"] == "scheduled":
            idx = state["shot_index"]
            if idx < len(shots):
                name, trigger_t, loc, target = shots[idx]
                if elapsed >= trigger_t:
                    if is_shader_compiling_in_log(log_path):
                        state["saw_compiling"] = True
                    take_shot(name, loc, target)
                    state["shot_index"] += 1
            else:
                # All 3 scheduled shots taken; check if shaders are still compiling
                if is_shader_compiling_in_log(log_path):
                    state["saw_compiling"] = True
                    state["phase"] = "wait_shaders"
                    state["last_log_check"] = now
                    log("Shaders still compiling after 270s; waiting up to 20 min total...")
                else:
                    # Wait 6 seconds after last shot, then take one clean final shot if needed or quit
                    state["phase"] = "quitting"
                    state["final_shot_time"] = now + 6.0
                    log("Scheduled shots complete and shaders idle; preparing to quit in 6s...")

        elif state["phase"] == "wait_shaders":
            if elapsed >= MAX_WAIT_SECONDS:
                log("Reached 20-minute max wait; taking final shot and quitting.")
                state["pending_final_shots"] = list(shots)
                state["phase"] = "final_shot"
                state["final_shot_time"] = now
            elif now - state["last_log_check"] >= 10.0:
                state["last_log_check"] = now
                if not is_shader_compiling_in_log(log_path):
                    log(f"Shader compilation finished at {elapsed:.1f}s; re-capturing final views...")
                    state["pending_final_shots"] = list(shots)
                    state["phase"] = "final_shot"
                    state["final_shot_time"] = now

        elif state["phase"] == "final_shot":
            if now >= state["final_shot_time"]:
                if state["pending_final_shots"]:
                    name, _, loc, target = state["pending_final_shots"].pop(0)
                    take_shot(f"final_{name}", loc, target)
                    state["final_shot_time"] = now + 5.0
                else:
                    state["phase"] = "quitting"
                    state["final_shot_time"] = now + 6.0

        elif state["phase"] == "quitting":
            if now >= state["final_shot_time"]:
                state["phase"] = "done"
                if state["handle"] is not None:
                    try:
                        unreal.unregister_slate_post_tick_callback(state["handle"])
                    except Exception:
                        pass
                log("Capture finished. Calling quit_editor().")
                unreal.SystemLibrary.quit_editor()

    state["handle"] = unreal.register_slate_post_tick_callback(on_tick)
    log("Registered slate post tick callback for showcase capture.")


if __name__ == "__main__":
    main()
