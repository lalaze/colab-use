# MiniMax-H3 / MiniMax-H3-Image job runner. `h3 gen` / `h3 edit` / `h3 video` run this
# inside the Colab VM's kernel (via `colab exec`), prepending:
#   H3_JOBS      list of dicts: {"kind": "t2i"|"edit"|"t2v"|"i2v", "prompt": ..., ...kwargs}
#   H3_RUN       dict: {"tag": ..., "stamp": "%Y%m%d-%H%M%S"}, so Drive backups get the local file names
#   H3_DRIVE     None, or {"remote", "folder", "config"} when Drive backup is on (`h3 drive on`)
#   H3_COMFY_SRC optional str: source of h3_comfy.py (written & reloaded so older VMs get the matching module)
# Prints one `H3_RESULT {json}` line per job (the local CLI downloads from it)
# and `H3_DONE {}` at the end. With H3_DRIVE each output is also uploaded to
# Google Drive with rclone (the result then carries "backup" or "backup_error").

import importlib
import json
import os
import subprocess
import sys
import threading
import time

CONTENT_DIR = os.environ.get("H3_CONTENT_DIR", "/content")
CONFIG_PATH = os.path.join(CONTENT_DIR, "h3_config.json")
COMFY_PATH = os.path.join(CONTENT_DIR, "h3_comfy.py")
if not os.path.exists(CONFIG_PATH):
    raise RuntimeError("这台 VM 还没初始化：先运行 `h3 up`")

if CONTENT_DIR not in sys.path:
    sys.path.insert(0, CONTENT_DIR)
comfy_src = globals().get("H3_COMFY_SRC")
if comfy_src:
    with open(COMFY_PATH, "w", encoding="utf-8") as f:
        f.write(comfy_src)
    importlib.invalidate_caches()
import h3_comfy  # noqa: E402

if comfy_src:
    importlib.reload(h3_comfy)

with open(CONFIG_PATH, encoding="utf-8") as f:
    cfg = json.load(f)
image_runner, video_runner, launch_args = h3_comfy.make_runners(cfg)
run = globals().get("H3_RUN") or {"tag": "h3", "stamp": time.strftime("%Y%m%d-%H%M%S")}
HEARTBEAT_SECONDS = float(os.environ.get("H3_HEARTBEAT_SECONDS", 30))

backup = None
drive = globals().get("H3_DRIVE")
if drive:
    try:
        backup = h3_comfy.DriveBackup(drive["remote"], drive["folder"], drive["config"])
    except Exception as e:  # noqa: BLE001  (no rclone download, ...): outputs still get made and downloaded
        print(f"⚠️  云盘备份没准备好，这次不备份（本地下载不受影响）：{e}", flush=True)

client = h3_comfy.ComfyClient()
try:
    client.get_json("/system_stats")
except Exception:  # noqa: BLE001
    print("ComfyUI 没有响应，正在重启（之前可能因为内存不足退出，`h3 logs` 可查看）…", flush=True)
    proc = subprocess.Popen(launch_args, cwd="/content/ComfyUI", stdout=open("/content/comfyui.log", "a"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    client.wait_ready(timeout=600, proc=proc)


def _heartbeat(stop, t0):
    # Keep the `colab exec` stream alive during long video jobs (local STALL_SECONDS is 15 min).
    while not stop.wait(HEARTBEAT_SECONDS):
        print(f"  … 已用 {int(time.time() - t0)} 秒", flush=True)


jobs = H3_JOBS  # noqa: F821  (injected by the caller)
for i, job in enumerate(jobs, 1):
    job = dict(job)
    kind = job.pop("kind")
    is_video = kind in ("t2v", "i2v")
    unit = "条" if is_video else "张"
    print(f"[{i}/{len(jobs)}] 生成中…（第一{unit}要先把权重读进显存，会慢一些）" if i == 1 else f"[{i}/{len(jobs)}] 生成中…",
          flush=True)
    stop = threading.Event()
    hb = threading.Thread(target=_heartbeat, args=(stop, time.time()), daemon=True)
    hb.start()
    try:
        r = h3_comfy.dispatch_job(kind, job, image_runner=image_runner, video_runner=video_runner)
    except (h3_comfy.ComfyError, OSError, ValueError) as e:
        stop.set()
        hb.join(timeout=1)
        print("H3_RESULT " + json.dumps({"index": i, "error": str(e)}), flush=True)
        continue
    finally:
        stop.set()
        hb.join(timeout=1)

    if is_video:
        record = {
            "index": i, "kind": kind, "paths": r.paths, "prompt": r.prompt, "width": r.width, "height": r.height,
            "seed": r.seed, "seconds": round(r.seconds, 1),
            "frames": r.frames, "fps": r.fps, "duration": r.duration, "steps": r.steps, "turbo": r.turbo,
            **r.extra,
        }
    else:
        record = {
            "index": i, "kind": kind, "paths": r.paths, "prompt": r.prompt, "width": r.width, "height": r.height,
            "seed": r.seed, "seconds": round(r.seconds, 1), "enhanced": r.enhanced, **r.extra,
        }
    if backup:
        try:
            record["backup"] = backup.backup(r.paths[0], f"{run['tag']}_{run['stamp']}_{i:03d}_s{r.seed}", record)
        except (h3_comfy.BackupError, OSError, subprocess.SubprocessError) as e:  # e.g. Drive full: keep going
            record["backup_error"] = str(e)
    print("H3_RESULT " + json.dumps(record), flush=True)
print("H3_DONE {}", flush=True)
