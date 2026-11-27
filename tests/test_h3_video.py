"""Unit and fake-colab E2E tests for MiniMax-H3 video support (stdlib only, offline)."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import stat
import struct
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zlib
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "remote"))

import h3_comfy  # noqa: E402


def _tiny_png(path: pathlib.Path, w: int = 64, h: int = 48):
    raw = b"".join(b"\x00" + b"\x80\x40\x20" * w for _ in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class TestVideoMath(unittest.TestCase):
    def test_video_length_table_and_grid(self):
        expected = {4: 107, 5: 124, 10: 243, 15: 362}
        for secs, frames in expected.items():
            self.assertEqual(h3_comfy.video_length(secs), frames, f"seconds={secs}")
        for secs in [0.1, 1, 4, 4.5, 5, 7.2, 10, 12.5, 15]:
            length = h3_comfy.video_length(secs)
            self.assertGreaterEqual(length, 5)
            self.assertEqual((length - 5) % 17, 0, f"seconds={secs} -> {length}")
            base = max(5, round(secs * 24))
            self.assertGreaterEqual(length, base)
            self.assertLess(length, base + 17)

    def test_video_canvas_known_sizes(self):
        self.assertEqual(h3_comfy.video_canvas("16:9"), (1344, 768))
        self.assertEqual(h3_comfy.video_canvas("9:16"), (768, 1344))
        self.assertEqual(h3_comfy.video_canvas("1:1"), (768, 768))
        self.assertEqual(h3_comfy.video_canvas("4:3"), (1024, 768))
        self.assertEqual(h3_comfy.video_canvas("3:4"), (768, 1024))
        self.assertEqual(h3_comfy.video_canvas("3:2"), (1152, 768))
        self.assertEqual(h3_comfy.video_canvas("2:3"), (768, 1152))
        self.assertEqual(h3_comfy.video_canvas("16:9", short=480), (864, 480))
        self.assertEqual(h3_comfy.video_canvas("1000:750"), (1024, 768))

    def test_video_canvas_invariants(self):
        max_pixels = 1344 * 768
        for aspect in ("21:9", "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "1000:750", "1920:1080", "2000:900"):
            rw, rh = h3_comfy.parse_aspect(aspect)
            w, h = h3_comfy.video_canvas(aspect, short=768)
            self.assertEqual(w % 32, 0)
            self.assertEqual(h % 32, 0)
            self.assertLessEqual(w * h, max_pixels)
            err = abs((w / h) / (rw / rh) - 1.0)
            self.assertLessEqual(err, 0.03, f"aspect={aspect} -> {w}x{h} err={err:.4f}")

        # Broad sweep at default short=768 across [1:3 .. 3:1]
        for i in range(100, 301, 5):
            for rw, rh in ((i, 100), (100, i)):
                w, h = h3_comfy.video_canvas(f"{rw}:{rh}", short=768)
                self.assertEqual(w % 32, 0)
                self.assertEqual(h % 32, 0)
                self.assertLessEqual(w * h, max_pixels)
                err = abs((w / h) / (rw / rh) - 1.0)
                self.assertLessEqual(err, 0.03, f"{rw}:{rh} -> {w}x{h} err={err:.4f}")


class TestVideoGraph(unittest.TestCase):
    COMMON = dict(
        dit="minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        text_encoder="qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        video_vae="minimax_h3_video_vae_int8_convrot.safetensors",
        audio_vae="minimax_h3_audio_vae_fp32.safetensors",
    )

    def _find_by_type(self, graph: dict, class_type: str) -> list[tuple[str, dict]]:
        return [(nid, node) for nid, node in graph.items() if node["class_type"] == class_type]

    def test_t2v_no_turbo(self):
        g = h3_comfy.video_graph("prompt", 1344, 768, 124, 42, **self.COMMON)
        self.assertEqual(self._find_by_type(g, "LoraLoaderModelOnly"), [])
        self.assertEqual(self._find_by_type(g, "LoadImage"), [])

        unet_id = self._find_by_type(g, "UNETLoader")[0][0]
        sched_id, sched = self._find_by_type(g, "BasicScheduler")[0]
        guider_id, guider = self._find_by_type(g, "BasicGuider")[0]
        sampler_id, sampler = self._find_by_type(g, "SamplerCustomAdvanced")[0]
        vae_dec = self._find_by_type(g, "VAEDecode")[0][1]
        aud_dec = self._find_by_type(g, "VAEDecodeAudio")[0][1]
        i2v = self._find_by_type(g, "MiniMaxH3ImageToVideo")[0][1]

        self.assertEqual(sched["inputs"]["model"], [unet_id, 0])
        self.assertEqual(guider["inputs"]["model"], [unet_id, 0])
        self.assertEqual(sched["inputs"]["steps"], 20)
        self.assertEqual(sched["inputs"]["scheduler"], "simple")
        self.assertEqual(sampler["inputs"]["guider"], [guider_id, 0])
        self.assertEqual(sampler["inputs"]["sigmas"], [sched_id, 0])
        self.assertEqual(vae_dec["inputs"]["samples"], [sampler_id, 0])
        self.assertEqual(aud_dec["inputs"]["samples"], [sampler_id, 0])
        self.assertNotIn("first_frame", i2v["inputs"])
        self.assertNotIn("last_frame", i2v["inputs"])

    def test_turbo_lora_wiring(self):
        lora_name = "minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"
        g = h3_comfy.video_graph("prompt", 1344, 768, 124, 7, steps=8, lora=lora_name, **self.COMMON)
        loras = self._find_by_type(g, "LoraLoaderModelOnly")
        self.assertEqual(len(loras), 1)
        lora_id, lora_node = loras[0]
        unet_id = self._find_by_type(g, "UNETLoader")[0][0]
        self.assertEqual(lora_node["inputs"]["model"], [unet_id, 0])
        self.assertEqual(lora_node["inputs"]["lora_name"], lora_name)
        self.assertEqual(lora_node["inputs"]["strength_model"], 1.0)

        sched = self._find_by_type(g, "BasicScheduler")[0][1]
        guider = self._find_by_type(g, "BasicGuider")[0][1]
        self.assertEqual(sched["inputs"]["model"], [lora_id, 0])
        self.assertEqual(guider["inputs"]["model"], [lora_id, 0])
        self.assertEqual(sched["inputs"]["steps"], 8)

    def test_first_and_last_frames(self):
        g = h3_comfy.video_graph("p", 1344, 768, 124, 1, first_frame="f.png", last_frame="l.png", **self.COMMON)
        i2v = self._find_by_type(g, "MiniMaxH3ImageToVideo")[0][1]
        first_node = g[i2v["inputs"]["first_frame"][0]]
        last_node = g[i2v["inputs"]["last_frame"][0]]
        self.assertEqual(first_node["class_type"], "LoadImage")
        self.assertEqual(first_node["inputs"]["image"], "f.png")
        self.assertEqual(last_node["class_type"], "LoadImage")
        self.assertEqual(last_node["inputs"]["image"], "l.png")

    def test_invalid_dimensions_raise(self):
        with self.assertRaises(ValueError):
            h3_comfy.video_graph("p", 1000, 768, 124, 1, **self.COMMON)
        with self.assertRaises(ValueError):
            h3_comfy.video_graph("p", 1344, 750, 124, 1, **self.COMMON)


class TestModelPathsAndDownload(unittest.TestCase):
    def test_lora_lands_in_loras_dir(self):
        rel = h3_comfy.model_rel_path("turbo_lora")
        self.assertTrue(rel.startswith("loras/"))
        self.assertEqual(rel, "loras/minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors")

        calls = []

        def fake_dl(*, repo_id, filename, local_dir):
            calls.append((repo_id, filename, local_dir))
            out = os.path.join(local_dir, filename)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            pathlib.Path(out).write_bytes(b"weights")
            return out

        with tempfile.TemporaryDirectory() as tmp:
            lora_path = h3_comfy._fetch_model(h3_comfy.MODEL_FILES["turbo_lora"], tmp, fake_dl)
            self.assertEqual(lora_path, os.path.join(tmp, "loras",
                                                     "minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"))
            self.assertTrue(os.path.isfile(lora_path))
            self.assertEqual(calls[-1][2], os.path.join(tmp, "loras"))

            dit_path = h3_comfy._fetch_model(h3_comfy.MODEL_FILES["video_dit"], tmp, fake_dl)
            self.assertEqual(dit_path, os.path.join(tmp, "diffusion_models",
                                                    "minimax_h3_fl2va_pruned_int8_convrot.safetensors"))
            self.assertEqual(calls[-1][2], tmp)

            # General rename/move fallback skips re-downloading when target already exists
            calls.clear()
            custom = ("org/repo", "sub/orig.safetensors", "loras/renamed.safetensors")
            p1 = h3_comfy._fetch_model(custom, tmp, fake_dl)
            self.assertEqual(p1, os.path.join(tmp, "loras", "renamed.safetensors"))
            self.assertEqual(len(calls), 1)
            p2 = h3_comfy._fetch_model(custom, tmp, fake_dl)
            self.assertEqual(p2, p1)
            self.assertEqual(len(calls), 1)

    def test_select_model_keys_sets_and_sizes(self):
        img = h3_comfy.select_model_keys()
        self.assertEqual(img, ["dit_int8", "text_encoder", "vae"])
        self.assertAlmostEqual(sum(h3_comfy.MODEL_SIZES_GB[k] for k in img), 49.29, places=2)

        vid = h3_comfy.select_model_keys("video", enhancer=True)  # enhancer ignored for video-only
        self.assertEqual(vid, ["text_encoder", "video_dit", "video_vae", "audio_vae", "turbo_lora"])
        self.assertAlmostEqual(sum(h3_comfy.MODEL_SIZES_GB[k] for k in vid), 53.49, places=2)

        both = h3_comfy.select_model_keys("both")
        self.assertEqual(both.count("text_encoder"), 1)
        self.assertEqual(both, ["dit_int8", "text_encoder", "vae", "video_dit", "video_vae", "audio_vae", "turbo_lora"])
        self.assertAlmostEqual(sum(h3_comfy.MODEL_SIZES_GB[k] for k in both), 75.64, places=2)


class TestConfigAndRunners(unittest.TestCase):
    def _touch(self, root: pathlib.Path, rel: str) -> str:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        return str(p)

    def test_legacy_flat_config_works_for_image_and_errors_for_video(self):
        legacy = {
            "dit_file": "/models/dit.safetensors",
            "text_encoder_file": "/models/te.safetensors",
            "vae_file": "/models/vae.safetensors",
            "enhancer_file": None,
            "comfy_output_dir": "/content/outputs",
            "launch_args": ["python", "main.py"],
        }
        img, vid, launch = h3_comfy.make_runners(legacy)
        self.assertIsInstance(img, h3_comfy.H3Image)
        self.assertIsNone(vid)
        self.assertEqual(launch, ["python", "main.py"])
        with self.assertRaises(h3_comfy.ComfyError) as ctx:
            h3_comfy.dispatch_job("t2v", {"prompt": "hi"}, image_runner=img, video_runner=vid)
        self.assertIn("--models video", str(ctx.exception))

    def test_nested_config_null_video_and_null_image(self):
        cfg_img_only = {
            "launch_args": ["python", "main.py"],
            "comfy_output_dir": "/content/outputs",
            "image": {
                "dit_file": "/models/dit.safetensors",
                "text_encoder_file": "/models/te.safetensors",
                "vae_file": "/models/vae.safetensors",
                "enhancer_file": None,
            },
            "video": None,
        }
        img, vid, _ = h3_comfy.make_runners(cfg_img_only)
        self.assertIsInstance(img, h3_comfy.H3Image)
        self.assertIsNone(vid)
        with self.assertRaises(h3_comfy.ComfyError) as ctx:
            h3_comfy.dispatch_job("i2v", {"prompt": "hi"}, image_runner=img, video_runner=vid)
        self.assertIn("--models video", str(ctx.exception))

        cfg_vid_only = {
            "launch_args": ["python", "main.py"],
            "comfy_output_dir": "/content/outputs",
            "image": None,
            "video": {
                "dit_file": "/models/vdit.safetensors",
                "text_encoder_file": "/models/te.safetensors",
                "video_vae_file": "/models/vvae.safetensors",
                "audio_vae_file": "/models/avae.safetensors",
                "turbo_lora_file": "/models/loras/turbo.safetensors",
            },
        }
        img2, vid2, _ = h3_comfy.make_runners(cfg_vid_only)
        self.assertIsNone(img2)
        self.assertIsInstance(vid2, h3_comfy.H3Video)
        with self.assertRaises(h3_comfy.ComfyError) as ctx2:
            h3_comfy.dispatch_job("t2i", {"prompt": "hi"}, image_runner=img2, video_runner=vid2)
        self.assertIn("--models image", str(ctx2.exception))

    def test_merge_config_preserves_existing_sections_when_files_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            img_files = {
                "dit_file": self._touch(root, "dit.safetensors"),
                "text_encoder_file": self._touch(root, "te.safetensors"),
                "vae_file": self._touch(root, "vae.safetensors"),
                "enhancer_file": None,
            }
            vid_files = {
                "dit_file": self._touch(root, "vdit.safetensors"),
                "text_encoder_file": img_files["text_encoder_file"],
                "video_vae_file": self._touch(root, "vvae.safetensors"),
                "audio_vae_file": self._touch(root, "avae.safetensors"),
                "turbo_lora_file": self._touch(root, "loras/turbo.safetensors"),
            }
            # 1) Legacy flat image config + installing video keeps both
            legacy = {**img_files, "comfy_output_dir": "/out", "launch_args": ["py"]}
            merged = h3_comfy.merge_config(legacy, launch_args=["py"], comfy_output_dir="/out", video=vid_files)
            self.assertEqual(h3_comfy.available_models(merged), ["image", "video"])

            # 2) Existing video config + installing image keeps both
            vid_only = h3_comfy.merge_config(None, launch_args=["py"], comfy_output_dir="/out", video=vid_files)
            self.assertEqual(h3_comfy.available_models(vid_only), ["video"])
            merged2 = h3_comfy.merge_config(vid_only, launch_args=["py"], comfy_output_dir="/out", image=img_files)
            self.assertEqual(h3_comfy.available_models(merged2), ["image", "video"])

            # 3) If video file was deleted on disk, merge drops video section
            os.unlink(vid_files["video_vae_file"])
            merged3 = h3_comfy.merge_config(vid_only, launch_args=["py"], comfy_output_dir="/out", image=img_files)
            self.assertEqual(h3_comfy.available_models(merged3), ["image"])

    def test_h3video_turbo_missing_lora_and_generate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            out_dir = root / "comfy_out"
            save_dir = root / "saved"
            out_dir.mkdir()
            (out_dir / "h3_t2v_00001_.mp4").write_bytes(b"ftypmp42")

            vid_no_lora = h3_comfy.H3Video(
                dit_file="/m/vdit.safetensors", text_encoder_file="/m/te.safetensors",
                video_vae_file="/m/vvae.safetensors", audio_vae_file="/m/avae.safetensors",
                comfy_output_dir=str(out_dir), turbo_lora_file=None, save_dir=str(save_dir),
            )
            with self.assertRaises(h3_comfy.ComfyError):
                vid_no_lora.generate("test", turbo=True)

            vid = h3_comfy.H3Video(
                dit_file="/m/vdit.safetensors", text_encoder_file="/m/te.safetensors",
                video_vae_file="/m/vvae.safetensors", audio_vae_file="/m/avae.safetensors",
                comfy_output_dir=str(out_dir), turbo_lora_file="/m/loras/turbo.safetensors",
                save_dir=str(save_dir),
            )
            captured = {}

            def fake_run(graph, timeout=3600):
                captured["graph"] = graph
                return {"outputs": {"14": {"images": [{"filename": "h3_t2v_00001_.mp4", "subfolder": "", "type": "output"}]}}}

            with mock.patch.object(vid.client, "run", side_effect=fake_run):
                res = vid.generate("ocean", seconds=5, turbo=True, seed=99)

            self.assertEqual(res.frames, 124)
            self.assertEqual(res.fps, 24)
            self.assertEqual(res.duration, round(124 / 24, 2))
            self.assertEqual(res.steps, 8)
            self.assertTrue(res.turbo)
            self.assertEqual((res.width, res.height), (1344, 768))
            self.assertTrue(res.paths[0].endswith(".mp4"))
            self.assertTrue(os.path.isfile(res.paths[0]))
            self.assertIn("15", captured["graph"])  # LoraLoaderModelOnly

            # aspect=None with first_frame / last_frame (and ImportError fallback when PIL unavailable)
            portrait = root / "portrait.png"
            landscape = root / "landscape.png"
            _tiny_png(portrait, 48, 64)   # 3:4
            _tiny_png(landscape, 64, 48)  # 4:3
            fake_pil_mod = mock.MagicMock()

            class _FakeIm:
                def __init__(self, path):
                    # Read PNG IHDR width/height directly (bytes 16..24)
                    data = pathlib.Path(path).read_bytes()
                    self.width, self.height = struct.unpack(">II", data[16:24])

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    pass

            fake_pil_mod.Image.open.side_effect = lambda p: _FakeIm(p)
            with mock.patch.dict(sys.modules, {"PIL": fake_pil_mod, "PIL.Image": fake_pil_mod.Image}), \
                 mock.patch.object(vid.client, "upload_image", side_effect=lambda p: os.path.basename(p)), \
                 mock.patch.object(vid.client, "run", side_effect=fake_run):
                r_first = vid.generate("p", first_frame=str(portrait), last_frame=str(landscape), seed=1)
                self.assertEqual((r_first.width, r_first.height), (768, 1024))
                r_last = vid.generate("p", last_frame=str(landscape), seed=2)
                self.assertEqual((r_last.width, r_last.height), (1024, 768))

            # Fallback to 16:9 when PIL is absent
            with mock.patch.dict(sys.modules, {"PIL": None}), \
                 mock.patch.object(vid.client, "upload_image", return_value="portrait.png"), \
                 mock.patch.object(vid.client, "run", side_effect=fake_run):
                r_nopil = vid.generate("p", first_frame=str(portrait), seed=3)
                self.assertEqual((r_nopil.width, r_nopil.height), (1344, 768))


class TestFakeColabCLI(unittest.TestCase):
    """End-to-end CLI tests using a fake `colab` executable on PATH (never touches real Colab)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.xdg_dir = self.root / "xdg"
        self.xdg_dir.mkdir()
        self.out_dir = self.root / "out"
        self.state_dir = self.root / "state"
        self.state_dir.mkdir()
        self.vm_dir = self.root / "vm_content"
        self.vm_dir.mkdir()

        fake_colab = self.bin_dir / "colab"
        fake_colab.write_text(textwrap.dedent(f"""\
            #!/usr/bin/env python3
            import fcntl, fnmatch, json, os, pathlib, shutil, sys, traceback

            state = pathlib.Path({str(self.state_dir)!r})
            vm_dir = pathlib.Path({str(self.vm_dir)!r})
            args = sys.argv[1:]
            lock_path = state / "state.lock"
            with lock_path.open("a+", encoding="utf-8") as lk:
                fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
                with (state / "calls.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(args) + "\\n")

            def _match_pattern(remote, mapping):
                if remote in mapping:
                    return mapping[remote]
                for pat, val in mapping.items():
                    if remote.endswith(pat) or fnmatch.fnmatch(remote, pat):
                        return val
                return None

            cmd = args[0] if args else ""
            if cmd == "status":
                sess = args[args.index("-s") + 1] if "-s" in args else "h3"
                print(f"[{{sess}}] fake-vm | A100 80GB | running")
                sys.exit(0)
            if cmd == "upload":
                src = pathlib.Path(args[-2])
                remote = args[-1]
                if not remote.startswith("/content/"):
                    print(f"[colab] Upload failed: unsupported path {{remote}}", file=sys.stderr)
                    sys.exit(1)
                rel = remote[len("/content/"):]
                if any(part.startswith(".") for part in pathlib.PurePosixPath(rel).parts):
                    print(f"[colab] Upload failed: hidden files not allowed: {{remote}}", file=sys.stderr)
                    sys.exit(1)
                dst = vm_dir / rel
                if not dst.parent.is_dir():
                    print(f"[colab] Upload failed: directory does not exist: {{dst.parent}}", file=sys.stderr)
                    sys.exit(1)
                max_bytes = os.environ.get("FAKE_UPLOAD_MAX_BYTES")
                if max_bytes and src.stat().st_size > int(max_bytes):
                    print("[colab] Upload failed: 408 Client Error: Request Timeout for url: https://fake.colab/upload", file=sys.stderr)
                    sys.exit(1)
                fails = json.loads(os.environ.get("FAKE_UPLOAD_FAILS", "{{}}"))
                with lock_path.open("a+", encoding="utf-8") as lk:
                    fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
                    cnt_file = state / "upload_counts.json"
                    counts = json.loads(cnt_file.read_text(encoding="utf-8")) if cnt_file.exists() else {{}}
                    n = counts.get(remote, 0) + 1
                    counts[remote] = n
                    cnt_file.write_text(json.dumps(counts), encoding="utf-8")
                limit = _match_pattern(remote, fails)
                if limit is not None and n <= int(limit):
                    print("[colab] Upload failed: 408 Client Error: Request Timeout for url: https://fake.colab/upload", file=sys.stderr)
                    sys.exit(1)
                shutil.copyfile(src, dst)
                corrupt = json.loads(os.environ.get("FAKE_UPLOAD_CORRUPT", "[]"))
                if any(remote == p or remote.endswith(p) or fnmatch.fnmatch(remote, p) for p in corrupt):
                    buf = bytearray(dst.read_bytes())
                    if buf:
                        buf[0] ^= 0xFF
                        dst.write_bytes(bytes(buf))
                sys.exit(0)
            if cmd == "download":
                dst = pathlib.Path(args[-1])
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"FAKEBYTES")
                sys.exit(0)
            if cmd == "usage":
                print("Balance: 100 CU")
                sys.exit(0)
            if cmd == "stop":
                print("Session terminated")
                sys.exit(0)
            if cmd == "exec":
                code = sys.stdin.read()
                if "H3_UPLOAD_PARTS" in code:
                    (state / "last_assemble_exec.py").write_text(code, encoding="utf-8")
                    mapped = code.replace("/content/", str(vm_dir) + "/")
                    try:
                        exec(compile(mapped, "<h3_assemble>", "exec"), {{}})
                    except Exception:
                        traceback.print_exc()
                        sys.exit(1)
                    sys.exit(0)
                (state / "last_exec.py").write_text(code, encoding="utf-8")
                results_json = os.environ.get("FAKE_H3_RESULTS", "[]")
                for rec in json.loads(results_json):
                    print("H3_RESULT " + json.dumps(rec, ensure_ascii=False), flush=True)
                done_json = os.environ.get("FAKE_H3_DONE", "{{}}")
                print("H3_DONE " + done_json, flush=True)
                sys.exit(0)
            sys.exit(1)
        """), encoding="utf-8")
        fake_colab.chmod(fake_colab.stat().st_mode | stat.S_IXUSR)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_h3(self, *args: str, results: list[dict] | None = None, done: dict | None = None,
                extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["PATH"] = f"{self.bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env["XDG_CONFIG_HOME"] = str(self.xdg_dir)
        env["FAKE_H3_RESULTS"] = json.dumps(results or [])
        env["FAKE_H3_DONE"] = json.dumps(done or {})
        if extra_env:
            env.update(extra_env)
        return subprocess.run([sys.executable, str(ROOT / "h3"), *args], text=True, capture_output=True, env=env)

    def _calls(self) -> list[list[str]]:
        p = self.state_dir / "calls.jsonl"
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _last_exec_vars(self) -> dict:
        code = (self.state_dir / "last_exec.py").read_text(encoding="utf-8")
        ns: dict = {}
        # Extract the injected header lines before the script body comments.
        header = []
        for line in code.splitlines():
            if line.startswith("#"):
                break
            header.append(line)
        exec("\n".join(header), ns)  # noqa: S102
        return ns

    def test_video_t2v_json_e2e(self):
        fake_res = [{
            "index": 1, "kind": "t2v", "paths": ["/content/outputs/h3_t2v_00001_.mp4"],
            "prompt": "a neon city street in rain", "width": 1344, "height": 768,
            "seed": 123, "seconds": 42.5, "frames": 124, "fps": 24, "duration": 5.17,
            "steps": 20, "turbo": False,
        }]
        r = self._run_h3("video", "a neon city street in rain", "--json", "-o", str(self.out_dir), results=fake_res)
        self.assertEqual(r.returncode, 0, r.stderr)

        events = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        self.assertEqual(len(events), 2)
        ev, done = events
        self.assertEqual(ev["event"], "video")
        self.assertTrue(ev["ok"])
        expected_keys = {
            "event", "ok", "index", "path", "meta", "seed", "width", "height",
            "frames", "fps", "duration", "steps", "turbo", "seconds", "prompt",
        }
        self.assertEqual(set(ev.keys()), expected_keys)
        self.assertTrue(ev["path"].endswith(".mp4"))
        self.assertTrue(os.path.basename(ev["path"]).startswith("t2v_"))
        self.assertTrue(os.path.isfile(ev["path"]))
        self.assertTrue(os.path.isfile(ev["meta"]))
        self.assertEqual(done["event"], "done")
        self.assertEqual(done["ok"], 1)
        self.assertEqual(done["failed"], 0)
        self.assertTrue(done["vm_running"])

        ns = self._last_exec_vars()
        self.assertEqual(ns["H3_JOBS"][0]["kind"], "t2v")
        self.assertEqual(ns["H3_JOBS"][0]["seconds"], 5)
        self.assertEqual(ns["H3_JOBS"][0]["res"], 768)
        self.assertEqual(ns["H3_COMFY_SRC"], (ROOT / "remote" / "h3_comfy.py").read_text(encoding="utf-8"))

    def test_video_i2v_uploads_and_down(self):
        first = self.root / "first.png"
        last = self.root / "last.png"
        _tiny_png(first, 64, 48)
        _tiny_png(last, 64, 48)
        fake_res = [{
            "index": 1, "kind": "i2v", "paths": ["/content/outputs/h3_i2v_00001_.mp4"],
            "prompt": "camera pans", "width": 1024, "height": 768,
            "seed": 7, "seconds": 15.0, "frames": 243, "fps": 24, "duration": 10.12,
            "steps": 8, "turbo": True,
        }]
        r = self._run_h3(
            "video", "camera pans", "--image", str(first), "--last", str(last),
            "--seconds", "10", "--res", "480", "--turbo", "--seed", "7",
            "--down", "--json", "-o", str(self.out_dir), results=fake_res,
        )
        self.assertEqual(r.returncode, 0, r.stderr)

        calls = self._calls()
        uploads = [c for c in calls if c[0] == "upload"]
        self.assertEqual(len(uploads), 2)
        self.assertTrue(uploads[0][-1].endswith("_first.png"))
        self.assertTrue(uploads[1][-1].endswith("_last.png"))
        self.assertTrue(any(c[0] == "stop" for c in calls))

        ns = self._last_exec_vars()
        job = ns["H3_JOBS"][0]
        self.assertEqual(job["kind"], "i2v")
        self.assertEqual(job["first_frame"], uploads[0][-1])
        self.assertEqual(job["last_frame"], uploads[1][-1])
        self.assertTrue(job["turbo"])
        self.assertEqual(job["seconds"], 10.0)
        self.assertEqual(job["res"], 480)

        events = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        self.assertTrue(os.path.basename(events[0]["path"]).startswith("i2v_"))
        self.assertFalse(events[-1]["vm_running"])

    def test_gen_json_regression_fields_unchanged(self):
        fake_res = [{
            "index": 1, "kind": "t2i", "paths": ["/content/outputs/h3_t2i_00001_.png"],
            "prompt": "a red fox", "width": 4096, "height": 4096,
            "seed": 55, "seconds": 30.2, "enhanced": False,
        }]
        r = self._run_h3("gen", "a red fox", "--json", "-o", str(self.out_dir), results=fake_res)
        self.assertEqual(r.returncode, 0, r.stderr)

        events = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        self.assertEqual(len(events), 2)
        ev, done = events
        self.assertEqual(ev["event"], "image")
        self.assertTrue(ev["ok"])
        self.assertEqual(
            set(ev.keys()),
            {"event", "ok", "index", "path", "meta", "seed", "width", "height", "seconds", "prompt"},
        )
        self.assertTrue(ev["path"].endswith(".png"))
        self.assertEqual(done["event"], "done")
        self.assertEqual(
            self._last_exec_vars()["H3_COMFY_SRC"],
            (ROOT / "remote" / "h3_comfy.py").read_text(encoding="utf-8"),
        )

        # Also verify edit --json regression
        ref = self.root / "ref.png"
        _tiny_png(ref)
        edit_res = [{
            "index": 1, "kind": "edit", "paths": ["/content/outputs/h3_edit_00001_.png"],
            "prompt": "edit <Picture 1>", "width": 2048, "height": 2048,
            "seed": 88, "seconds": 19.4, "enhanced": False,
        }]
        r2 = self._run_h3("edit", "edit <Picture 1>", str(ref), "--json", "-o", str(self.out_dir), results=edit_res)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        ev2 = json.loads(r2.stdout.splitlines()[0])
        self.assertEqual(ev2["event"], "image")
        self.assertEqual(
            set(ev2.keys()),
            {"event", "ok", "index", "path", "meta", "seed", "width", "height", "seconds", "prompt"},
        )
        self.assertEqual(
            self._last_exec_vars()["H3_COMFY_SRC"],
            (ROOT / "remote" / "h3_comfy.py").read_text(encoding="utf-8"),
        )

    def test_video_error_event_and_validation_failures(self):
        # VM returns error (e.g. video models not installed)
        r = self._run_h3(
            "video", "hi", "--json", "-o", str(self.out_dir),
            results=[{"index": 1, "error": "这台 VM 没有装视频模型：先运行 `h3 up --models video`"}],
        )
        self.assertNotEqual(r.returncode, 0)
        events = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        self.assertEqual(events[0], {"event": "video", "ok": False, "index": 1,
                                     "error": "这台 VM 没有装视频模型：先运行 `h3 up --models video`"})
        self.assertEqual(events[1]["event"], "done")
        self.assertEqual(events[1]["failed"], 1)

        # Validation errors must exit non-zero without calling colab exec
        for bad_args in [
            ("video", "p", "--seconds", "20"),
            ("video", "p", "--seconds", "2"),
            ("video", "p", "--res", "500"),
            ("video", "p", "--res", "1024"),
            ("video", "p", "--steps", "0"),
            ("video", "p", "--image", str(self.root / "missing.png")),
            ("video",),
        ]:
            (self.state_dir / "calls.jsonl").unlink(missing_ok=True)
            res = self._run_h3(*bad_args)
            self.assertNotEqual(res.returncode, 0, f"expected failure for {bad_args}")
            self.assertEqual(self._calls(), [], f"should fail before calling colab for {bad_args}")

    def test_up_models_flag_default_and_video(self):
        # Default up sends models="image" (backward compatible)
        r = self._run_h3("up", done={"gpu": "A100", "vram_gib": 80.0, "dit": "int8",
                                     "enhancer": False, "models": ["image"], "minutes": 10.0})
        self.assertEqual(r.returncode, 0, r.stderr)
        ns = self._last_exec_vars()
        self.assertEqual(ns["H3_CFG"]["models"], "image")
        self.assertIn("image", r.stdout)

        # up --models video sends models="video" and prints video next-step hint
        r2 = self._run_h3("up", "--models", "video", done={"gpu": "A100", "vram_gib": 80.0, "dit": None,
                                                           "enhancer": False, "models": ["video"], "minutes": 10.5})
        self.assertEqual(r2.returncode, 0, r2.stderr)
        ns2 = self._last_exec_vars()
        self.assertEqual(ns2["H3_CFG"]["models"], "video")
        self.assertIn("video", r2.stdout)

        # up --models both sends models="both"
        r3 = self._run_h3("up", "--models", "both", done={"gpu": "A100", "vram_gib": 80.0, "dit": "int8",
                                                          "enhancer": False, "models": ["image", "video"], "minutes": 14.0})
        self.assertEqual(r3.returncode, 0, r3.stderr)
        self.assertEqual(self._last_exec_vars()["H3_CFG"]["models"], "both")

    def test_video_prompts_file_and_backup_field(self):
        pfile = self.root / "prompts.txt"
        pfile.write_text("# comment\nfirst prompt\n\nsecond prompt\n", encoding="utf-8")
        fake_res = [
            {"index": 1, "kind": "t2v", "paths": ["/content/outputs/a.mp4"], "prompt": "first prompt",
             "width": 1344, "height": 768, "seed": 1, "seconds": 10.0, "frames": 124, "fps": 24,
             "duration": 5.17, "steps": 20, "turbo": False, "backup": "h3-outputs/t2v_1.mp4"},
            {"index": 2, "kind": "t2v", "paths": ["/content/outputs/b.mp4"], "prompt": "second prompt",
             "width": 1344, "height": 768, "seed": 2, "seconds": 11.0, "frames": 124, "fps": 24,
             "duration": 5.17, "steps": 20, "turbo": False, "backup_error": "quota exceeded"},
        ]
        r = self._run_h3("video", "-f", str(pfile), "--json", "-o", str(self.out_dir), results=fake_res)
        self.assertEqual(r.returncode, 0, r.stderr)
        events = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        self.assertEqual(len(events), 3)
        by_idx = {e["index"]: e for e in events[:-1]}
        self.assertEqual(by_idx[1]["backup"], "h3-outputs/t2v_1.mp4")
        self.assertEqual(by_idx[2]["backup_error"], "quota exceeded")
        self.assertEqual(events[2]["total"], 2)
        self.assertEqual([j["prompt"] for j in self._last_exec_vars()["H3_JOBS"]], ["first prompt", "second prompt"])

    def test_generate_heartbeat_emits_during_slow_job(self):
        # Verify remote/generate.py heartbeat loop prints progress while a job runs.
        gen_src = (ROOT / "remote" / "generate.py").read_text(encoding="utf-8")
        self.assertIn("_heartbeat", gen_src)
        self.assertIn("HEARTBEAT_SECONDS", gen_src)

        script = textwrap.dedent(f"""\
            import json, os, pathlib, sys, time
            from unittest import mock

            sys.path.insert(0, {str(ROOT / "remote")!r})
            import h3_comfy

            tmp = pathlib.Path({str(self.root)!r})
            cfg_path = tmp / "h3_config.json"
            cfg_path.write_text(json.dumps({{
                "launch_args": ["python", "main.py"],
                "comfy_output_dir": str(tmp),
                "image": None,
                "video": {{
                    "dit_file": "/m/vdit.safetensors",
                    "text_encoder_file": "/m/te.safetensors",
                    "video_vae_file": "/m/vvae.safetensors",
                    "audio_vae_file": "/m/avae.safetensors",
                    "turbo_lora_file": "/m/loras/turbo.safetensors",
                }},
            }}))

            def slow_generate(self, prompt, **kw):
                time.sleep(0.25)
                return h3_comfy.VideoResult(
                    paths=[str(tmp / "out.mp4")], prompt=prompt, width=1344, height=768,
                    seed=1, seconds=0.25, frames=124, fps=24, duration=5.17, steps=20, turbo=False,
                )

            ns = {{"H3_JOBS": [{{"kind": "t2v", "prompt": "hi"}}], "H3_RUN": {{"tag": "t2v", "stamp": "0"}}, "H3_DRIVE": None}}
            with mock.patch.object(h3_comfy.ComfyClient, "get_json", return_value={{}}), \\
                 mock.patch.object(h3_comfy.H3Video, "generate", slow_generate):
                exec(compile({gen_src!r}, "generate.py", "exec"), ns)
        """)
        env = dict(os.environ, H3_HEARTBEAT_SECONDS="0.05", H3_CONTENT_DIR=str(self.root))
        r = subprocess.run([sys.executable, "-c", script], text=True, capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("已用", r.stdout)
        self.assertIn("H3_RESULT ", r.stdout)
        self.assertIn("H3_DONE {}", r.stdout)

    def test_stale_vm_module_reloaded_for_legacy_flat_config(self):
        # Simulate a VM booted with the last pre-video h3_comfy.py and a flat h3_config.json,
        # whose Colab kernel has already imported the old h3_comfy module.
        # Pinned to the commit before video support, so the test keeps meaning the same after this change is committed.
        legacy = "351bc054dfffe6b5e1cf74a0673ec9066395362f:remote/h3_comfy.py"
        try:
            git_res = subprocess.run(
                ["git", "-C", str(ROOT), "show", legacy],
                capture_output=True, text=True, check=False,
            )
        except FileNotFoundError:
            self.skipTest("git is not available")
        if git_res.returncode != 0:
            self.skipTest(f"could not read {legacy}: {git_res.stderr.strip()}")
        old_comfy_src = git_res.stdout
        new_comfy_src = (ROOT / "remote" / "h3_comfy.py").read_text(encoding="utf-8")

        loader = importlib.machinery.SourceFileLoader("h3_cli_test", str(ROOT / "h3"))
        spec = importlib.util.spec_from_loader("h3_cli_test", loader)
        assert spec is not None
        h3_cli = importlib.util.module_from_spec(spec)
        loader.exec_module(h3_cli)

        fake_content = self.root / "fake_content"
        fake_out = fake_content / "outputs"
        fake_out.mkdir(parents=True)
        (fake_content / "h3_comfy.py").write_text(old_comfy_src, encoding="utf-8")
        _tiny_png(fake_out / "h3_t2i_00001_.png", 64, 64)
        (fake_content / "h3_config.json").write_text(json.dumps({
            "dit_file": "/content/ComfyUI/models/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
            "text_encoder_file": "/content/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "vae_file": "/content/ComfyUI/models/vae/minimax_h3_image_vae_fp16.safetensors",
            "enhancer_file": None,
            "comfy_output_dir": str(fake_out),
            "launch_args": ["python", "main.py"],
        }), encoding="utf-8")

        jobs = [
            {"kind": "t2i", "prompt": "a red fox in snow", "aspect": "1:1", "megapixels": 4, "seed": 42, "enhance": False},
            {"kind": "t2v", "prompt": "waves crashing on rocks", "seconds": 5, "res": 768, "turbo": False, "seed": 7},
        ]
        built_code = h3_cli.build_code(
            "generate.py",
            H3_JOBS=jobs,
            H3_RUN={"tag": "t2i", "stamp": "20261127-000000"},
            H3_DRIVE=None,
            H3_COMFY_SRC=new_comfy_src,
        )
        graphs_path = self.root / "queued_graphs.json"

        driver = textwrap.dedent(f"""\
            import json, pathlib, sys
            from unittest import mock

            fake_content = {str(fake_content)!r}
            sys.path.insert(0, fake_content)
            import h3_comfy
            assert not hasattr(h3_comfy, "make_runners"), "expected legacy h3_comfy before generate.py"

            queued = []

            class _FakeResp:
                def __init__(self, payload):
                    self._data = json.dumps(payload).encode("utf-8")
                def read(self):
                    return self._data
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    pass

            def fake_urlopen(req, timeout=60):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if url.endswith("/system_stats"):
                    return _FakeResp({{"system": {{"comfyui_version": "0.45.5"}}, "devices": []}})
                if url.endswith("/prompt"):
                    queued.append(json.loads(req.data.decode("utf-8"))["prompt"])
                    return _FakeResp({{"prompt_id": "pid-1"}})
                if url.endswith("/history/pid-1"):
                    return _FakeResp({{
                        "pid-1": {{
                            "status": {{"status_str": "success", "completed": True}},
                            "outputs": {{"9": {{"images": [{{"filename": "h3_t2i_00001_.png", "subfolder": "", "type": "output"}}]}}}},
                        }}
                    }})
                raise AssertionError(f"unexpected URL: {{url}}")

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                exec(compile({built_code!r}, "generate.py", "exec"), {{}})

            assert hasattr(sys.modules["h3_comfy"], "make_runners"), "h3_comfy should have been reloaded"
            pathlib.Path({str(graphs_path)!r}).write_text(json.dumps(queued), encoding="utf-8")
        """)

        env = dict(os.environ, H3_CONTENT_DIR=str(fake_content))
        r = subprocess.run([sys.executable, "-c", driver], text=True, capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")
        self.assertNotIn("AttributeError", r.stdout + r.stderr)

        results = [json.loads(line[len("H3_RESULT "):])
                   for line in r.stdout.splitlines() if line.startswith("H3_RESULT ")]
        self.assertEqual(len(results), 2, r.stdout)
        self.assertIn("H3_DONE {}", r.stdout)

        # 1) t2i succeeds end-to-end through H3Image.generate -> ComfyUI /prompt
        r_t2i, r_t2v = results
        self.assertNotIn("error", r_t2i)
        self.assertEqual(r_t2i["index"], 1)
        self.assertEqual(r_t2i["kind"], "t2i")
        self.assertEqual(r_t2i["prompt"], "a red fox in snow")
        self.assertEqual((r_t2i["width"], r_t2i["height"]), (2048, 2048))
        self.assertEqual(r_t2i["seed"], 42)
        self.assertEqual(r_t2i["paths"], [str(fake_out / "h3_t2i_00001_.png")])

        queued_graphs = json.loads(graphs_path.read_text(encoding="utf-8"))
        self.assertEqual(len(queued_graphs), 1)
        self.assertEqual(queued_graphs[0]["5"]["class_type"], "MiniMaxH3ImageConditioning")
        self.assertEqual(queued_graphs[0]["5"]["inputs"]["prompt"], "a red fox in snow")

        # 2) t2v returns a clear error telling the user to run `h3 up --models video` (not AttributeError)
        self.assertEqual(r_t2v["index"], 2)
        self.assertIn("error", r_t2v)
        self.assertIn("h3 up --models video", r_t2v["error"])
        self.assertNotIn("AttributeError", r_t2v["error"])

        # Disk copy on the VM was refreshed to the new module source.
        self.assertEqual((fake_content / "h3_comfy.py").read_text(encoding="utf-8"), new_comfy_src)

    def test_upload_small_file_single_upload_no_assemble(self):
        small = self.root / "small.png"
        small_bytes = os.urandom(64 * 1024)
        small.write_bytes(small_bytes)
        fake_res = [{
            "index": 1, "kind": "i2v", "paths": ["/content/outputs/h3_i2v_00001_.mp4"],
            "prompt": "pan", "width": 1344, "height": 768,
            "seed": 1, "seconds": 10.0, "frames": 124, "fps": 24, "duration": 5.17,
            "steps": 20, "turbo": False,
        }]
        r = self._run_h3(
            "video", "pan", "--image", str(small), "--json", "-o", str(self.out_dir),
            results=fake_res,
            extra_env={"FAKE_UPLOAD_MAX_BYTES": "1000000", "H3_UPLOAD_RETRY_WAIT": "0"},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self._calls()
        uploads = [c for c in calls if c[0] == "upload"]
        execs = [c for c in calls if c[0] == "exec"]
        self.assertEqual(len(uploads), 1)
        self.assertEqual(len(execs), 1)  # only generate.py, no assemble exec
        self.assertFalse((self.state_dir / "last_assemble_exec.py").exists())
        remote_first = self._last_exec_vars()["H3_JOBS"][0]["first_frame"]
        self.assertEqual(remote_first, uploads[0][-1])
        self.assertEqual((self.vm_dir / remote_first.removeprefix("/content/")).read_bytes(), small_bytes)

        # Boundary: size == CHUNK must still use direct single upload
        (self.state_dir / "calls.jsonl").unlink(missing_ok=True)
        exact = self.root / "exact.png"
        exact_bytes = os.urandom(4096)
        exact.write_bytes(exact_bytes)
        edit_res = [{
            "index": 1, "kind": "edit", "paths": ["/content/outputs/h3_edit_00001_.png"],
            "prompt": "edit <Picture 1>", "width": 2048, "height": 2048,
            "seed": 2, "seconds": 5.0, "enhanced": False,
        }]
        r2 = self._run_h3(
            "edit", "edit <Picture 1>", str(exact), "--json", "-o", str(self.out_dir),
            results=edit_res,
            extra_env={"H3_UPLOAD_CHUNK": "4096", "FAKE_UPLOAD_MAX_BYTES": "4096", "H3_UPLOAD_RETRY_WAIT": "0"},
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)
        calls2 = self._calls()
        self.assertEqual(len([c for c in calls2 if c[0] == "upload"]), 1)
        self.assertEqual(len([c for c in calls2 if c[0] == "exec"]), 1)
        self.assertFalse((self.state_dir / "last_assemble_exec.py").exists())

    def test_upload_5mb_chunked_video_and_edit_e2e(self):
        big = self.root / "big.png"
        raw = os.urandom(5_000_000)
        big.write_bytes(raw)
        fake_res = [{
            "index": 1, "kind": "i2v", "paths": ["/content/outputs/h3_i2v_00001_.mp4"],
            "prompt": "camera pans", "width": 1344, "height": 768,
            "seed": 7, "seconds": 12.0, "frames": 124, "fps": 24, "duration": 5.17,
            "steps": 20, "turbo": False,
        }]
        r = self._run_h3(
            "video", "camera pans", "--image", str(big), "--json", "-o", str(self.out_dir),
            results=fake_res,
            extra_env={"FAKE_UPLOAD_MAX_BYTES": "1000000", "H3_UPLOAD_RETRY_WAIT": "0"},
        )
        self.assertEqual(r.returncode, 0, r.stderr)

        calls = self._calls()
        uploads = [c for c in calls if c[0] == "upload"]
        execs = [c for c in calls if c[0] == "exec"]
        self.assertEqual(len(uploads), 5)
        self.assertEqual(len(execs), 2)  # 1 assemble + 1 generate
        self.assertTrue((self.state_dir / "last_assemble_exec.py").exists())
        part_remotes = sorted(c[-1] for c in uploads)
        for idx, rp in enumerate(part_remotes):
            self.assertRegex(rp, rf"^/content/h3up_[0-9a-f]+_{idx:04d}\.part$")

        remote_first = self._last_exec_vars()["H3_JOBS"][0]["first_frame"]
        self.assertTrue(remote_first.startswith("/content/h3ref_") and remote_first.endswith("_first.png"))
        assembled = self.vm_dir / remote_first.removeprefix("/content/")
        self.assertTrue(assembled.is_file())
        self.assertEqual(assembled.read_bytes(), raw)
        self.assertEqual(list(self.vm_dir.glob("*.part")), [])
        self.assertEqual(list(self.vm_dir.glob("*.h3tmp.*")), [])
        self.assertIn("⬆ 首帧 = big.png（5.0 MB，分 5 块上传）", r.stderr)

        # Also verify `h3 edit` with a non-multiple file size and custom H3_UPLOAD_CHUNK
        (self.state_dir / "calls.jsonl").unlink(missing_ok=True)
        ref = self.root / "ref_big.png"
        ref_raw = os.urandom(1_200_000)
        ref.write_bytes(ref_raw)
        edit_res = [{
            "index": 1, "kind": "edit", "paths": ["/content/outputs/h3_edit_00001_.png"],
            "prompt": "edit <Picture 1>", "width": 2048, "height": 2048,
            "seed": 9, "seconds": 8.0, "enhanced": False,
        }]
        r2 = self._run_h3(
            "edit", "edit <Picture 1>", str(ref), "--json", "-o", str(self.out_dir),
            results=edit_res,
            extra_env={"H3_UPLOAD_CHUNK": "500000", "FAKE_UPLOAD_MAX_BYTES": "500000", "H3_UPLOAD_RETRY_WAIT": "0"},
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)
        uploads2 = [c for c in self._calls() if c[0] == "upload"]
        self.assertEqual(len(uploads2), 3)
        remote_img = self._last_exec_vars()["H3_JOBS"][0]["images"][0]
        self.assertEqual((self.vm_dir / remote_img.removeprefix("/content/")).read_bytes(), ref_raw)
        self.assertEqual(list(self.vm_dir.glob("*.part")), [])
        self.assertIn("⬆ <Picture 1> = ref_big.png（1.2 MB，分 3 块上传）", r2.stderr)

    def test_upload_chunk_retry_succeeds(self):
        img = self.root / "retry.png"
        raw = os.urandom(500_000)
        img.write_bytes(raw)
        fake_res = [{
            "index": 1, "kind": "i2v", "paths": ["/content/outputs/h3_i2v_00001_.mp4"],
            "prompt": "retry ok", "width": 1344, "height": 768,
            "seed": 3, "seconds": 9.0, "frames": 124, "fps": 24, "duration": 5.17,
            "steps": 20, "turbo": False,
        }]
        r = self._run_h3(
            "video", "retry ok", "--image", str(img), "--json", "-o", str(self.out_dir),
            results=fake_res,
            extra_env={
                "H3_UPLOAD_CHUNK": "200000",
                "FAKE_UPLOAD_MAX_BYTES": "200000",
                "FAKE_UPLOAD_FAILS": json.dumps({"_0001.part": 1}),
                "H3_UPLOAD_RETRY_WAIT": "0",
            },
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        uploads = [c for c in self._calls() if c[0] == "upload"]
        self.assertEqual(len(uploads), 4)  # 3 parts + 1 retry on _0001.part
        self.assertEqual(sum(1 for c in uploads if c[-1].endswith("_0001.part")), 2)
        remote_first = self._last_exec_vars()["H3_JOBS"][0]["first_frame"]
        self.assertEqual((self.vm_dir / remote_first.removeprefix("/content/")).read_bytes(), raw)
        self.assertEqual(list(self.vm_dir.glob("*.part")), [])

        # Small file retry: first upload fails, second succeeds, no assemble exec
        (self.state_dir / "calls.jsonl").unlink(missing_ok=True)
        (self.state_dir / "upload_counts.json").unlink(missing_ok=True)
        (self.state_dir / "last_assemble_exec.py").unlink(missing_ok=True)
        small = self.root / "retry_small.png"
        small_bytes = os.urandom(1024)
        small.write_bytes(small_bytes)
        r2 = self._run_h3(
            "video", "small retry ok", "--image", str(small), "--json", "-o", str(self.out_dir),
            results=fake_res,
            extra_env={"FAKE_UPLOAD_FAILS": json.dumps({"_first.png": 1}), "H3_UPLOAD_RETRY_WAIT": "0"},
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)
        uploads2 = [c for c in self._calls() if c[0] == "upload"]
        self.assertEqual(len(uploads2), 2)
        self.assertFalse((self.state_dir / "last_assemble_exec.py").exists())
        remote_small = self._last_exec_vars()["H3_JOBS"][0]["first_frame"]
        self.assertEqual((self.vm_dir / remote_small.removeprefix("/content/")).read_bytes(), small_bytes)

    def test_upload_chunk_fails_after_3_attempts_and_reports_json_error(self):
        img = self.root / "fail.png"
        img.write_bytes(os.urandom(500_000))
        r = self._run_h3(
            "video", "should fail", "--image", str(img), "--json", "-o", str(self.out_dir),
            extra_env={
                "H3_UPLOAD_CHUNK": "200000",
                "FAKE_UPLOAD_MAX_BYTES": "200000",
                "FAKE_UPLOAD_FAILS": json.dumps({"_0001.part": 3}),
                "H3_UPLOAD_RETRY_WAIT": "0",
            },
        )
        self.assertNotEqual(r.returncode, 0)
        events = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        self.assertEqual(len(events), 1, r.stdout)
        self.assertEqual(events[0]["event"], "error")
        self.assertIn("408", events[0]["error"])
        self.assertIn("ffmpeg", events[0]["error"])

        calls = self._calls()
        uploads = [c for c in calls if c[0] == "upload"]
        self.assertEqual(sum(1 for c in uploads if c[-1].endswith("_0001.part")), 3)
        self.assertEqual([c for c in calls if c[0] == "exec"], [])

        # Also verify E2E sha256 mismatch during remote assembly exits non-zero with JSON error and no target file
        (self.state_dir / "calls.jsonl").unlink(missing_ok=True)
        (self.state_dir / "upload_counts.json").unlink(missing_ok=True)
        for f in self.vm_dir.iterdir():
            f.unlink()
        r2 = self._run_h3(
            "video", "corrupt part", "--image", str(img), "--json", "-o", str(self.out_dir),
            extra_env={
                "H3_UPLOAD_CHUNK": "200000",
                "FAKE_UPLOAD_MAX_BYTES": "200000",
                "FAKE_UPLOAD_CORRUPT": json.dumps(["_0001.part"]),
                "H3_UPLOAD_RETRY_WAIT": "0",
            },
        )
        self.assertNotEqual(r2.returncode, 0)
        events2 = [json.loads(line) for line in r2.stdout.splitlines() if line.strip()]
        self.assertEqual(len(events2), 1, r2.stdout)
        self.assertEqual(events2[0]["event"], "error")
        self.assertIn("sha256", events2[0]["error"])
        self.assertIn("ffmpeg", events2[0]["error"])
        self.assertEqual(list(self.vm_dir.iterdir()), [])


class TestUploadAssemble(unittest.TestCase):
    """Standalone tests for the remote chunk-assembly code generator."""

    @classmethod
    def setUpClass(cls):
        loader = importlib.machinery.SourceFileLoader("h3_cli_upload_test", str(ROOT / "h3"))
        spec = importlib.util.spec_from_loader("h3_cli_upload_test", loader)
        assert spec is not None
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        cls.h3_cli = mod

    def test_assemble_sha256_mismatch_raises_and_leaves_no_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            chunks = [os.urandom(1200), os.urandom(1200), os.urandom(500)]
            parts = []
            for i, data in enumerate(chunks):
                p = root / f"h3up_tok_{i:04d}.part"
                p.write_bytes(data)
                parts.append(str(p))
            target = root / "target.png"
            total = sum(len(c) for c in chunks)
            code = self.h3_cli.build_assemble_code(parts, str(target), total, "0" * 64)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(RuntimeError) as ctx:
                    exec(compile(code, "<assemble>", "exec"), {})  # noqa: S102
            self.assertIn("sha256", str(ctx.exception))
            self.assertFalse(target.exists())
            self.assertEqual(list(root.glob("*.h3tmp.*")), [])
            self.assertEqual(list(root.glob("*.part")), [])
            done_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("H3_DONE ")]
            self.assertEqual(len(done_lines), 1)
            self.assertFalse(json.loads(done_lines[0][len("H3_DONE "):])["ok"])

    def test_assemble_size_mismatch_and_happy_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            full = os.urandom(3100)
            digest = hashlib.sha256(full).hexdigest()

            # Size mismatch leaves no target or temp files
            p0, p1 = root / "bad_0000.part", root / "bad_0001.part"
            p0.write_bytes(full[:1500])
            p1.write_bytes(full[1500:])
            target_bad = root / "bad.png"
            code_bad = self.h3_cli.build_assemble_code([str(p0), str(p1)], str(target_bad), len(full) + 1, digest)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError) as ctx:
                    exec(compile(code_bad, "<assemble>", "exec"), {})  # noqa: S102
            self.assertIn("大小", str(ctx.exception))
            self.assertFalse(target_bad.exists())
            self.assertEqual(list(root.glob("*.h3tmp.*")), [])
            self.assertEqual(list(root.glob("bad_*.part")), [])

            # Happy path writes exact file, cleans parts, and reports H3_DONE
            q0, q1, q2 = root / "ok_0000.part", root / "ok_0001.part", root / "ok_0002.part"
            q0.write_bytes(full[:1000])
            q1.write_bytes(full[1000:2500])
            q2.write_bytes(full[2500:])
            target_ok = root / "ok.png"
            code_ok = self.h3_cli.build_assemble_code([str(q0), str(q1), str(q2)], str(target_ok), len(full), digest)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(code_ok, "<assemble>", "exec"), {})  # noqa: S102
            self.assertEqual(target_ok.read_bytes(), full)
            self.assertEqual(list(root.glob("ok_*.part")), [])
            self.assertEqual(list(root.glob("*.h3tmp.*")), [])
            done = json.loads(buf.getvalue().strip()[len("H3_DONE "):])
            self.assertEqual(done, {"ok": True, "path": str(target_ok), "bytes": len(full), "sha256": digest})


class TestUploadCancel(unittest.TestCase):
    """Ctrl-C during a chunked upload must stop the workers instead of retrying in new subprocesses."""

    def test_ctrl_c_cancels_running_parts_without_retry(self):
        import signal
        import threading
        import time

        loader = importlib.machinery.SourceFileLoader("h3_cli_cancel_test", str(ROOT / "h3"))
        spec = importlib.util.spec_from_loader("h3_cli_cancel_test", loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)

        calls, lock = [], threading.Lock()

        def fake_colab(*args, **kwargs):
            # Like a `colab upload` killed by the terminal's SIGINT: both running parts get interrupted
            # (exit 1) while Ctrl-C lands in the main thread, which by then waits for results; any later
            # call would be a wrongful retry. The delay keeps the signal out of the pool's thread start-up.
            with lock:
                calls.append(args)
                first = len(calls) == 1
            if first:
                threading.Timer(0.1, os.kill, (os.getpid(), signal.SIGINT)).start()  # a real signal wakes blocked waits
            time.sleep(0.3)
            return subprocess.CompletedProcess(args, 1, "", "interrupted")

        with tempfile.TemporaryDirectory() as tmp:
            big = pathlib.Path(tmp) / "big.png"
            big.write_bytes(os.urandom(5000))
            with mock.patch.object(mod, "colab", fake_colab), \
                    mock.patch.object(mod, "UPLOAD_CHUNK", 1000), \
                    mock.patch.object(mod, "UPLOAD_RETRY_WAIT", 0.5), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                t0 = time.monotonic()
                with self.assertRaises(SystemExit) as cm:
                    mod.upload_file("h3", big, "/content/h3ref_x_first.png", label="首帧")
                elapsed = time.monotonic() - t0
        self.assertEqual(cm.exception.code, 130)
        self.assertLessEqual(len(calls), mod.UPLOAD_WORKERS, f"retried after Ctrl-C: {len(calls)} upload calls")
        self.assertLess(elapsed, 1.5)


if __name__ == "__main__":
    unittest.main()
