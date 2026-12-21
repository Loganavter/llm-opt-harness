"""TensorRT builder optimization level map: build time vs runtime, level 3 vs level 5.

The app defaults to optimization level 5 (`settings_store.py`, backend default 5). Level 5 only
widens the tactic search (always compile dynamic kernels AND compare against static ones; level 3
picks by heuristic) - so the runtime delta is per architecture/config, while the build-time cost
is paid on every first build AND grows with resolution (the builder times candidate kernels on
the GPU). This instrument measures both through the SHIPPED build path
(`TorchTensorRTHandler.build_engine` for single-image models, `InterpolateRifeTorch` with
backend='tensorrt' for interpolation), fp16, static shapes, levels 3 and 5 only:

  shapes    480p (854x480) and 720p (1280x720) on every row; the tile shape 160x120 (the app's
            tiled-path engine shape) on every single-image row; 1080p (1920x1080) on the heavy
            subset (creator restorations + wild flagships) - so the build-time-vs-resolution
            axis is measured, not guessed, and no second run is needed to answer
            "is level 5 worth it at my resolution".
  inputs    real decoded frames (`--prep-frames` extracts a small bank from a source clip;
            workers resize/crop it to the cell shape). Dense inference time is
            content-independent, but the A/A gate then runs on the real inference path.
  rows      per (architecture, graph CONFIG) - see MANIFEST. The interpolate lane is RIFE only:
            GMFSS/GIMM/IFRNet log "TensorRT is not implemented for X yet, falling back to
            PyTorch" in their constructors and build no engine at all.

One subprocess per (row, shape) cell builds BOTH levels (measured separately), runs an A/A
identity gate (same engine, same input, twice -> byte-identical output), then times the two
engines in interleaved rounds inside that one session. The parent holds
/var/tmp/opencode/gpu.lock for the whole run (one GPU job at a time), appends one raw JSON row
per cell the moment it finishes (resumable), and `--report` turns the raw rows into corpus
records + the verified page. A cell whose A/A gate fails quotes no runtime number.

Run (app interpreter - a clone cell has neither torch nor weights):
  <app-python> harness/model/esrgan-compact/scripts/trt_opt_level_map.py --prep-frames
  <app-python> harness/model/esrgan-compact/scripts/trt_opt_level_map.py
  <app-python> harness/model/esrgan-compact/scripts/trt_opt_level_map.py --report
"""
from __future__ import annotations
from pathlib import Path as _BridgePath
import sys as _BridgeSys
_HARNESS_ROOT = _BridgePath(__file__).resolve().parents[4]
if str(_HARNESS_ROOT) not in _BridgeSys.path:
    _BridgeSys.path.insert(0, str(_HARNESS_ROOT))
from harness.rve_bridge import add_rve_to_path as _add_rve_to_path
_add_rve_to_path()

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _p in (str(_ROOT), str(_ROOT / "backend")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

LEVELS = (3, 5)
ROUNDS, PER_ROUND = 6, 10
WORKER_TIMEOUT_S = 21600  # SCUNet @480p alone took ~2300 s of builds; 720p/1080p cells need the headroom

SHAPES_BASE = [(854, 480), (1280, 720)]
SHAPE_TILE = (160, 120)
SHAPE_1080 = (1920, 1080)
# 1080p spot rows: the heavy creator restorations + wild flagships - the shapes where the
# level-5 build cost is most likely to veto the runtime delta.
EXTRA_1080 = {
    "drunet_color.pth", "scunet_color_real_psnr.pth", "nafnet_gopro1x.pth",
    "4x-eula-anifilm-v1.pth", "2x_AnimeJaNai_V2_Compact_36k.pth", "2x_AniSD_G6i1_SPAN_215K.pth",
}

# Rows are per (architecture, graph CONFIG), because the level-5 delta can depend on graph
# size inside one architecture (a 15-minute build and a 1-minute build of the same tag are
# different decisions). Population, decided 2026-12-13: everything the backend can build into
# TRT that either (a) the wild actually trains - OpenModelDB (672 models, counted 2026-12-13)
# intersected with the vendored spandrel registry, top architectures by wild population
# ESRGAN..PLKSR, each on a heavy->light config ladder with ONE checkpoint per config (weights
# do not change tactic choice; graph shapes do) - or (b) only its creator ships, which the app
# still builds by default path. Params are recorded per row.
MANIFEST = [
    # lane, architecture, config, checkpoint file (under models/)
    # -- wild lane: OpenModelDB-populated architectures the spandrel loader accepts ---------
    ("wild", "ESRGAN", "64nf23nb", "4x-eula-anifilm-v1.pth"),
    ("wild", "ESRGAN", "32nf12nb", "4x-NMKD-YandereNeo.pth"),
    ("wild", "Compact", "64nf16nc", "2x_AnimeJaNai_V2_Compact_36k.pth"),
    ("wild", "Compact", "small-0.6M", "2x_OpenProteus_Compact_i2_70K.pth"),
    ("wild", "Compact", "24nf8nc", "2x-SuperUltraCompact-Pretrain.pth"),
    ("wild", "SPAN", "48nf", "2x_AniSD_G6i1_SPAN_215K.pth"),
    ("wild", "SPAN", "DeH264-2.6M", "1x_DeH264_SPAN.safetensors"),
    ("wild", "DAT", "medium-s64", "4xTextureDAT2_otf.pth"),
    ("wild", "SwinIR", "Medium-s64w8", "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth"),
    ("wild", "SwinIR", "Small-s64w8", "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth"),
    ("wild", "OmniSR", "64nf5nr", "4x-OmniSR-DIV2K.pth"),
    ("wild", "PLKSR", "catalog-1x", "1xDeH264_realplksr.pth"),
    # -- creator lane: one graph per architecture, app-bundled checkpoints -------------------
    ("creator", "DRUNet", "only", "drunet_color.pth"),
    ("creator", "DnCNN", "only", "dncnn_color_blind.pth"),
    ("creator", "SCUNet", "only", "scunet_color_real_psnr.pth"),
    ("creator", "NAFNet", "only", "nafnet_gopro1x.pth"),
    ("creator", "RTMoSR", "only", "1xDeH264_RTMoSR.pth"),
    ("creator", "SuperUltraCompact", "only", "deH264_SuperUltraCompact.safetensors"),
    # -- interpolate lane: RIFE classes (GMFSS/GIMM/IFRNet build no TRT engine; see docstring)
    ("rife", "RIFE", "4.6", "rife4.6.pkl"),
    ("rife", "RIFE", "4.7", "rife4.7.pkl"),
    ("rife", "RIFE", "4.13", "rife4.15.pkl"),
    ("rife", "RIFE", "4.21", "rife4.22.pkl"),
    ("rife", "RIFE", "4.22-lite", "rife4.22-lite.pkl"),
    ("rife", "RIFE", "4.25", "rife4.25.pkl"),
    ("rife", "RIFE", "4.25-heavy", "rife4.26.heavy.pkl"),
]


def shapes_for(lane: str, name: str) -> list[tuple[int, int]]:
    shapes = list(SHAPES_BASE)
    if lane != "rife":
        shapes.append(SHAPE_TILE)
    if name in EXTRA_1080:
        shapes.append(SHAPE_1080)
    return shapes


RAW_PATH = _ROOT / "harness/model/esrgan-compact/logs/trt-opt-levels/raw.jsonl"
SCRATCH_ROOT = Path("/tmp/opencode/trt-opt-map")
BANK_PATH = SCRATCH_ROOT / "frames.npy"
BANK_META_PATH = SCRATCH_ROOT / "frames-meta.json"

# Real source clip for the frame bank (first existing wins). The 1440x1080 bake-off clip the
# live queue runs already used; `--prep-frames` records exactly which frames were taken.
SOURCE_CANDIDATES = [
    "/workspace/user/Videos/batch1/clip1.mov",
    os.path.expanduser("~/Videos/batch1/clip1.mov"),
]
BANK_TIMES_S = [10, 80, 160, 240, 320, 390]


def _binding() -> dict:
    import tensorrt as trt
    import torch

    cc = torch.cuda.get_device_capability(0)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": f"{cc[0]}.{cc[1]}",
        "torch": torch.__version__,
        "tensorrt": trt.__version__,
        "cuda": torch.version.cuda,
    }


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _cell_id(lane: str, arch: str, config: str, name: str, w: int, h: int) -> str:
    return f"{lane}:{arch}:{config}:{name}@{w}x{h}"


# --------------------------------------------------------------------------- frame bank

def prep_frames() -> int:
    import numpy as np

    src = next((p for p in SOURCE_CANDIDATES if os.path.exists(p)), None)
    if src is None:
        print(f"no source clip found in {SOURCE_CANDIDATES}", file=sys.stderr)
        return 2
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", src],
        capture_output=True, text=True, check=True)
    sw, sh = (int(v) for v in probe.stdout.strip().split(",")[:2])
    frames = []
    for t in BANK_TIMES_S:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(t), "-i", src, "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True).stdout
        frame = np.frombuffer(raw, dtype=np.uint8)
        if frame.size != sw * sh * 3:
            print(f"frame at {t}s: got {frame.size} bytes, want {sw * sh * 3}", file=sys.stderr)
            return 2
        frames.append(frame.reshape(sh, sw, 3))
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    bank = np.stack(frames)
    np.save(BANK_PATH, bank)
    BANK_META_PATH.write_text(json.dumps({
        "source": src, "source_w": sw, "source_h": sh, "times_s": BANK_TIMES_S,
        "frames": len(frames)}, indent=1), encoding="utf-8")
    print(f"bank -> {BANK_PATH} shape={bank.shape} from {src}")
    return 0


_BANK_CACHE = {}


def _bank_frame(index: int, w: int, h: int):
    """One bank frame as an fp16 CUDA tensor [1,3,h,w] in 0..1, resized to the cell shape."""
    import torch
    import torch.nn.functional as F

    if "bank" not in _BANK_CACHE:
        import numpy as np

        _BANK_CACHE["bank"] = np.load(BANK_PATH)
    bank = _BANK_CACHE["bank"]
    img = torch.from_numpy(bank[index % len(bank)]).to("cuda", dtype=torch.float32)
    img = img.permute(2, 0, 1).unsqueeze(0) / 255.0
    if tuple(img.shape[-2:]) != (h, w):
        img = F.interpolate(img, size=(h, w), mode="bilinear", align_corners=False)
    return img.to(torch.float16).contiguous()


# --------------------------------------------------------------------------- workers

def _worker_upscale(ckpt: Path, scratch: Path, w: int, h: int) -> dict:
    import torch
    from src.pytorch.tensor_rt_handler import TorchTensorRTHandler
    from src.pytorch.upscale_model_wrapper import UpscaleModelWrapper

    device = torch.device("cuda", 0)  # indexed: torch_tensorrt parses the index out of the string
    # Production parity: UpscaleTorch.__init__ runs under @torch.inference_mode(), and the
    # wrapper's own probes poison inference tensors otherwise ("Inference tensors do not track
    # version counter" on the second probe) - construction + builds stay inside it here too.
    with torch.inference_mode():
        wrapper = UpscaleModelWrapper(model_path=str(ckpt), device=device, precision=torch.float16)
    model = wrapper.get_model()
    channels = wrapper.get_dummy_input(w, h).shape[1]
    x = _bank_frame(0, w, h)
    if channels == 1:
        x = x.float().mean(dim=1, keepdim=True).half().contiguous()
    elif channels != 3:
        x = x[:, :channels].contiguous()

    row: dict = {"scale": wrapper.get_scale(), "head_pad": wrapper.get_head_pad(),
                 "params": sum(p.numel() for p in model.parameters())}
    mods = {}
    for level in LEVELS:
        level_dir = scratch / f"level{level}"
        level_dir.mkdir(parents=True, exist_ok=True)
        handler = TorchTensorRTHandler(model_parent_path=str(level_dir), trt_optimization_level=level)
        t0 = time.perf_counter()
        with torch.inference_mode():
            mod = handler.build_engine(
                model, torch.float16, device,
                example_inputs=(x,),
                trt_engine_name=f"probe_{ckpt.name}_{w}x{h}_level{level}.engine",
                trt_multi_precision_engine=False,
                num_avg_timing_iters=8,
                tiling_optimization_level="full",
            )
        row[f"build_s_{level}"] = round(time.perf_counter() - t0, 3)
        row[f"module_{level}"] = type(mod).__name__
        mods[level] = mod

    aa = {}
    for level, mod in mods.items():
        with torch.inference_mode():
            y1 = mod(x).clone()
            y2 = mod(x)
            torch.cuda.synchronize()
        aa[level] = bool(torch.equal(y1, y2))
        del y1, y2
    row["aa"] = aa

    rounds: dict[int, list[float]] = {level: [] for level in LEVELS}
    with torch.inference_mode():
        for mod in mods.values():
            for _ in range(3):
                mod(x)
        torch.cuda.synchronize()
        for r in range(ROUNDS):
            order = LEVELS if r % 2 == 0 else LEVELS[::-1]
            for level in order:
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                for _ in range(PER_ROUND):
                    mods[level](x)
                e.record()
                torch.cuda.synchronize()
                rounds[level].append(round(s.elapsed_time(e) / PER_ROUND, 3))
    row["rounds_ms"] = rounds
    for level in LEVELS:
        kept = rounds[level][1:]  # round 1 discarded (warmup/clock state), median of the rest
        row[f"ms_median_{level}"] = round(_median(kept), 3)
    return row


def _worker_rife(ckpt: Path, scratch: Path, w: int, h: int) -> dict:
    import torch
    from src.pytorch.InterpolateArchs.detect_interpolate_arch import ArchDetect
    from src.pytorch.interpolate_rife import InterpolateRifeTorch
    from src.utils.frame import Frame

    detected = ArchDetect(str(ckpt)).getArchName()
    row: dict = {"detected_arch": detected}
    frame_a = _bank_frame(0, w, h)
    frame_b = _bank_frame(1, w, h)

    def make_frame(tensor) -> Frame:
        fr = Frame(backend="pytorch", width=w, height=h, device="cuda",
                   gpu_id=0, hdr_mode=False, dtype=torch.float16)
        fr.set_frame_tensor(tensor)
        return fr

    def consume(inst, tensor) -> list:
        outs = list(inst(make_frame(tensor)))
        torch.cuda.synchronize()
        return [o.get_frame_tensor().clone() for o in outs]

    def reset(inst):
        inst.frame0 = None
        for attr in ("encode0", "f0encode", "img0"):
            if hasattr(inst, attr):
                try:
                    setattr(inst, attr, None)
                except Exception:
                    pass

    insts = {}
    for level in LEVELS:
        level_dir = scratch / f"level{level}"
        level_dir.mkdir(parents=True, exist_ok=True)
        link = level_dir / ckpt.name
        if not link.exists():
            link.symlink_to(ckpt.resolve())
        t0 = time.perf_counter()
        inst = InterpolateRifeTorch(
            modelPath=str(link), ceilInterpolateFactor=2, width=w, height=h,
            device="auto", dtype="float16", backend="tensorrt", ensemble=False,
            trt_optimization_level=level, trt_static_shape=True,
        )
        deadline = time.perf_counter() + 180
        while getattr(inst, "flownet", None) is None and time.perf_counter() < deadline:
            time.sleep(0.2)
        row[f"build_s_{level}"] = round(time.perf_counter() - t0, 3)
        insts[level] = inst

    aa = {}
    for level, inst in insts.items():
        with torch.inference_mode():
            reset(inst)
            consume(inst, frame_a)
            out1 = consume(inst, frame_b)
            reset(inst)
            consume(inst, frame_a)
            out2 = consume(inst, frame_b)
        aa[level] = bool(out1 and out2 and len(out1) == len(out2)
                         and all(torch.equal(a, b) for a, b in zip(out1, out2)))
    row["aa"] = aa

    rounds: dict[int, list[float]] = {level: [] for level in LEVELS}
    with torch.inference_mode():
        for inst in insts.values():
            reset(inst)
            consume(inst, frame_a)
            consume(inst, frame_b)
            consume(inst, frame_b)
        for r in range(ROUNDS):
            order = LEVELS if r % 2 == 0 else LEVELS[::-1]
            for level in order:
                t0 = time.perf_counter()
                for _ in range(PER_ROUND):
                    consume(insts[level], frame_b)
                rounds[level].append(round((time.perf_counter() - t0) * 1000.0 / PER_ROUND, 3))
    row["rounds_ms"] = rounds
    for level in LEVELS:
        row[f"ms_median_{level}"] = round(_median(rounds[level][1:]), 3)
    row["runtime_note"] = ("wall time of __call__ generator consumption incl. pad/convert; "
                           "identical overhead both levels, cancels in the ratio")
    return row


def _run_worker(lane: str, ckpt: Path, scratch: Path, w: int, h: int) -> dict:
    row = {"lane": lane, "checkpoint": ckpt.name, "w": w, "h": h}
    try:
        row.update(_binding())
        if lane != "rife":
            row.update(_worker_upscale(ckpt, scratch, w, h))
        else:
            row.update(_worker_rife(ckpt, scratch, w, h))
        row["status"] = "ok" if all(row.get("aa", {}).values()) else "aa-fail"
    except Exception:
        row["status"] = "error"
        row["error"] = traceback.format_exc(limit=6)[-1500:]
    return row


# --------------------------------------------------------------------------- parent

def run_all(retry_errors: bool, only: str = "") -> int:
    lock_path = Path("/var/tmp/opencode/gpu.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = open(lock_path, "a+")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("gpu.lock is held by another job - refusing to measure concurrently", file=sys.stderr)
        return 3
    print("gpu.lock held by this process", flush=True)
    if not BANK_PATH.exists():
        print(f"frame bank missing ({BANK_PATH}); run --prep-frames first", file=sys.stderr)
        return 2
    frames_desc = "see frames-meta.json"
    if BANK_META_PATH.exists():
        m = json.loads(BANK_META_PATH.read_text())
        frames_desc = f"{m['source']} @{m['source_w']}x{m['source_h']} t={m['times_s']}s"

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if RAW_PATH.exists():
        for line in RAW_PATH.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["row_id"]] = r
    session = "t-" + time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())

    cells = []
    for lane, arch, config, name in MANIFEST:
        for (w, h) in shapes_for(lane, name):
            cells.append((lane, arch, config, name, w, h))
    if only:
        cells = [c for c in cells if only in _cell_id(*c)]

    with open(RAW_PATH, "a", encoding="utf-8") as raw:
        for lane, arch, config, name, w, h in cells:
            cid = _cell_id(lane, arch, config, name, w, h)
            prev = done.get(cid)
            if prev is not None and not (retry_errors and prev.get("status") == "error"):
                print(f"skip {cid} (status={prev.get('status')})", flush=True)
                continue
            ckpt = _ROOT / "models" / name
            base = {"row_id": cid, "lane": lane, "arch": arch, "config": config,
                    "checkpoint": name, "w": w, "h": h, "session": session,
                    "frames": frames_desc}
            if not ckpt.exists():
                row = {**base, "status": "error", "error": f"checkpoint missing: {ckpt}"}
                raw.write(json.dumps(row) + "\n"); raw.flush(); os.fsync(raw.fileno())
                print(f"error {cid}: checkpoint missing", flush=True)
                continue
            scratch = SCRATCH_ROOT / cid.replace(":", "-").replace("/", "-")
            print(f"run {cid} ...", flush=True)
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--worker", lane,
                     arch, str(ckpt), str(scratch), str(w), str(h)],
                    capture_output=True, text=True, timeout=WORKER_TIMEOUT_S)
                tail = proc.stderr[-1200:]
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                proc, tail, rc = None, "worker timeout", -1
            row = None
            if proc is not None:
                for line in proc.stdout.splitlines():
                    if line.startswith("ROW_JSON:"):
                        row = json.loads(line[len("ROW_JSON:"):])
            if row is None:
                row = {**base, "status": "error",
                       "error": f"worker rc={rc}; stderr tail:\n{tail}"}
            row.update({**base, "wall_s": round(time.perf_counter() - t0, 1)})
            raw.write(json.dumps(row) + "\n"); raw.flush(); os.fsync(raw.fileno())
            print(f"done {cid}: status={row.get('status')} wall={row['wall_s']}s "
                  f"build3={row.get('build_s_3')} build5={row.get('build_s_5')} "
                  f"ms3={row.get('ms_median_3')} ms5={row.get('ms_median_5')}", flush=True)
    print(f"raw rows -> {RAW_PATH}", flush=True)
    return 0


# --------------------------------------------------------------------------- report

RECOMMEND_MARGIN_PCT = 10.0  # policy, stated on the page: take 5 only if it buys >=10% runtime


def report() -> int:
    from harness.core import Population, Record, Store

    rows = [json.loads(l) for l in RAW_PATH.read_text().splitlines() if l.strip()]
    by_id = {}
    for r in rows:
        by_id[r["row_id"]] = r
    ordered = []
    for lane, arch, config, name in MANIFEST:
        for (w, h) in shapes_for(lane, name):
            cid = _cell_id(lane, arch, config, name, w, h)
            if cid in by_id:
                ordered.append(by_id[cid])
    if not ordered:
        print("no raw rows yet", file=sys.stderr)
        return 2

    import hashlib

    raw_sha = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
    store = Store(session=ordered[-1].get("session", ""))
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"TL{counter:03d}"

    def pop_for(r: dict, level: int, label: str) -> Population:
        items = (f"L{level}/{r['checkpoint']}@{r['w']}x{r['h']}",)
        return Population.of("checkpoint-shape", items,
                             f"{label}: {r['lane']} {r['arch']}/{r.get('config','?')} "
                             f"{r['checkpoint']} {r['w']}x{r['h']} level {level}")

    lines: list[str] = []
    lines.append("# TensorRT builder optimization level 3 vs 5: build time vs runtime per architecture/config/shape.")
    lines.append("#")
    b = ordered[0]
    lines.append(f"# Binding (first row; every row carries its own): {b.get('gpu')} "
                 f"(CC {b.get('compute_capability')}), TensorRT {b.get('tensorrt')}, "
                 f"torch {b.get('torch')}, CUDA {b.get('cuda')}.")
    lines.append(f"# Sessions: {sorted({r.get('session') for r in ordered})}.")
    lines.append(f"# Inputs: real frames - {b.get('frames')}; each cell resizes bank frame 0 (rife: frames 0->1) to its shape.")
    lines.append("# Method: shipped build path per lane (TorchTensorRTHandler fp16 tiling-full "
                 "avg_timing_iters=8 static shape; InterpolateRifeTorch static shape), one subprocess")
    lines.append("# per (row, shape) cell, both levels built there, A/A identity gate (same engine twice, same")
    lines.append(f"# input, byte-equal output), then {ROUNDS} interleaved rounds x {PER_ROUND} calls on CUDA events")
    lines.append("# (rife: wall time of __call__ consumption), median of rounds 2+ (round 1 discarded).")
    lines.append(f"# Decision rule (policy, not a measurement): recommend level 5 only where its median runtime")
    lines.append(f"# beats level 3 by >= {RECOMMEND_MARGIN_PCT:.0f}%; otherwise level 3 (the build time is the tiebreak).")
    lines.append("#")
    lines.append("# lane arch/config | checkpoint | shape | build3_s | build5_s | ms3 | ms5 | delta% (5 vs 3) | A/A | recommend")
    table: list[str] = []
    claim_rows: list[tuple[dict, dict]] = []

    for r in ordered:
        lane, arch, config, name = r["lane"], r["arch"], r.get("config", "?"), r["checkpoint"]
        shape = f"{r['w']}x{r['h']}"
        if r.get("status") == "error":
            table.append(f"# {lane} {arch}/{config} | {name} | {shape} | ERROR: "
                         f"{str(r.get('error',''))[-160:].splitlines()[-1] if r.get('error') else '?'}")
            continue
        instrument = ("TorchTensorRTHandler.build_engine fp16 tiling-full avg_timing_iters=8 static shape; "
                      "runtime CUDA events, 6 interleaved rounds, median of rounds 2+") if lane != "rife" else \
                     ("InterpolateRifeTorch backend=tensorrt trt_static_shape=True constructor build; "
                      "runtime wall __call__ consumption, 6 interleaved rounds, median of rounds 2+")
        config_base = (f"{lane} {arch}/{config} ckpt={name} input {shape} fp16; {r.get('gpu')} "
                       f"CC {r.get('compute_capability')}; TRT {r.get('tensorrt')}; torch {r.get('torch')}; "
                       f"frames: {r.get('frames','')}")
        ids = {}
        for level in LEVELS:
            ids[(level, "build")] = next_id()
            store.emit(Record(
                value=float(r[f"build_s_{level}"]), unit="s",
                population=pop_for(r, level, "engine build wall time"),
                instrument=instrument, config=f"{config_base}; builderOptimizationLevel {level}",
                session=r.get("session", ""), statistic="single", tier="measured",
                id=ids[(level, "build")], run="trt_opt_level_map worker",
                artifact=str(RAW_PATH.relative_to(_ROOT)),
                extra={"aa": bool(r.get("aa", {}).get(str(level), r.get("aa", {}).get(level))),
                       "level": level, "row_id": r["row_id"], "artifact_sha256": raw_sha}))
            ms_id = next_id()
            tier = "measured" if r["status"] == "ok" else "assumed"
            store.emit(Record(
                value=float(r[f"ms_median_{level}"]), unit="ms",
                population=pop_for(r, level, "runtime per call median"),
                instrument=instrument, config=f"{config_base}; builderOptimizationLevel {level}",
                session=r.get("session", ""), statistic="median", tier=tier,
                id=ms_id, run="trt_opt_level_map worker",
                artifact=str(RAW_PATH.relative_to(_ROOT)),
                extra={"rounds_ms": r.get("rounds_ms", {}).get(str(level), r.get("rounds_ms", {}).get(level)),
                       "level": level, "row_id": r["row_id"], "artifact_sha256": raw_sha, "n": ROUNDS - 1,
                       "aa": bool(r.get("aa", {}).get(str(level), r.get("aa", {}).get(level)))}))
            ids[(level, "ms")] = ms_id
        claim_rows.append((r, ids))
        if r["status"] == "ok":
            delta = (r["ms_median_3"] - r["ms_median_5"]) / r["ms_median_3"] * 100.0
            rec = 5 if delta >= RECOMMEND_MARGIN_PCT else 3
            table.append(f"# {lane} {arch}/{config} | {name} | {shape} | {r['build_s_3']:.1f} | {r['build_s_5']:.1f} | "
                         f"{r['ms_median_3']:.2f} | {r['ms_median_5']:.2f} | {delta:+.1f}% | pass | {rec}"
                         + (f" params={r['params']}" if r.get("params") else "")
                         + (f" (detected {r['detected_arch']})" if r.get("detected_arch") else ""))
        else:
            table.append(f"# {lane} {arch}/{config} | {name} | {shape} | {r['build_s_3']:.1f} | {r['build_s_5']:.1f} | "
                         f"(A/A FAIL - no runtime quoted) | fail | -")

    lines.extend(table)
    missing = [_cell_id(lane, arch, config, name, w, h)
               for lane, arch, config, name in MANIFEST
               for (w, h) in shapes_for(lane, name)
               if _cell_id(lane, arch, config, name, w, h) not in by_id]
    if missing:
        lines.append("#")
        lines.append("# NOT RUN (the run was stopped before completion; resume by rerunning the script - "
                     "done cells skip, raw rows persist):")
        for cid in missing:
            lines.append(f"#   {cid}")
    lines.append("#")
    lines.append("# NOT checked (uncovered scope): level 4 (only the 3 and 5 endpoints are measured); other GPU")
    lines.append("# generations (magnitudes/build times are per-SM; the per-architecture/config decision is the")
    lines.append("# transfer hypothesis, spot-checks pending); fp32/int8; dynamic-shape engines; shapes other than")
    lines.append("# 854x480 / 1280x720 / 160x120 tile / 1920x1080 spot rows; wild configs beyond the measured ladder")
    lines.append("# (they interpolate between the measured endpoints, they are not measured); RIFE 4.20 class (no")
    lines.append("# checkpoint in the app catalog); TemporalSPAN (no catalog entry); GMFSS/GIMM/IFRNet (no TRT")
    lines.append("# build in the shipped path - 'TensorRT is not implemented yet' fallback to PyTorch); ESRGAN+ /")
    lines.append("# SPSR / CUGAN / tSCUNet wild tags (spandrel has no such architectures; a checkpoint filed under")
    lines.append("# them would surface as an error or aa-fail row above, not silently pass); scene-change nets;")
    lines.append("# ONNX and NCNN lanes (no TRT builder). App default stays 5 until this map is read.")
    lines.append("#")
    lines.append("# Run: python3 -m harness.cli check harness/model/esrgan-compact/pages/trt-opt-levels.txt "
                 "\\\n#        --records harness/model/esrgan-compact/records/trt-opt-levels.jsonl")
    lines.extend(store.claims_text().strip().splitlines())
    page_path = _ROOT / "harness/model/esrgan-compact/pages/trt-opt-levels.txt"
    page_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rec_path = _ROOT / "harness/model/esrgan-compact/records/trt-opt-levels.jsonl"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    store.dump(str(rec_path))
    print(f"page -> {page_path}\nrecords -> {rec_path} ({counter} records)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=6, metavar=("LANE", "ARCH", "CKPT", "SCRATCH", "W", "H"),
                    help="internal: run one cell (lane arch ckpt scratch-dir width height)")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--prep-frames", action="store_true")
    ap.add_argument("--only", default="", help="substring filter on cell id (smoke runs)")
    args = ap.parse_args(argv)

    if args.prep_frames:
        return prep_frames()
    if args.worker:
        lane, arch, ckpt, scratch, w, h = args.worker
        row = _run_worker(lane, Path(ckpt), Path(scratch), int(w), int(h))
        row["arch"] = arch
        print("ROW_JSON:" + json.dumps(row))
        return 0
    if args.report:
        return report()
    return run_all(args.retry_errors, args.only)


if __name__ == "__main__":
    raise SystemExit(main())
