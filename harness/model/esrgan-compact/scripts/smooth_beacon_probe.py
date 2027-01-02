#!/usr/bin/env python3
"""Item 10: per-hop SmoothQuant s and Beacon clipping-aware fit / EC, on the current int8 body stack.

Model 2x-AniScale.pth, clip_g 1920x1080 8-bit, calibration frames 0/42/84/126, evaluation on the 13-frame
spread set (0,42,...,503) of 2027-01-02-int8-spread. Injecting per-hop per-channel grids through
RVE_INT8_GRID_FIT is arithmetically identical to folding a per-channel scale into the hop weights:
weight = w*grid and codes = round(x/grid), the same identity SmoothQuant s uses (W*s, x/s).

Variants:
  base                         shipped K=2 per-channel grids
  smooth_a03/a05               single-s RVE_INT8_SMOOTH control (real env path)
  single_inject_a03/a05        same scales injected as grid*s (equivalence check)
  perhop_a03/a05               per-hop s_i = max|X_i|^alpha / max|W_i|^(1-alpha) from calibration grids
  beacon_ls                    least-squares per-hop scale (Beacon closed form, fit on fp16 calib activations)
  beacon_clip_tau{000,0001,001,005,05}  c = max(c_ls, quantile(|y|, 1-tau)/127)
  beacon_ec                    sequential fit on the partially quantised model's inputs
"""
import gc, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'logs' / 'smooth-beacon'
(OUT / 'fits').mkdir(parents=True, exist_ok=True)
PROJECTS = HERE.parents[4]
FORK = Path(os.environ.get('RVE_ROOT', str(PROJECTS / 'REAL-Video-Enhancer')))
sys.path.insert(0, str(FORK / 'backend'))
sys.path.insert(0, str(FORK / 'runtimes' / 'pytorch-cuda-cu132'))
FF = FORK / 'bin' / 'ffmpeg'
CLIP = Path(os.environ.get('RVE_CLIP', '/home/jorj/2Tb/reuse-corpus/clip_g.mkv'))
MODEL = Path(os.environ.get('RVE_MODEL', str(PROJECTS / 'article-rve' / 'measurements' / '2027-01-02-matched-8bit' / 'models_fork' / '2x-AniScale.pth')))
IDX = [0, 42, 84, 126, 169, 211, 253, 295, 338, 380, 422, 464, 503]
CALIB = [0, 42, 84, 126]
EVAL_HELDOUT = [169, 211, 253, 295, 338, 380, 422, 464, 503]

os.environ.update({'RVE_INT8_CALIB_CACHE': '0', 'RVE_INT8_NO_EVENTS': '1',
                   'RVE_TAIL_YUV': '0', 'RVE_TAIL_YUV10': '0'})
for k in ('RVE_INT8_SMOOTH', 'RVE_INT8_SMOOTH_ALPHA', 'RVE_INT8_GRID_FIT', 'RVE_INT8_GRID_K',
          'RVE_INT8_BIAS_CORR', 'RVE_INT8_PER_CHANNEL', 'RVE_INT8_GRID_MARGIN'):
    os.environ.pop(k, None)

from rve_backend.pytorch.upscale_model_wrapper import UpscaleModelWrapper
from rve_backend.pytorch.compact.int8_body import Int8Body, smooth_scales

H, W = 1080, 1920
sel = '+'.join(f'eq(n,{i})' for i in IDX)
raw = subprocess.run([str(FF), '-v', 'error', '-i', str(CLIP), '-vf', f"select='{sel}'",
                      '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                     check=True, capture_output=True).stdout
arr = np.frombuffer(raw, dtype=np.uint8)[:len(IDX) * H * W * 3].reshape(len(IDX), H, W, 3)
frames = [torch.from_numpy(arr[i].copy()).permute(2, 0, 1).contiguous().float().div_(255.0).half()
          .unsqueeze(0).cuda() for i in range(len(IDX))]
by_idx = {idx: frames[k] for k, idx in enumerate(IDX)}
calib_frames = [by_idx[i] for i in CALIB]

wrapper = UpscaleModelWrapper(str(MODEL), torch.device('cuda', 0), torch.float16)
model = wrapper.get_model().eval()


def metrics(ref, got):
    a = (ref.float().clamp(0, 1) * 255.0).round().to(torch.int16)
    b = (got.float().clamp(0, 1) * 255.0).round().to(torch.int16)
    d = (a - b).abs()
    wc = d.amax(dim=1)
    return {'over8_pct': round((wc > 8).float().mean().item() * 100, 6),
            'peak': int(wc.max().item()),
            'mean_abs': round(d.float().mean().item(), 4)}


with torch.no_grad():
    refs = {idx: model(by_idx[idx]).float().cpu() for idx in IDX}


def save_grids(name, grids):
    path = OUT / 'fits' / f'{name}.npz'
    np.savez(path, **{f'grid_{i}': np.asarray(g, dtype=np.float32).reshape(64) for i, g in enumerate(grids)})
    return str(path)


def build_body(fit_path=None, smooth_env=None):
    os.environ.pop('RVE_INT8_GRID_FIT', None)
    os.environ.pop('RVE_INT8_SMOOTH', None)
    os.environ.pop('RVE_INT8_SMOOTH_ALPHA', None)
    if fit_path:
        os.environ['RVE_INT8_GRID_FIT'] = fit_path
    if smooth_env is not None:
        os.environ['RVE_INT8_SMOOTH'], os.environ['RVE_INT8_SMOOTH_ALPHA'] = smooth_env
    body = Int8Body(model)
    with torch.no_grad():
        body.calibrate(calib_frames)
        body._build()
    body.out_yuv = False
    body.out_yuv10 = False
    return body


def measure(body):
    rows = []
    with torch.no_grad():
        for idx in IDX:
            y = body(by_idx[idx])
            torch.cuda.synchronize()
            m = metrics(refs[idx], y.float().cpu())
            m['source_frame'] = idx
            rows.append(m)
    held = [r for r in rows if r['source_frame'] in EVAL_HELDOUT]
    def summ(rs):
        return {'worst_over8_pct': max(r['over8_pct'] for r in rs),
                'worst_frame': max(rs, key=lambda r: r['over8_pct'])['source_frame'],
                'peak': max(r['peak'] for r in rs),
                'mean_abs_avg': round(sum(r['mean_abs'] for r in rs) / len(rs), 4),
                'frames': len(rs)}
    return {'rows': rows, 'all': summ(rows), 'heldout': summ(held)}


results = {'clip': str(CLIP), 'model': str(MODEL), 'calib_frames': CALIB,
           'eval_frames': IDX, 'heldout_frames': EVAL_HELDOUT, 'variants': {}}


def run_variant(name, fit_path=None, smooth_env=None, keep_body=False):
    body = build_body(fit_path, smooth_env)
    r = measure(body)
    results['variants'][name] = r
    print(f"{name:26s} heldout worst {r['heldout']['worst_over8_pct']:.6f}% (frame {r['heldout']['worst_frame']}) "
          f"peak {r['heldout']['peak']:2d} mean {r['heldout']['mean_abs_avg']:.4f} | "
          f"all worst {r['all']['worst_over8_pct']:.6f}%", flush=True)
    if keep_body:
        return body, r
    del body
    gc.collect(); torch.cuda.empty_cache()
    return None, r


# 1. baseline and collect its grids
base_body, _ = run_variant('base', keep_body=True)
s_act, outs = base_body._grids
s_grids = [g.detach().float().cpu().numpy().copy() for g in base_body._hop_grids]
s_out = outs[-1].detach().float().cpu().numpy().copy()
wmax = [base_body.inner[i].weight.detach().float().abs().amax(dim=(0, 2, 3)).cpu().numpy()
        for i in range(16)]
actmax = [s_act.detach().float().cpu().numpy() * 127.0] + \
         [outs[i].detach().float().cpu().numpy() * 127.0 for i in range(15)]
del base_body
gc.collect(); torch.cuda.empty_cache()


def smooth_s(act, w, alpha):
    return smooth_scales(torch.tensor(act) * 127.0, torch.tensor(w) * 127.0, alpha).numpy()


# 2. single-s real env + injection
for a, tag in ((0.3, 'a03'), (0.5, 'a05')):
    run_variant(f'smooth_{tag}', smooth_env=('1', str(a)))
    s = smooth_scales(torch.tensor(actmax[0]), torch.tensor(wmax[0]), a).numpy()
    grids = [s_grids[i] * s for i in range(16)]
    run_variant(f'single_inject_{tag}', fit_path=save_grids(f'single_inject_{tag}', grids))

# 3. per-hop s
for a, tag in ((0.3, 'a03'), (0.5, 'a05')):
    grids = []
    for i in range(16):
        si = smooth_scales(torch.tensor(actmax[i]), torch.tensor(wmax[i]), a).numpy()
        grids.append(s_grids[i] * si)
    run_variant(f'perhop_{tag}', fit_path=save_grids(f'perhop_{tag}', grids))

# 4. activation capture on calib frames: one hop at a time across the 4 frames
acts = []
with torch.no_grad():
    for f in calib_frames:
        a = model.body[0](f)
        a = F.prelu(a, model.body[1].weight)
        acts.append(a)                       # input to hop 0, fp16 (1,64,H,W)
inner_conv = [model.body[2 + 2 * i] for i in range(16)]
inner_prelu = [model.body[3 + 2 * i] for i in range(16)]

ls_grids, clip_grids = [], {0.0: [], 0.001: [], 0.01: [], 0.05: []}
sub_samples = {k: [] for k in clip_grids}
num_h = [np.zeros(64, dtype=np.float64) for _ in range(16)]
den_h = [np.zeros(64, dtype=np.float64) for _ in range(16)]
max_h = [np.zeros(64, dtype=np.float64) for _ in range(16)]
with torch.no_grad():
    for hop in range(16):
        g = torch.tensor(s_grids[hop], dtype=torch.float32, device='cuda').view(1, 64, 1, 1)
        num = np.zeros(64, dtype=np.float64); den = np.zeros(64, dtype=np.float64)
        mx = np.zeros(64, dtype=np.float64)
        subs = []
        for a in acts:
            y = a.float()
            mx = np.maximum(mx, y.abs().amax(dim=(0, 2, 3)).cpu().numpy().astype(np.float64))
            q = torch.floor(y / g + 0.5).clamp(-127, 127)
            num += (y * q).sum(dim=(0, 2, 3)).cpu().numpy().astype(np.float64)
            den += (q * q).sum(dim=(0, 2, 3)).cpu().numpy().astype(np.float64)
            subs.append(y[:, :, ::8, ::8].abs().reshape(64, -1).cpu())
        c_ls = (num / np.maximum(den, 1.0)).astype(np.float32)
        abs_sub = torch.cat(subs, dim=1)
        ls_grids.append(c_ls)
        for tau in clip_grids:
            if tau == 0.0:
                cmin = (mx / 127.0).astype(np.float32)
            else:
                qv = torch.quantile(abs_sub, 1.0 - tau, dim=1).numpy().astype(np.float32) / 127.0
                cmin = qv
            clip_grids[tau].append(np.maximum(c_ls, cmin).astype(np.float32))
        if hop < 15:
            acts = [F.prelu(inner_conv[hop](a), inner_prelu[hop].weight) for a in acts]
        print(f'  fit hop {hop}: grid mean ratio ls/K2 {float(np.mean(c_ls / s_grids[hop])):.3f}', flush=True)

run_variant('beacon_ls', fit_path=save_grids('beacon_ls', ls_grids))
(OUT / 'smooth_beacon_partial.json').write_text(json.dumps(results, indent=1))
for tau in sorted(clip_grids):
    tag = '000' if tau == 0.0 else str(tau).replace('0.', '').rstrip('0')
    run_variant(f'beacon_clip_tau{tag}', fit_path=save_grids(f'beacon_clip_tau{tag}', clip_grids[tau]))

# 5. Beacon EC: sequential fit against the partially quantised model's inputs
def conv3x3_gemm(codes, w_q):
    # 9 shifted (N,64)@(64,64) float32 matmuls; avoids cuDNN's 31 GiB im2col workspace on 1080p fp32
    h, w = codes.shape[2], codes.shape[3]
    padded = F.pad(codes, (1, 1, 1, 1)).permute(0, 2, 3, 1).contiguous()[0]
    out = torch.zeros((h * w, w_q.shape[0]), device=codes.device, dtype=torch.float32)
    for i in range(3):
        for j in range(3):
            a = padded[i:i + h, j:j + w, :].reshape(h * w, codes.shape[1])
            out.addmm_(a, w_q[:, :, i, j].t())
            del a
    return out.reshape(1, h, w, w_q.shape[0]).permute(0, 3, 1, 2)


ec_grids = []
with torch.no_grad():
    xs = []
    for f in calib_frames:
        a = model.body[0](f)
        xs.append(F.prelu(a, model.body[1].weight).half())
    for hop in range(16):
        gbase = torch.tensor(s_grids[hop], dtype=torch.float32, device='cuda').view(1, 64, 1, 1)
        num = np.zeros(64, dtype=np.float64); den = np.zeros(64, dtype=np.float64)
        for x in xs:
            yf = x.float()
            q = torch.floor(yf / gbase + 0.5).clamp(-127, 127)
            num += (yf * q).sum(dim=(0, 2, 3)).cpu().numpy().astype(np.float64)
            den += (q * q).sum(dim=(0, 2, 3)).cpu().numpy().astype(np.float64)
            del yf, q
        c_ec = (num / np.maximum(den, 1.0)).astype(np.float32)
        ec_grids.append(c_ec)
        grid_t = torch.tensor(c_ec, device='cuda').view(1, 64, 1, 1)
        w = inner_conv[hop].weight.detach().float()
        gw = w * grid_t.view(1, 64, 1, 1)
        w_sc = gw.abs().amax(dim=(1, 2, 3), keepdim=True) / 127.0
        w_q = torch.round(gw / w_sc.clamp_min(1e-8)).clamp(-127, 127)
        new_xs = []
        for x in xs:
            codes = torch.floor(x.float() / grid_t + 0.5).clamp(-127, 127)
            z = conv3x3_gemm(codes, w_q) * w_sc.view(1, 64, 1, 1) + inner_conv[hop].bias.detach().float().view(1, 64, 1, 1)
            z = F.prelu(z, inner_prelu[hop].weight.detach().float())
            new_xs.append(z.half())
            del codes, z
        xs = new_xs
        gc.collect(); torch.cuda.empty_cache()
        print(f'  EC hop {hop}: grid mean ratio ec/K2 {float(np.mean(c_ec / s_grids[hop])):.3f}', flush=True)

run_variant('beacon_ec', fit_path=save_grids('beacon_ec', ec_grids))

def ratio_stats(grids):
    rat = np.stack([g / s_grids[i] for i, g in enumerate(grids)])
    return {'mean_ratio_vs_K2': round(float(rat.mean()), 4), 'min_ratio': round(float(rat.min()), 4),
            'max_ratio': round(float(rat.max()), 4)}

results['grids'] = {'smooth_single_a05': ratio_stats([s_grids[i] * smooth_scales(torch.tensor(actmax[0]), torch.tensor(wmax[0]), 0.5).numpy() for i in range(16)]),
                    'smooth_perhop_a05': ratio_stats([s_grids[i] * smooth_scales(torch.tensor(actmax[i]), torch.tensor(wmax[i]), 0.5).numpy() for i in range(16)]),
                    'beacon_ls': ratio_stats(ls_grids), 'beacon_ec': ratio_stats(ec_grids)}
for tau in sorted(clip_grids):
    tag = '000' if tau == 0.0 else str(tau).replace('0.', '').rstrip('0')
    results['grids'][f'beacon_clip_tau{tag}'] = ratio_stats(clip_grids[tau])

(OUT / 'smooth_beacon_results.json').write_text(json.dumps(results, indent=1))
print('saved', OUT / 'smooth_beacon_results.json')
