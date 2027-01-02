#!/usr/bin/env python3
"""Spread-sample check of current int8 body vs fp16 model on clip_g (13 frames across the clip)."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; OUT=HERE.parent/'logs'/'int8-quality-current-stack'; OUT.mkdir(parents=True,exist_ok=True); PROJECTS=HERE.parents[4]; FORK=Path(os.environ.get('RVE_ROOT',str(PROJECTS/'REAL-Video-Enhancer'))); sys.path.insert(0,str(FORK/'backend')); sys.path.insert(0,str(FORK/'runtimes'/'pytorch-cuda-cu132'))
FF=FORK/'bin'/'ffmpeg'; CLIP=Path(os.environ.get('RVE_CLIP', '/home/jorj/2Tb/reuse-corpus/clip_g.mkv'))
MODEL=Path(os.environ.get('RVE_MODEL',str(PROJECTS/'article-rve'/'measurements'/'2027-01-02-matched-8bit'/'models_fork'/'2x-AniScale.pth')))
os.environ['RVE_INT8_CALIB_CACHE']='0'; os.environ['RVE_INT8_NO_EVENTS']='1'
from rve_backend.pytorch.upscale_model_wrapper import UpscaleModelWrapper
from rve_backend.pytorch.compact.int8_body import Int8Body
idx=[0,42,84,126,169,211,253,295,338,380,422,464,503]
sel='+'.join(f'eq(n,{i})' for i in idx)
raw=subprocess.run([str(FF),'-v','error','-i',str(CLIP),'-vf',f"select='{sel}'",'-vsync','0','-f','rawvideo','-pix_fmt','rgb24','-'],check=True,capture_output=True).stdout
H,W=1080,1920
arr=np.frombuffer(raw,dtype=np.uint8)[:len(idx)*H*W*3].reshape(len(idx),H,W,3)
frames=[torch.from_numpy(arr[i].copy()).permute(2,0,1).contiguous().float().div_(255.0).half().unsqueeze(0).cuda() for i in range(len(idx))]
wrapper=UpscaleModelWrapper(str(MODEL),torch.device('cuda',0),torch.float16); model=wrapper.get_model().eval()
def metrics(ref,got):
    a=(ref.float().clamp(0,1)*255.0).round().to(torch.int16); b=(got.float().clamp(0,1)*255.0).round().to(torch.int16)
    d=(a-b).abs(); wc=d.amax(dim=1)
    return {'over8_pct':round((wc>8).float().mean().item()*100,6),'peak':int(wc.max().item()),'mean_abs':round(d.float().mean().item(),4)}
with torch.no_grad():
    refs=[model(f).float().cpu() for f in frames]
body=Int8Body(model)
with torch.no_grad():
    body.calibrate([frames[0]]); body._build(); body.out_yuv=False; body.out_yuv10=False
    rows=[]
    for i,f in enumerate(frames):
        y=body(f); torch.cuda.synchronize()
        m=metrics(refs[i],y.float().cpu()); m['source_frame']=idx[i]; rows.append(m)
res={'clip':str(CLIP),'model':str(MODEL),'frames':len(idx),'source_frames':idx,'rows':rows,
     'worst_over8_pct':max(r['over8_pct'] for r in rows),'worst_frame':max(rows,key=lambda r:r['over8_pct'])['source_frame'],
     'peak_all':max(r['peak'] for r in rows),'mean_abs_avg':round(sum(r['mean_abs'] for r in rows)/len(rows),4)}
(OUT/'spread_results.json').write_text(json.dumps(res,indent=1))
print(json.dumps(res,indent=1))
