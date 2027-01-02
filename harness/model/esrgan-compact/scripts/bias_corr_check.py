#!/usr/bin/env python3
"""RVE_INT8_BIAS_CORR=0 vs 1 on 2x-AniScale / clip_g spread frames (same calibration as smooth_beacon_probe.py)."""
import gc, json, os, subprocess, sys
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; OUT=HERE.parent/'logs'/'smooth-beacon'; OUT.mkdir(parents=True,exist_ok=True); PROJECTS=HERE.parents[4]; FORK=Path(os.environ.get('RVE_ROOT',str(PROJECTS/'REAL-Video-Enhancer')))
sys.path.insert(0,str(FORK/'backend')); sys.path.insert(0,str(FORK/'runtimes'/'pytorch-cuda-cu132'))
FF=FORK/'bin'/'ffmpeg'; CLIP=Path('/home/jorj/2Tb/reuse-corpus/clip_g.mkv')
MODEL=Path(os.environ.get('RVE_MODEL',str(PROJECTS/'article-rve'/'measurements'/'2027-01-02-matched-8bit'/'models_fork'/'2x-AniScale.pth')))
IDX=[0,42,84,126,169,211,253,295,338,380,422,464,503]; CALIB=[0,42,84,126]; HELD=[169,211,253,295,338,380,422,464,503]
os.environ.update({'RVE_INT8_CALIB_CACHE':'0','RVE_INT8_NO_EVENTS':'1','RVE_TAIL_YUV':'0','RVE_TAIL_YUV10':'0'})
for k in ('RVE_INT8_SMOOTH','RVE_INT8_GRID_FIT','RVE_INT8_GRID_K','RVE_INT8_BIAS_CORR'): os.environ.pop(k,None)
from rve_backend.pytorch.upscale_model_wrapper import UpscaleModelWrapper
from rve_backend.pytorch.compact.int8_body import Int8Body
H,W=1080,1920
sel='+'.join(f'eq(n,{i})' for i in IDX)
raw=subprocess.run([str(FF),'-v','error','-i',str(CLIP),'-vf',f"select='{sel}'",'-vsync','0','-f','rawvideo','-pix_fmt','rgb24','-'],check=True,capture_output=True).stdout
arr=np.frombuffer(raw,dtype=np.uint8)[:len(IDX)*H*W*3].reshape(len(IDX),H,W,3)
frames=[torch.from_numpy(arr[i].copy()).permute(2,0,1).contiguous().float().div_(255.0).half().unsqueeze(0).cuda() for i in range(len(IDX))]
by={i:frames[k] for k,i in enumerate(IDX)}; calib=[by[i] for i in CALIB]
model=UpscaleModelWrapper(str(MODEL),torch.device('cuda',0),torch.float16).get_model().eval()
def metrics(ref,got):
    a=(ref.float().clamp(0,1)*255.0).round().to(torch.int16); b=(got.float().clamp(0,1)*255.0).round().to(torch.int16)
    d=(a-b).abs(); wc=d.amax(dim=1)
    return {'over8_pct':round((wc>8).float().mean().item()*100,6),'peak':int(wc.max().item()),'mean_abs':round(d.float().mean().item(),4)}
with torch.no_grad(): refs={i:model(by[i]).float().cpu() for i in IDX}
res={'clip':str(CLIP),'model':str(MODEL),'calib_frames':CALIB,'variants':{}}
for name,env in (('bias_off',None),('bias_on','1')):
    os.environ.pop('RVE_INT8_BIAS_CORR',None)
    if env: os.environ['RVE_INT8_BIAS_CORR']=env
    body=Int8Body(model)
    with torch.no_grad():
        body.calibrate(calib); body._build()
    body.out_yuv=False; body.out_yuv10=False
    rows=[]
    with torch.no_grad():
        for i in IDX:
            y=body(by[i]); torch.cuda.synchronize(); m=metrics(refs[i],y.float().cpu()); m['source_frame']=i; rows.append(m)
    held=[r for r in rows if r['source_frame'] in HELD]
    res['variants'][name]={'rows':rows,'all':{'worst_over8_pct':max(r['over8_pct'] for r in rows),'peak':max(r['peak'] for r in rows),'mean_abs_avg':round(sum(r['mean_abs'] for r in rows)/len(rows),4)},
        'heldout':{'worst_over8_pct':max(r['over8_pct'] for r in held),'worst_frame':max(held,key=lambda r:r['over8_pct'])['source_frame'],'peak':max(r['peak'] for r in held),'mean_abs_avg':round(sum(r['mean_abs'] for r in held)/len(held),4)}}
    print(name, res['variants'][name]['heldout'], flush=True)
    del body; gc.collect(); torch.cuda.empty_cache()
(OUT/'bias_corr_results.json').write_text(json.dumps(res,indent=1))
print('saved')
