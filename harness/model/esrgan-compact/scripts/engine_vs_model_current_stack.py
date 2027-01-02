import sys, os, json, torch, numpy as np, subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent; OUT=HERE.parent/'logs'/'engine-vs-model-current-stack'; OUT.mkdir(parents=True,exist_ok=True); PROJECTS=HERE.parents[4]; FORK=Path(os.environ.get('RVE_ROOT',str(PROJECTS/'REAL-Video-Enhancer'))); sys.path.insert(0,str(FORK/'backend')); sys.path.insert(0,str(FORK/'runtimes'/'pytorch-cuda-cu132')); sys.path.insert(0,str(FORK/'vendor'/'trt-standard-2.15.0'))
import torch_tensorrt
from rve_backend.pytorch.upscale_model_wrapper import UpscaleModelWrapper
MODELDIR=Path(os.environ.get('RVE_MODEL_DIR',str(PROJECTS/'article-rve'/'measurements'/'2027-01-02-matched-8bit'/'models_fork'))); MODEL=MODELDIR/'2x-AniScale.pth'
ENG=list(MODELDIR.glob('*1920x1080*flavor-standard*'))[0]
FF=FORK/'bin'/'ffmpeg'; CLIP=Path(os.environ.get('RVE_CLIP', '/home/jorj/2Tb/reuse-corpus/clip_g.mkv'))
idx=[0,42,84,126,169,211,253,295,338,380,422,464,503]
sel='+'.join(f'eq(n,{i})' for i in idx)
raw=subprocess.run([str(FF),'-v','error','-i',str(CLIP),'-vf',f"select='{sel}'",'-vsync','0','-f','rawvideo','-pix_fmt','rgb24','-'],check=True,capture_output=True).stdout
arr=np.frombuffer(raw,dtype=np.uint8)[:len(idx)*1080*1920*3].reshape(len(idx),1080,1920,3)
frames=[torch.from_numpy(arr[i].copy()).permute(2,0,1).contiguous().float().div_(255.0).half().unsqueeze(0).cuda() for i in range(len(idx))]
wrapper=UpscaleModelWrapper(str(MODEL),torch.device('cuda',0),torch.float16); model=wrapper.get_model().eval(); eng=torch_tensorrt.load(str(ENG))
def metrics(a,b):
    x=(a.float().clamp(0,1)*255).round().to(torch.int16); y=(b.float().clamp(0,1)*255).round().to(torch.int16)
    d=(x-y).abs().amax(dim=1); return round((d>8).float().mean().item()*100,6), int(d.max().item()), round(d.float().mean().item(),4)
rows=[]
with torch.no_grad():
    for i,f in enumerate(frames):
        e=eng(f); m=model(f)
        if isinstance(e,(tuple,list)): e=e[0]
        o,p,ma=metrics(m,e); rows.append({'source_frame':idx[i],'over8_pct':o,'peak':p,'mean_abs':ma})
res={'clip':str(CLIP),'model':str(MODEL),'engine':str(ENG),'frames':len(idx),'rows':rows,
     'worst_over8_pct':max(r['over8_pct'] for r in rows),'peak_all':max(r['peak'] for r in rows),
     'mean_abs_avg':round(sum(r['mean_abs'] for r in rows)/len(rows),4)}
(OUT/'engine_results.json').write_text(json.dumps(res,indent=1))
print(json.dumps(res,indent=1))
