import sys, os, json, torch, numpy as np, subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent; OUT=HERE.parent/'logs'/'engine-vs-model-current-stack'; OUT.mkdir(parents=True,exist_ok=True); PROJECTS=HERE.parents[4]; FORK=Path(os.environ.get('RVE_ROOT',str(PROJECTS/'REAL-Video-Enhancer'))); sys.path.insert(0,str(FORK/'backend')); sys.path.insert(0,str(FORK/'runtimes'/'pytorch-cuda-cu132'))
from rve_backend.pytorch.spandrel import ModelLoader
from rve_backend.pytorch.upscale_model_wrapper import UpscaleModelWrapper
MODEL=Path(os.environ.get('RVE_MODEL',str(PROJECTS/'article-rve'/'measurements'/'2027-01-02-matched-8bit'/'models_fork'/'2x-AniScale.pth')))
FF=FORK/'bin'/'ffmpeg'; CLIP=Path(os.environ.get('RVE_CLIP', '/home/jorj/2Tb/reuse-corpus/clip_g.mkv'))
raw=subprocess.run([str(FF),'-v','error','-i',str(CLIP),'-frames:v','2','-f','rawvideo','-pix_fmt','rgb24','-'],check=True,capture_output=True).stdout
arr=np.frombuffer(raw,dtype=np.uint8)[:2*1080*1920*3].reshape(2,1080,1920,3)
frames=[torch.from_numpy(arr[i].copy()).permute(2,0,1).contiguous().float().div_(255.0).half().unsqueeze(0).cuda() for i in range(2)]
desc=ModelLoader().load_from_file(str(MODEL)); raw_model=desc.model.eval().cuda().half()
wrapper=UpscaleModelWrapper(str(MODEL), torch.device('cuda',0), torch.float16); padded_model=wrapper.get_model().eval()
def metrics(a,b):
    x=(a.float().clamp(0,1)*255).round().to(torch.int16); y=(b.float().clamp(0,1)*255).round().to(torch.int16)
    d=(x-y).abs().amax(dim=1); return round((d>8).float().mean().item()*100,5), int(d.max().item()), round(d.float().mean().item(),3)
rows=[]
with torch.no_grad():
    for i,f in enumerate(frames):
        a=raw_model(f); b=padded_model(f)
        m=metrics(a,b); rows.append({'frame':i,'over8_pct':m[0],'peak':m[1],'mean_abs':m[2]})
        print('frame',i,'raw vs padded torch', m)
res={'clip':str(CLIP),'model':str(MODEL),'frames':len(frames),'rows':rows,
     'worst_over8_pct':max(r['over8_pct'] for r in rows),'peak_all':max(r['peak'] for r in rows),
     'max_mean_abs':max(r['mean_abs'] for r in rows)}
(OUT/'headpad_results.json').write_text(json.dumps(res,indent=1))
