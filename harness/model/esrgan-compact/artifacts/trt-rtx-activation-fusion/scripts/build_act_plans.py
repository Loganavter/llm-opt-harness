import argparse, collections, json, os, tempfile, time
import torch, torch.nn as nn, torch.nn.functional as F, torch_tensorrt, tensorrt as trt
SCALE=1.0507009873554804934193349852946; ALPHA=1.6732632423543772848170429916717
class M(nn.Module):
    def __init__(self, form):
        super().__init__(); self.form=form; self.conv1=nn.Conv2d(64,64,3,1,1); self.conv2=nn.Conv2d(64,64,3,1,1)
        self.w1=nn.Parameter(torch.full((1,),0.25)); self.wc=nn.Parameter(torch.linspace(-0.2,0.5,64))
    def forward(self,x):
        y=self.conv1(x); f=self.form
        if f=='selu_plain': y=torch.nn.functional.selu(y)
        elif f=='selu_rewrite': y=SCALE*(torch.maximum(y, torch.zeros_like(y)) + ALPHA*(torch.exp(torch.minimum(y, torch.zeros_like(y)))-1.0))
        elif f=='softplus_plain': y=F.softplus(y)
        elif f=='softplus_rewrite': y=torch.relu(y)+torch.log1p(torch.exp(-torch.abs(y)))
        elif f=='prelu_scalar_plain': y=F.prelu(y, self.w1)
        elif f=='prelu_scalar_rewrite': y=torch.relu(y)+self.w1*torch.clamp(y,max=0)
        elif f=='prelu_channel_plain': y=F.prelu(y, self.wc)
        elif f=='prelu_channel_rewrite':
            w=self.wc.view(1,-1,1,1); y=torch.relu(y)+w*torch.clamp(y,max=0)
        else: raise ValueError(f)
        return self.conv2(y)

ap=argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('--stacks-root', default='/tmp/opencode/trt-verify/acts')
a=ap.parse_args()
outroot=os.path.join(a.stacks_root,a.stack); os.makedirs(outroot,exist_ok=True)
forms=['selu_plain','selu_rewrite','softplus_plain','softplus_rewrite','prelu_scalar_plain','prelu_scalar_rewrite','prelu_channel_plain','prelu_channel_rewrite']
meta={}
for shape_tag,H,W in [('timing',480,854),('parity',64,64)]:
    for form in forms:
        torch.manual_seed(1234)
        m=M(form).eval().half().cuda()
        x=torch.randn(1,64,H,W,dtype=torch.float16,device='cuda')
        t0=time.time()
        with torch.inference_mode():
            ep=torch.export.export(m,(x,))
            mod=torch_tensorrt.dynamo.compile(ep,(x,),min_block_size=1,optimization_level=3,tiling_optimization_level='full')
        build_s=time.time()-t0
        path=tempfile.mktemp(suffix='.engine'); torch_tensorrt.save(mod,path,output_format='torchscript',inputs=(x,))
        loaded=torch.jit.load(path,map_location='cuda:0'); ch=next(c for c in loaded.modules() if hasattr(c,'engine'))
        info=json.loads(ch.engine.get_engine_layer_info()); names=[str(l) for l in info['Layers']]
        hist=collections.Counter()
        for l in names:
            if l.startswith('['): hist[l.split(']')[0][1:]]+=1
            elif l.startswith('__myl_'): hist['myl:'+l[len('__myl_'):].rsplit('_myl',1)[0]]+=1
            else: hist['other']+=1
        plan=bytes(ch.engine.serialized_engine_tensor().numpy().tobytes())
        ppath=os.path.join(outroot,f'{shape_tag}_{form}.plan'); open(ppath,'wb').write(plan)
        meta[f'{shape_tag}_{form}']={'form':form,'shape_tag':shape_tag,'H':H,'W':W,'layers':len(names),'layers_hist':dict(hist),'build_s':build_s,'plan_bytes':len(plan),'version_tt':torch_tensorrt.__version__,'version_trt':trt.__version__}
        print('PLAN',shape_tag,form,a.stack,'layers',len(names),'build_s',round(build_s,2),'hist',dict(hist),flush=True)
open(os.path.join(outroot,'meta.json'),'w').write(json.dumps(meta,indent=1))
