import argparse, json, os, sys, time
import numpy as np, torch, torch_tensorrt, tensorrt as trt
ap=argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('--root', default='/tmp/opencode/trt-verify/acts'); ap.add_argument('--iters', type=int, default=40); ap.add_argument('--warmup', type=int, default=10)
a=ap.parse_args()
forms=['selu_plain','selu_rewrite','softplus_plain','softplus_rewrite','prelu_scalar_plain','prelu_scalar_rewrite','prelu_channel_plain','prelu_channel_rewrite']
DT={trt.DataType.FLOAT:torch.float32, trt.DataType.HALF:torch.float16}
torch.manual_seed(42)
x=torch.randn(1,64,480,854,dtype=torch.float16,device='cuda')
out={}
for form in forms:
    path=os.path.join(a.root,a.stack,f'timing_{form}.plan')
    eng=trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(path,'rb').read())
    ctx=eng.create_execution_context(); names=[eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
    inp=next(n for n in names if eng.get_tensor_mode(n)==trt.TensorIOMode.INPUT)
    outp=next(n for n in names if eng.get_tensor_mode(n)==trt.TensorIOMode.OUTPUT)
    odt=DT[eng.get_tensor_dtype(outp)]; oshape=tuple(ctx.get_tensor_shape(outp))
    y=torch.empty(oshape,device='cuda',dtype=odt)
    ctx.set_tensor_address(inp,int(x.data_ptr())); ctx.set_tensor_address(outp,int(y.data_ptr()))
    stream=torch.cuda.current_stream().cuda_stream
    for _ in range(a.warmup): ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    ev=[]
    for _ in range(a.iters):
        s=torch.cuda.Event(True); e=torch.cuda.Event(True); s.record(); ctx.execute_async_v3(stream); e.record(); ev.append((s,e))
    torch.cuda.synchronize()
    vals=[s.elapsed_time(e) for s,e in ev]
    out[form]={'median_ms': float(np.median(vals)), 'mean_ms': float(np.mean(vals)), 'min_ms': float(min(vals)), 'max_ms': float(max(vals)), 'values': vals, 'version_trt': trt.__version__}
print(json.dumps(out))
