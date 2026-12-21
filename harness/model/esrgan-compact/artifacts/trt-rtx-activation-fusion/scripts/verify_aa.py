"""A/A gate for the TensorRT-RTX activation fusion A/B plans.

Loads every saved parity plan for one stack, runs each 16-input sample twice through
the same execution context, and reports whether the two outputs are identical.  Reads
only saved plans: it neither rebuilds nor overwrites parity outputs.

Run once per stack with that stack's torch_tensorrt/tensorrt on PYTHONPATH:
    python3 verify_aa.py <stack> --root <acts-root>
"""
import argparse, hashlib, json, os
import torch, torch_tensorrt, tensorrt as trt

ap = argparse.ArgumentParser()
ap.add_argument("stack")
ap.add_argument("--root", default="/tmp/opencode/trt-verify/acts")
a = ap.parse_args()
FORMS = ["selu_plain", "selu_rewrite", "softplus_plain", "softplus_rewrite",
         "prelu_scalar_plain", "prelu_scalar_rewrite",
         "prelu_channel_plain", "prelu_channel_rewrite"]
DT = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
out = {}
for form in FORMS:
    path = os.path.join(a.root, a.stack, f"parity_{form}.plan")
    raw = open(path, "rb").read()
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(raw)
    ctx = eng.create_execution_context()
    names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
    inp = next(n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
    outp = next(n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
    idt = DT[eng.get_tensor_dtype(inp)]
    odt = DT[eng.get_tensor_dtype(outp)]
    ishape = tuple(ctx.get_tensor_shape(inp))
    oshape = tuple(ctx.get_tensor_shape(outp))
    y = torch.empty(oshape, device="cuda", dtype=odt)
    mismatched = []
    for i in range(16):
        g = torch.Generator(device="cpu")
        g.manual_seed(100 + i)
        x = torch.randn(*ishape, dtype=torch.float32, generator=g).to("cuda", dtype=idt)
        ctx.set_tensor_address(inp, int(x.data_ptr()))
        ctx.set_tensor_address(outp, int(y.data_ptr()))
        stream = torch.cuda.current_stream().cuda_stream
        ctx.execute_async_v3(stream)
        torch.cuda.synchronize()
        y1 = y.clone()
        ctx.execute_async_v3(stream)
        torch.cuda.synchronize()
        if not torch.equal(y1, y):
            mismatched.append(i)
    out[form] = {
        "aa_identical": not mismatched,
        "mismatched_inputs": mismatched,
        "n_inputs": 16,
        "shape": list(oshape),
        "dtype": str(idt),
        "plan_sha256": hashlib.sha256(raw).hexdigest(),
    }
print(json.dumps({"stack": a.stack, "tensorrt": trt.__version__, "forms": out}, indent=1))
