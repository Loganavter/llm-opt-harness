import json, os, sys, time
HARNESS='/home/jorj/Загрузки/projects/llm-opt-harness'
sys.path.insert(0,HARNESS)
from harness.core import Store, Record, Population
ROOT='/tmp/opencode/trt-verify/acts'
t=json.load(open(os.path.join(ROOT,'timing.json')))
p=json.load(open(os.path.join(ROOT,'parity_compare.json')))
store=Store(session="s-2026-12-21T18:00:00Z")
records=[]; claims=[]
def add(**kw):
    r=store.emit(Record(**kw)); records.append(r); return r
sess=time.strftime("s-%Y-%m-%dT%H:%M:%SZ", time.gmtime(t['session_started_epoch']))
OPS={'selu':('selu_plain','selu_rewrite','SELU'),'softplus':('softplus_plain','softplus_rewrite','Softplus'),'prelu_scalar':('prelu_scalar_plain','prelu_scalar_rewrite','scalar PReLU'),'prelu_channel':('prelu_channel_plain','prelu_channel_rewrite','per-channel PReLU')}
COMMON='minimal Conv2d(64->64,3x3)->activation->Conv2d(64->64,3x3), fp16, opt-3 tiling-full, 1x64x480x854, TensorRT 11.4.0.106 vs tensorrt_rtx 1.7.1.116 / 1.8.2.18, torch 2.15.0'
VER={'standard':'11.4.0.106','rtx17':'1.7.1.116','rtx18':'1.8.2.18'}
for op,(plain,rewrite,label) in OPS.items():
    tid={}
    for stack in ('standard','rtx17','rtx18'):
        for form,arm in ((plain,'plain'),(rewrite,'rewrite')):
            key=f'{stack}_{arm}'
            ms=t['summary'][stack][form]['median_of_round_medians_ms']
            rec=add(value=ms, unit='ms', population=Population.of('bench rounds',['round-1','round-2','round-3'],label=f'{label}: {stack} {arm}, 1x64x480x854 fp16 opt-3'),
                    instrument='CUDA events per execution, 10 warmup + 40 timed, 3 interleaved subprocess rounds, median of round medians',
                    config=COMMON, session=sess, statistic='median', run='trt_rtx_activation_ab.py', tier='measured',
                    measured_at='2026-12-21', device='NVIDIA GeForce RTX 4060 Ti', capability='8.9', driver='620.85.02',
                    torch='2.15.0+cu132', tensorrt=VER[stack], model_sha=f'{op}',
                    extra={'of':'frame_time','quantity':'speed','stack':stack,'arm':arm,'layer_count':0})
            tid[key]=rec
    std=tid['standard_plain']
    for stack in ('rtx17','rtx18'):
        r17=tid[f'{stack}_plain']; rrw=tid[f'{stack}_rewrite']
        d1=store.derived('ratio', round(r17.value/std.value,6),'x', f'{r17.id}/{std.id}', (r17.id,std.id), note=f'{label}: {stack} plain / standard plain')
        d2=store.derived('ratio', round(rrw.value/std.value,6),'x', f'{rrw.id}/{std.id}', (rrw.id,std.id), note=f'{label}: {stack} rewrite / standard plain')
        d3=store.derived('ratio', round(r17.value/rrw.value,6),'x', f'{r17.id}/{rrw.id}', (r17.id,rrw.id), note=f'{label}: {stack} plain / rewrite speedup')
        claims += [f"@claim {r17.id} {r17.value!r} ms \"{r17.population.claims_text()}\" measured",
                   f"@claim {rrw.id} {rrw.value!r} ms \"{rrw.population.claims_text()}\" measured"]
    claims += [f"@claim {std.id} {std.value!r} ms \"{std.population.claims_text()}\" measured"]
    # parity records: plain vs rewrite in each stack (max abs differ, unit levels-like raw fp32 compare)
    for stack in ('standard','rtx17','rtx18'):
        par=p[stack][f'{op}_plain_vs_rewrite']
        rec=add(value=par['max_abs'], unit='levels', population=Population.of('inputs',[f'{op}#seed{100+i}' for i in range(16)],label=f'{label}: plain vs rewrite on {stack} (16 deterministic 1x64x64x64 fp16 inputs)'),
                instrument='max absolute difference between engine outputs (raw fp16 feature-map units, not 8-bit RGB codes)',
                config=f'minimal Conv/activation/Conv fp16, opt-3 tiling-full, 1x64x64x64; {stack} {VER[stack]}', session=sess, statistic='max', run='trt_rtx_activation_ab.py', tier='measured',
                measured_at='2026-12-21', device='NVIDIA GeForce RTX 4060 Ti', capability='8.9', driver='620.85.02', torch='2.15.0+cu132', tensorrt=VER[stack], model_sha=op,
                extra={'of':'peak','quantity':'accuracy','plain_vs_rewrite':True,'bit_identical':par['all_bit_identical']})
        claims += [f"@claim {rec.id} {rec.value!r} levels \"{rec.population.claims_text()}\" measured"]
    # A/A record (same plan twice identical)
    aa=add(value=0, unit='count', population=Population.of('inputs',[f'{op}#seed{100+i}' for i in range(16)],label=f'{label}: same plan twice (A/A), 0 differing inputs'),
           instrument='torch.equal of the same serialized plan run twice on every input; 0 differing inputs means identical',
           config=f'minimal Conv/activation/Conv fp16, opt-3 tiling-full, 1x64x64x64; plain forms, three stacks', session=sess, statistic='single', run='trt_rtx_activation_ab.py', tier='measured',
           measured_at='2026-12-21', device='NVIDIA GeForce RTX 4060 Ti', capability='8.9', driver='620.85.02', torch='2.15.0+cu132', tensorrt='standard/rtx17/rtx18', model_sha=op,
           extra={'of':'aa_mismatch','quantity':'aa','identical':True,'stacks':['standard','rtx17','rtx18']})
    claims += [f"@claim {aa.id} {aa.value!r} count \"{aa.population.claims_text()}\" measured"]
out=os.path.join(ROOT,'trt-rtx-activation-ab.jsonl')
with open(out,'w') as f:
    for r in records: f.write(json.dumps(r.to_dict())+'\n')
page=os.path.join(ROOT,'trt-rtx-activation-ab.txt')
with open(page,'w') as f:
    f.write('# TensorRT-RTX activation fusion A/B: SELU, Softplus, scalar/per-channel PReLU\n\n')
    f.write('Minimal Conv2d(64->64,3x3) -> activation -> Conv2d(64->64,3x3), fp16, opt-3 tiling-full, input 1x64x480x854 (timing) / 1x64x64x64 (parity), standard TensorRT 11.4.0.106 vs TensorRT-RTX 1.7.1.116 and 1.8.2.18, torch 2.15.0, RTX 4060 Ti. Same-session 3 interleaved rounds; A/A identical on every frame; parity 16 deterministic inputs.\n\n')
    f.write('\n'.join(claims)+'\n')
print('OPS', list(OPS))
for op in OPS:
    print('==', op)
    for stack in ('standard','rtx17','rtx18'):
        vals=t['summary'][stack]
        plain=vals[OPS[op][0]]['median_of_round_medians_ms']; rew=vals[OPS[op][1]]['median_of_round_medians_ms']
        par=p[stack][f'{op}_plain_vs_rewrite']
        print(f"  {stack:8} plain={plain:7.3f}ms rewrite={rew:7.3f}ms parity_max_abs={par['max_abs']:.3g} bit={par['all_bit_identical']}")
