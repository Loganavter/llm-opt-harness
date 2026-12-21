import json, os
import numpy as np
ROOT='/tmp/opencode/trt-verify/acts'
STACKS=['standard','rtx17','rtx18']
FORMS=['selu_plain','selu_rewrite','softplus_plain','softplus_rewrite','prelu_scalar_plain','prelu_scalar_rewrite','prelu_channel_plain','prelu_channel_rewrite']
PAIRS=[('plain_vs_rewrite',{'selu':('selu_plain','selu_rewrite'),'softplus':('softplus_plain','softplus_rewrite'),'prelu_scalar':('prelu_scalar_plain','prelu_scalar_rewrite'),'prelu_channel':('prelu_channel_plain','prelu_channel_rewrite')})]
out={}
def cmp(a_dir,b_dir,form_a,form_b):
    rows=[]
    for i in range(16):
        a=np.load(os.path.join(a_dir,f'{form_a}_{i:02d}.npy')).astype(np.float32)
        b=np.load(os.path.join(b_dir,f'{form_b}_{i:02d}.npy')).astype(np.float32)
        d=np.abs(a-b)
        rows.append({'frame':i,'max_abs':float(d.max()),'mean_abs':float(d.mean()),'bit_identical':bool(np.array_equal(a,b)),'n_diff':int((a!=b).sum()),'n':int(a.size),'share_gt_1e-2':float((d>1e-2).mean()*100.0)})
    return {'n':len(rows),'max_abs':max(r['max_abs'] for r in rows),'mean_abs':float(np.mean([r['mean_abs'] for r in rows])),'all_bit_identical':all(r['bit_identical'] for r in rows),'max_n_diff':max(r['n_diff'] for r in rows),'n':int(rows[0]['n']),'worst_share_gt_1e-2_pct':max(r['share_gt_1e-2'] for r in rows),'rows':rows}
for stack in STACKS:
    d=os.path.join(ROOT,stack,'parity_out')
    out[stack]={}
    for name,(fa,fb) in {'selu':('selu_plain','selu_rewrite'),'softplus':('softplus_plain','softplus_rewrite'),'prelu_scalar':('prelu_scalar_plain','prelu_scalar_rewrite'),'prelu_channel':('prelu_channel_plain','prelu_channel_rewrite')}.items():
        out[stack][f'{name}_plain_vs_rewrite']=cmp(d,d,fa,fb)
# cross-stack standard plain vs rtx plain
for other in ('rtx17','rtx18'):
    out[f'standard_vs_{other}']={}
    ds=os.path.join(ROOT,'standard','parity_out'); do=os.path.join(ROOT,other,'parity_out')
    for name,fa in {'selu':'selu_plain','softplus':'softplus_plain','prelu_scalar':'prelu_scalar_plain','prelu_channel':'prelu_channel_plain'}.items():
        out[f'standard_vs_{other}'][f'{name}_plain']=cmp(ds,do,fa,fa)
open(os.path.join(ROOT,'parity_compare.json'),'w').write(json.dumps(out,indent=1))
for k,v in out.items():
    print('==',k)
    for kk,vv in v.items():
        print(f"  {kk:28} max_abs={vv['max_abs']:.6g} mean_abs={vv['mean_abs']:.3g} bit={vv['all_bit_identical']} n_diff={vv['max_n_diff']}/{vv['n']} share>1e-2={vv['worst_share_gt_1e-2_pct']:.4g}%")
