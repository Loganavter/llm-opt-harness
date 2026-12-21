import json, os, subprocess, sys, statistics, time
PY='/home/jorj/.cache/opencode/verify/rve-live-venv/bin/python'
WORKER='/tmp/opencode/trt-verify/time_acts_stack.py'
VENDOR={
 'standard':'/home/jorj/.cache/opencode/verify/rve-live-app/vendor/trt-standard-2.15.0',
 'rtx17':'/home/jorj/.cache/opencode/verify/rve-live-app/vendor/trt-rtx-2.15.0',
 'rtx18':'/home/jorj/.cache/opencode/verify/rve-trt-prelu-1.8/vendor/trt-rtx-2.15.0',
}
orders=[['standard','rtx17','rtx18'],['rtx17','rtx18','standard'],['rtx18','standard','rtx17']]
root='/tmp/opencode/trt-verify/acts'
rounds={s:{} for s in VENDOR}
for rnd,order in enumerate(orders,1):
    for stack in order:
        env=dict(os.environ); env.pop('RVE_TRT_FLAVOR',None); env['PYTHONPATH']=VENDOR[stack]
        raw=subprocess.check_output([PY,WORKER,stack,'--root',root],env=env,stderr=subprocess.DEVNULL)
        data=json.loads(raw.decode().strip().splitlines()[-1])
        for form,v in data.items(): rounds[stack].setdefault(form,[]).append(v)
        print('round',rnd,stack,'ok',len(data),flush=True)
forms=list(next(iter(rounds['standard'].values())).keys()) if False else list(next(iter(rounds['standard'].keys())))
summary={}
for stack in VENDOR:
    summary[stack]={}
    for form in rounds[stack]:
        meds=[round_['median_ms'] for round_ in rounds[stack][form]]
        summary[stack][form]={'median_of_round_medians_ms': float(statistics.median(meds)),
                              'round_medians_ms': meds,
                              'rounds': rounds[stack][form]}
out={'session_started_epoch': time.time(),'iters':40,'warmup':10,'summary':summary}
open(os.path.join(root,'timing.json'),'w').write(json.dumps(out,indent=1))
for form in sorted(summary['standard']):
    s=summary['standard'][form]['median_of_round_medians_ms']
    r17=summary['rtx17'][form]['median_of_round_medians_ms']; r18=summary['rtx18'][form]['median_of_round_medians_ms']
    print(f"{form:24} std={s:7.3f} rtx17={r17:7.3f} ({r17/s:.3f}x) rtx18={r18:7.3f} ({r18/s:.3f}x)")
