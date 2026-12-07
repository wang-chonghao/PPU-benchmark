"""Offline decision worksheet. Produces candidates, never silently changes hardware configs."""
import argparse,csv,json,math,statistics
from pathlib import Path
from collections import defaultdict

def close(a,b,tol=.05):return a>0 and b>0 and abs(a/b-1)<=tol

def native_rows(root):
    data=json.loads((root/'analysis.json').read_text())
    def acceptable(x):
        return x and x.get('pasm_verified') and x['r2']>=.99 and not any('spill' in f or f=='fit_rejected' for f in x['flags'])
    def find(p,**changes):
        want=dict(p,**changes)
        return next((x for x in data if x['params']==want and acceptable(x)),None)
    rows=[]
    for r in data:
        p=r['params'];mode=p['mode']
        if mode not in (1,2,3):continue
        field='aiu_B_per_cycle' if mode==3 else 'logical_read_B_per_cycle'
        rate=r[field];reasons=[]
        if not r.get('pasm_verified'):reasons.append('PASM_review_missing_or_stale')
        if not isinstance(rate,(int,float)) or not math.isfinite(rate) or rate<=0:reasons.append('invalid_rate')
        if r['r2']<.99 or 'fit_rejected' in r['flags']:reasons.append('fit_rejected')
        if any('spill' in f for f in r['flags']):reasons.append('spill_or_stack_review')
        if mode in (1,2):
            u16=find(p,unroll=16);u64=find(p,unroll=64)
            if not u16 or not u64 or not close(u64[field] or 0,u16[field] or 0):reasons.append('unroll_plateau_missing')
            prev={4:1,8:4,16:8}.get(p['slots']);q=find(p,slots=prev) if prev else None
            if not q or not close(rate or 0,q[field] or 0):reasons.append('slot_plateau_missing')
            prevw=p['warps']-1 if 2<=p['warps']<=16 else {20:16,24:20,28:24,32:28}.get(p['warps']);q=find(p,warps=prevw) if prevw else None
            if not q or not close(rate or 0,q[field] or 0):reasons.append('warp_plateau_missing')
        else:
            prev={4:1,8:4}.get(p['copies']);q=find(p,copies=prev) if prev else None
            if not q or not close(rate or 0,q[field] or 0):reasons.append('copy_depth_plateau_missing')
        if p['blocks']!=1:reasons.append('device_total_do_not_divide_by_CUs_without_distribution_evidence')
        rows.append(dict(source=str(root),case_id=r['id'],parameter={1:'matrix_tsm_read',2:'ordinary_tsm_read',3:'aiu_path_effective_rate'}[mode],
                         same=p['same'],scope=r['scope'],B_per_cycle=rate,r2=r['r2'],params=json.dumps(p,sort_keys=True),
                         status='REVIEW_CANDIDATE' if not reasons else 'LOWER_BOUND_OR_RETEST',reasons=';'.join(reasons),
                         required_manual_checks='PASM counts; stable actual clock; no spill; independent repeat; cache/port attribution'))
    return rows

def gemm_rows(paths):
    rows=[]
    for path in paths:
        r=json.loads(path.read_text());m,n,k=r.get('shape',[0,0,0])
        peak=r.get('peak_tflops') or r.get('cu_count',0)*r.get('clock_mhz',0)*r.get('flops_per_cu_cycle',8192)/1e6
        if r.get('status')!='passed':
            rows.append(dict(result_path=str(path),case=r.get('case','unknown'),state=r.get('status','unknown'),thermal='not_timed',us='',TFLOPS='',MFU_percent='',note=r.get('error','No passed timed result')));continue
        for thermal,key in [('hot','hot_us'),('after_scrub','after_scrub_us')]:
            values=r.get(key,[])
            if not values or any(not math.isfinite(x) or x<=0 for x in values) or peak<=0:raise ValueError('invalid timing/peak: '+str(path))
            us=statistics.median(values);tf=2*m*n*k/us/1e6;mfu=tf/peak
            rows.append(dict(result_path=str(path),case=r['case'],state='REVIEW_MFU_GT_100' if mfu>1 else 'passed',thermal=thermal,
                             us=us,TFLOPS=tf,MFU_percent=100*mfu,note='event time; after_scrub is not proven cold; peak='+str(peak)+' TFLOPS'))
    return rows

def acu_rows(path):
    groups=defaultdict(list)
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['complete_call_verified'].lower()!='true' or not row['evidence'].strip():raise ValueError('ACU complete-call scope and evidence must be verified')
            result=(path.parent/row['result_path']).resolve()
            groups[result].append(row)
    rows=[]
    for result,items in groups.items():
        if len({x['sample_id'] for x in items})!=len(items):raise ValueError('duplicate sample IDs; one row must represent one complete call')
        r=json.loads(result.read_text())
        if r.get('status') not in ('passed','profiled') or r.get('integer_check')!='all_elements_exact' or r.get('random_check',{}).get('status')!='passed':raise ValueError('ACU result lacks correctness acceptance')
        times=[float(x['call_us']) for x in items]
        if any(not math.isfinite(x) or x<=0 for x in times):raise ValueError('invalid ACU duration')
        m,n,k=r['shape'];peak=r.get('peak_tflops') or r['cu_count']*r['clock_mhz']*r.get('flops_per_cu_cycle',8192)/1e6
        us=statistics.median(times);tf=2*m*n*k/us/1e6
        thermal={x['thermal'] for x in items}
        if len(thermal)!=1:raise ValueError('do not mix hot/cold samples in one ACU group')
        rows.append(dict(result_path=str(result),case=r['case'],state='REVIEW' if len(times)<3 or tf>peak else 'scope_verified',
                         thermal='ACU '+next(iter(thermal)),us=us,TFLOPS=tf,MFU_percent=100*tf/peak,
                         note=f'{len(times)} complete-call samples; evidence: '+ '; '.join(x['evidence'] for x in items)))
    return rows

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--native',type=Path,nargs='*',default=[]);p.add_argument('--gemm',type=Path,nargs='*',default=[]);p.add_argument('--acu-times',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    native=[r for path in a.native for r in native_rows(path)]
    paths=sorted({p for root in a.gemm for p in root.rglob('result.json')})
    gemm=gemm_rows(paths)
    if a.acu_times:gemm+=acu_rows(a.acu_times)
    if not native and not gemm:raise ValueError('no results found')
    write_csv(a.out/'parameter-candidates.csv',native);write_csv(a.out/'gemm-mfu.csv',gemm)
    (a.out/'report.json').write_text(json.dumps(dict(parameters=native,gemm=gemm),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# 内网判读工作表','','REVIEW_CANDIDATE 只表示通过本脚本的平台筛选，仍需 PASM、频率、缓存归因及独立重复验收。不得自动修改 GTSim 参数。','',
           '| GEMM | 状态 | 计时口径 | μs | TFLOPS | MFU |','|---|---|---|---:|---:|---:|']
    for r in gemm:
        fmt=lambda x:f'{x:.3f}' if isinstance(x,(int,float)) else str(x).replace('|','/')
        lines.append('|'+ '|'.join([r['case'],r['state'],r['thermal'],fmt(r['us']),fmt(r['TFLOPS']),fmt(r['MFU_percent'])])+ '|')
    lines+=['','参数明细见 parameter-candidates.csv；状态原因逐项处理，勿把最高观测值自动当峰值。',
            '完整判读步骤：docs/GEMM_RESULT_RECIPE.md。数据仅在内网保存。']
    (a.out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(a.out/'REPORT.md')
if __name__=='__main__':main()
