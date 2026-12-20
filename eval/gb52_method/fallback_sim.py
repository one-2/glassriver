"""Offline check of the table fallback on stored runs (GR 179). No model call.

For each header-role run, a table whose rows fail the judge at share T or more takes the rows and verdicts of the paired
control run instead. The hybrid rows are scored with score.py on the labelled cells (rows with no label are skipped, so
use it on runs that are fully labelled).

  python3 eval/gb52_method/fallback_sim.py [VARIANT_PREFIX]      default prefix: headerrole
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score
sample,pool=score.load_sample(),score.load_pool()
R=Path(__file__).resolve().parent / 'runs'
PREFIX=sys.argv[1] if len(sys.argv)>1 else 'headerrole'
def rows_by_chunk(n):
    d={}
    for r in score.load_run(R/n): d.setdefault((r['arxiv_id'],r['source_ref']),[]).append(r)
    return d
kinds={(s['chunk']['arxiv_id'],s['chunk']['ref']):s['chunk']['kind'] for s in sample}
def share_fail(rs): return sum(r['verify'].get('verdict')!='pass' for r in rs)/len(rs) if rs else 0
def empty_share(rs): return sum((not r['model_raw']) or (not r['eval_raw']) or (not r['metric']) for r in rs)/len(rs) if rs else 0
def hybrid(i,trig):
    v,c=rows_by_chunk(f'{PREFIX}-r{i}'),rows_by_chunk(f'control-r{i}')
    out=[];fb=[]
    for k in v:
        rs=v[k]
        if kinds.get(k)=='table' and trig(rs):
            rs=c.get(k,[]);fb.append(k)
        out+=rs
    out=[{**r,'id':j} for j,r in enumerate(out)]
    return out,fb
def stats(trig,label):
    ok=n=0;fbn=0
    for i in (1,2,3):
        rows,fb=hybrid(i,trig);fbn+=len(fb)
        m=score.match(sample,rows)
        for s,x in zip(sample,m):
            if x['status']=='kept':
                l=score.label_of(s,x['row'],pool)
                if l is None: continue
                n+=1;ok+=l=='OK'
    print(f"{label:28s} fallback tables(3 runs)={fbn:3d} OK={ok} labelled={n} prec={ok/n:.3f} yield={ok/450:.3f}")
stats(lambda rs:False,'none (M1)')
stats(lambda rs:True,'all (control)')
for t in (0.15,0.2,0.3,0.4,0.5):
    stats(lambda rs,t=t:share_fail(rs)>=t,f'post fail share>={t}')
for t in (0.05,0.1,0.2):
    stats(lambda rs,t=t:empty_share(rs)>=t,f'pre empty share>={t}')
