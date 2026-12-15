"""Read-only compact progress for the ten-case serial-CPU CFD batch."""
import argparse
import json
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',default='cfd10_1000_20261109');p.add_argument('--compact',action='store_true');a=p.parse_args()
    out=ROOT/'outputs'/a.batch;m=json.loads((out/'manifest.json').read_text())
    result=[]
    for row in m['candidates']:
        case=ROOT/'runs'/row['run_name'];statefile=case/'pipeline.json'
        if not statefile.exists():continue
        state=json.loads(statefile.read_text());item={'pair':row['pair_index'],'status':state['status'],
            'stage':state['stages'][-1]['name'] if state['stages'] else 'preflight'}
        log=case/'logs/solver.log'
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-30000));tail=stream.read().decode('utf-8',errors='replace')
            steps=re.findall(r'^Time = (\d+)',tail,re.M)
            if steps:item['iteration']=int(steps[-1])
        summary=ROOT/'outputs'/row['run_name']/'summary.json'
        if summary.exists():
            s=json.loads(summary.read_text(encoding='utf-8'))
            item.update(max_C=s['base_max_C'],dp_Pa=s['pressure_drop_Pa'],failed=[k for k,v in s['checks'].items() if not v])
        result.append(item)
    if a.compact:
        result={'finished':sum(r['status']!='running' for r in result),'total':len(m['candidates']),
            'active':[r for r in result if r['status']=='running']}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
