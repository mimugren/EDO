"""Download public author sources for inspection only; do not execute them."""
import json
import hashlib
from audit_heatgen_source import fetch, OUT

def get_json(url):
    return json.loads(fetch(url, 5_000_000))

def main():
    base='https://api.github.com/repos/hkeramat/HeatGen'
    meta=get_json(base)
    branch=meta['default_branch']
    commit=get_json(base+'/commits/'+branch)['sha']
    tree=get_json(base+'/git/trees/'+commit+'?recursive=1')
    report={'repository':meta['html_url'],'commit':commit,'tree':tree,'downloads':[]}
    folder=OUT/'repository'
    folder.mkdir(exist_ok=True)
    for item in tree['tree']:
        if item['type']!='blob':continue
        path=item['path']
        if not path.lower().endswith(('.py','.m','.md','.txt','.csv','.json','.dat','.stl','.step','.stp','.iges','.igs','.npy','.npz','.mat')):continue
        if item.get('size',0)>20_000_000:continue
        url='https://raw.githubusercontent.com/hkeramat/HeatGen/'+commit+'/'+path
        data=fetch(url,20_000_000)
        target=folder/path.replace('/','__')
        target.write_bytes(data)
        report['downloads'].append({'path':path,'url':url,'local_path':str(target),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    for name in ('branches','tags','releases'):
        report[name]=get_json(base+'/'+name+'?per_page=100')
    commits=get_json(base+'/commits?per_page=100')
    report['history']=[]
    for entry in commits:
        past=get_json(base+'/git/trees/'+entry['sha']+'?recursive=1')
        report['history'].append({'commit':entry['sha'],'message':entry['commit']['message'],'files':[{'path':x['path'],'sha':x['sha']} for x in past['tree'] if x['type']=='blob']})
    (OUT/'repository_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'commit':commit,'files':[x['path'] for x in tree['tree'] if x['type']=='blob'],'history_files':sorted({x['path'] for c in report['history'] for x in c['files']}),'commit_count':len(commits),'branches':[x['name'] for x in report['branches']],'tags':report['tags'],'releases':report['releases']},indent=2))

if __name__=='__main__':main()
