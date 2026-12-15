"""Read public source archive and repository metadata; never execute downloaded code."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/heatgen_source_audit_20261110'


def fetch(url,limit):
    req=urllib.request.Request(url,headers={'User-Agent':'EDO-academic-source-audit/1.0','Accept':'*/*'})
    with urllib.request.urlopen(req,timeout=60) as response:
        value=response.read(limit+1)
    if len(value)>limit:raise ValueError('Public payload exceeded download bound')
    return value


def main():
    OUT.mkdir(exist_ok=True)
    report={'sources':{},'errors':{}}
    url='https://arxiv.org/src/2511.09578v1'
    try:
        path=OUT/'arxiv_source.tar'
        if not path.exists():path.write_bytes(fetch(url,50_000_000))
        payload=path.read_bytes()
        with tarfile.open(fileobj=io.BytesIO(payload),mode='r:*') as archive:
            members=[];text_hits={}
            for member in archive.getmembers():
                members.append({'name':member.name,'size':member.size,'file':member.isfile()})
                if member.isfile() and member.size<3_000_000 and member.name.lower().endswith(('.tex','.txt','.bib','.csv','.json','.py','.m')):
                    text=archive.extractfile(member).read().decode('utf-8',errors='replace')
                    text_hits[member.name]=[{'line':i,'text':line[:1200]} for i,line in enumerate(text.splitlines(),1)
                                            if any(k in line.lower() for k in ('github','zenodo','figshare','mendeley','availability','supplement','mailto','@','coordinates','control points','includegraphics'))]
                    # Store flat text files only; no archive paths are extracted to disk.
                    if member.name.lower().endswith('.tex'):
                        (OUT/('source_'+Path(member.name).name+'.txt')).write_text(text,encoding='utf-8')
        report['sources']['arxiv']={'url':url,'sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload),'members':members,'text_hits':text_hits}
        print('ARXIV MEMBERS',json.dumps(members),flush=True)
        print('ARXIV TEXT HITS',json.dumps(text_hits),flush=True)
    except Exception as exc:
        report['errors']['arxiv']=str(exc);print('arxiv:',str(exc),flush=True)
    for label,url in [('github_heatgen','https://api.github.com/search/repositories?q=HeatGen&per_page=100'),
                      ('github_author','https://api.github.com/search/users?q=Hadi%20Keramati&per_page=20'),
                      ('crossref','https://api.crossref.org/works/10.1016%2Fj.ijheatmasstransfer.2026.128579')]:
        try:
            value=json.loads(fetch(url,5_000_000));(OUT/(label+'.json')).write_text(json.dumps(value,indent=2),encoding='utf-8')
            if label=='github_heatgen':result={'total':value['total_count'],'repositories':[{'full_name':r['full_name'],'url':r['html_url'],'description':r['description']} for r in value['items']]}
            elif label=='github_author':result={'total':value['total_count'],'users':[{'login':r['login'],'url':r['html_url']} for r in value['items']]}
            else:result={k:value['message'].get(k) for k in ('title','link','relation','resource','author')}
            report['sources'][label]={'url':url,'result':result};print(label,json.dumps(result),flush=True)
        except Exception as exc:
            report['errors'][label]=str(exc);print(label,str(exc),flush=True)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
