"""Check local checkpoint bytes against local Hugging Face download records."""
import argparse,hashlib,json,os,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
index=a.model_dir/'model.safetensors.index.json';mapping=json.loads(index.read_text())['weight_map'];files=sorted(set(mapping.values()));out={}
for name in files:
 f=a.model_dir/name;record=a.model_dir/'.cache/huggingface/download'/f'{name}.metadata';lines=record.read_text().splitlines();commit,etag=lines[:2]
 assert re.fullmatch('[0-9a-f]{40}',commit) and re.fullmatch('[0-9a-f]{64}',etag)
 h=hashlib.sha256()
 with f.open('rb') as stream:
  if hasattr(os,'posix_fadvise'):os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_SEQUENTIAL)
  for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
  if hasattr(os,'posix_fadvise'):os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
 actual=h.hexdigest();out[name]={'bytes':f.stat().st_size,'sha256':actual,'local_download_etag':etag,'local_download_commit':commit,'match':actual==etag}
 assert actual==etag,'Local model shard mismatches its recorded download hash'
 print(name,'hash matches download record',flush=True)
assert len({x['local_download_commit'] for x in out.values()})==1
cfg={name:hashlib.sha256((a.model_dir/name).read_bytes()).hexdigest() for name in ('config.json','model.safetensors.index.json')}
result={'schema':'local_checkpoint_hash_audit_v1','files':out,'configuration_sha256':cfg,'scope':'Current local bytes vs local Hugging Face download records; no remote metadata fetch, no retrospective proof of past in-memory weights; no weights redistributed'}
with a.out.open('x') as f:json.dump(result,f,indent=2)
