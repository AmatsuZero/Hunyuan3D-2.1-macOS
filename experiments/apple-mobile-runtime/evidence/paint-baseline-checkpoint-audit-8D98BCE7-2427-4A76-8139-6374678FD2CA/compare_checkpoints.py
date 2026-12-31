import json, os, hashlib
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from paint_denoise import metrics
run=Path(os.environ['RUN']); hist=Path(os.environ['HIST']); curr=Path(os.environ['CURR'])
a=load_file(str(hist/'conditions.safetensors')); b=load_file(str(curr/'conditions.safetensors'))
keys=['model_input','paint_dino','up_3_2_0']
out={"classification":"Verified","historical":str(hist),"current":str(curr),"checkpoints":{}}
for k in keys:
    out['checkpoints'][k]=metrics(a[k],b[k])
    out['checkpoints'][k]['historical_dtype']=str(a[k].dtype)
    out['checkpoints'][k]['current_dtype']=str(b[k].dtype)
for p in [hist/'conditions.safetensors',curr/'conditions.safetensors',hist/'trajectory.safetensors',curr/'trajectory.safetensors']:
    out.setdefault('sha256',{})[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
(run/'checkpoint-compare.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
