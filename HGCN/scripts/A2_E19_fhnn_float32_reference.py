"""Recreate the archived FHNN precision as a separate E19 reference."""
from pathlib import Path
import importlib.util,json
import numpy as np,pandas as pd,torch
from threadpoolctl import threadpool_limits
import A2_E19_matched_cfg36 as e

def main():
 with threadpool_limits(limits=1):
  e.setup();parent=e.BASE;e.BASE=parent/'reference_fhnn_float32';e.BASE.mkdir(exist_ok=True)
  torch.set_default_dtype(torch.float32)
  for g in e.CTX['graphs']:g['features']=g['features'].float();g['adj_train_norm']=g['adj_train_norm'].float()
  source=dict(dtype='float32',role='Separate observed reproduction reference, not part of the primary float64 encoder comparison.',source_sha256=e.sha(Path(__file__)),parent_manifest_sha256=e.sha(parent/'manifest.json'))
  mp=e.BASE/'manifest.json'
  if mp.exists():assert json.loads(mp.read_text())==source
  else:e.atomic(mp,source)
  for k in [1,2,3,4,5]:e.train('FHNN',k)
  target=e.BASE/'features/FHNN'
  if not e.complete(target):
   from aim2_embed import full_graph_input
   p=e.fresh(target);zz=[];rr=[];tt=[];dd=[];geo=e.Lorentz()
   for k in [1,2,3,4,5]:
    m=e.load_model('FHNN',k)
    with torch.no_grad():
     z=torch.stack([m.encode(*full_graph_input(e.CTX['adj'][row])) for row in e.CTX['people'].row]);err=float((-z[...,0]**2+(z[...,1:]**2).sum(-1)+1).abs().max());assert err<=1e-3
     zz.append(z.numpy());rr.append(geo.dist0(z).numpy());tt.append(geo.logmap0(z)[...,1:].reshape(71,180).numpy());d=torch.stack([geo.dist(z[s].unsqueeze(0),z).sum(-1) for s in range(71)]).numpy();d=(d+d.T)/2;np.fill_diagonal(d,0);dd.append(d)
   np.savez_compressed(p/'embeddings.npz',subject_key=e.CTX['people'].subject_key.to_numpy(str),row=e.CTX['people'].row.to_numpy(int),fold=e.CTX['people'].fold.to_numpy(int),Z=np.stack(zz),radii=np.stack(rr),tangent=np.stack(tt),D=np.stack(dd));e.commit(p,target)
  e.observed('FHNN');g=e.predictions('FHNN');spec=importlib.util.spec_from_file_location('refstats',e.ROOT/'VCI_FHNN/scripts/aim2_final_model.py');stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats);table=stats.with_ci(g.true_class.to_numpy(int),g.predicted_class.to_numpy(int),g.score.to_numpy(),g.prediction.to_numpy(),g.true_score.to_numpy());table.to_csv(e.BASE/'m4_metrics.csv',index=False)
  arch=pd.read_csv(e.ROOT/'VCI_FHNN/results/aim2/final_model/final_model_metrics.csv');joined=table.merge(arch[['metric','estimate']],on='metric',suffixes=('_fresh','_archived'));joined['difference']=joined.estimate_fresh-joined.estimate_archived;joined.to_csv(e.BASE/'archive_comparison.csv',index=False)
  e.atomic(e.BASE/'status.json',dict(state='complete',original_precision=True,clinical_metrics_match_archive=bool(np.allclose(joined.estimate_fresh,joined.estimate_archived,rtol=1e-5,atol=1e-5)),note='Observed reproduction only. Archived permutation p-values are not inherited.'))
  print(joined[['metric','estimate_fresh','estimate_archived','difference']].to_string(index=False))

if __name__=='__main__':main()
