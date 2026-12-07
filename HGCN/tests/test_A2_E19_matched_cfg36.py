"""Check the shared cfg36 contract, native FHNN replay, and label isolation."""
from pathlib import Path
import copy,sys,tempfile,unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import A2_E19_matched_cfg36 as e

class MatchedCfg36Checks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.old_dtype=torch.get_default_dtype();e.setup(write=False)
 @classmethod
 def tearDownClass(cls):torch.set_default_dtype(cls.old_dtype)
 def test_data_and_patient_roles_match_yash(self):
  e.check_graphs();self.assertEqual(len(e.CTX['y']),52);self.assertEqual(e.CTX['yc'].sum(),16)
 def test_fhnn_native_model_and_decoder_reproduce(self):
  torch.manual_seed(0);m=e.model('FHNN');args=copy.deepcopy(m.args);args.feat_dim=90
  torch.manual_seed(0);native=e.LPModel(args);native.dc=e.ref.LearnedFermiDirac.build(1,.5)
  for k,v in m.state_dict().items():self.assertTrue(torch.equal(v,native.state_dict()[k]),k)
  m.eval();native.eval();g=e.CTX['graphs'][0]
  h=m.encode(g['features'],g['adj_train_norm']);hh=native.encode(g['features'],g['adj_train_norm']);self.assertTrue(torch.equal(h,hh))
  np.testing.assert_array_equal(m.decode(h,g['train_pos']).detach(),e.ref.decode(native,hh,g['train_pos']).detach())
 def test_both_encoders_use_identical_decoder_on_identical_points(self):
  a=e.model('HGCN');b=e.model('FHNN');v=torch.tensor([[1.,0.,0.],[np.cosh(.5),np.sinh(.5),0.],[np.cosh(1.),0.,np.sinh(1.)]],dtype=torch.float32);pairs=torch.tensor([[0,1],[1,2]])
  self.assertTrue(torch.equal(a.decode(v,pairs),b.decode(v,pairs)))
 def test_optimizer_never_decays_decoder_or_bias(self):
  for family in ['FHNN','HGCN']:
   m=e.model(family);g=e.groups(m);regular={id(p) for p in g[0]['params']};free={id(p) for p in g[1]['params']}
   self.assertFalse(regular&free);self.assertEqual(len(regular|free),len([p for p in m.parameters() if p.requires_grad]))
   for name,p in m.named_parameters():
    if any(k in name for k in ['bias','scale','dc.']):self.assertIn(id(p),free)
 def test_future_labels_do_not_change_ridge_selection(self):
  rng=np.random.default_rng(1);x=rng.normal(size=(52,104)).astype(np.float32);y=e.CTX['y'];tr=np.flatnonzero(e.CTX['folds']!=1);te=np.flatnonzero(e.CTX['folds']==1);changed=y.copy();changed[te]=1000
  p,_,a=e.fit_m4(x,y,tr,te);pp,_,b=e.fit_m4(x,changed,tr,te);np.testing.assert_array_equal(p,pp);self.assertEqual(a,b)
  original,_=e.classifiers.fit_predict('M4','moca6m',{'tangent':x},tr,te,y);np.testing.assert_array_equal(p,original)
 def test_shuffle_preserves_site_score_sets(self):
  y=e.CTX['y'];sites=e.CTX['sites'];yp=y.copy();rng=np.random.default_rng(10000)
  for s in np.unique(sites):
   ix=np.where(sites==s)[0];yp[ix]=y[rng.permutation(ix)];np.testing.assert_array_equal(np.sort(yp[ix]),np.sort(y[ix]))
 def test_saved_artifact_rejects_damage(self):
  with tempfile.TemporaryDirectory() as tmp:
   a=Path(tmp)/'part';a.mkdir();(a/'value').write_text('ok');b=Path(tmp)/'saved';e.commit(a,b);self.assertTrue(e.complete(b));(b/'value').write_text('changed')
   with self.assertRaises(ValueError):e.complete(b)

if __name__=='__main__':unittest.main()
