"""Check Euclidean geometry and the equal-dimension clinical feature contract."""
from pathlib import Path
import copy,sys,unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import A2_E20_matched_gcn as g

class MatchedGCNChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_dtype=torch.get_default_dtype()
        import models.encoders as enc
        cls.old_dim_helper=enc.get_dim_act
        g.setup()
    @classmethod
    def tearDownClass(cls):
        import models.encoders as enc
        enc.get_dim_act=cls.old_dim_helper
        torch.set_default_dtype(cls.old_dtype)
    def test_native_gcn_forward_parity_and_capacity(self):
        torch.manual_seed(0);m=g.model();args=copy.deepcopy(m.args)
        torch.manual_seed(0);native=g.e.LPModel(args);native.dc=g.e.ref.LearnedFermiDirac.build(1,.5)
        for k,v in m.state_dict().items():self.assertTrue(torch.equal(v,native.state_dict()[k]),k)
        m.eval();native.eval();graph=g.CTX['graphs'][0]
        z=m.encode(graph['features'],graph['adj_train_norm'])
        self.assertEqual(tuple(z.shape),(90,2));self.assertEqual(sum(p.numel() for p in m.parameters()),11908)
        self.assertTrue(torch.equal(z,native.encode(graph['features'],graph['adj_train_norm'])))
    def test_squared_distance_decoder_does_not_clip_or_mutate(self):
        m=g.model();z=torch.tensor([[0.,0.],[3.,4.],[3.,4.]])
        original=z.clone();pairs=torch.tensor([[0,1],[1,2]])
        expected=m.dc(torch.tensor([25.,0.])).reshape(-1)
        self.assertTrue(torch.equal(m.decode(z,pairs),expected));self.assertTrue(torch.equal(z,original))
    def test_unselected_regions_cannot_affect_features(self):
        rng=np.random.default_rng(0);z=rng.normal(size=(6,90,2));mask=g.CTX['mask']
        changed=z.copy();changed[:,np.setdiff1d(np.arange(90),mask)]+=1000
        a=g.make_features(z,mask);b=g.make_features(changed,mask)
        self.assertEqual(a['tangent'].shape,(6,104));self.assertEqual(a['radii'].shape,(6,52))
        for key in a:np.testing.assert_array_equal(a[key],b[key])
    def test_selected_distance_uses_euclidean_not_hyperbolic_geometry(self):
        mask=g.CTX['mask'];z=np.zeros((2,90,2));z[1,mask,0]=3;z[1,mask,1]=4
        f=g.make_features(z,mask)
        self.assertEqual(f['D'][0,1],52*5);self.assertEqual(f['D'][1,0],52*5)
        np.testing.assert_array_equal(np.diag(f['D']),np.zeros(2))
        np.testing.assert_array_equal(f['radii'][1],np.full(52,5.))

if __name__=='__main__':unittest.main()
