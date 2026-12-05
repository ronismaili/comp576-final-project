"""Check graph construction, patient isolation, geometry, and new training objectives."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import A2_E7_10_encoder_studies as study


class EncoderStudyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc,cls.common=study.hgcn.read_config()
        study.hgcn.initialize(cls.enc,0)
        rng=np.random.default_rng(4)
        P=rng.uniform(.1,.9,(90,90)); P=(P+P.T)/2; np.fill_diagonal(P,0)
        cls.P=P

    def test_weighted_support_and_stable_density_nesting(self):
        b=study.top_graph(self.P,200); w=study.top_graph(self.P,200,True)
        np.testing.assert_array_equal(b>0,w>0)
        np.testing.assert_array_equal(w[b>0],self.P[b>0])
        self.assertEqual(np.count_nonzero(np.triu(study.top_graph(self.P,801),1)),801)
        self.assertTrue(np.all(study.top_graph(self.P,400)[b>0]>0))
        tie=np.ones((90,90)); np.fill_diagonal(tie,0)
        a=study.top_graph(tie,2)
        self.assertEqual(a[0,1],1);self.assertEqual(a[0,2],1);self.assertEqual(a[0,3],0)

    def test_hidden_edges_are_absent_and_weight_values_survive(self):
        a=study.top_graph(self.P,200,True)
        g=study.graph_inputs(np.asarray([a]),self.common)[0]
        dense=g['adj_train_norm'].to_dense().numpy()
        hidden=torch.cat([g['val_pos'],g['test_pos']]).numpy()
        self.assertFalse(dense[hidden[:,0],hidden[:,1]].any())
        i,j=g['train_pos'][0].numpy()
        # Row normalization includes a unit self loop. Their ratio recovers the PLV weight.
        self.assertAlmostEqual(dense[i,j]/dense[i,i],a[i,j],places=6)
        np.testing.assert_allclose(dense.sum(1),1,atol=2e-7)

    def test_block_batch_preserves_independent_graph_embeddings(self):
        model=study.hgcn.HGCNModel(self.enc,90);model.eval()
        inputs=[study.normalized_input(study.top_graph(self.P,k)) for k in (200,400)]
        with torch.no_grad():
            a=torch.stack([model.encode(x,g) for x,g in inputs])
            b=study.batch_encode(model,inputs)
        torch.testing.assert_close(a,b,rtol=0,atol=1e-10)

    def test_geometry_accepts_2_4_8_dimensions_with_correct_tangent(self):
        for dim in (2,4,8):
            enc=copy.deepcopy(self.enc);enc['model']['intrinsic_dim']=dim
            model=study.hgcn.HGCNModel(enc,90);model.eval()
            with torch.no_grad(): z=study.batch_encode(model,[study.normalized_input(study.top_graph(self.P,200))]).numpy()
            f,error=study.geometry(z)
            self.assertEqual(f['radii'].shape,(1,90));self.assertEqual(f['tangent'].shape,(1,90*dim));self.assertLess(error,1e-3)
            with torch.no_grad(): direct=model.encoder.manifold.logmap0(torch.from_numpy(z.reshape(90,dim+1)),model.c).numpy()[:,1:]
            np.testing.assert_allclose(f['tangent'].reshape(90,dim),direct,rtol=1e-7,atol=1e-8)

    def test_augmentations_keep_nodes_identity_symmetry_and_subset(self):
        a=study.top_graph(self.P,200)
        b=study.perturb(a,np.random.default_rng(0),.1)
        self.assertEqual(b.shape,(90,90));np.testing.assert_array_equal(b,b.T)
        self.assertFalse(np.diag(b).any());self.assertFalse(np.any(b>a))
        self.assertEqual(np.count_nonzero(np.triu(b,1)),180)
        x,_=study.normalized_input(b);torch.testing.assert_close(x,torch.eye(90))

    def test_contrastive_loss_has_correct_pairing_and_finite_gradient(self):
        a=torch.eye(4,requires_grad=True)
        good=study.contrastive_loss(a,a,.2)
        bad=study.contrastive_loss(a,torch.roll(a,1,0),.2)
        self.assertLess(float(good),float(bad));good.backward();self.assertTrue(torch.isfinite(a.grad).all())
        with self.assertRaises(ValueError): study.contrastive_loss(a[:1],a[:1],.2)

    def test_contrastive_training_uses_unique_training_patients(self):
        full=np.asarray([study.top_graph(np.roll(np.roll(self.P,i,0),i,1),200) for i in range(4)])
        graphs=study.graph_inputs(full,self.common)
        man=pd.DataFrame({'row':[0,1,2,3],'subject_key':['a','a','b','c']})
        fg=study.hgcn.shared.FoldGraphs([0,1,2],[],[3])
        cfg={'seed':0,'contrastive':{'epochs':2,'learning_rate':.001,'weight_decay':.001,
                                   'batch_size':32,'edge_drop':.1,'temperature':.2}}
        with tempfile.TemporaryDirectory() as tmp:
            model,meta=study.contrastive_train(cfg,self.enc,full,graphs,man,fg,Path(tmp)/'model')
            self.assertEqual(meta['unique_training_patients'],2)
            self.assertEqual(meta['training_rows'],[0,1,2])
            z=study.encode_people(model,[study.normalized_input(full[3])]);study.geometry(z)

    def test_outer_patient_cannot_enter_encoder_training(self):
        man=pd.DataFrame({'row':[0,1,2],'subject_key':['a','b','c']})
        people=pd.DataFrame({'subject_key':['a','b','c'],'fold':[1,2,3]})
        from unittest.mock import patch
        bad=study.hgcn.shared.FoldGraphs([0,1],[],[2])
        with patch.object(study.hgcn.shared,'fold_graphs',return_value=bad):
            with self.assertRaises(ValueError): study.subject_partitions(man,pd.DataFrame(),people,1)

    def test_classifiers_do_not_use_outer_test_labels(self):
        rng=np.random.default_rng(0);X=rng.normal(size=(20,4));y=np.tile([0,1],10)
        train=np.arange(16);test=np.arange(16,20)
        for kind in ('lr','hgb'):
            _,p=study.classifier_fit(X,y,train,test,kind,0)
            changed=y.copy();changed[test]=1-changed[test]
            _,q=study.classifier_fit(X,changed,train,test,kind,0)
            np.testing.assert_array_equal(p,q)

    def test_neural_fit_keeps_frozen_layers_and_ignores_test_labels(self):
        inputs=[study.normalized_input(study.top_graph(np.roll(np.roll(self.P,i,0),i,1),200)) for i in range(6)]
        y=np.asarray([0,1,0,1,0,1]);train=np.arange(4);test=np.arange(4,6)
        cfg={'seed':0,'supervised':{'epochs':2,'head_lr':.01,'encoder_lr':.001,'weight_decay':.001}}
        study.hgcn.initialize(self.enc,0);model=study.hgcn.HGCNModel(self.enc,90);state=model.state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ('frozen','fine_tuned_last','scratch'):
                p,a=study.neural_fit(cfg,self.enc,state,inputs,y,train,test,kind,Path(tmp)/kind)
                changed=y.copy();changed[test]=1-changed[test]
                q,b=study.neural_fit(cfg,self.enc,state,inputs,changed,train,test,kind,Path(tmp)/(kind+'changed'))
                np.testing.assert_array_equal(p,q)
                x=torch.load(Path(tmp)/kind/'checkpoint.pt',weights_only=True)
                z=torch.load(Path(tmp)/(kind+'changed')/'checkpoint.pt',weights_only=True)
                for key in ('mean','sd'):torch.testing.assert_close(x[key],z[key],rtol=0,atol=0)
                if kind=='frozen': self.assertFalse(a['updated_encoder_parameters'])
                if kind=='fine_tuned_last':self.assertTrue(all(k.startswith('encoder.layers.1.') for k in a['updated_encoder_parameters']))

    def test_completion_rejects_modified_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'partial';p.mkdir();(p/'result').write_text('a');f=Path(tmp)/'final'
            study.commit(p,f);self.assertTrue(study.complete(f));(f/'result').write_text('b')
            with self.assertRaises(ValueError):study.complete(f)


if __name__=='__main__':unittest.main()
