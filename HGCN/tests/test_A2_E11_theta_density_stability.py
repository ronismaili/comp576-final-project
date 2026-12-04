"""Check seed isolation and patient-level paired resampling for E11."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import A2_E11_theta_density_stability as e


class DensityStabilityChecks(unittest.TestCase):
    def test_perfect_paired_improvement_has_unit_difference_and_interval(self):
        y=np.array([0,1,0,1])
        a=np.stack([1-y,1-y]);b=np.stack([y,y])
        r=e.paired_seed_analysis(y,a,b,100,0)
        self.assertEqual(r['delta_balanced_accuracy'],1.)
        self.assertEqual(r['ci_lo'],1.);self.assertEqual(r['ci_hi'],1.)
        self.assertEqual(r['n_patients'],4);self.assertEqual(r['n_seeds'],2)

    def test_duplicating_seed_does_not_create_extra_patient_precision(self):
        y=np.array([0,0,0,1,1,1])
        a=np.array([[0,1,0,0,1,0]]);b=np.array([[0,0,0,0,1,1]])
        first=e.paired_seed_analysis(y,a,b,1000,0)
        twice=e.paired_seed_analysis(y,np.repeat(a,3,axis=0),np.repeat(b,3,axis=0),1000,0)
        for k in ['ba_binary05','ba_binary20','delta_balanced_accuracy','ci_lo','ci_hi','n_patients']:
            self.assertAlmostEqual(first[k],twice[k])

    def test_mean_effect_is_mean_of_paired_seed_effects(self):
        y=np.array([0,1,0,1])
        a=np.array([[0,0,0,0],[0,1,0,1]])
        b=np.array([[0,1,0,1],[1,1,1,1]])
        r=e.paired_seed_analysis(y,a,b,100,0)
        self.assertEqual(r['delta_balanced_accuracy'],0.)
        self.assertEqual(r['ba_binary05'],.75);self.assertEqual(r['ba_binary20'],.75)

    def test_invalid_seed_patient_shape_is_rejected(self):
        with self.assertRaises(ValueError):e.paired_seed_analysis(np.array([0,1]),np.zeros((2,3)),np.zeros((2,3)),10,0)

    def test_entrypoint_initializes_float64_before_preprocessing(self):
        import A2_E11_theta_density_stability_run as runner
        previous=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            with patch.object(e,'main',side_effect=lambda:self.assertEqual(torch.get_default_dtype(),torch.float64)) as called:
                runner.main()
                called.assert_called_once()
        finally:torch.set_default_dtype(previous)

    def test_config_disallows_cherry_picked_seed_set(self):
        cfg=yaml.safe_load(e.DEFAULT.read_text());cfg['encoder_seeds']=[0,2,3]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'config.yaml';p.write_text(yaml.safe_dump(cfg))
            with self.assertRaises(ValueError):e.read_config(p)

    def test_encoder_seed_changes_but_classifier_seed_stays_fixed(self):
        cfg,enc,common,_,_=e.read_config(e.DEFAULT)
        people=pd.DataFrame({'subject_key':list('abcdef'),'site':['JHU']*6,'fold':[2,2,2,2,1,1],
                             'impaired':[0,1,0,1,0,1],'row':range(6)})
        man=people[['subject_key','row']].copy()
        fg=e.hgcn.shared.FoldGraphs([0,1,2,3],[],[4,5])
        train=np.arange(4);test=np.arange(4,6);seen=[];class_seed=[]
        def fake_train(current,common,graphs,man,splits,band,fold,seed,out):
            seen.append(seed);out.mkdir(parents=True)
            e.hgcn.initialize(current,seed);model=e.hgcn.HGCNModel(current,90)
            torch.save(model.state_dict(),out/'checkpoint.pt');return {}
        def fake_classifier(X,y,fit,held,kind,seed):
            class_seed.append(seed);return {'seed':seed},np.array([.3,.7])
        z=np.zeros((6,90,3));z[:,:,0]=1
        with tempfile.TemporaryDirectory() as tmp,patch.object(e.study,'subject_partitions',return_value=(fg,train,test)),\
             patch.object(e.hgcn,'train_fold',side_effect=fake_train),\
             patch.object(e.study,'encode_people',return_value=z),\
             patch.object(e.study,'classifier_fit',side_effect=fake_classifier):
            for seed in [1,2]:
                e.run_job(cfg,enc,common,people,man,pd.DataFrame(),np.zeros((6,90,90)),[],seed,'binary20',1,Path(tmp))
                self.assertTrue(e.study.complete(Path(tmp)/f'seed{seed}/binary20/fold1'))
        self.assertEqual(seen,[1,2]);self.assertEqual(class_seed,[0,0])


if __name__=='__main__':unittest.main()
