"""Check the fixed follow-up design and isolate outer evaluation labels."""
from pathlib import Path
import sys,tempfile,unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import A2_E15_18_subnetwork_studies as e

class SubnetworkFollowupChecks(unittest.TestCase):
    def setUp(self):
        self.before=e.A,e.CFG
        e.CFG=e.configs()['E15']
        rng=np.random.default_rng(12)
        self.X=rng.normal(size=(52,8));self.y=np.tile([21.,23.,24.,25.,26.,27.,28.,29.,30.,27.,28.,29.,30.],4)
        e.A=dict(y6=self.y,yc=(self.y<26).astype(int),y1=self.y+rng.normal(size=52),sites=np.tile(['JHU','UTH'],26))
        self.tr=np.arange(40);self.te=np.arange(40,52)
        self.limits=threadpool_limits(limits=1);self.limits.__enter__()
    def tearDown(self):
        e.A,e.CFG=self.before
        self.limits.__exit__(None,None,None)
    def test_outer_labels_cannot_change_fits_or_selection(self):
        changed=self.y.copy();changed[self.te]=1000
        for method in ['ridge','logistic']:
            a,b,c,_=e.fit(self.X,method,'functional',self.tr,self.te)
            aa,bb,cc,_=e.fit(self.X,method,'functional',self.tr,self.te,changed)
            np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(b,bb);self.assertEqual(c,cc)
    def test_inner_logistic_roles_exclude_outer_patients(self):
        _,_,choice,_=e.fit(self.X,'logistic','functional',self.tr,self.te)
        self.assertEqual(len(choice['candidates']),4)
        for c in choice['candidates']:
            held=[]
            for r in c['roles']:
                self.assertFalse(set(r['train'])&set(r['validation']))
                self.assertFalse((set(r['train'])|set(r['validation']))&set(self.te))
                held+=r['validation']
            self.assertEqual(sorted(held),self.tr.tolist())
    def test_ridge_matches_original_m4_helper(self):
        a,b,_,_=e.fit(self.X,'ridge','all',self.tr,self.te)
        aa,bb=e.old.baseline.classifiers.fit_predict('M4','moca6m',{'tangent':self.X},self.tr,self.te,self.y)
        np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(b,bb)
    def test_seed_repeats_do_not_increase_patient_sample_size(self):
        g=pd.DataFrame(dict(subject_key=np.arange(52),target=self.y,prediction=self.y,score=-self.y,predicted_class=e.A['yc']))
        h=g.copy();h['predicted_class']=0
        one=e.paired([g],[h],'one');three=e.paired([g]*3,[h]*3,'three')
        for k in ['ba_change','ba_ci_lo','ba_ci_hi','mae_change','mae_ci_lo','mae_ci_hi']:
            self.assertAlmostEqual(one[k],three[k])
        self.assertEqual(three['n_patients'],52);self.assertEqual(three['n_seeds'],3)
    def test_paired_identical_predictions_have_zero_change_interval(self):
        g=pd.DataFrame(dict(subject_key=np.arange(52),target=self.y,prediction=self.y,score=-self.y,predicted_class=e.A['yc']))
        r=e.paired([g]*3,[g]*3,'identical')
        self.assertEqual([r[k] for k in ['ba_change','ba_ci_lo','ba_ci_hi','mae_change']],[0,0,0,0])
    def test_predeclared_job_counts(self):
        self.assertEqual([len(e.specs(x))*5 for x in e.NAMES],[40,500,40,65])
    def test_saved_masks_preserve_region_count_and_bilateral_pairs(self):
        import json
        masks=json.loads((e.BASE/'region_masks.json').read_text())
        labels=(e.ROOT/'VCI_FHNN/data/interim/roi_labels.txt').read_text().splitlines()
        groups={}
        for i,label in enumerate(labels):groups.setdefault(label.split(' ',1)[1],[]).append(i)
        selected=[]
        for name,mask in masks.items():
            if name=='all':continue
            self.assertEqual(len(mask),52);self.assertEqual(len(set(mask)),52)
            selected.append(tuple(mask))
            for pair in groups.values():self.assertIn(sum(i in mask for i in pair),[0,2])
        self.assertEqual(len(set(selected)),26)

    def test_complete_job_detects_damage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'job.partial';p.mkdir();(p/'value').write_text('original')
            final=Path(d)/'job';e.study.commit(p,final);self.assertTrue(e.complete(final))
            (final/'value').write_text('damaged')
            with self.assertRaises(ValueError):e.complete(final)

if __name__=='__main__':unittest.main()
