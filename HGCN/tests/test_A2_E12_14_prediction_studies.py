"""Check training-only selection, future-target isolation, and resumed artifacts."""
from pathlib import Path
import sys,tempfile,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import A2_E12_14_prediction_studies as e

class ExtendedPredictionChecks(unittest.TestCase):
    def test_future_labels_never_enter_fitting_or_inner_selection(self):
        rng=np.random.default_rng(10);n=28;X=rng.normal(size=(n,7));D=np.sqrt(((X[:,None]-X[None,:])**2).sum(-1));tr=np.arange(22);te=np.arange(22,n)
        c,_=e.config('E13');y=np.linspace(15,30,n);changed=y.copy();changed[te]=1000
        for model,p in [('M1',dict(n_estimators=12,max_depth=3,min_samples_leaf=2,max_features='sqrt')),('M2',dict(C=1.,gamma='scale',epsilon=.1)),('M3',dict(C=1.,lam=1.,epsilon=.1)),('M4',dict(pca=None,alpha=1.))]:
            s=dict(model=model,task='moca6m');a,b=e.fit_predict(s,p,X,D,None,y,tr,te);aa,bb=e.fit_predict(s,p,X,D,None,changed,tr,te)
            np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(b,bb)
            r=e.inner_result(s,p,X,D,None,y,tr,c);q=e.inner_result(s,p,X,D,None,changed,tr,c);self.assertEqual(r,q)
    def test_m3_uses_no_test_test_distances(self):
        rng=np.random.default_rng(2);X=rng.normal(size=(24,3));D=np.sqrt(((X[:,None]-X[None,:])**2).sum(-1));tr=np.arange(18);te=np.arange(18,24);dd=D.copy();dd[np.ix_(te,te)]=100000
        s=dict(model='M3',task='current');p=dict(C=1.,lam=1.);y=np.tile([0,1],12)
        a,b=e.fit_predict(s,p,None,D,None,y,tr,te);aa,bb=e.fit_predict(s,p,None,dd,None,y,tr,te);np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(b,bb)
    def test_regression_ranking_uses_mae_instead_of_class_accuracy(self):
        good=dict(mae=1.,rmse=2.,balanced_accuracy=.4);bad=dict(mae=3.,rmse=4.,balanced_accuracy=.9)
        self.assertGreater(e.rank(good,'moca6m',0),e.rank(bad,'moca6m',1))
    def test_grids_include_baseline_and_valid_pca_dimensions(self):
        c,_=e.config('E12');g=e.grid('M1','current',90,c);self.assertIn(dict(n_estimators=500,max_depth=None,min_samples_leaf=1,max_features='sqrt'),g)
        self.assertTrue(all(p['pca'] is None for p in e.grid('M4','moca6m',1,c)))
    def test_integrity_records_reject_damage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'saved.json';e.signed_save(p,dict(candidate=0,value=1.));self.assertEqual(e.signed_read(p)['candidate'],0)
            p.write_text(p.read_text().replace('1.0','2.0'))
            with self.assertRaises(ValueError):e.signed_read(p)
    def test_predeclared_procedure_counts_and_no_future_scan_inputs(self):
        self.assertEqual([len(e.specifications(x)) for x in ['E12','E13','E14']],[32,31,64])
        self.assertTrue(all(s['task']=='moca6m' for s in e.specifications('E13')))
        a={'y1':np.array([20,28,30]),'y6':np.array([np.nan,27,25]),'folds':np.array([1,2,3]),'sites':np.array(['A','B','A'])}
        idx,y,_,_=e.task_arrays(a,'moca6m');np.testing.assert_array_equal(idx,[1,2]);np.testing.assert_array_equal(y,[27,25])

if __name__=='__main__':unittest.main()
