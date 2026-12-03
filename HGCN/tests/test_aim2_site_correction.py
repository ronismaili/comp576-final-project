"""E6 safety checks. These tests require no patient data."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import aim2_site_correction as e6


class SiteCorrectionChecks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(20)
        self.X=rng.normal(size=(32,5))
        self.X[16:]=self.X[16:]*3+10
        self.sites=np.repeat(['JHU','UTH'],16)
        self.train=np.r_[np.arange(12),np.arange(16,28)]
        self.test=np.r_[np.arange(12,16),np.arange(28,32)]

    def test_training_sites_have_zero_mean_and_unit_population_sd(self):
        original=self.X.copy()
        fitted=e6.fit_site_scaler(self.X,self.sites,self.train,1e-12)
        transformed=e6.transform_sites(self.X,self.sites,fitted)
        for name in ('JHU','UTH'):
            train=self.train[self.sites[self.train]==name]
            np.testing.assert_allclose(transformed[train].mean(0),0,atol=1e-12)
            np.testing.assert_allclose(transformed[train].std(0,ddof=0),1,atol=1e-12)
            i=list(fitted['sites']).index(name)
            np.testing.assert_allclose(transformed[self.test[self.sites[self.test]==name]],
                (original[self.test[self.sites[self.test]==name]]-fitted['mean'][i])/fitted['scale'][i])
        np.testing.assert_array_equal(self.X,original)

    def test_extreme_held_out_values_do_not_change_correction_parameters(self):
        a=e6.fit_site_scaler(self.X,self.sites,self.train,1e-12)
        changed=self.X.copy();changed[self.test]+=1e6
        b=e6.fit_site_scaler(changed,self.sites,self.train,1e-12)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_array_equal(e6.transform_sites(self.X,self.sites,a)[self.train],
                                      e6.transform_sites(changed,self.sites,b)[self.train])

    def test_constant_features_are_finite_and_unknown_sites_are_rejected(self):
        X=self.X.copy();X[:,0]=7
        fitted=e6.fit_site_scaler(X,self.sites,self.train,1e-12)
        out=e6.transform_sites(X,self.sites,fitted)
        np.testing.assert_array_equal(out[:,0],0)
        np.testing.assert_array_equal(fitted['scale'][:,0],1)
        sites=self.sites.copy();sites[-1]='NEW'
        with self.assertRaisesRegex(ValueError,'Unknown'):
            e6.transform_sites(X,sites,fitted)
        with self.assertRaisesRegex(ValueError,'two patients'):
            e6.fit_site_scaler(X,self.sites,np.array([0,16]),1e-12)

    def test_held_out_clinical_labels_do_not_change_predictions(self):
        y=np.tile([0,1],16)
        fitted=e6.fit_site_scaler(self.X,self.sites,self.train,1e-12)
        X=e6.transform_sites(self.X,self.sites,fitted)
        _,pred,score=e6.fit_predict(X,y,self.train,self.test,dict(seed=0))
        changed=y.copy();changed[self.test]=1-changed[self.test]
        _,other,other_score=e6.fit_predict(X,changed,self.train,self.test,dict(seed=0))
        np.testing.assert_array_equal(pred,other)
        np.testing.assert_array_equal(score,other_score)

    def test_identical_arms_have_exactly_zero_paired_difference(self):
        y=np.tile([0,1],16);pred=y.copy();score=np.where(y,.8,.2)
        result=e6.paired_bootstrap(y,pred,score,pred,score,30,0)
        self.assertTrue(all(value==0 for value in result.values()))


if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
