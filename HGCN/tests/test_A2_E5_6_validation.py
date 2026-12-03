"""Safety checks for pairwise geometry and permutation inference."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import A2_E5_6_validation as follow
import A2_E1_4_classifier_comparison as base
class FollowupChecks(unittest.TestCase):
    def test_distances_match_a_known_geodesic_and_survive_a_boost(self):
        x=np.linspace(-1,1,90)
        z=np.stack([np.cosh(x),np.sinh(x),np.zeros(90)],-1)[None,None]
        expected=np.abs(x[:,None]-x[None,:])[np.triu_indices(90,1)]
        np.testing.assert_allclose(follow.pair_distances(z)[0,0],expected,atol=1e-7)
        a=.4;boost=z.copy()
        boost[...,0]=np.cosh(a)*z[...,0]+np.sinh(a)*z[...,1]
        boost[...,1]=np.sinh(a)*z[...,0]+np.cosh(a)*z[...,1]
        np.testing.assert_allclose(follow.pair_distances(boost),follow.pair_distances(z),atol=1e-7)
        with self.assertRaises(ValueError):
            follow.pair_distances(z*2)

    def test_shuffles_preserve_the_declared_blocks(self):
        y=np.tile([0,0,1,1],10)
        sites=np.repeat(['JHU','UTH'],20)
        folds=np.tile(np.repeat(np.arange(1,6),4),2)
        for scheme in ('within_site','within_site_fold'):
            result=follow.shuffled_labels(y,sites,folds,41,scheme)
            np.testing.assert_array_equal(result,follow.shuffled_labels(y,sites,folds,41,scheme))
            for site in np.unique(sites):
                for k in (range(1,6) if scheme=='within_site_fold' else [None]):
                    idx=(sites==site) if k is None else (sites==site)&(folds==k)
                    np.testing.assert_array_equal(np.sort(result[idx]),np.sort(y[idx]))
        with self.assertRaises(ValueError):
            follow.shuffled_labels(y,sites,folds,1,'invalid')

    def test_fixed_model_optimization_matches_the_full_fit_procedure(self):
        rng=np.random.default_rng(1)
        X=rng.normal(size=(40,6));y=np.tile([0,1],20)
        folds=np.tile(np.arange(1,6),8)
        F={k:{'test':X} for k in range(1,6)}
        cfg=dict(seed=0,inner_folds=3)
        fast_pred,fast_score=follow.fixed_hgb(F,'test',y,folds,cfg)
        slow_pred=np.empty(40);slow_score=np.empty(40)
        for k in range(1,6):
            tr=np.where(folds!=k)[0];te=np.where(folds==k)[0]
            _,p,s,_=base.fit_outer(dict(model='hgb',tune_threshold=False),X,y,tr,te,cfg)
            slow_pred[te],slow_score[te]=p,s
        np.testing.assert_array_equal(fast_pred,slow_pred)
        np.testing.assert_array_equal(fast_score,slow_score)

    def test_p_values_count_ties_and_never_equal_zero(self):
        result=follow.permutation_summary(.7,[.7,.6,.8,.5],2)
        self.assertEqual(result['extreme_count'],2)
        self.assertEqual(result['perm_p'],.6)
        self.assertEqual(result['bonferroni_p'],1)
        result=follow.permutation_summary(.9,[.7,.6,.8,.5],2)
        self.assertEqual(result['perm_p'],.2)
        self.assertEqual(result['bonferroni_p'],.4)

    def test_resume_record_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'round.json'
            data=dict(seed=10,score=.6)
            follow.save_round(path,data)
            self.assertEqual(follow.round_record(path),data)
            stored=json.loads(path.read_text());stored['score']=.8
            path.write_text(json.dumps(stored))
            with self.assertRaisesRegex(ValueError,'damaged'):
                follow.round_record(path)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        unittest.main()
