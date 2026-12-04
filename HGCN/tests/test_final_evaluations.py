"""Check final reporting statistics and patient/label isolation."""
from pathlib import Path
import json,sys,tempfile,unittest
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import A1_04_final_evaluation as a1
import A2_01_final_evaluation as a2


class FinalEvaluationChecks(unittest.TestCase):
    def test_equal_graph_scores_give_zero_paired_change_with_repeated_visits(self):
        man=pd.DataFrame({'row':[0,1,2,3],'subject_key':['a','a','b','c'],
                          'cohort':['VCI']*4,'site':['JHU','JHU','UTH','UTH']})
        rows=[]
        for method in ['hgcn_baseline','hgcn_tuned','template','CN','AA']:
            for i,x in enumerate([.6,.9,.7,.8]):rows.append(dict(band='Alpha',row=i,method=method,roc_auc=x,ap=x))
        summary,dif=a1.summarize(pd.DataFrame(rows),man,{},100,0)
        self.assertTrue((dif.diff_roc_auc==0).all());self.assertTrue((dif.roc_auc_subject_ci_lo==0).all())
        self.assertTrue((dif.roc_auc_subject_ci_hi==0).all())
        x=summary[(summary.method=='hgcn_tuned')&(summary.subset=='VCI')].iloc[0]
        self.assertAlmostEqual(x.roc_auc,.75);self.assertEqual(x.n_subjects,3);self.assertEqual(x.n_graphs,4)

    def test_within_site_shuffle_preserves_each_sites_class_counts(self):
        y=np.array([0,1,0,0,1,1]);sites=np.array(['JHU']*3+['UTH']*3)
        for seed in [0,1,10000]:
            yp=a2.shuffle_within_site(y,sites,seed)
            for site in ['JHU','UTH']:np.testing.assert_array_equal(np.sort(yp[sites==site]),np.sort(y[sites==site]))

    def test_controls_use_raw_edges_or_binary_degrees_with_matched_classifier(self):
        arrays={'alpha_raw':np.ones((8,4005)),'alpha_degree':np.ones((8,90))*3}
        for model,key,clf in [('raw_RF','alpha_raw','M1'),('raw_SVM','alpha_raw','M2'),
                              ('degree_RF','alpha_degree','M1'),('degree_SVM','alpha_degree','M2')]:
            f,actual=a2.features(arrays,'Alpha',1,model)
            self.assertIs(f['radii'],arrays[key]);self.assertEqual(actual,clf)

    def test_control_fits_ignore_outer_evaluation_labels(self):
        rng=np.random.default_rng(0)
        arrays={'y':np.tile([0,1],12),'folds':np.array([2]*18+[1]*6),
                'alpha_raw':rng.normal(size=(24,7)),'alpha_degree':rng.normal(size=(24,5))}
        changed=arrays['y'].copy();changed[18:]=1-changed[18:]
        for model in ['raw_RF','raw_SVM','degree_RF','degree_SVM']:
            _,p,s=a2.fit_fold(arrays,'Alpha',model,1,arrays['y'])
            _,q,t=a2.fit_fold(arrays,'Alpha',model,1,changed)
            np.testing.assert_array_equal(p,q);np.testing.assert_allclose(s,t,atol=0,rtol=0)

    def test_round_damage_and_wrong_round_identity_are_rejected(self):
        record={'index':0,'seed':10000,'scores':{f'{b}/{m}':.5 for b in ['Alpha','Theta'] for m in a2.MODELS}}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'round.json'
            p.write_text(json.dumps(dict(record,payload_sha256=a2.round_signature(record))))
            self.assertEqual(a2.read_round(p,0),record)
            with self.assertRaises(ValueError):a2.read_round(p,1)
            obj=json.loads(p.read_text());obj['scores']['Alpha/M3']=.9;p.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):a2.read_round(p,0)

    def test_holm_family_has_sixteen_model_band_cells(self):
        self.assertEqual(len(a2.MODELS)*2,16)
        self.assertNotIn('majority',a2.MODELS)


if __name__=='__main__':unittest.main()
