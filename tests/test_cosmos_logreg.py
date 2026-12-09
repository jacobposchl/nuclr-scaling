import ast
from pathlib import Path
import unittest
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scripts.decode_pretrain_eval_cosmos import fit_logreg


class CosmosLogregTests(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(120,6))*np.arange(1,7)+4
        y=np.array(['CB']*20+['HPF']*40+['TH']*60)
        x[y=='CB',0]-=3; x[y=='TH',1]+=4
        query=rng.normal(size=(18,6))*2-5
        return x,y,query

    def test_matches_original_evaluator_exactly(self):
        # Extract only the original function, avoiding Ray and W&B initialization.
        path=Path(__file__).resolve().parents[1]/'src/utils/emb_evaluator/classifiers.py'
        tree=ast.parse(path.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='logistic_classification')
        node.decorator_list=[]
        env=dict(np=np,StandardScaler=StandardScaler,LogisticRegression=LogisticRegression,Pipeline=Pipeline)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
        x,y,q=self.data()
        original=env['logistic_classification'](x,y,q,np.repeat('CB',len(q)),True)['model']
        actual=fit_logreg(x,y,np.unique(y))
        np.testing.assert_array_equal(actual.predict(q),original.predict(q))
        np.testing.assert_array_equal(actual.predict_proba(q),original.predict_proba(q))
        self.assertEqual(actual.named_steps['classifier'].get_params(),original.named_steps['classifier'].get_params())

    def test_scaler_is_training_only_and_raw_head_reconstructs(self):
        x,y,q=self.data(); model=fit_logreg(x,y,np.unique(y))
        scaler=model.named_steps['scaler']; head=model.named_steps['classifier']
        np.testing.assert_allclose(scaler.mean_,x.mean(0))
        w=head.coef_/scaler.scale_; b=head.intercept_-w@scaler.mean_
        before=scaler.mean_.copy()
        np.testing.assert_allclose(q@w.T+b,model.decision_function(q),atol=1e-12)
        model.predict(q*100)
        np.testing.assert_array_equal(scaler.mean_,before)
        self.assertEqual(head.C,1.);self.assertEqual(head.class_weight,'balanced')


if __name__=='__main__':unittest.main()
