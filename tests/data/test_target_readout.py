"""Independent reference fits, fold isolation and original-unit CPU/CUDA scoring."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from composite_krr.config import KRRConfig, template
from composite_krr.cv.cache import build_distance_cache
from composite_krr.cv.scoring import score_estimator_params_from_cache
from composite_krr.data.readout import (
    ExtensiveTargetRegressor,
    FittedReadout,
    reference_block,
)
from composite_krr.estimators import CompositeKRREstimator
from composite_krr.search.cache import _maybe_build_distance_cache
from tests import ROOT


class TargetReadoutTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(82)
        self.counts = rng.integers(0, 5, (30, 3)).astype(float) + 1
        self.size = self.counts.sum(axis=1, keepdims=True)
        self.geometry = rng.normal(size=(30, 2))
        self.y = self.counts @ [-100., -200., -300.] + self.size.ravel()*np.sin(self.geometry[:, 0])
        self.cv = KFold(3, shuffle=True, random_state=12)
        self.X = self.matrix(np.c_[self.size, self.counts], self.geometry)

    @staticmethod
    def matrix(*blocks):
        X = np.empty((len(blocks[0]), len(blocks)), dtype=object)
        for i, block in enumerate(blocks):
            X[:, i] = list(block)
        return X

    def settings(self, mode='counts', per_atom=True):
        return dict(descriptor='composition', size_column=0, elemental_baseline=mode, per_atom=per_atom)

    def estimator(self, mode='counts', per_atom=True, backend='numpy', device='cpu'):
        reg = CompositeKRREstimator(names=['composition', 'geometry'], kernel_types=['rbf', 'laplacian'],
            normalizations=['standard', 'standard'], gammas=[.2, .3], kernel_weights=[.4, .6],
            alpha=.03, compute_dtype='float64', backend=backend, pytorch_device=device)
        return ExtensiveTargetRegressor(regressor=reg, transformer=StandardScaler(), readout=self.settings(mode, per_atom))

    def cache(self, estimator, X=None, y=None):
        return build_distance_cache(self.X if X is None else X, self.y if y is None else y, self.cv,
            names=estimator.regressor.names, kernel_types=estimator.regressor.kernel_types,
            normalizations=estimator.regressor.normalizations, target_transformer=StandardScaler(),
            target_readout=estimator.readout, n_jobs=1)

    def test_reference_and_scaler_match_independent_training_only_oracle(self):
        est=self.estimator();cache=self.cache(est);train,val=next(self.cv.split(self.X))
        coefficients=np.linalg.lstsq(self.counts[train],self.y[train,None],rcond=None)[0]
        residual=(self.y[train,None]-self.counts[train]@coefficients)/self.size[train]
        scaler=StandardScaler().fit(residual)
        inverse=cache.folds[0].target_transformer
        np.testing.assert_allclose(inverse.fitted_readout_record['baseline_coefficients'],coefficients)
        np.testing.assert_allclose(inverse.baseline,self.counts[val]@coefficients)
        np.testing.assert_allclose(inverse.scale,self.size[val])
        np.testing.assert_allclose(inverse.transformer.mean_,scaler.mean_)
        np.testing.assert_allclose(cache.folds[0].y_train_transformed,scaler.transform(residual))

    def test_validation_labels_do_not_change_reference_or_scaler(self):
        est=self.estimator();a=self.cache(est);_,val=next(self.cv.split(self.X))
        changed=self.y.copy();changed[val]+=1e8;b=self.cache(est,y=changed)
        for key in ('y_train_transformed',):
            np.testing.assert_array_equal(getattr(a.folds[0],key),getattr(b.folds[0],key))
        for key in ('scale','baseline'):
            np.testing.assert_array_equal(getattr(a.folds[0].target_transformer,key),getattr(b.folds[0].target_transformer,key))

    def test_counts_and_fractions_reconstruct_same_reference(self):
        fractional=self.matrix(np.c_[self.size,self.counts/self.size],self.geometry)
        a=FittedReadout.fit(self.X,self.y,['composition','geometry'],self.settings())
        b=FittedReadout.fit(fractional,self.y,['composition','geometry'],self.settings('fractions'))
        np.testing.assert_allclose(a.coefficients,b.coefficients,rtol=1e-11,atol=1e-11)
        np.testing.assert_allclose(a.transform(self.X,self.y),b.transform(fractional,self.y),atol=1e-11)

    def test_numpy_cache_matches_direct_cv_for_all_arms_and_multioutput(self):
        for mode,per_atom in [('counts',False),('none',True),('counts',True)]:
            for y in (self.y,np.c_[self.y,2*self.y+self.geometry[:,1]]):
                est=self.estimator(mode,per_atom);cache=self.cache(est,y=y)
                direct=cross_val_score(est,self.X,y,cv=self.cv,scoring='neg_mean_absolute_error')
                actual=score_estimator_params_from_cache(est,{},cache,scoring='neg_mean_absolute_error',backend='numpy',n_jobs=1)
                np.testing.assert_allclose(actual,direct,rtol=1e-9,atol=1e-9)

    def test_exact_elemental_energy_extrapolates_without_nonlinear_residual(self):
        y=self.counts@[-100.,-200.,-300.]
        est=self.estimator().fit(self.X,y)
        counts=np.array([[15.,20.,30.],[1.,3.,2.]])
        x=self.matrix(np.c_[counts.sum(axis=1),counts],np.zeros((2,2)))
        np.testing.assert_allclose(est.predict(x),counts@[-100.,-200.,-300.],atol=1e-8)

    def test_cache_binding_rejects_changed_readout(self):
        est=self.estimator();cache=self.cache(est)
        with self.assertRaisesRegex(ValueError,'readout'):
            score_estimator_params_from_cache(est,{'readout':self.settings('none')},cache,
                scoring='neg_mean_absolute_error',backend='numpy')
        built=_maybe_build_distance_cache(est,self.X,self.y,self.cv,n_components=2,block_size=16,dtype='float64',n_jobs=1,memory_fraction=.8)
        self.assertEqual(built.target_readout,est.readout)

    def test_config_and_reference_fail_closed(self):
        cfg=template();name=cfg['descriptors'][0]['id']
        cfg['target']['readout']=dict(descriptor=name,per_atom=True)
        parsed=KRRConfig.from_mapping(cfg)
        with self.assertRaisesRegex(ValueError,'structured'):_=parsed.values
        for override in ({'target.readout.descriptor':'missing'}, {'model.backend':'nystrom'},
                         {'model.linear_baseline':name},{'search.target_space':'transformed'},
                         {'reporting.kernel_alignment.target_space':'transformed'}):
            with self.subTest(override=override), self.assertRaises(ValueError):parsed.with_overrides(override)
        bad=self.matrix(np.c_[np.zeros_like(self.size),self.counts],self.geometry)
        with self.assertRaisesRegex(ValueError,'positive integer'):reference_block(bad,['composition','geometry'],self.settings())
        with self.assertRaisesRegex(ValueError,'sum'):reference_block(self.X,['composition','geometry'],self.settings('fractions'))

    @unittest.skipUnless(importlib.util.find_spec('torch'),'Torch unavailable')
    def test_torch_original_unit_scores_and_predictions_match_numpy(self):
        import torch
        device=os.environ.get('KRR_TEST_TORCH_DEVICE','cpu')
        if device.startswith('cuda') and not torch.cuda.is_available():self.fail('Requested CUDA verification is unavailable')
        for mode,per_atom in [('counts',False),('none',True),('counts',True),('fractions',True)]:
            X=self.X if mode!='fractions'else self.matrix(np.c_[self.size,self.counts/self.size],self.geometry)
            reference=self.estimator(mode,per_atom);cache=self.cache(reference,X=X)
            expected=cross_val_score(reference,X,self.y,cv=self.cv,scoring='neg_mean_absolute_error')
            actual=score_estimator_params_from_cache(reference,{},cache,scoring='neg_mean_absolute_error',backend='pytorch',
                pytorch_device=device,pytorch_dtype='float64',pytorch_candidate_batch_size=2)
            np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-8)
            numpy_model=clone(reference).fit(X,self.y)
            torch_model=self.estimator(mode,per_atom,'pytorch',device).fit(X,self.y)
            np.testing.assert_allclose(torch_model.predict(X),numpy_model.predict(X),rtol=1e-9,atol=1e-8)

    def test_native_run_retains_readout_and_fold_parameters_and_original_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary)
            np.save(p/'composition.npy',np.c_[self.size,self.counts]);np.save(p/'geometry.npy',self.geometry);np.save(p/'y.npy',self.y)
            cfg=dict(descriptors=[dict(id='composition',path='composition.npy'),dict(id='geometry',path='geometry.npy')],
                target=dict(path='y.npy',normalization='standard',readout=self.settings()),
                split=dict(mode='random',n_train=20,n_folds=3),output=dict(directory='out'),
                search=dict(random=dict(stage1=1,stage2=1,stage3=0),bayesian=dict(trials=0)),
                execution=dict(n_jobs=1,distance_cache=dict(n_jobs=1)))
            (p/'config.json').write_text(json.dumps(cfg))
            run=subprocess.run([sys.executable,str(ROOT / "main.py"),'--config',str(p/'config.json')],
                capture_output=True,text=True,timeout=60,env={**os.environ,'MPLBACKEND':'Agg','OPENBLAS_NUM_THREADS':'1'})
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            metrics=json.loads((p/'out/run_metrics.json').read_text());folds=json.loads((p/'out/target_readout_cv.json').read_text())
            self.assertEqual(len(folds['folds']),3)
            self.assertEqual(metrics['target_readout']['settings'],self.settings())
            y=np.load(p/'out/y_true.npy');pred=np.load(p/'out/y_predictions.npy')
            self.assertAlmostEqual(float(np.mean(abs(y-pred))),metrics['mae'])
            self.assertIn('target_readout.json',metrics['artifacts'])


if __name__=='__main__':unittest.main()
