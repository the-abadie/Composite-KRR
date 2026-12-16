import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from composite_krr.config import KRRConfig, run


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class G4Tests(unittest.TestCase):
    def test_trial_pruning_keeps_weight_coordinate_and_reuses_adjoint(self):
        from unittest.mock import Mock, patch

        from composite_krr.config.schema import G4Budget
        from composite_krr.search.kite.refinement import Local
        search = Mock(gradients=0)
        search.best.best_score_ = -1.
        search.bounds.return_value = np.array([[-2., 2.]]*3)
        search.trial.return_value = (1., 1.)
        point = np.array([0., 0., 0., 1.-1e-13, 1e-13])
        for enabled in (False, True):
            search.clock.limits = G4Budget(prune_trial_weights=enabled)
            local = Local(search, None, [0, 1], point, 0, 1, 10)
            local.value(point)
            self.assertEqual(local.last[-1] == 0., enabled)
            self.assertEqual(local.last[-2:].sum(), 1.)
            with patch('composite_krr.search.kite.refinement.deferred_gradient', return_value=np.array([0., 0., 0., 0., -1.])):
                self.assertEqual(local.jac(point)[-1], -1.)
            self.assertEqual(local.evals, 1)
            local.value(np.array([0., 0., 0., 1.-1e-12, 1e-12]))
            self.assertEqual(local.last[-1], 1e-12)

    def test_failed_phase_retains_timing(self):
        import torch

        from composite_krr.search.profile import SearchProfile
        profile = SearchProfile(torch.device('cpu'))
        with self.assertRaises(ArithmeticError), profile.phase('cholesky'):
            raise ArithmeticError()
        self.assertEqual(profile.calls['cholesky'], 1)
        self.assertIn('cholesky', profile.summary()['seconds'])

    def test_last_adam_score_defers_gradient_until_requested(self):
        from unittest.mock import Mock, patch

        from composite_krr.search.kite.refinement import Local
        search = Mock(gradients=0)
        search.best.best_score_ = -1.
        search.bounds.return_value = np.array([[-2., 2.]]*2)
        search.trial.return_value = (1., 1.)
        start = np.array([0., 0., 1.])
        for strategy in (None, 'decoupled'):
            local = Local(search, None, [0], start, 0, 1, 5)
            local.strategy = strategy
            with patch('composite_krr.search.kite.refinement.deferred_gradient', return_value=np.ones(3)) as gradient:
                local.adam(start, 1)
                gradient.assert_not_called()
                local.jac(local.best_x)
                gradient.assert_called_once()
                self.assertEqual(local.evals, 1)

    def test_refinement_coordinates(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from composite_krr.search.kite.refinement import Local
        x = np.array([.1, .2, .3, .4, .6])
        grad = np.array([2., 4., 8., 1001., 999.])
        for mode in ("r1a", "r1b"):
            search = Mock(refinement=mode, gradients=0)
            search.best.best_score_ = -1.
            search.bounds.return_value = np.array([[-2., 2.]]*3)
            search.trial.side_effect = lambda cache, blocks, p, *args: (1., 1. + (p-x)@grad)
            local = Local(search, None, [0, 1], x, 0, 1, 30)
            local.method = "adam"
            with patch("composite_krr.search.kite.refinement.deferred_gradient", return_value=grad):
                local.jac(x)
            local.method = "slsqp"

            def inspect(fun, z, *, jac, bounds, constraints, **kwargs):
                d = 1./np.sqrt([2., 4., 8., 1., 1.]) if mode == "r1b" else np.ones(5)
                np.testing.assert_allclose(jac(z), d*[2., 4., 8., 1., -1.])
                np.testing.assert_allclose(np.diff(bounds).ravel()*d, [4., 4., 4., 1., 1.])
                direction = np.array([.1, -.2, .3, .25, -.25])/d
                self.assertAlmostEqual(constraints["fun"](z+direction), 0.)
                self.assertAlmostEqual(constraints["jac"](z)@direction, 0.)
                slope = jac(z)@direction
                self.assertAlmostEqual((fun(z+1e-4*direction)-fun(z-1e-4*direction))/2e-4, slope)
                return SimpleNamespace(x=z, success=True, nit=1, message='ok', status=0)

            with patch("composite_krr.search.kite.refinement.minimize", inspect):
                local.slsqp(x)
            np.testing.assert_array_equal(grad, [2., 4., 8., 1001., 999.])

    def test_recovery_backtracks_and_restarts_within_budget(self):
        from unittest.mock import Mock, patch

        from composite_krr.search.kite.refinement import Local
        search = Mock(refinement="r2", gradients=0)
        search.bounds.return_value = np.array([[-2., 2.]]*2)
        search.best.best_score_ = -1.
        search.trial.side_effect = lambda cache, blocks, x, *args: (1.+x[0]**2,)*2
        start = np.array([.5, 0., 1.])
        local = Local(search, None, [0], start, 0, 1, 4)
        local.value(start)
        with patch("composite_krr.search.kite.refinement.deferred_gradient", side_effect=lambda c,x,*a,**kw: np.array([2*x[0],0.,0.])), \
                patch.object(local, "slsqp", return_value="ok") as restart:
            local.recover("stalled")
        restart.assert_called_once()
        np.testing.assert_allclose(restart.call_args.args[0], [.3, 0., 1.])
        self.assertEqual(local.evals, 4)
        self.assertAlmostEqual(local.best_mae, 1.09)

    def test_refinement_arms_and_two_branch_budget(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            for name, data in [('x', x), ('z', x**2), ('y', np.exp(x[:, 0] + x[:, 2]**2/4))]:
                np.save(root/f'{name}.npy', data)
            reference = None
            for arm in (None, 'r1a', 'r1b', 'r2', 'r3'):
                out = root/str(arm)/'g4h20'/'seed_1'
                cfg = KRRConfig.from_mapping(dict(
                    descriptors=[dict(id=k, path=str(root/f'{k}.npy'), kernel=f)
                                 for k, f in [('x','rbf'), ('z','laplacian')]],
                    target=dict(path=str(root/'y.npy'), normalization='log_standard'),
                    split=dict(mode='random', n_train=36, n_folds=3),
                    search=dict(paired_optimizer='g4h20', g4_budget=dict(starts=3, initial_evaluations=15,
                        expansion_strategy='decoupled', refinement_strategy=arm,
                        cycles=4, cycle_evaluations=40, metric_strategy='m4a')),
                    execution=dict(backend='pytorch', n_jobs=1, torch=dict(device='cpu'),
                                   distance_cache=dict(n_jobs=1, storage='device_packed')),
                    reporting=dict(search_profile=True, screening_diagnostics=arm == 'r3'),
                    output=dict(directory=str(out)), verbosity=0))
                if arm == "r3":
                    with self.assertRaises(ValueError):
                        cfg.with_overrides({"search.g4_budget.cycle_evaluations": 41})
                run(cfg)
                events = list(map(json.loads, (out/'search_history.jsonl').read_text().splitlines()))
                trials = [r for r in events if r['event']=='trial']
                sobol = [r['mean_score'] for r in trials if r['method']=='sobol']
                if reference is None:
                    reference = sobol
                self.assertEqual(sobol, reference)
                self.assertLessEqual(len(trials), 96+45+160)
                self.assertEqual(any(r['event']=='g4_scaling' for r in events), arm=='r1b')
                if arm == 'r3':
                    early = [r for r in events if r['event']=='g4_beam_branch']
                    self.assertEqual([r['cycle'] for r in early], [1,1,2,2])
                    self.assertEqual(len({r['branch'] for r in early}), 2)
                    costs = [r for r in events if r['event']=='g4_screen_cost' and r['cycle'] <= 2]
                    self.assertEqual([(r['cycle'], r['branch']) for r in costs],
                                     [(r['cycle'], r['branch']) for r in early])
                    for e in early:
                        rows = [r for r in trials if r['branch']==e['branch'] and r['cycle']<e['cycle']]
                        self.assertAlmostEqual(-max(r['mean_score'] for r in rows), e['initial_mae'])
                    self.assertTrue(all(r['evaluations'] <= 20 for r in events
                                        if r['event']=='g4_local_end' and r['cycle'] in (1,2)))
                    winner = next(r['winner'] for r in events if r['event']=='g4_beam_end')
                    self.assertTrue(all(r['branch']==winner for r in trials if r['cycle']>2))
                self.assertTrue(np.isfinite(np.load(out/'y_predictions.npy')).all())

    def test_slsqp_cached_success_distinguishes_stationarity_without_extra_work(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from composite_krr.search.kite.refinement import Local
        point = np.array([0., 0., 1.])
        for slope in (0., .25):
            search = Mock(gradients=0)
            search.best.best_score_ = -1.
            search.bounds.return_value = np.array([[-2., 2.]]*2)
            search.trial.return_value = (1., 1.)
            local = Local(search, None, [0], point, 0, 1, 40)
            local.value(point)
            local.grad = np.array([slope, 0., 0.])
            def immediate(fun, x, *, jac, **kwargs):
                fun(x)
                jac(x)
                return SimpleNamespace(x=x, success=True, nit=1, message='ok', status=0)
            with patch('composite_krr.search.kite.refinement.minimize', immediate):
                self.assertEqual(local.slsqp(point), 'ok')
            event = search.event.call_args.kwargs
            self.assertEqual(search.trial.call_count, 1)
            self.assertEqual((event['evaluations'], event['gradients']), (0, 0))
            self.assertTrue(event['success_no_step'])
            self.assertEqual(event['end_projected_inf'], slope)
            self.assertEqual(event['success_high_residual'], bool(slope))

    def test_curvature_ranking_and_joint_safeguard(self):
        from types import SimpleNamespace

        from composite_krr.search.kite.screening import (
            _joint_start,
            _quadratic,
            _rerank,
        )
        base = SimpleNamespace(kernel_types=['rbf'])
        ranked = [(-1000., 0, 'matern32', .1), (-10., 0, 'matern52', .1)]
        def probe(terms):
            (_, _, _, old), (_, family, _, t) = terms
            self.assertAlmostEqual(old+t, 1.)
            slope, h = (-1000., 1e10) if family == 'matern32' else (-10., 1e3)
            loss = 1 + slope*t + .5*h*t*t
            return loss, loss
        order, records = _rerank(base, {}, [(0,'rbf',.1,1.)], ranked, None, 1., probe)
        self.assertEqual(order, ranked[::-1])
        self.assertAlmostEqual(records[ranked[0]]['mass'], 1e-7, places=14)
        self.assertAlmostEqual(records[ranked[1]]['mass'], .004)  # four probe widths
        self.assertEqual(_quadratic(1., -1., .01, .98)[1], .01)
        self.assertEqual(_quadratic(1., -1., .01, None)[1], 0.)
        x = np.array([7., .75, .25, 0., 0.])
        scores = iter([None, .9, .92, .99])
        start, scale, attempts = _joint_start(x, 4, [.2,.3], 1., lambda p: (next(scores), None))
        self.assertEqual(scale, .1)
        np.testing.assert_allclose(start, [7., .7425, .2475, .004, .006])
        self.assertEqual(len(attempts), 4)
        fallback, scale, _ = _joint_start(x, 4, [.01,.02], 1., lambda p: (1., None))
        np.testing.assert_array_equal(fallback, x)
        self.assertEqual(scale, 0.)

    def test_curvature_shortlist_reuses_temporary_geometry_and_respects_cap(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from composite_krr.search.kite.screening import _rerank
        base = SimpleNamespace(kernel_types=['rbf']*10)
        extras = {(0, 'l1'): object(), (1, 'l1'): object()}
        build = Mock()
        ranked = [(-20., 2, 'mahalanobis:matern32', .1), (-19., 2, 'mahalanobis:matern52', .1)]
        ranked += [(-10.+i, i, 'matern32', .2) for i in range(9)]
        def probe(terms):
            self.assertLessEqual(len(extras), 3)
            return .9, .9
        args = (base, extras, [(0, 'rbf', .1, 1.)], ranked, build, 1., probe)
        _, records = _rerank(*args)
        build.assert_called_once()
        self.assertEqual(len(records), 8)
        self.assertEqual(len(extras), 2)
        extras[3, 'l1'] = object()
        _, records = _rerank(*args)
        self.assertNotIn(ranked[0], records)
        build.assert_called_once()

    def test_group_rates_survive_weight_backtracking(self):
        from unittest.mock import Mock, patch

        from composite_krr.search.kite.refinement import Local
        for strategy in ('decoupled', 'alternating', 'group_adaptive', 'decoupled_powers', 'decoupled_groups'):
            search = Mock(gradients=0)
            search.bounds.return_value = np.array([[-2., 2.]]*3)
            search.best.best_score_ = -1.
            start = np.array([0., 0., 0., 1.4, 1., 0.])
            cache = Mock(kernel_types=['power:1.4', 'rbf'])
            points = []
            def score(cache, blocks, x, *args):
                points.append(x.copy())
                loss = 1. + (x[-1]-.0003)**2 - .01*x[:4].sum()
                return loss, loss
            search.trial.side_effect = score
            local = Local(search, cache, [0, 1], start, 0, 1, 200)
            local.strategy = strategy
            with patch('composite_krr.search.kite.refinement.deferred_gradient', side_effect=lambda *a, **kw:
                       np.array([-.01]*4 + [1., -1.])):
                local.adam(start, 40)
            events = [c.kwargs for c in search.event.call_args_list if c.args[0]=='g4_expansion_step']
            self.assertEqual(events[0]['group'], 'weights')
            self.assertEqual(events[0]['accepted_fraction'], .01)
            self.assertEqual(events[1]['rate_multiplier'], 1.)
            self.assertEqual(events[1]['accepted_fraction'], 1.)
            self.assertGreater(local.best_x[0], .1)
            self.assertLessEqual(len(points), 40)
            np.testing.assert_allclose(np.array(points)[:, -2:].sum(axis=1), 1.)
            if strategy == 'decoupled':
                self.assertEqual(len(events), 2)
            elif strategy in ('decoupled_powers', 'decoupled_groups'):
                middle = ['continuous'] if strategy == 'decoupled_powers' else ['alpha', 'gammas']
                self.assertEqual([e['group'] for e in events], ['weights', *middle, 'powers'])
                # The first post-calibration trial moves every group together.
                i = events[-1]['attempts'][-1]['evaluation']
                delta = points[i] - points[i-1]
                self.assertTrue(np.all(delta[:4] > 0))
                self.assertTrue(0 < delta[-1] < .001)
            elif strategy == 'group_adaptive':
                self.assertEqual([e['group'] for e in events[:4]], ['weights','alpha','gammas','powers'])
                self.assertEqual(events[4]['rate_multiplier'], .01)
            else:
                self.assertEqual(events[2]['rate_multiplier'], .01)
                self.assertTrue(any(e['group']=='continuous' for e in events[3:]))

    def test_power_backtracking_does_not_shrink_joint_bandwidth_step(self):
        from unittest.mock import Mock, patch

        from composite_krr.search.kite.refinement import Local
        for strategy in ('decoupled_powers', 'decoupled_groups'):
            search = Mock(gradients=0)
            search.bounds.return_value = np.array([[-2., 2.]]*3)
            search.best.best_score_ = -1.
            start = np.array([0., 0., 0., 1.4, 1., 0.])
            points = []
            def trial(cache, blocks, x, *args):
                points.append(x.copy())
                loss = 1. + (x[3]-1.401)**2 - .01*(x[:3].sum()+x[-1])
                return loss, loss
            search.trial.side_effect = trial
            local = Local(search, Mock(kernel_types=['power:1.4', 'rbf']), [0, 1], start, 0, 1, 200)
            local.strategy = strategy
            with patch('composite_krr.search.kite.refinement.deferred_gradient', return_value=np.array([-.01]*4 + [1., -1.])):
                local.adam(start, 40)
            power, = [c.kwargs for c in search.event.call_args_list
                      if c.args[0]=='g4_expansion_step' and c.kwargs['group']=='powers']
            self.assertEqual(power['accepted_fraction'], .01)
            # One extra evaluation restores the accepted point after the last probe.
            i = power['attempts'][-1]['evaluation']
            delta = points[i+1] - points[i]
            self.assertTrue(np.all(delta[:3] > .1))
            self.assertAlmostEqual(delta[3]/delta[1], .01)

    def test_calibration_persists_and_adaptive_rate_recovers(self):
        from unittest.mock import Mock, patch

        from composite_krr.search.kite.refinement import Local
        for strategy in ('calibrated', 'adaptive'):
            search = Mock(gradients=0)
            search.bounds.return_value = np.array([[-2., 2.]])
            search.best.best_score_ = -1.
            points = []
            def trial(cache, blocks, x, *args):
                points.append(x[-1])
                loss = 1. + (x[-1] - .00045)**2
                return loss, loss
            search.trial.side_effect = trial
            start = np.array([0., 1., 0.])
            local = Local(search, None, [], start, 1, 1, 100)
            local.strategy = strategy
            with patch('composite_krr.search.kite.refinement.deferred_gradient', return_value=np.array([0., 1., -1.])):
                local.adam(start, 20)
            events = [c.kwargs for c in search.event.call_args_list if c.args[0]=='g4_expansion_step']
            self.assertEqual(events[0]['accepted_fraction'], .01)
            self.assertAlmostEqual(points[6], .0005, places=5)
            self.assertLessEqual(local.evals, 20)
            if strategy == 'adaptive':
                self.assertEqual(events[1]['rate_multiplier'], .01)
                self.assertAlmostEqual(events[2]['rate_multiplier'], .015)
                self.assertLessEqual(local.best_mae, 1. + .00005**2)
            else:
                self.assertEqual(len(events), 1)

    def test_directional_uses_admitted_slopes_and_reserves_slsqp(self):
        from unittest.mock import Mock

        from composite_krr.search.kite.refinement import Local
        point = np.array([0., 0., 0., 0., 1., 0., 0.])
        search = Mock()
        search.bounds.return_value = np.array([[-2., 2.]]*4)
        search.best.best_score_ = -1.
        def score(cache, blocks, x, branch, cycle, method):
            self.assertEqual(method, 'directional')
            self.assertAlmostEqual(x[-3:].sum(), 1.)
            self.assertAlmostEqual(x[-1], 3*x[-2])
            t = 1-x[-3]
            loss = 1. - .06*t + t*t
            return loss, loss
        search.trial.side_effect = score
        screen = dict(smooth_loss=1., admitted_slopes=[-.024, -.072])
        for limit in (2, 200):
            local = Local(search, None, [0, 1, 2], point, 1, 1, limit)
            local.directional(point, screen)
            self.assertLessEqual(local.evals, min(limit-1, 10))
            self.assertAlmostEqual(local.best_x[-3], 1. if limit == 2 else .97)
        local = Local(search, None, [0, 1, 2], point, 1, 1, 200)
        local.directional(point, dict(admitted_slopes=[]))
        self.assertEqual(local.evals, 0)

    def test_expansion_variants_preserve_starts_and_limits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            for name, data in [('x', x), ('z', x**2), ('y', np.exp(x[:, 0] + x[:, 2]**2/4))]:
                np.save(root/f'{name}.npy', data)
            starts = None
            for variant in (None, 'small_lr', 'calibrated', 'adaptive', 'direct', 'directional',
                            'decoupled', 'alternating', 'group_adaptive', 'decoupled_powers',
                            'decoupled_groups', 'c1a', 'c1b'):
                admission = variant if variant in ('c1a','c1b') else None
                strategy = 'calibrated' if admission else variant
                out = root/str(variant)/'g4h20'/'seed_1'
                cfg = KRRConfig.from_mapping(dict(
                    descriptors=[dict(id=k, path=str(root/f'{k}.npy'), kernel=f)
                                 for k, f in [('x','rbf'), ('z','laplacian')]],
                    target=dict(path=str(root/'y.npy'), normalization='log_standard'),
                    split=dict(mode='random', n_train=36, n_folds=3),
                    search=dict(paired_optimizer='g4h20', g4_budget=dict(starts=2, initial_evaluations=12,
                        expansion_strategy=strategy, admission_strategy=admission,
                        cycles=2, cycle_evaluations=50, metric_strategy='m4a')),
                    execution=dict(backend='pytorch', n_jobs=1, torch=dict(device='cpu'),
                                   distance_cache=dict(n_jobs=1, storage='device_packed')),
                    reporting=dict(search_profile=True), output=dict(directory=str(out)), verbosity=0))
                if strategy:
                    with self.assertRaises(ValueError):
                        cfg.with_overrides({'search.g4_budget.safeguard_expansion': True})
                if admission == 'c1b':
                    with self.assertRaises(ValueError):
                        cfg.with_overrides({'search.g4_budget.expansion_strategy': 'directional'})
                run(cfg)
                events = list(map(json.loads, (out/'search_history.jsonl').read_text().splitlines()))
                trials = [r for r in events if r['event']=='trial']
                initial = [(r['params'], r['mean_score']) for r in trials if not r['cycle']]
                if starts is None:
                    starts = initial
                self.assertEqual(starts, initial)
                expanded = [r for r in trials if r['cycle']]
                self.assertEqual(expanded[0]['method'], {'direct':'slsqp','directional':'directional'}.get(strategy,'adam'))
                for cycle in (1, 2):
                    methods = [r['method'] for r in expanded if r['cycle']==cycle]
                    self.assertLessEqual(len(methods), 50)
                    self.assertLessEqual(methods.count('adam') + methods.count('directional'), 10)
                    if strategy in ('direct', 'directional'):
                        self.assertNotIn('adam', methods)
                end = next(e for e in events if e['event']=='g4_end')
                stops = [e for e in events if e['event']=='g4_slsqp_end']
                summary = json.loads((out/'search_summary.json').read_text())['settings']['slsqp']
                self.assertEqual(summary['calls'], len(stops))
                self.assertGreaterEqual(len(stops), 2)
                self.assertEqual(summary['success_no_step_high_residual'], sum(
                    e['success_no_step'] and e['success_high_residual'] for e in stops))
                self.assertEqual(sum(e['evaluations'] for e in stops),
                                 sum(t['method']=='slsqp' for t in trials))
                screens = [e for e in events if e['event']=='g4_admission']
                probes = sum(len(e['probes'])+len(e['joint']) for e in screens)
                self.assertEqual(end['admission_probes'], probes)
                self.assertEqual(end['objective_evaluations'], len(trials)+end['screens']+probes)
                if admission:
                    self.assertGreater(probes, 0)
                    profile = json.loads((out/'search_summary.json').read_text())['settings']['search_timing']['profile']
                    self.assertEqual(profile['calls']['cholesky'], 3*end['objective_evaluations'])
                    self.assertTrue(all(e['cycle']<=2 and len(e['probes'])<=8 for e in screens))
                    first = screens[0]
                    if admission == 'c1a':
                        self.assertFalse(first['joint'])
                        self.assertEqual(first['initial_weights'][-1], 0.)
                    else:
                        self.assertEqual(len(first['joint']), 4)
                        best = min([first['incumbent_mae']] + [j['mae'] for j in first['joint']])
                        self.assertAlmostEqual(-expanded[0]['mean_score'], best, places=7)
                    np.testing.assert_allclose(expanded[0]['params']['kernel_weights'],
                                               first['initial_weights'], atol=1e-14)
                if strategy in ('calibrated', 'adaptive'):
                    self.assertTrue(any(e['event']=='g4_expansion_step' for e in events))
                if strategy == 'small_lr':
                    self.assertLess(np.max(np.abs(np.subtract(expanded[0]['params']['kernel_weights'],
                                                              expanded[1]['params']['kernel_weights']))), .001)

    def test_expansion_backtracks_within_adam_allowance(self):
        from unittest.mock import Mock, patch

        from composite_krr.search.kite.refinement import Local
        start = np.array([0., 1., 0.])
        for target, cap, expected in [(.025, 8, 1.), (.00025, 8, .01), (0., 4, None)]:
            search = Mock(gradients=0)
            search.bounds.return_value = np.array([[-2., 2.]])
            search.best.best_score_ = -1.
            def score(cache, blocks, x, *args):
                self.assertAlmostEqual(x[1:].sum(), 1.)
                self.assertGreaterEqual(min(x[1:]), 0.)
                loss = 1. + (x[2]-target)**2
                return loss, loss
            search.trial.side_effect = score
            local = Local(search, None, [], start, 1, 1, 5*cap)
            with patch('composite_krr.search.kite.refinement.deferred_gradient', return_value=np.array([0., 1., -1.])):
                local.adam(start, cap, safeguard=True)
            event, = [c.kwargs for c in search.event.call_args_list if c.args[0]=='g4_expansion_step']
            self.assertEqual(event['accepted_fraction'], expected)
            self.assertAlmostEqual(local.best_x[2], target)
            self.assertLessEqual(local.evals, cap)
            self.assertEqual(search.trial.call_count, local.evals)

    def test_low_gain_stopping(self):
        from composite_krr.config.schema import G4Budget
        from composite_krr.search.kite.convergence import low_gain
        self.assertTrue(G4Budget().low_gain_stopping)
        self.assertFalse(low_gain([0.]))
        self.assertTrue(low_gain([.01, .00249]))
        self.assertTrue(low_gain([.02, .0049, .0049]))
        self.assertFalse(low_gain([.01, .0025]))
        self.assertFalse(low_gain([.005, .004]))
        self.assertFalse(low_gain([.004, .005]))

    def test_stationarity(self):
        from composite_krr.search.kite.convergence import converged, residual
        bounds = np.array([[-2., 2.]])
        x = np.array([-2., 1., 0.])
        self.assertEqual(residual(x, np.array([2., 1., 2.]), bounds), 0.)
        self.assertGreater(residual(x, np.array([2., 2., 1.]), bounds), .1)
        self.assertTrue(converged(0., 0., [0., .0001]))
        for args in [(0., None, [0., 0.]), (0., -.1, [0., 0.]), (.01, 0., [0., 0.]),
                     (0., 0., [0.]), (0., 0., [.002, 0.])]:
            self.assertFalse(converged(*args))

    def test_deferred(self):
        from composite_krr.backends.torch_cache import distance_cache_to_pytorch
        from composite_krr.search.kite.objective import evaluate
        from composite_krr.search.kite.refinement import deferred_gradient
        from tests.data.test_target_readout import TargetReadoutTests
        data = TargetReadoutTests()
        data.setUp()
        cache = distance_cache_to_pytorch(data.cache(data.estimator()), device='cpu', dtype='float64')
        p = np.r_[np.log([.03, .2, .3]), .4, .6]
        vectors = []
        expected = evaluate(cache, p)
        actual = evaluate(cache, p, adjoints=vectors, defer_gradient=True)
        np.testing.assert_allclose(actual[0], expected[0])
        np.testing.assert_allclose(deferred_gradient(cache, p, vectors), expected[2], atol=1e-11)

    def test_normalized_gradient_and_projection(self):
        from composite_krr.search.kite.convergence import (
            diagonal_simplex,
            normalized_objective,
            simplex,
        )
        np.testing.assert_array_equal(simplex(np.array([1e20, 1e20, -1e20])), [.5, .5, 0.])
        z = np.array([.1, .2, .3, .6])
        def fun(z):
            return normalized_objective(z, 1, lambda x: x @ x, lambda x: 2*x)
        for step in np.eye(4)*1e-6:
            diff = (fun(z+step)[0]-fun(z-step)[0])/2
            self.assertAlmostEqual(diff, fun(z)[1] @ step, places=10)
        w = np.array([.1, .3, .9])
        steps = np.array([.5, 1., .1])
        p = diagonal_simplex(w, steps)
        self.assertAlmostEqual(p.sum(), 1.)
        self.assertGreaterEqual(p.min(), 0.)
        np.testing.assert_allclose(((w-p)/steps)[p>0], ((w-p)/steps)[-1])
        np.testing.assert_allclose(diagonal_simplex(np.array([2., -1.]), np.ones(2)), [1., 0.])

    def test_repeat_uses_one_restart_and_stops_without_false_convergence(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from composite_krr.search.kite import optimization as g4
        bounds = np.array([[-2., 2.]]*3)
        x = np.array([-2., 2., 0., 1., 0.])
        def screen(*args, diagnostics, **kwargs):
            diagnostics.update(point=x, gradient=np.ones(5), blocks=[0, 1],
                               min_slope=-1., capacity=False, added=1)
            return SimpleNamespace(kernel_types=['rbf', 'laplacian']), [0, 1], x
        budget = SimpleNamespace(starts=2, initial_evaluations=3, cycles=4,
                                 cycle_evaluations=5, alternative_restart=True, final_diagnostic_screen=False,
                                 low_gain_stopping=False)
        for arm in ('g4s', 'g4l', 'g4h', 'g4a'):
            search = Mock(screens=0, gradients=0, lead=1)
            search.bounds.return_value = bounds
            search.trial.return_value = (1., 1.)
            search.best.best_score_ = -1.
            with (patch('composite_krr.search.kite.optimization.Search', return_value=search), patch('composite_krr.search.kite.optimization.Local') as local,
                  patch('composite_krr.search.kite.optimization.expand', side_effect=screen) as expand, patch('composite_krr.search.kite.optimization.attach_random_search_history')):
                g4.optimize(SimpleNamespace(n_components=2), [1.,2.], [[1.,2.]]*2,
                            None, 12, '', None, SimpleNamespace(limits=budget, arm=arm))
            self.assertEqual(expand.call_count, 1)
            self.assertEqual(local.call_count, 4)  # Two initial starts, expansion, alternative.
            point = local.return_value.run.call_args.args[0]
            np.testing.assert_array_equal(point, g4.alternate_start(x, bounds, 12))
            self.assertTrue(np.all(np.abs(point[:3])<=2))
            self.assertGreater(point[-1], 0)
            self.assertAlmostEqual(point[3:].sum(), 1.)
            self.assertEqual(sum(c.args[0]=='g4_restart' for c in search.event.call_args_list), 1)
            search.stage.finish.assert_called_once_with(stop_reason='duplicate_stall')

        budget.alternative_restart = False
        for arm, expected, stop, diagnostic in [('g4rescue', [False, True], 'duplicate_stall', False),
                                                ('g4h20', [False], 'duplicate_stall', False),
                                                ('g4s', [False, False], 'low_gain', False),
                                                ('g4s', [False, False], 'low_gain', True)]:
            budget.low_gain_stopping = stop == 'low_gain'
            budget.final_diagnostic_screen = diagnostic
            search = Mock(screens=0, gradients=0, lead=1)
            search.bounds.return_value = bounds
            search.trial.return_value = (1., 1.)
            search.best.best_score_ = -1.
            with (patch('composite_krr.search.kite.optimization.Search', return_value=search), patch('composite_krr.search.kite.optimization.Local') as local,
                  patch('composite_krr.search.kite.optimization.expand', side_effect=screen) as expand, patch('composite_krr.search.kite.optimization.attach_random_search_history')):
                g4.optimize(SimpleNamespace(n_components=2), [1.,2.], [[1.,2.]]*2,
                            None, 12, '', None, SimpleNamespace(limits=budget, arm=arm))
            self.assertEqual(expand.call_count, 2 + int(diagnostic) if arm == 'g4s' else 1)
            calls = local.return_value.run.call_args_list
            self.assertEqual([c.kwargs['rescue'] for c in calls[2:]], expected)
            self.assertEqual(sum(c.args[0]=='g4_rescue' for c in search.event.call_args_list), sum(expected))
            search.stage.finish.assert_called_once_with(stop_reason=stop)

    def test_hybrid_handoff_uses_best_point_and_shared_cap(self):
        from unittest.mock import Mock

        from composite_krr.search.kite.refinement import Local
        for arm, rescue, limit, steps in [('g4h20', False, 160, 32), ('g4h20', False, 200, 40),
                                           ('g4rescue', True, 200, 100), ('g4rescue', False, 200, 0)]:
            search = Mock()
            search.clock.arm = arm
            search.best.best_score_ = -1.
            start = np.array([0., 1.])
            local = Local(search, None, [], start, 1, 1, limit)
            local.best_x = np.array([.2, 1.])
            local.adam = Mock(return_value='step_limit')
            local.slsqp = Mock(return_value='ok')
            local.run(start, rescue=rescue)
            if steps:
                local.adam.assert_called_once_with(start, steps, safeguard=False)
            else:
                local.adam.assert_not_called()
            local.slsqp.assert_called_once_with(local.best_x if steps else start)

    def test_log_levels_preserve_search_and_scores(self):
        import re
        from contextlib import redirect_stderr
        from io import StringIO

        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            for name, data in [('x', x), ('z', x**2), ('y', np.exp(x[:, 0] + x[:, 2]**2/4))]:
                np.save(root/f'{name}.npy', data)
            trials = []
            for level in (1, 2):
                out = root/str(level)/'g4h20'/'seed_1'
                cfg = KRRConfig.from_mapping(dict(
                    seed=1, verbosity=level,
                    descriptors=[dict(id=k, path=str(root/f'{k}.npy'), kernel=f)
                                 for k, f in [('x','rbf'), ('z','laplacian')]],
                    target=dict(path=str(root/'y.npy'), normalization='log_standard'),
                    split=dict(mode='random', n_train=36, n_folds=3),
                    search=dict(paired_optimizer='g4h20', g4_budget=dict(starts=2, initial_evaluations=12,
                        cycles=2, cycle_evaluations=16, metric_strategy='m4a')),
                    execution=dict(backend='pytorch', n_jobs=1, torch=dict(device='cpu'),
                                   distance_cache=dict(n_jobs=1, storage='device_packed')),
                    output=dict(directory=str(out))))
                with redirect_stderr(StringIO()):
                    run(cfg)
                log = (out/'run.log').read_text()
                events = list(map(json.loads, (out/'search_history.jsonl').read_text().splitlines()))
                trials.append([(e['params'], e['mean_score']) for e in events if e['event']=='trial'])
                reason = next(e['reason'] for e in events if e['event']=='g4_end')
                self.assertIn('stop '+reason, log)
                self.assertIn('best CV MAE', log)
                self.assertIn('cycle 1/2', log)
                for message in ('Preprocessing fold=', 'Distance cache memory budget:', 'RUNTIME BREAKDOWN'):
                    self.assertEqual(message in log, level == 2)
                metrics = json.loads((out/'run_metrics.json').read_text())
                for name in ('mae', 'rmse'):
                    match = re.search(rf'Held-out test {name.upper()}\s*:\s*(\S+)', log)
                    self.assertIsNotNone(match, name)
                    np.testing.assert_allclose(float(match[1]), metrics[name], rtol=1e-5)
            self.assertEqual(*trials)

    def test_search(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            np.save(root/'x.npy', x)
            np.save(root/'z.npy', x**2)
            np.save(root/'y.npy', np.exp(x[:, 0] + x[:, 2]**2/4))
            screens = []
            for arm in ('g4s', 'g4a', 'g4l', 'g4h', 'g4rescue', 'g4h20'):
                out = root/arm/'seed_1'
                cfg = KRRConfig.from_mapping(dict(
                    descriptors=[dict(id="x", path=str(root/'x.npy'), kernel="rbf"),
                                 dict(id="z", path=str(root/'z.npy'), kernel="laplacian")],
                    target=dict(path=str(root/'y.npy'), normalization='log_standard'),
                    split=dict(mode="random", n_train=36, n_folds=3),
                    search=dict(paired_optimizer=arm, g4_budget=dict(starts=2, initial_evaluations=12,
                                                                    safeguard_expansion=arm == 'g4h20',
                                                                    alternative_restart=arm not in ('g4rescue','g4h20'),
                                                                    cycles=2, cycle_evaluations=16)),
                    execution=dict(backend="pytorch", n_jobs=1, torch=dict(device="cpu"),
                                   distance_cache=dict(n_jobs=1, storage="device_packed")),
                    reporting=dict(search_profile=arm=='g4h20',
                                   kernel_alignment=dict(enabled=True, include_target=True)),
                    output=dict(directory=str(out)), verbosity=0))
                run(cfg)
                events = list(map(json.loads, (out/'search_history.jsonl').read_text().splitlines()))
                trials = [r for r in events if r['event']=='trial']
                if arm == 'g4s':
                    self.assertEqual([e['cycle'] for e in events if e['event']=='g4_check'], [1, 2])
                    diagnostic = root/'diagnostic'/arm/'seed_1'
                    run(cfg.with_overrides({'search.g4_budget.final_diagnostic_screen': True,
                                            'reporting.screening_diagnostics': True,
                                            'output.directory': str(diagnostic)}))
                    checked = list(map(json.loads, (diagnostic/'search_history.jsonl').read_text().splitlines()))
                    self.assertEqual([e['cycle'] for e in checked if e['event']=='g4_check'], [1, 2, 3])
                    stop = next(e['stopping'] for e in checked if e['event']=='g4_end')
                    self.assertTrue(stop['checked'])
                    self.assertEqual(stop['last_check']['trigger'], 'cycle_limit')
                    final = stop['last_check']
                    self.assertEqual(final['screen_evaluations'], int(not final['reused_screen']))
                    self.assertEqual(final['screen_seconds'] > 0, not final['reused_screen'])
                    self.assertEqual([(e['params'], e['mean_score']) for e in trials],
                                     [(e['params'], e['mean_score']) for e in checked if e['event']=='trial'])
                    np.testing.assert_array_equal(np.load(out/'y_predictions.npy'),
                                                  np.load(diagnostic/'y_predictions.npy'))
                methods = {r['method'] for r in trials[96:]}
                self.assertEqual(methods, dict(g4s={'slsqp'}, g4l={'lbfgsb'},
                                               g4h={'adam', 'slsqp'}, g4a={'adam'},
                                               g4h20={'adam', 'slsqp'},
                                               g4rescue=({'adam','slsqp'} if any(e['event']=='g4_rescue'
                                                         for e in events) else {'slsqp'}))[arm])
                if arm == 'g4h20':
                    self.assertTrue(any(e['event']=='g4_expansion_step' for e in events))
                    for e in events:
                        if e['event']=='g4_switch':
                            self.assertEqual(e['adam_steps'], 3 if e['cycle'] else 2)
                screens.append([r['params'] for r in trials[:96]])
                self.assertEqual(screens[0], screens[-1])
                end = next(r for r in events if r['event']=='g4_end')
                self.assertEqual(end['objective_evaluations'], len(trials)+end['screens'])
                self.assertLessEqual(end['objective_evaluations'], 155)
                self.assertEqual(end['gradient_evaluations'], end['screens']+sum(t['event']=='g4_gradient' for t in events))
                for trial in trials:
                    weights = trial['params']['kernel_weights']
                    self.assertAlmostEqual(sum(weights), 1.)
                    self.assertGreaterEqual(min(weights), 0.)
                s = json.loads((out/'search_summary.json').read_text())
                profile = s['settings']['search_timing'].get('profile')
                if arm == 'g4h20':
                    self.assertEqual(profile['calls']['cholesky'], 3*end['objective_evaluations'])
                    self.assertEqual(profile['calls']['gradient'], 3*end['gradient_evaluations'])
                    self.assertEqual(profile['calls']['screen_inclusive'], end['screens'])
                    self.assertTrue(all(t>=0 for t in profile['seconds'].values()))
                else:
                    self.assertIsNone(profile)
                self.assertAlmostEqual(s['selected']['score'], max(t['mean_score'] for t in trials))
                self.assertAlmostEqual(-s['best_score'], json.loads((out/'run_metrics.json').read_text())['cv_mae'])
