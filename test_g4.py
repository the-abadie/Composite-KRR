import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from run_config import KRRConfig, run


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class G4Tests(unittest.TestCase):
    def test_group_rates_survive_weight_backtracking(self):
        from unittest.mock import Mock, patch
        from g4 import Local
        for strategy in ('decoupled', 'alternating', 'group_adaptive'):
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
            with patch('g4.deferred_gradient', side_effect=lambda *a, **kw:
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
            elif strategy == 'group_adaptive':
                self.assertEqual([e['group'] for e in events[:4]], ['weights','alpha','gammas','powers'])
                self.assertEqual(events[4]['rate_multiplier'], .01)
            else:
                self.assertEqual(events[2]['rate_multiplier'], .01)
                self.assertTrue(any(e['group']=='continuous' for e in events[3:]))

    def test_calibration_persists_and_adaptive_rate_recovers(self):
        from unittest.mock import Mock, patch
        from g4 import Local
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
            with patch('g4.deferred_gradient', return_value=np.array([0., 1., -1.])):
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
        from g4 import Local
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
            for strategy in (None, 'small_lr', 'calibrated', 'adaptive', 'direct', 'directional',
                             'decoupled', 'alternating', 'group_adaptive'):
                out = root/str(strategy)/'g4h20'/'seed_1'
                cfg = KRRConfig.from_mapping(dict(
                    descriptors=[dict(id=k, path=str(root/f'{k}.npy'), kernel=f)
                                 for k, f in [('x','rbf'), ('z','laplacian')]],
                    target=dict(path=str(root/'y.npy'), normalization='log_standard'),
                    split=dict(mode='random', n_train=36, n_folds=3),
                    search=dict(paired_optimizer='g4h20', g4_budget=dict(starts=2, initial_evaluations=12,
                        expansion_strategy=strategy, cycles=2, cycle_evaluations=50, metric_strategy='m4a')),
                    execution=dict(backend='pytorch', n_jobs=1, torch=dict(device='cpu'),
                                   distance_cache=dict(n_jobs=1, storage='device_packed')),
                    reporting=dict(search_profile=True), output=dict(directory=str(out)), verbosity=0))
                if strategy:
                    with self.assertRaises(ValueError):
                        cfg.with_overrides({'search.g4_budget.safeguard_expansion': True})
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
                self.assertEqual(end['objective_evaluations'], len(trials)+end['screens'])
                if strategy in ('calibrated', 'adaptive'):
                    self.assertTrue(any(e['event']=='g4_expansion_step' for e in events))
                if strategy == 'small_lr':
                    self.assertLess(np.max(np.abs(np.subtract(expanded[0]['params']['kernel_weights'],
                                                              expanded[1]['params']['kernel_weights']))), .001)

    def test_expansion_backtracks_within_adam_allowance(self):
        from unittest.mock import Mock, patch
        from g4 import Local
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
            with patch('g4.deferred_gradient', return_value=np.array([0., 1., -1.])):
                local.adam(start, cap, safeguard=True)
            event, = [c.kwargs for c in search.event.call_args_list if c.args[0]=='g4_expansion_step']
            self.assertEqual(event['accepted_fraction'], expected)
            self.assertAlmostEqual(local.best_x[2], target)
            self.assertLessEqual(local.evals, cap)
            self.assertEqual(search.trial.call_count, local.evals)

    def test_stationarity(self):
        from g4 import converged, residual
        bounds = np.array([[-2., 2.]])
        x = np.array([-2., 1., 0.])
        self.assertEqual(residual(x, np.array([2., 1., 2.]), bounds), 0.)
        self.assertGreater(residual(x, np.array([2., 2., 1.]), bounds), .1)
        self.assertTrue(converged(0., 0., [0., .0001]))
        for args in [(0., None, [0., 0.]), (0., -.1, [0., 0.]), (.01, 0., [0., 0.]),
                     (0., 0., [0.]), (0., 0., [.002, 0.])]:
            self.assertFalse(converged(*args))

    def test_deferred(self):
        from g1 import evaluate
        from g4 import deferred_gradient
        from test_target_readout import TargetReadoutTests
        from pytorch_backend import distance_cache_to_pytorch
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
        from g4 import diagonal_simplex, normalized_objective, simplex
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
        from unittest.mock import patch, Mock
        import g4
        bounds = np.array([[-2., 2.]]*3)
        x = np.array([-2., 2., 0., 1., 0.])
        def screen(*args, diagnostics, **kwargs):
            diagnostics.update(point=x, gradient=np.ones(5), blocks=[0, 1],
                               min_slope=-1., capacity=False, added=1)
            return SimpleNamespace(kernel_types=['rbf', 'laplacian']), [0, 1], x
        budget = SimpleNamespace(starts=2, initial_evaluations=3, cycles=4,
                                 cycle_evaluations=5, alternative_restart=True)
        for arm in ('g4s', 'g4l', 'g4h', 'g4a'):
            search = Mock(screens=0, gradients=0, lead=1)
            search.bounds.return_value = bounds
            search.trial.return_value = (1., 1.)
            search.best.best_score_ = -1.
            with (patch('g4.Search', return_value=search), patch('g4.Local') as local,
                  patch('g4.expand', side_effect=screen) as expand, patch('g4.attach_random_search_history')):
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
        for arm, expected in [('g4rescue', [False, True]), ('g4h20', [False])]:
            search = Mock(screens=0, gradients=0, lead=1)
            search.bounds.return_value = bounds
            search.trial.return_value = (1., 1.)
            search.best.best_score_ = -1.
            with (patch('g4.Search', return_value=search), patch('g4.Local') as local,
                  patch('g4.expand', side_effect=screen) as expand, patch('g4.attach_random_search_history')):
                g4.optimize(SimpleNamespace(n_components=2), [1.,2.], [[1.,2.]]*2,
                            None, 12, '', None, SimpleNamespace(limits=budget, arm=arm))
            self.assertEqual(expand.call_count, 1)
            calls = local.return_value.run.call_args_list
            self.assertEqual([c.kwargs['rescue'] for c in calls[2:]], expected)
            self.assertEqual(sum(c.args[0]=='g4_rescue' for c in search.event.call_args_list), sum(expected))
            search.stage.finish.assert_called_once_with(stop_reason='duplicate_stall')

    def test_hybrid_handoff_uses_best_point_and_shared_cap(self):
        from unittest.mock import Mock
        from g4 import Local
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
