"""Checks for the new experiment, independent of archived performance numbers."""
import unittest

import numpy as np

from wake.driven import DrivenChannel, Inlet, observe
from wake.generalize import (UNIFORM, baseline, benchmark, forecast_rows, qualifies,
                            replay, round_order, timing_summary)
from wake.guided import COLUMNS, FrontChannel, WakeFront, integrate, patch
from wake.inlets import DEVELOPMENT, FAMILIES, HELD, LEVELS, LONG, TIMED, length
from wake.live import Restart
from wake.online import NextWake
from wake.regimes import LIMITS
from wake.sweep import fingerprint
from wake.transport import TransportWake


class GeneralizationTests(unittest.TestCase):
    def test_split_and_clocks(self):
        self.assertEqual(len(HELD), 24)
        self.assertTrue(set(TIMED) <= set(HELD))
        self.assertEqual(len({v.seed for v in (*HELD.values(), *LONG.values())}), 26)
        self.assertFalse({v.seed for v in DEVELOPMENT.values()} & {v.seed for v in HELD.values()})
        for family in FAMILIES:
            for level in LEVELS:
                a, b = [v for v in HELD.values() if v.reynolds == level and v.profile == family]
                x = a.trace(116., 20, 10)
                y = a.trace(116., 60, 10)
                np.testing.assert_allclose(x, y[1::3], rtol=0, atol=1e-12)
                self.assertFalse(np.array_equal(x, b.trace(116., 20, 10)))
        for name, spec in LONG.items():
            self.assertEqual(length(name), 400)
            values = spec.trace(116., 20, length(name))
            self.assertEqual(values.shape, (16000, 2))
            self.assertTrue(np.all(np.abs(values-[1., 0.]) <= [.15, .40]))

    def test_prefix_and_edges(self):
        model = TransportWake()
        with self.assertRaises(RuntimeError):
            model.predict()
        x = np.zeros((29, 70, 2))
        model.update(x)
        x[0, 0] = 1
        self.assertFalse(model.predict().any())
        model.update(x)
        np.testing.assert_array_equal(model.predict(), 2*x)
        h = model.features.reshape(-1, 29, 70, 2)
        self.assertFalse(h[6, :, 0].any())
        self.assertFalse(h[6, :, -1].any())
        np.testing.assert_array_equal(h[6, 0, 1], [1, 1])
        with self.assertRaises(ValueError):
            model.update(np.full_like(x, np.nan))
        with self.assertRaises(ValueError):
            TransportWake(ridge=0.)

    def test_advection_and_replay(self):
        rng = np.random.default_rng(832)
        a = rng.normal(size=(29, 170, 2)).astype(np.float32)
        data = np.stack([a[:, i:i+70] for i in range(100, -1, -1)])
        x, wake = data[0], data[1:]
        pred = replay(x, wake, TransportWake())
        prev = replay(x, wake, NextWake())
        self.assertLess(np.linalg.norm(pred[80:]-wake[80:]),
                        .5*np.linalg.norm(prev[80:]-wake[80:]))
        rows = list(forecast_rows("synthetic", x, wake, pred, wake))
        self.assertEqual([r["frame"] for r in rows], list(range(81, 101)))
        self.assertAlmostEqual(rows[-1]["transport"], rows[-1]["transport_fine"])
        pred[10, 2, 0, 1] += 1.
        with self.assertRaises(AssertionError):
            list(forecast_rows("synthetic", x, wake, pred, wake))

    def test_front_moves_toward_predicted_curvature(self):
        g = WakeFront(80)
        x = np.zeros((29, 70, 2))
        x[6, 5+g.center//2] = 1.
        z = g.choose(0, x)
        self.assertGreater(z[0].sum(), z[-1].sum())
        self.assertIsNone(g.choose(1, x[::-1]))
        self.assertIsNone(g.choose(5, x))
        z = g.choose(10, x[::-1])
        self.assertLess(z[0].sum(), z[-1].sum())
        self.assertEqual(g.checks, 3)
        mask = patch(z)
        self.assertEqual(mask.sum(), 40*43+10*z.sum())
        self.assertTrue(mask[20:60, 27:70].all())
        z[1, 1] = False
        with self.assertRaises(ValueError):
            patch(z)
        with self.assertRaises(ValueError):
            patch(np.zeros((4, COLUMNS), bool))

    def test_native_front_checks(self):
        case = Inlet(100, "steady")
        with FrontChannel(20, case, mode=0) as channel:
            with self.assertRaises(ValueError):
                channel.refine_front(np.ones((4, COLUMNS), bool))
        with FrontChannel(20, case, frames=2, mode=1) as channel:
            channel.refine_front(np.ones((4, COLUMNS), bool), channel.field())
            channel.advance()
            f = np.zeros((4, COLUMNS), bool)
            f[:, 0] = True
            channel.refine_front(f)
            self.assertTrue(np.isfinite(channel.advance()).all())

    def test_no_inlet_lookahead(self):
        case = Inlet(80, "steady")
        class Change:
            reynolds = 80

            def trace(self, start, d, frames):
                values = case.trace(start, d, frames)
                values[9*2*d:, 0] = 1.12
                return values
        with DrivenChannel(20, case, frames=3) as c:
            c.advance(3)
            initial = c.field()
        a, b = (integrate(Restart(spec, initial, [], 0., 0.), 14) for spec in (case, Change()))
        np.testing.assert_array_equal(a.predictions[:10], b.predictions[:10])
        np.testing.assert_array_equal(a.trace.masks[:10], b.trace.masks[:10])
        self.assertNotEqual(fingerprint(a.trace), fingerprint(b.trace))
        np.testing.assert_array_equal(a.predictions, replay(observe(initial), a.trace.wake, TransportWake()))
        self.assertEqual(a.updates, 13)
        self.assertAlmostEqual(a.trace.control, a.fit_s+a.decision_s+a.remap_s)
        self.assertTrue(0 < a.fit_s < a.trace.control < a.trace.seconds)
        for fixed in (False, True):
            x = integrate(Restart(case, initial, [], 0., 0.), 14, forecast=False, fixed=fixed)
            self.assertEqual(x.fit_s, 0.)
            self.assertEqual(x.checks, 1 if fixed else 3)
            self.assertFalse(x.predictions.size)

    def test_strict_gate_and_balanced_rounds(self):
        scores = {k: dict(passed=False, **LIMITS) for k in UNIFORM}
        self.assertIsNone(baseline(scores))
        scores["uniform30"]["passed"] = scores["uniform40"]["passed"] = True
        self.assertEqual(baseline(scores), "uniform30")
        row = dict(passed=True, **LIMITS)
        self.assertTrue(qualifies(row, scores["uniform30"]))
        scores["uniform30"]["lift_rmse"] *= .8
        self.assertFalse(qualifies(row, scores["uniform30"]))
        names = ["uniform30", "world", "transport"]
        order = list(round_order(TIMED[0], names, 3))
        for col in zip(*order):
            self.assertEqual(set(col), set(names))
        times = [dict(method=m, total_s=t, spin_s=2., fit_s=.1, control_s=.2)
                 for m, t in zip(names, (3., 4., 2.))]
        self.assertNotIn("ratio", timing_summary(times, "uniform30", False, False))
        result = timing_summary(times, "uniform30", True, False)
        self.assertAlmostEqual(result["ratio"], 1.5)
        self.assertAlmostEqual(result["from_rest"], 1.25)
        self.assertNotIn("strict_ratio", result)

    def test_invalid_parallel_timing(self):
        with self.assertRaises(ValueError):
            benchmark(None, TIMED, workers=2, repeats=3)
        with self.assertRaises(ValueError):
            benchmark(None, ["random80a", "random80a"])


if __name__ == "__main__":
    unittest.main()
