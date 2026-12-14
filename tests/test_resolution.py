"""Physical alignment and timing checks for the optional higher-resolution mode."""
import unittest
import numpy as np

from wake.check_resolution import FRESH, RETRO, balanced
from wake.driven import DrivenChannel, observe
from wake.generalize import replay
from wake.guided import integrate
from wake.live import Restart
from wake.resolution import parent_resolution, resolve, scaled_patch
from wake.sweep import fingerprint
from wake.transport import TransportWake


class ResolutionTests(unittest.TestCase):
    def test_prior_and_split(self):
        self.assertEqual(parent_resolution(99, 200), 20)
        self.assertEqual(parent_resolution(100, 200), 30)
        self.assertEqual(parent_resolution(70, 201), 30)
        with self.assertRaises(ValueError):
            parent_resolution(190, 200)
        self.assertEqual(len(FRESH), 9)
        self.assertEqual(len({c.seed for c in FRESH.values()}), 9)
        self.assertFalse({c.seed for c in RETRO.values()} & {c.seed for c in FRESH.values()})

    def test_lane_alignment(self):
        widths = np.array([15, 16, 19, 20])
        z = np.arange(60) < widths[:, None]
        m = scaled_patch(z)
        self.assertEqual(m.shape, (123, 660))
        self.assertTrue(m[30:90, 40:105].all())
        n = m[30:90, 105:].sum(1)[::15]
        self.assertLessEqual(np.max(np.abs(n/30-widths/20)), .5/30+1e-10)
        z[0, 4] = False
        with self.assertRaises(ValueError):
            scaled_patch(z)

    def test_gate_runs_the_corresponding_solver(self):
        for re in (70, 130):
            spec = FRESH[f"check_rapid{re}"]
            with DrivenChannel(20, spec, frames=4) as ch:
                ch.advance(4)
                start = Restart(spec, ch.field(), [], 0., 0.)
            run = resolve(start, 13)
            low = integrate(start, 13)
            self.assertEqual(fingerprint(run.trace) == fingerprint(low.trace), re == 70)
            expected = replay(observe(start.initial), run.trace.wake, TransportWake())
            np.testing.assert_array_equal(run.predictions, expected)
            self.assertEqual(run.updates, 12)
            self.assertEqual(run.checks, 3)
            self.assertTrue(0 < run.fit_s < run.trace.control < run.trace.seconds)

    def test_clock_order(self):
        order = list(balanced("check_rapid130", "uniform40", 30, 3))
        for pos in zip(*order):
            self.assertEqual(set(pos), {"transport", "uniform40", "resolved"})
        for row in balanced("check_rapid70", "uniform30", 20, 3):
            self.assertEqual(set(row), {"uniform30", "resolved"})


if __name__ == "__main__":
    unittest.main()
