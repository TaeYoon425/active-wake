from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
import numpy as np

from wake.data import load, prepare, Split
from wake.phase import PhaseModel, WakePredictor
from wake.policy import Reader


class PhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = load("synthetic", ".")
        d, cls.stats = prepare(cls.series, 6, 5, .1, 11)
        cls.model = PhaseModel.fit(d["train"], .1)
        cls.test = d["test"]

    def test_recovers_known_frequency_without_test_clock(self):
        t = np.arange(128)
        omega = 2*np.pi / 49.3
        train = Split(t, np.sin(omega*(t[:, None]-np.arange(6,0,-1))),
                      np.cos(omega*t)[:, None], np.cos(omega*(t+5)))
        m = PhaseModel.fit(train, .01)
        self.assertAlmostEqual(m.omega, omega, places=6)
        perm = np.random.default_rng(2).permutation(len(t))
        p = m.sense(train.history[perm], Reader(train.probes[perm]), 1)
        self.assertLess(np.sqrt(np.mean((p.at_stop()-train.target[perm])**2)), .01)

    def test_causal_and_non_repeating(self):
        m, t = self.model, self.test
        reader = Reader(t.probes)
        a = m.sense(t.history, reader, 8)
        self.assertTrue(np.all(reader.used.sum(1)==8))
        poisoned = np.where(reader.used, t.probes, np.nan)
        b = m.sense(t.history, Reader(poisoned), 8)
        np.testing.assert_array_equal(a.actions, b.actions)
        np.testing.assert_allclose(a.pred, b.pred)
        other = m.sense(t.history, Reader(-t.probes), 2)
        np.testing.assert_array_equal(a.actions[:,0], other.actions[:,0])
        np.testing.assert_array_equal(a.pred[:,0], other.pred[:,0])

    def test_stop_is_a_hard_read_boundary(self):
        m, t = self.model, self.test
        a = m.sense(t.history, Reader(t.probes), 4)
        reader = Reader(t.probes)
        b = m.sense(t.history, reader, 4, stop=np.median(a.spread[:, 0]))
        self.assertTrue(np.any(b.count == 0) and np.any(b.count > 0))
        np.testing.assert_array_equal(reader.used.sum(1), b.count)
        np.testing.assert_allclose(a.pred[np.arange(len(b.count)), b.count], b.at_stop())
        for actions, count in zip(b.actions, b.count):
            self.assertTrue(np.all(actions[count:]==-1))

    def test_public_interface_uses_source_units(self):
        mean, std = np.array(self.stats["mean"]), np.array(self.stats["std"])
        m, t = self.model, self.test
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"model.npz"
            np.savez(file, **asdict(m), mean=mean, std=std, layout=self.series.layout,
                     reference=self.series.reference, lead=5)
            api = WakePredictor.load(file)
        raw = t.probes*std[1:-1]+mean[1:-1]
        a = api.predict(t.history*std[0]+mean[0], Reader(raw))
        b = m.sense(t.history, Reader(t.probes), 2)
        np.testing.assert_array_equal(a.actions, b.actions)
        np.testing.assert_allclose(a.at_stop(), b.at_stop()*std[-1]+mean[-1])

    def test_fixed_selector_cannot_duplicate(self):
        order = self.model.fixed_order(8)
        self.assertEqual(len(set(order)), 8)
        with self.assertRaises(ValueError):
            self.model.sense(self.test.history, Reader(self.test.probes), 2, order=[1,1])


if __name__ == "__main__":
    unittest.main()
