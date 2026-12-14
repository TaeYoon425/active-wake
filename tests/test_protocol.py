import tempfile
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
import torch

from wake.data import fetch, load, prepare
from wake.model import World
from wake.policy import POLICIES, Reader, Trace, choose_threshold, decide, rollout
from wake.baselines import fit_fixed, predict_fixed


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        cls.series = load("synthetic", ".")
        cls.parts, cls.stats = prepare(cls.series, 6, 5, 0.1, 17)
        cls.models = [World(24).eval() for _ in range(3)]
        cls.block = cls.parts["test"]

    def replay(self, probes, policy="goal", threshold=None):
        reader = Reader(probes)
        tr = rollout(self.models, self.block.history, reader, policy, list(range(24)),
                     4, 0.1, 42, threshold)
        return tr, reader.used

    def test_disjoint_frames(self):
        used = []
        for key in ("train", "val", "test"):
            block = self.parts[key]
            self.assertEqual(block.history.shape, (len(block.anchor), 6))
            frames = set(range(block.anchor.min()-6, block.anchor.max()+6))
            self.assertTrue(all(frames.isdisjoint(s) for s in used))
            used.append(frames)
        self.assertEqual([len(f) for f in used], [120, 40, 40])
        self.assertEqual(self.block.anchor.tolist(), list(range(166, 195)))

    def test_train_statistics_and_earlier_history_ignore_future(self):
        changed = self.series.history.copy()
        changed[166:] += 10000
        other, stats = prepare(replace(self.series, history=changed), 6, 5, .1, 17)
        self.assertEqual(stats, self.stats)
        np.testing.assert_array_equal(self.block.history[0], other["test"].history[0])
        np.testing.assert_array_equal(self.parts["train"].history, other["train"].history)
        np.testing.assert_array_equal(self.block.history[1, :-1], self.block.history[0, 1:])

    def test_bad_checksum_never_used(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "cylinder_nektar_wake.mat").write_bytes(b"bad data")
            with self.assertRaises(ValueError):
                fetch(root)

    def test_refuse_invalid_windows(self):
        for h, lead in [(0, 5), (6, 0), (30, 10)]:
            with self.assertRaises(ValueError):
                prepare(self.series, h, lead, 0, 1)

    def test_never_read_unselected_or_duplicate(self):
        for policy in POLICIES:
            full, seen = self.replay(self.block.probes, policy)
            self.assertTrue(np.all(seen.sum(1) == 4))
            poisoned = np.where(seen, self.block.probes, np.nan)
            replay, _ = self.replay(poisoned, policy)
            np.testing.assert_array_equal(full.actions, replay.actions)
            np.testing.assert_array_equal(full.pred, replay.pred)
            alternate, _ = self.replay(-self.block.probes, policy)
            np.testing.assert_array_equal(full.actions[:, 0], alternate.actions[:, 0])
            np.testing.assert_array_equal(full.pred[:, 0], alternate.pred[:, 0])

    def test_masked_inputs_do_not_matter(self):
        h = torch.from_numpy(self.block.history)
        x = torch.from_numpy(self.block.probes)
        mask = torch.rand_like(x) < .3
        m = self.models[0]
        first = m(h, x, mask)
        second = m(h, x.masked_fill(~mask, float("nan")), mask)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b)

    def test_goal_can_choose_less_uncertain_sensor(self):
        y = np.array([[-1], [-1], [1], [1]])
        x = np.array([[-4,-1], [4,-1], [-4,1], [4,1]])[:,None,:]
        args = (y, x, np.zeros((1, 2), bool), 0.1, [], 0, None)
        self.assertEqual(decide("uncertainty", *args).item(), 0)
        self.assertEqual(decide("goal", *args).item(), 1)

    def test_early_stop_prevents_reads(self):
        full, _ = self.replay(self.block.probes)
        empty, used = self.replay(np.full_like(self.block.probes, np.nan), threshold=1e6)
        self.assertFalse(used.any())
        np.testing.assert_array_equal(full.pred[:, 0], empty.at_stop())
        partial, used = self.replay(self.block.probes, threshold=np.median(full.spread[:, 0]))
        self.assertTrue((partial.count == 0).any() and (partial.count > 0).any())
        np.testing.assert_array_equal(partial.count, used.sum(1))
        for i, k in enumerate(partial.count):
            np.testing.assert_array_equal(partial.actions[i, :k], full.actions[i, :k])
            self.assertTrue((partial.actions[i, k:] == -1).all())
            self.assertAlmostEqual(partial.at_stop()[i], full.pred[i, k], places=5)

    def test_stopping_rule_reports_infeasibility(self):
        tr = Trace(np.array([[2.,1.]]), np.array([[0.3,0.1]]), np.array([[0]]), np.array([1]))
        fail = choose_threshold(tr, np.zeros(1), .5)
        self.assertFalse(fail["feasible"])
        self.assertEqual(fail["val_k"], 1.)
        self.assertEqual(choose_threshold(tr, np.zeros(1), 2.)["val_k"], 0.)

    def test_ridge_cost_matches_fixed(self):
        order, weights = fit_fixed(self.parts["train"], 4, 0.1)
        r = Reader(self.block.probes)
        y = predict_fixed(self.block.history, r, order, weights)
        self.assertEqual(y.shape, (29,5))
        self.assertTrue(np.isfinite(y).all())
        self.assertTrue(r.used[:, order].all())
        self.assertTrue((r.used.sum(1) == 4).all())
        with self.assertRaises(ValueError):
            r(np.array([0]), np.array([order[0]]))


if __name__ == "__main__":
    unittest.main()
