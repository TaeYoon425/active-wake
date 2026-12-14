"""Exercise the actual C++/Python interface and the causal mesh feedback loop."""
import unittest
from unittest.mock import patch

import numpy as np

from wake.channel import Channel, resample, shape
from wake.cylinder import cycles, prelude, run
from wake.cylinder_bench import log_decisions
from wake.local_focus import (ACTIONS, COLS, ROWS, LocalFocus, fronts, mask_for,
                              select_front, target)


class GridTests(unittest.TestCase):
    def test_cell_centres(self):
        a = np.zeros((*shape(10),3))
        a[...,1] = (np.arange(220)+.5)/10
        b = resample(a,20)
        np.testing.assert_allclose(b[10,2:-2,1],(np.arange(440)[2:-2]+.5)/20,rtol=1e-7)
        with self.assertRaises(ValueError):
            resample(a[:-1],20)

    def test_wall_and_boundaries(self):
        with Channel(10) as sim:
            f = sim.advance(3)
            self.assertEqual(f.shape,(60,2))
            self.assertTrue(np.isfinite(f).all())
            state = sim.field()
            self.assertEqual(abs(state[18:22,18:22]).max(),0)
            self.assertGreater(state[20,0,1],state[0,0,1])
        with self.assertRaises(RuntimeError):
            sim.field()

    def test_invalid_patch(self):
        for value in (0,1,.3,256):
            with Channel(10) as sim, self.assertRaises(ValueError):
                sim.refine(np.full(shape(10),value))

    def test_nested_masks(self):
        rng = np.random.default_rng(8)
        for n in (12,24,36,48):
            w,_ = fronts(n)
            self.assertTrue((w.sum(1)==n).all())
            self.assertLessEqual(abs(np.diff(w,axis=1)).max(),3)
            tiles = select_front(rng.random((ROWS,COLS)), n)
            self.assertFalse((np.diff(tiles.astype(int),axis=1)>0).any())
            for d in (10,20):
                mask = mask_for(d,tiles)
                self.assertEqual(mask.sum(),(20+n)*(d//2)**2)
        with self.assertRaises(ValueError):
            fronts(100)

    def test_real_substeps_and_feedback(self):
        tiles = np.zeros((6,12),bool)
        tiles[1:-1,:6] = True
        static = mask_for(10,tiles)
        shifted = mask_for(10,np.roll(tiles,1,axis=0))
        with Channel(10) as c, Channel(10) as a, Channel(10) as b:
            initial = c.field()
            self.assertGreater(a.refine(static,initial),0)
            b.refine(static,initial)
            c.advance()
            a.advance()
            b.advance()
            # The fine solution must actually affect the parent and forces.
            self.assertGreater(np.linalg.norm(a.field()-c.field()),.001)
            np.testing.assert_array_equal(a.field(),b.field())
            b.refine(shifted)
            fa, fb = a.advance(5), b.advance(5)
            self.assertTrue(np.isfinite(b.field()).all())
            self.assertGreater(np.linalg.norm(a.field()-b.field()),.001)
            self.assertGreater(np.linalg.norm(fa-fb),1e-8)

    def test_crossings(self):
        t = np.arange(.01,21,.01)
        self.assertAlmostEqual(cycles(t,np.sin(2*np.pi*.3*t))[1],.3,places=7)
        with self.assertRaises(ValueError):
            cycles(t,np.ones_like(t))


class LoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.start = prelude(10,spin=500,samples=120)

    def test_sensor_firewall(self):
        from wake import local_focus as focus
        history, state = self.start.history, self.start.field
        with patch.object(focus,"at",wraps=focus.at) as read:
            _, actions, y, _ = self.start.atlas.forecast(history,state)
        self.assertEqual(read.call_count,2)
        self.assertNotEqual(*actions)
        for call, a in zip(read.call_args_list,actions):
            self.assertEqual(call.args[1:],ACTIONS[a])
        # Modifying the downstream scoring point cannot affect phase inference.
        alt = state.copy()
        alt[19:21,49:51,2] += 25
        self.assertNotEqual(target(state),target(alt))
        self.assertEqual(y, self.start.atlas.forecast(history,alt)[2])

    def test_forecast_controls_the_grid(self):
        atlas = self.start.atlas
        masks = []
        for row in (1,4):
            field = np.zeros((ROWS,COLS))
            field[row,:] = 100
            with patch.object(atlas,"forecast",return_value=(field,[0,1],0.,.5)):
                mask,_ = LocalFocus(atlas,"world",24).decide(self.start.history,self.start.field)
                masks.append(mask)
        self.assertFalse(np.array_equal(*masks))

    def test_closed_loop(self):
        a = run(self.start,"world",10,frames=40)
        b = run(self.start,"fixed",10,frames=40)
        self.assertEqual(a.updates,b.updates)
        self.assertEqual(a.maps.shape,(20,6,12))
        self.assertTrue((a.maps.sum((1,2))==24).all())
        self.assertTrue((a.maps!=a.maps[0]).any())
        self.assertTrue((b.maps==b.maps[0]).all())
        self.assertGreater(np.linalg.norm(a.samples-b.samples),.01)
        for entry in log_decisions(a):
            self.assertEqual(entry["future_probe"],a.probes[entry["frame"]+1])
            self.assertEqual(entry["mask"].count("1"),24)


if __name__ == "__main__":
    unittest.main()
