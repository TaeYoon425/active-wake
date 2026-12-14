"""Acceptance boundaries, forcing continuity and numerical optimization tests."""
import unittest
import numpy as np

from wake.local_focus import mask_for, select
from wake.recurrence import fill_gap, interpolate, propose, resume
from wake.regimes import (CONDITIONS, LIMITS, Condition, FlowChannel, Trace,
                          errors, grow)
from wake.sweep import compare, passed


class RegimeTests(unittest.TestCase):
    def test_bad_settings(self):
        for kwargs in (dict(reynolds=0),dict(reynolds=190),dict(reynolds=100,amplitude=.1),
                       dict(reynolds=70,skew=np.nan),dict(reynolds=100,frequency=.2)):
            with self.assertRaises(ValueError):
                Condition(**kwargs)
        with self.assertRaises(ValueError):
            FlowChannel(10,Condition(100),start=-.1)

    def test_flow_parameters_change_dynamics(self):
        outputs = []
        for condition in ("re20","re100","skew100","pulse100"):
            with FlowChannel(10,CONDITIONS[condition]) as c:
                c.advance(4)
                outputs.append(c.field())
        for i in (0,2,3):
            self.assertGreater(np.linalg.norm(outputs[i]-outputs[1]),.01)

    def test_pulse_clock(self):
        pulse = CONDITIONS["pulse100"]
        with FlowChannel(10,pulse,start=1.) as a, FlowChannel(10,pulse,start=0.) as b:
            a.advance()
            b.advance()
            self.assertGreater(np.mean(a.field()[:,0,1]),np.mean(b.field()[:,0,1])+.03)
        # Different call boundaries must leave the phase and the field unchanged.
        with FlowChannel(10,pulse,start=5.) as a, FlowChannel(10,pulse,start=5.) as b:
            a.advance(12)
            b.advance(7)
            b.advance(5)
            np.testing.assert_array_equal(a.field(),b.field())

    def test_nested_compact_matches_full_storage(self):
        rng = np.random.default_rng(240)
        for case in ("re60","skew100","mixed120"):
            condition = CONDITIONS[case]
            with FlowChannel(10,condition) as a, FlowChannel(10,condition,compact=True) as b:
                initial = a.field()
                for k in range(5):
                    mask = mask_for(10,select(rng.random((6,12)),20+2*k))
                    for channel in (a,b):
                        channel.refine(mask,initial if not k else None)
                    np.testing.assert_allclose(a.advance(2),b.advance(2),atol=2e-5,rtol=1e-5)
                    np.testing.assert_allclose(a.field(),b.field(),atol=2e-5,rtol=1e-5)

    def test_growth_budget_and_ranking(self):
        rng = np.random.default_rng(840)
        old = np.zeros((6,12),bool)
        for _ in range(25):
            scores = rng.random((6,12))
            chosen = grow(scores,old)
            n = int(chosen.sum())
            self.assertTrue(16<=n<=36)
            priority = scores*(1+.08*old)
            np.testing.assert_array_equal(chosen,select(priority,n))
            if n<36:
                self.assertGreaterEqual(scores[chosen].sum(),.70*scores.sum()-1e-11)
            if n>16:
                self.assertLess(scores[select(priority,n-1)].sum(),.70*scores.sum())
            old = chosen
        with self.assertRaises(ValueError):
            grow(-scores,old)
        with self.assertRaises(ValueError):
            grow(scores[:-1],old)

    def test_all_four_limits_apply(self):
        self.assertTrue(passed(LIMITS))
        for k in LIMITS:
            self.assertFalse(passed({**LIMITS,k:1.01*LIMITS[k]}))
            self.assertFalse(passed({**LIMITS,k:np.nan}))

    def test_scoring_window(self):
        def trace():
            return Trace(np.ones((4,2,2,2)),np.ones(4),np.zeros(4),np.zeros(4),np.empty(0),0.,0.)
        a,b = trace(),trace()
        a.wake[0] = 500
        a.drag[0] = 2.
        a.lift[1:] = .04
        sc = errors(a,b,1)
        self.assertAlmostEqual(sc["lift_rmse"],.04)
        self.assertEqual(sc["wake_l2"],0.)
        self.assertTrue(passed(sc))
        self.assertFalse(passed(errors(a,b,0)))

    def test_comparison_does_not_reward_inaccuracy(self):
        rows = [dict(case="fixture",method=m,median_s=t,passed=ok,mean_tiles=24,**LIMITS)
                for m,t,ok in [("uniform20",1,False),("uniform30",4,True),("uniform40",7,True),
                               ("fixed24",3,True),("adaptive",2,True)]]
        times = [dict(repeat=1,method=r["method"],seconds=r["median_s"]) for r in rows]
        summary = compare(rows,times,.1,.3)
        self.assertEqual(summary["baseline"],"uniform30")
        self.assertEqual(summary["speedup"],2.)
        self.assertTrue(summary["strict"])
        rows[1]["drag_relative"] *= .5
        self.assertFalse(compare(rows,times,.1,.3)["strict"])
        rows[-1]["passed"] = False
        self.assertNotIn("speedup",compare(rows,times,.1,.3))
        rows[-1]["passed"] = True
        rows[1]["passed"] = rows[2]["passed"] = False
        self.assertNotIn("speedup",compare(rows,times,.1,.3))


class CycleTests(unittest.TestCase):
    def test_interpolation(self):
        t = np.arange(11.)
        q = np.linspace(0,10,31)
        np.testing.assert_allclose(interpolate(t**3,q),q**3,atol=1e-10)
        with self.assertRaises(ValueError):
            interpolate(t,[11.])

    def test_recurrence_needs_a_periodic_field(self):
        t = np.arange(200)
        signal = np.sin(2*np.pi*t/32)
        force = np.column_stack((np.ones(200),signal))
        wake = np.column_stack((signal,np.ones(200)))
        k = 112
        jump = propose(wake[:k],force[:k],signal[:k],40)
        self.assertIsNotNone(jump)
        self.assertEqual(jump.frames,64)
        dest = signal.copy()
        dest[k:] = np.nan
        fill_gap(dest,jump,40)
        np.testing.assert_allclose(dest[:176],signal[:176],atol=1e-10)
        self.assertTrue(np.isnan(dest[176:]).all())
        wake[100] += .2
        self.assertIsNone(propose(wake[:k],force[:k],signal[:k],40))
        self.assertIsNone(propose(wake[:k],force[:k],np.zeros(k),40))

    def test_fractional_resume(self):
        from wake.recurrence import Jump
        condition = CONDITIONS["re100"]
        with FlowChannel(10,condition) as a, FlowChannel(10,condition) as b:
            last = a.advance()
            b.advance()
            jump = Jump(112,66,2,1327,33.175,0.,0.)
            out = resume(a,last,jump)
            q = np.empty((13,2),float)
            b.dll.advance_grid(b.ptr,13,q.ctypes.data)
            np.testing.assert_array_equal(out[:7],last[-7:])
            np.testing.assert_array_equal(out[7:],q)
            np.testing.assert_array_equal(a.field(),b.field())


if __name__=="__main__":
    unittest.main()
