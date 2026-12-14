"""Exercise the model's information boundary, numerical coupling and accounting."""
import unittest

import numpy as np

from wake.driven import CASES, DrivenChannel, Inlet, observe
from wake.live import Restart, rollout
from wake.local_focus import mask_for
from wake.online import EventGrid, NextWake, activity
from wake.regimes import Condition, FlowChannel, LIMITS
from wake.study import comparison, forecasts, skill
from wake.sweep import fingerprint


class OnlineTests(unittest.TestCase):
    def test_learning_starts_cold(self):
        model = NextWake()
        x = np.ones((29,70,2))
        with self.assertRaises(RuntimeError):
            model.predict()
        model.update(x)
        np.testing.assert_array_equal(model.predict(),x)
        x *= 2
        np.testing.assert_array_equal(model.predict(),x/2)
        model.update(x)
        np.testing.assert_array_equal(model.predict(),x*1.5)
        with self.assertRaises(ValueError):
            model.update(x*np.nan)

    def test_predicts_on_a_chirp(self):
        # This is a numerical unit test. The benchmark uses full CFD trajectories.
        m = NextWake()
        errors = []
        previous = None
        for i in range(110):
            t = i*.1
            x = np.full((29,70,2),np.sin(1.4*t+.045*t*t))
            if i>=40:
                errors.append([(prediction[0,0,0]-x[0,0,0])**2,
                               (linear[0,0,0]-x[0,0,0])**2])
            m.update(x)
            prediction = m.predict()
            linear = x if i==0 else 2*x-previous
            previous = x
        a,b = np.mean(errors,axis=0)
        self.assertLess(a,b*.1)

    def test_forecast_drives_selection_and_mismatch_drives_cadence(self):
        a,b = EventGrid(),EventGrid()
        x = np.zeros((29,70,2))
        x[7,9,0] = 1.
        y = x[::-1].copy()
        self.assertFalse(np.array_equal(a.choose(0,x),b.choose(0,y)))
        self.assertIsNone(a.choose(1,y,.04))
        self.assertIsNone(a.choose(2,y,.001))
        self.assertIsNotNone(a.choose(2,y,.04))
        self.assertEqual(a.checks,2)
        np.testing.assert_array_equal(activity(np.ones_like(x)),0.)

    def test_aperiodic_profiles(self):
        for key,case in CASES.items():
            q = case.trace(116.,20,200)
            self.assertEqual(q.shape,(8000,2))
            self.assertGreater(np.ptp(q[:,0]),.05)
            self.assertGreater(q[:,0].min(),.8)
            self.assertLess(q[:,0].max(),1.2)
            self.assertEqual(q.tolist(),case.trace(116.,20,200).tolist())
            a,b = case.values(np.array([117.,125.,128.]))
            self.assertFalse(np.allclose(a,a[0]),key)
        self.assertFalse(np.array_equal(CASES["random120"].trace(116.,20,4),
                                        CASES["random150"].trace(116.,20,4)))

    def test_continuous_time_and_bounds(self):
        case = CASES["random120"]
        with DrivenChannel(20,case,frames=5) as a, DrivenChannel(20,case,frames=5) as b:
            forces = a.advance(5)
            split = np.concatenate([b.advance(2),b.advance(3)])
            np.testing.assert_array_equal(forces,split)
            np.testing.assert_array_equal(a.field(),b.field())
            with self.assertRaises(ValueError):
                b.advance()
            self.assertEqual(observe(a.field()).shape,(29,70,2))
        with self.assertRaises(ValueError):
            DrivenChannel(30,case,mode=1)

    def test_reduces_to_original_in_steady_inlet(self):
        case = Inlet(100,"steady")
        with DrivenChannel(20,case) as a, FlowChannel(20,Condition(100)) as b:
            for c in (a,b):
                c.refine(mask_for(20,np.ones((6,12),bool)),c.field())
            np.testing.assert_allclose(a.advance(3),b.advance(3),atol=2e-5)
            np.testing.assert_allclose(a.field(),b.field(),atol=2e-5)

    def test_fast_patch_and_frame_boundaries(self):
        case = CASES["ramp60"]
        m = mask_for(20,np.eye(6,12,dtype=bool))
        m[:,:27] = 0
        with DrivenChannel(20,case,mode=1) as a, DrivenChannel(20,case,mode=1) as b:
            invalid = m.copy()
            invalid[10,75]=0
            with self.assertRaises(ValueError):
                a.refine(invalid)
            for c in (a,b):
                c.refine(m,c.field())
            np.testing.assert_array_equal(a.advance(3),np.concatenate([b.advance(),b.advance(2)]))
            np.testing.assert_array_equal(a.field(),b.field())

    def test_future_drive_not_visible_to_forecast(self):
        class Surprise:
            reynolds = 100

            def trace(self,start,d,frames):
                data = Inlet(100,"steady").trace(start,d,frames)
                data[9*2*d:,0] = 1.12
                return data

        case = Inlet(100,"steady")
        with DrivenChannel(20,case) as c:
            c.advance(3)
            x = c.field()
        first = rollout(Restart(case,x,None,0.,0.),"world",14)
        second = rollout(Restart(Surprise(),x,None,0.,0.),"world",14)
        np.testing.assert_array_equal(first.predictions[:10],second.predictions[:10])
        np.testing.assert_array_equal(first.trace.masks[:10],second.trace.masks[:10])
        self.assertNotEqual(fingerprint(first.trace),fingerprint(second.trace))
        self.assertEqual(first.updates,13)
        self.assertEqual(first.collection_s,0)
        self.assertGreater(first.fit_s,0.)
        self.assertAlmostEqual(first.trace.control,first.decision_s+first.fit_s+first.remap_s)
        self.assertGreater(first.trace.seconds,first.trace.control)

    def test_forecast_timing_and_scoring(self):
        t = np.arange(1.,201.)
        tr = type("Fields",(),dict(wake=t[:,None,None,None]**2))()
        scores = skill(list(forecasts("fixture",tr,tr.wake.copy(),tr)))
        self.assertEqual(scores["model"],0.)
        self.assertLess(scores["linear"],scores["hold"])
        self.assertAlmostEqual(scores["linear"],np.sqrt(4*120/(t[80:]**4).sum()))

    def test_no_strict_ratio_when_one_metric_regresses(self):
        def make(name,t,ok=True):
            return dict(method=name,total_s=t,passed=ok,control_s=.05,**LIMITS,
                        model=.1,hold=.2,linear=.15,model_fine=.1,hold_fine=.2,linear_fine=.15)
        rows = [make("uniform20",1,False),make("uniform30",3),make("phase",4),make("world",2)]
        times = [dict(repeat=1,method=r["method"],total_s=r["total_s"]) for r in rows]
        a = comparison("fixture",rows,times,2.)
        self.assertEqual(a["strict_ratio"],1.5)
        self.assertEqual(a["from_rest"],1.25)
        rows[1]["probe_rmse"] *= .5
        b = comparison("fixture",rows,times,2.)
        self.assertIsNone(b["strict_ratio"])
        self.assertTrue(b["matched"])
        rows[3]["passed"] = False
        self.assertNotIn("tolerance_ratio",comparison("fixture",rows,times,2.))


if __name__=="__main__":
    unittest.main()
