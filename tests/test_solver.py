import unittest
import numpy as np
from scipy.fft import irfft2

from wake.solver import (Focus, Stepper, compare, fields, grid, initial_condition,
                         integrate, norms, project, resize)


class FlowTests(unittest.TestCase):
    def test_taylor_green_decay_and_parseval(self):
        w = initial_condition("taylor", 64)
        sol = integrate(w, dt=.01, viscosity=.025, steps=32, n=64)
        expected = w*np.exp(-2*.025*.32)
        np.testing.assert_allclose(sol.spectra[-1], expected, atol=1e-14)
        u, v, omega = sol.final
        np.testing.assert_allclose(norms(expected),
            [np.sqrt(np.mean(u*u+v*v)), np.sqrt(np.mean(omega**2))], atol=1e-13)

    def test_analytic_nonlinear_advection_and_velocity_sign(self):
        x, y = np.meshgrid(*[np.arange(48)*np.pi/24]*2)
        w = project(np.sin(x)+np.sin(2*y))
        u, v, _ = fields(w)
        np.testing.assert_allclose(u, .5*np.cos(2*y), atol=2e-14)
        np.testing.assert_allclose(v, -np.cos(x), atol=2e-14)
        rhs = Stepper(48, .01, .01).advect(w)
        np.testing.assert_allclose(irfft2(rhs, norm="forward"),
                                   1.5*np.cos(x)*np.cos(2*y), atol=2e-13)

    def test_energy_and_enstrophy_inviscid_derivatives(self):
        w = initial_condition("decay", 96)
        radius, k2, inv, keep, velocity, _, factor = grid(96)
        rhs = Stepper(96, .01, 0.).advect(w)
        product = (w.conj()*rhs).real*factor
        self.assertLess(abs(product.sum()), 1e-12)
        self.assertLess(abs((product*inv).sum()), 1e-12)
        self.assertEqual(abs(rhs[~keep]).max(), 0.)
        kx = np.arange(w.shape[1])
        ky = np.fft.fftfreq(len(w))[:,None]*len(w)
        self.assertLess(abs((kx*velocity[0]+ky*velocity[1])*w).max(), 1e-14)

    def test_projection_preserves_low_modes_and_removes_high_modes(self):
        w = initial_condition("decay", 96)
        small = resize(w, 48)
        back = resize(small, 96)
        np.testing.assert_allclose(back, w*(grid(96)[0] < 16))
        with self.assertRaises(ValueError):
            project(np.ones((32,32)))

    def test_controller_refines_on_new_high_frequencies(self):
        rule = Focus((48,64,96))
        smooth = initial_condition("taylor",64)
        self.assertEqual(rule.choose(smooth, abs(smooth)), 48)
        growing = smooth.copy()
        growing[1,20] = .02
        self.assertEqual(rule.choose(growing, abs(smooth)), 96)

    def test_adaptive_saves_stage_points_at_matched_times(self):
        w = initial_condition("taylor",96)
        fixed = integrate(w, dt=.01, steps=20, viscosity=.01, n=96, save_every=4)
        auto = integrate(w, dt=.01, steps=20, viscosity=.01,
                         focus=Focus((32,48,96),2), save_every=4)
        self.assertLess(auto.work, fixed.work)
        self.assertLess(compare(auto, fixed).max(), 1e-12)
        fixed.times[-1] += .01
        with self.assertRaises(ValueError):
            compare(auto, fixed)

    def test_unstable_step_rejected(self):
        with self.assertRaises(FloatingPointError):
            integrate(initial_condition("taylor",48), n=48, dt=2., steps=2, viscosity=.01)


if __name__ == "__main__":
    unittest.main()
