"""The Metal kernels (flyverse/metal.py) against the torch implementations they replace. Runs on a Mac
with MPS; skipped elsewhere."""
from dataclasses import fields
import unittest

import numpy as np
import scipy.sparse as sp
import torch

from flyverse import batch_world, metal, world
from flyverse.brain import Brain, LIFParams
from flyverse.fly import FlyBrain
from test_control import graph

HAVE = torch.backends.mps.is_available() and metal.available()


@unittest.skipUnless(HAVE, "Metal kernels need an MPS device")
class SparseTests(unittest.TestCase):
    def test_matvec_matches_scipy(self):
        rng = np.random.default_rng(0)
        for rows, cols, density in ((300, 200, 0.05), (1, 50, 0.5), (64, 64, 0.0), (1000, 10, 0.3)):
            M = sp.random(rows, cols, density=density, format="csr", dtype=np.float32, random_state=rng)
            m = metal.MetalCSR(M, "mps")
            for B in (1, 4):
                x = torch.rand(B, cols)
                y = m.matvec(x.to("mps")).cpu()
                ref = torch.from_numpy(np.asarray(M @ x.numpy().T).T.astype(np.float32))
                torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-6)
            x1 = torch.rand(cols)
            torch.testing.assert_close(m.matvec(x1.to("mps")).cpu(), torch.from_numpy(np.asarray(M @ x1.numpy()).astype(np.float32)), rtol=1e-5, atol=1e-6)

    def test_segmented_uint16_and_batch_tiles(self):
        rng = np.random.default_rng(7)
        # Cover all 3 column regimes: <=65536 (has_hi=0), 65537..131072 (has_hi=1), >131072 (32-bit fallback)
        for rows, cols, want_seg16, want_hi in ((128, 4096, True, 0), (128, 70000, True, 1), (64, 140000, False, 0)):
            r_idx = rng.integers(0, rows, size=2500)
            c_idx = rng.integers(0, cols, size=2500)
            vals = rng.normal(size=2500).astype(np.float32)
            M = sp.csr_matrix((vals, (r_idx, c_idx)), shape=(rows, cols), dtype=np.float32)
            M.sum_duplicates(); M.sort_indices()
            m = metal.MetalCSR(M, "mps")
            self.assertEqual(m._seg16, want_seg16)
            self.assertEqual(m._has_hi, want_hi)
            np.testing.assert_array_equal(m.indices.cpu().numpy(), M.indices)
            for B in (1, 2, 4, 5, 8, 9):
                x = torch.randn(B, cols, dtype=torch.float32)
                y = m.matvec(x.to("mps")).cpu()
                ref = torch.from_numpy(np.asarray(M @ x.numpy().T).T.astype(np.float32))
                torch.testing.assert_close(y, ref, rtol=2e-5, atol=2e-5)
                if want_seg16 and B > 1:
                    b_pad = 4 if B <= 4 else ((B + 7) // 8) * 8
                    xT = torch.zeros(cols, b_pad, dtype=torch.float32)
                    xT[:, :B] = x.T
                    yT = torch.empty(B, rows, dtype=torch.float32, device="mps")
                    m.matvec_T(xT.to("mps"), B, yT)
                    torch.testing.assert_close(yT.cpu(), ref, rtol=2e-5, atol=2e-5)

    def test_matvec_rejects_bad_input(self):
        m = metal.MetalCSR(sp.eye(8, format="csr", dtype=np.float32), "mps")
        with self.assertRaises(ValueError):
            m.matvec(torch.zeros(2, 16, device="mps")[:, :8])   # non-contiguous
        with self.assertRaises(ValueError):
            m.matvec(torch.zeros(2, 5, device="mps"))            # wrong width


@unittest.skipUnless(HAVE, "Metal kernels need an MPS device")
class BrainTests(unittest.TestCase):
    def pair(self, batch=1, params=None, seed=3):
        c = graph()
        return (Brain(c, params, device="mps", seed=seed, batch=batch, metal_kernels=True),
                Brain(c, params, device="mps", seed=seed, batch=batch, metal_kernels=False))

    def assert_same(self, bm, bt, steps):
        for b in (bm, bt):
            b.record_activity = True
            b.step(steps)
        for name in ("spikes", "spike_counts", "refrac"):
            torch.testing.assert_close(getattr(bm, name), getattr(bt, name), rtol=0, atol=0)
        for name in ("v", "g", "rate", "adapt", "res", "spike_buf"):     # spike_buf = spikes * res: rounding
            torch.testing.assert_close(getattr(bm, name), getattr(bt, name), rtol=1e-5, atol=1e-4)
        self.assertGreater(float(bt.spike_counts.sum()), 0)

    def test_drive_and_depression(self):
        bm, bt = self.pair()                    # ORN_DM1 has depressing synapses by default
        for b in (bm, bt):
            b.set_drive([0], 12.0)
        self.assert_same(bm, bt, 400)

    def test_poisson_shares_the_generator(self):
        bm, bt = self.pair(batch=3)
        for b in (bm, bt):
            b.set_poisson([0, 1], np.array([[200.0, 50.0], [0.0, 0.0], [400.0, 0.0]]))
        self.assert_same(bm, bt, 300)
        self.assertEqual(float(bm.spike_counts[1].sum()), 0.0)

    def test_frozen_and_no_adaptation(self):
        bm, bt = self.pair(params=LIFParams(adapt_jump=0.0, std_u_by_type={}))
        for b in (bm, bt):
            b.freeze([2]); b.set_drive([0, 3], 15.0)
        self.assert_same(bm, bt, 200)
        self.assertEqual(float(bm.spike_counts[0, 2]), 0.0)

    def test_reset_and_readouts(self):
        bm, _ = self.pair()
        bm.set_drive([0], 12.0); bm.step(100)
        self.assertGreater(bm.mean_rate([0]), 0.0)
        bm.reset()
        self.assertEqual(float(bm.rate.abs().sum()), 0.0)
        self.assertEqual(bm.mean_rate([0]), 0.0)

    def test_explicit_request_needs_event_driven(self):
        with self.assertRaises(ValueError):
            Brain(graph(), LIFParams(event_driven=False), device="mps", metal_kernels=True)
        with self.assertRaises(ValueError):
            Brain(graph(), device="cpu", metal_kernels=True)
        self.assertFalse(Brain(graph(), device="cpu").metal)

    def test_multistep_predecay_and_compact_scatter_match_single_steps(self):
        c = graph()
        a = Brain(c, device="mps", seed=11, batch=3, metal_kernels=True, cuda_compact=True)
        b = Brain(c, device="mps", seed=11, batch=3, metal_kernels=True, cuda_compact=False)
        for br in (a, b):
            br.record_activity = True
            br.set_poisson([0, 1], np.array([[300.0, 100.0], [50.0, 250.0], [0.0, 400.0]]))
            br.set_drive([2, 3], 8.0)
        a.step(20)
        for _ in range(20):
            b.step(1)
        for name in ("v", "g", "rate", "adapt", "res", "refrac", "spikes", "spike_counts", "spike_buf"):
            torch.testing.assert_close(getattr(a, name), getattr(b, name), rtol=1e-5, atol=1e-5, msg=name)

    def test_motor_group_means_and_spike_total_cache(self):
        for batch in (1, 3):
            fb = FlyBrain(graph(), device="mps", batch=batch, seed=5)
            self.assertTrue(fb.brain.metal)
            fb.brain.rate.copy_(torch.arange(batch * 6, device="mps", dtype=torch.float32).view(batch, 6) * 1.37)
            fb.brain.spikes[:, ::2] = 1.0
            actual = fb.motor()
            np.testing.assert_array_equal(fb.brain.total_spikes(), 3.0 if batch == 1 else np.full(batch, 3.0))
            fb.brain.spikes[:, 1] = 1.0  # direct edits must invalidate cached spike total
            np.testing.assert_array_equal(fb.brain.total_spikes(), 4.0 if batch == 1 else np.full(batch, 4.0))
            fb.brain.metal = False
            expected = fb.motor()
            fb.brain.metal = True
            for f in fields(actual):
                a, b = getattr(actual, f.name), getattr(expected, f.name)
                if isinstance(a, dict):
                    self.assertEqual(a.keys(), b.keys())
                    for key in a:
                        np.testing.assert_allclose(a[key], b[key], rtol=1e-5, atol=1e-5)
                else:
                    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
            fb.wings.gf = np.array([], dtype=int)  # selector mutation must invalidate group cache
            self.assertEqual(fb.motor().row(0).gf, 0.0)


@unittest.skipUnless(HAVE, "Metal kernels need an MPS device")
class OpticKernelTests(unittest.TestCase):
    def test_substep_matches_torch_formula(self):
        torch.manual_seed(0)
        B, n = 2, 500
        v = torch.randn(B, n, device="mps") * 0.3; adapt = torch.rand(B, n, device="mps") * 0.1
        y = torch.randn(B, n, device="mps"); pr = torch.randn(B, n, device="mps"); sk = torch.randn(B, n, device="mps") * 0.1
        a = torch.rand(n, device="mps") * 0.9; bvec = (torch.rand(n, device="mps") > 0.3).float() * 0.5
        gain_rr, adapt_gain, a_ad = 1.0, 1.0, 0.9975
        dr0 = (v + bvec).clamp(0, 1) - bvec
        inp = gain_rr * y + pr - adapt_gain * adapt; inp = inp + sk
        v_ref = inp + (v - inp) * a[None]; adapt_ref = dr0 + (adapt - dr0) * a_ad
        dr_ref = (v_ref + bvec).clamp(0, 1) - bvec
        dr = torch.empty_like(v)
        metal.optic_dr(v, bvec, dr)
        torch.testing.assert_close(dr, dr0, rtol=0, atol=1e-6)
        vm, am = v.clone(), adapt.clone()
        metal.optic_substep(vm, am, dr, y, pr, sk, a, bvec, gain_rr, adapt_gain, a_ad)
        torch.testing.assert_close(vm, v_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(am, adapt_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(dr, dr_ref, rtol=1e-5, atol=1e-6)

    def test_substep_transposed_matches_torch_formula(self):
        torch.manual_seed(2)
        for B in (2, 4, 5, 8):
            n = 259
            b_pad = 4 if B <= 4 else ((B + 7) // 8) * 8
            v = torch.randn(B, n, device="mps") * 0.3
            adapt = torch.rand(B, n, device="mps") * 0.1
            y = torch.randn(B, n, device="mps")
            pr = torch.randn(B, n, device="mps")
            sk = torch.randn(B, n, device="mps") * 0.1
            a = torch.rand(n, device="mps") * 0.9
            bvec = (torch.rand(n, device="mps") > 0.3).float() * 0.5
            dr0 = (v + bvec).clamp(0, 1) - bvec
            inp = 1.0 * y + pr - 1.0 * adapt; inp = inp + sk
            v_ref = inp + (v - inp) * a[None]
            adapt_ref = dr0 + (adapt - dr0) * 0.9975
            dr_ref = (v_ref + bvec).clamp(0, 1) - bvec
            drT = torch.empty(n, b_pad, device="mps")
            metal.optic_dr_T(v, bvec, drT)
            torch.testing.assert_close(drT[:, :B].T, dr0, rtol=0, atol=1e-6)
            vm, am = v.clone(), adapt.clone()
            metal.optic_substep_T(vm, am, drT, y, pr, sk, a, bvec, 1.0, 1.0, 0.9975)
            torch.testing.assert_close(vm, v_ref, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(am, adapt_ref, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(drT[:, :B].T, dr_ref, rtol=1e-5, atol=1e-6)

    def test_photoreceptor_kernel_matches_torch(self):
        torch.manual_seed(4)
        B, n_col = 3, 40
        n_cells = n_col * 5
        mean_sens = torch.rand(n_cells, 4, device="mps")
        has = (torch.rand(n_cells, device="mps") > 0.15)
        pr_cell = torch.randint(0, n_cells, (120,), dtype=torch.int32, device="mps")
        I_lp_m = torch.zeros(B, n_cells, device="mps"); I_mn_m = torch.zeros(B, n_cells, device="mps")
        I_lp_t = I_lp_m.clone(); I_mn_t = I_mn_m.clone()
        contrast_m = torch.zeros(B, n_cells, device="mps")
        a_pr_m = torch.empty(B, 120, device="mps")
        fresh_m = torch.ones(B, dtype=torch.bool, device="mps"); fresh_t = fresh_m.clone()
        a_lp, a_ad, eps, clip = 0.3679, 0.9672, 0.02, 2.0
        for step in range(4):
            if step == 2:
                fresh_m[1] = True; fresh_t[1] = True
            rad = torch.rand(B, n_col, 4, device="mps")
            metal.optic_photoreceptor(rad, mean_sens, has.view(torch.uint8), fresh_m.view(torch.uint8),
                                      I_lp_m, I_mn_m, contrast_m, pr_cell, a_pr_m, a_lp, a_ad, eps, clip, n_col)
            I = (rad[:, :, None, :] * mean_sens.view(1, n_col, 5, 4)).sum(-1).reshape(B, n_cells)
            I_lp_t = torch.where(fresh_t[:, None], I, I_lp_t)
            I_mn_t = torch.where(fresh_t[:, None], I, I_mn_t)
            fresh_t[:] = False
            I_lp_t = a_lp * I_lp_t + (1.0 - a_lp) * I
            I_mn_t = a_ad * I_mn_t + (1.0 - a_ad) * I_lp_t
            c_t = ((I_lp_t - I_mn_t) / (I_mn_t + eps)).clamp(-1.0, clip)
            c_t = torch.where(has[None], c_t, torch.zeros_like(c_t))
            a_pr_t = c_t[:, pr_cell.long()]
            self.assertFalse(bool(fresh_m.any()))
            torch.testing.assert_close(I_lp_m, I_lp_t, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(I_mn_m, I_mn_t, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(a_pr_m, a_pr_t, rtol=1e-5, atol=1e-5)


@unittest.skipUnless(HAVE, "Metal kernels need an MPS device")
class TraceTests(unittest.TestCase):
    def rays(self, n=2000, seed=0):
        g = torch.Generator().manual_seed(seed)
        o = torch.tensor([-0.49, 0.05, 0.7512]) + torch.randn(n, 3, generator=g) * torch.tensor([0.3, 0.3, 0.02])
        d = torch.randn(n, 3, generator=g); d = d / d.norm(dim=1, keepdim=True)
        return o, d

    def both(self, w, o, d):
        rm = w.trace(o, d); w._metal = False
        try:
            rt = w.trace(o, d)
        finally:
            w._metal = True
        return rm, rt

    def test_matches_torch_tracer(self):
        w, info = world.make_room(0)
        o, d = self.rays()
        rm, rt = self.both(w, o, d)
        self.assertEqual(rm.shape, (2000, 4))
        self.assertGreater(float((rt > 0).float().mean()), 0.5)
        torch.testing.assert_close(rm, rt, rtol=2e-3, atol=5e-4)        # fast-math rounding inside the value noise
        w.detail = 0.0
        rm, rt = self.both(w, o, d)
        torch.testing.assert_close(rm, rt, rtol=0, atol=0)               # flat colours: identical

    def test_moved_sphere_and_empty_classes(self):
        w, info = world.make_room(0)
        w.spheres.append(world.Sphere((9, 9, 9), (0.03, 0.03, 0.03), "black"))
        o = torch.tensor([[-0.49, 0.05, 0.7512]] * 3); d = torch.tensor([[1.0, 0.0, 0.0]] * 3)
        before = w.trace(o, d).clone()
        w.move_sphere(len(w.spheres) - 1, (-0.3, 0.05, 0.7512))         # in-place edit of the packed buffers
        after = w.trace(o, d)
        self.assertGreater(float((before - after).abs().max()), 1e-3)
        empty = world.World(planes=[world.Plane((1, 0, 0), (-1, 0, 0), "wall")])
        rm, rt = self.both(empty, o, d)
        torch.testing.assert_close(rm, rt, rtol=2e-3, atol=5e-4)
        self.assertTrue(bool((world.World().trace(o, d) == 0).all()))    # nothing to hit

    def test_camera_matches(self):
        w, info = world.make_room(0)
        im = w.render_camera((-0.49, 0.05, 0.7512), (1, 0, 0.05), (0, 0, 1), 64, 40, 110); w._metal = False
        try:
            it = w.render_camera((-0.49, 0.05, 0.7512), (1, 0, 0.05), (0, 0, 1), 64, 40, 110)
        finally:
            w._metal = True
        torch.testing.assert_close(im, it, rtol=2e-3, atol=5e-4)

    def test_trace_retina_and_batch_world_match_torch(self):
        rng = np.random.default_rng(13)
        dirs_b = rng.normal(size=(60, 7, 3)).astype(np.float32)
        dirs_b /= np.linalg.norm(dirs_b, axis=-1, keepdims=True)
        wts = np.full(7, 1.0 / 7.0, dtype=np.float32)
        # Single-scene World.trace_retina (single pose & batched poses)
        w, _ = world.make_room(0)
        eye = np.array([-0.49, 0.05, 0.7512], dtype=np.float32)
        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        left = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        rm = w.trace_retina(dirs_b, wts, eye, fwd, left, up)
        w._metal = False
        try:
            rt = w.trace_retina(dirs_b, wts, eye, fwd, left, up)
        finally:
            w._metal = True
        torch.testing.assert_close(rm, rt, rtol=2e-3, atol=5e-4)

        # Batched independent-scene BatchWorld.trace and BatchWorld.trace_retina
        bw = batch_world.BatchWorld([world.make_room(s)[0] for s in (0, 1, 2)], device="mps")
        o, d = self.rays(300, seed=1)
        ob = torch.stack([o, o + torch.tensor([0.02, 0.0, 0.0]), o - torch.tensor([0.0, 0.02, 0.0])])
        db = torch.stack([d, d, d])
        bm = bw.trace(ob, db)
        bw._metal = False
        try:
            bt = bw.trace(ob, db)
        finally:
            bw._metal = True
        torch.testing.assert_close(bm, bt, rtol=2e-3, atol=5e-4)
        bw.detail = 0.0
        for sub in bw.worlds:
            sub.detail = 0.0
        bm0 = bw.trace(ob, db); bw._metal = False
        try:
            bt0 = bw.trace(ob, db)
        finally:
            bw._metal = True
        torch.testing.assert_close(bm0, bt0, rtol=0, atol=0)
        bw.move_sphere(0, (-0.3, 0.05, 0.78), rows=[1])
        bm_ret = bw.trace_retina(dirs_b, wts, np.repeat(eye[None], 3, axis=0),
                                 np.repeat(fwd[None], 3, axis=0),
                                 np.repeat(left[None], 3, axis=0),
                                 np.repeat(up[None], 3, axis=0))
        bw._metal = False
        try:
            bt_ret = bw.trace_retina(dirs_b, wts, np.repeat(eye[None], 3, axis=0),
                                     np.repeat(fwd[None], 3, axis=0),
                                     np.repeat(left[None], 3, axis=0),
                                     np.repeat(up[None], 3, axis=0))
        finally:
            bw._metal = True
        torch.testing.assert_close(bm_ret, bt_ret, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
