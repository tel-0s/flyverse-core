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

    def test_sell24_and_sell16_exact_across_tiers_splits_and_escapes(self):
        rng = np.random.default_rng(42)
        rows, cols = 160, 131072
        row_ids, col_ids, vals = [], [], []
        # Row 0: empty (zero-nnz)
        # Row 1: short row with huge column delta (> 65536 up to 131071), |w| > 63 split, negative weights, explicit zero
        for c, w in ((0, 5), (511, -3), (512, 70), (65535, -130), (65536, 1), (131071, -200), (1000, 0)):
            row_ids.append(1); col_ids.append(c); vals.append(w)
        # Row 2: medium row (400 nnz > short_max=256) with |w| > 63 and col >= 65536
        mc = np.sort(rng.choice(cols, size=400, replace=False))
        mw = rng.integers(-150, 151, size=400); mw[mw == 0] = 1
        row_ids.extend([2] * 400); col_ids.extend(mc.tolist()); vals.extend(mw.tolist())
        # Row 3: long row (1800 nnz > med_max=1536) with |w| > 63 and col >= 65536
        lc = np.sort(rng.choice(cols, size=1800, replace=False))
        lw = rng.integers(-120, 121, size=1800); lw[lw == 0] = -1
        row_ids.extend([3] * 1800); col_ids.extend(lc.tolist()); vals.extend(lw.tolist())
        # Rows 4..159: mix of short (odd & even token lengths, local & large deltas) and empty rows
        for r in range(4, rows):
            if r % 11 == 0:
                continue
            k = int(rng.integers(1, 90))
            cs = np.sort(rng.choice(cols, size=k, replace=False))
            ws = rng.integers(-90, 91, size=k); ws[ws == 0] = 2
            row_ids.extend([r] * k); col_ids.extend(cs.tolist()); vals.extend(ws.tolist())

        M_int = sp.csr_matrix((np.asarray(vals, dtype=np.float32), (row_ids, col_ids)), shape=(rows, cols))
        M_int.sum_duplicates(); M_int.sort_indices()
        rscale = rng.uniform(0.01, 0.5, size=rows).astype(np.float32)
        M_ref = (sp.diags(rscale) @ M_int).tocsr()

        x = torch.randn(1, cols, dtype=torch.float32)
        x_mps = x.to("mps")
        for cls in (metal.MetalSELL24, metal.MetalSELL16):
            mat = cls(M_int, rscale, "mps")
            for gain in (1.0, 2.5):
                # Start from a dirty uninitialized buffer to confirm zero-nnz rows are overwritten
                out = torch.full((1, rows), 999.0, dtype=torch.float32, device="mps")
                y = mat.matvec(x_mps, out=out, gain=gain).cpu()
                ref = torch.from_numpy((M_ref @ x.numpy()[0] * gain).astype(np.float32))[None]
                torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-4)

        # Verify MetalSELL16 fused substep matches PyTorch formula over 5 double-buffered substeps
        n_sq = 128
        rr_idx, cc_idx, vv = [], [], []
        for r in range(n_sq):
            if r == 0:
                continue  # empty row must still execute substep
            k = 30 if r > 2 else (40 if r == 1 else 60)
            cs = np.sort(rng.choice(n_sq, size=k, replace=False))
            ws = rng.integers(-80, 81, size=k); ws[ws == 0] = 1
            rr_idx.extend([r] * k); cc_idx.extend(cs.tolist()); vv.extend(ws.tolist())
        M_sq = sp.csr_matrix((np.asarray(vv, dtype=np.float32), (rr_idx, cc_idx)), shape=(n_sq, n_sq))
        rs_sq = rng.uniform(0.02, 0.2, size=n_sq).astype(np.float32)
        M_sq_ref = (sp.diags(rs_sq) @ M_sq).tocsr()
        sell16 = metal.MetalSELL16(M_sq, rs_sq, "mps", short_max=35, med_max=50)
        v0 = torch.randn(1, n_sq, device="mps") * 0.2
        ad0 = torch.rand(1, n_sq, device="mps") * 0.1
        pr0 = torch.randn(1, n_sq, device="mps") * 0.1
        sp0 = torch.randn(1, n_sq, device="mps") * 0.05
        a_v = torch.rand(n_sq, device="mps") * 0.8 + 0.1
        b_v = (torch.rand(n_sq, device="mps") > 0.3).float() * 0.5
        vm, adm = v0.clone(), ad0.clone()
        dr_in = torch.empty_like(vm); dr_out = torch.empty_like(vm)
        metal.optic_dr(vm, b_v, dr_in)
        vt, adt = v0.cpu().clone(), ad0.cpu().clone()
        a_cpu, b_cpu, pr_cpu, sp_cpu = a_v.cpu(), b_v.cpu(), pr0.cpu(), sp0.cpu()
        for _ in range(5):
            sell16.substep(dr_in, vm, adm, dr_out, pr0, sp0, a_v, b_v, 1.0, 1.0, 0.9975)
            dr_in, dr_out = dr_out, dr_in
            dr_t = (vt + b_cpu[None]).clamp(0, 1) - b_cpu[None]
            y_t = torch.from_numpy((M_sq_ref @ dr_t.numpy()[0]).astype(np.float32))[None]
            inp_t = (1.0 * y_t + pr_cpu - 1.0 * adt) + sp_cpu
            vt = inp_t + (vt - inp_t) * a_cpu[None]
            adt = dr_t + (adt - dr_t) * 0.9975
        dr_t_final = (vt + b_cpu[None]).clamp(0, 1) - b_cpu[None]
        torch.testing.assert_close(vm.cpu(), vt, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(adm.cpu(), adt, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dr_in.cpu(), dr_t_final, rtol=1e-4, atol=1e-4)

    def test_parallel_group_means_and_ui_helpers(self):
        rng = np.random.default_rng(9)
        N = 60_000
        rates = torch.from_numpy(rng.uniform(0.0, 100.0, size=(2, N)).astype(np.float32)).to("mps")
        groups = [np.array([], dtype=np.int32), np.array([3], dtype=np.int32),
                  np.arange(0, 50_000, dtype=np.int32), np.arange(10, 1000, 7, dtype=np.int32)]
        ptr = torch.tensor(np.r_[0, np.cumsum([len(g) for g in groups])], dtype=torch.int32, device="mps")
        idx = torch.tensor(np.concatenate(groups), dtype=torch.int32, device="mps")
        got = metal.group_means(ptr, idx, rates, None).cpu().numpy()
        r_np = rates.cpu().numpy()
        for b in range(2):
            for k, g in enumerate(groups):
                want = float(r_np[b, g].mean()) if len(g) else 0.0
                np.testing.assert_allclose(got[b, k], want, rtol=1e-5, atol=1e-5)
        # abs_mean and extract_r16_contrast
        vec = torch.randn(1, 12345, device="mps")
        torch.testing.assert_close(metal.abs_mean(vec).cpu(), vec.abs().mean().reshape(1).cpu(), rtol=1e-5, atol=1e-5)
        c5 = torch.randn(1466 * 5, device="mps")
        torch.testing.assert_close(metal.extract_r16_contrast(c5).cpu(), c5.view(-1, 5)[:, 0].cpu(), rtol=0, atol=0)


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

    def test_compact_b1_lif_grid_stride_delays_and_mutation_fallbacks(self):
        # Test >256 simultaneous spikes (grid-stride scatter_from_list), n_delay=1 and n_delay=4,
        # frozen+pruned compact path vs Torch reference, plus external mutation fallbacks.
        import pandas as pd
        from flyverse.connectome import Connectome
        N = 400
        rng = np.random.default_rng(21)
        rows = rng.integers(0, 300, size=2000)
        cols = rng.integers(0, 300, size=2000)
        W = sp.csr_matrix((rng.integers(1, 15, size=2000).astype(np.float32), (rows, cols)), shape=(N, N))
        nrn = pd.DataFrame({
            "bodyId": np.arange(1, N + 1, dtype=np.int64),
            "type": ["ORN_DM1" if i < 20 else "KC" for i in range(N)],
            "superclass": ["ol_intrinsic" if i >= 300 else "cb_intrinsic" for i in range(N)],
            "nt": ["acetylcholine"] * N,
            "in_syn": np.asarray(abs(W).sum(axis=1)).ravel().astype(np.float32),
            "in_syn_l2": np.sqrt(np.asarray(W.power(2).sum(axis=1)).ravel()).astype(np.float32),
        })
        c = Connectome(nrn, W, {int(b): i for i, b in enumerate(nrn.bodyId)}, dataset="malecns")
        for delay in (0.5, 2.0):
            lp = LIFParams(delay=delay, receptor_model=None)
            bm = Brain(c, lp, device="mps", seed=9, batch=1, metal_kernels=True)
            bt = Brain(c, lp, device="mps", seed=9, batch=1, metal_kernels=False)
            for br in (bm, bt):
                br.record_activity = True
                br.freeze(np.arange(300, N))
                br.prune(np.arange(300, N))
            self.assertTrue(bm._compact_csc_ok and bm._fast_lif_ok)
            # Drive all 300 active cells simultaneously (>256 spikes in one step!)
            for br in (bm, bt):
                br.drive[:, :300] = 20.0
                br.poisson_p[:, :20] = 0.25
                br._poisson_on = True
            bm._ack_active_write("drive")
            bm._ack_active_write("poisson_p")
            bm.step(20); bt.step(20)
            self.assertTrue(bm._compact_synced and bm._fast_lif_ok)
            for name in ("spikes", "spike_counts", "refrac"):
                torch.testing.assert_close(getattr(bm, name), getattr(bt, name), rtol=0, atol=0, msg=name)
            for name in ("v", "g", "rate", "adapt", "res", "spike_buf"):
                torch.testing.assert_close(getattr(bm, name), getattr(bt, name), rtol=1e-5, atol=1e-4, msg=name)
            # External mutation of brain.v must seamlessly fall back and match Torch
            bm.v[0, 5] = -46.0; bt.v[0, 5] = -46.0
            bm.spike_counts.zero_(); bt.spike_counts.zero_()
            bm.step(10); bt.step(10)
            self.assertFalse(bm._fast_lif_ok)
            for name in ("spikes", "spike_counts", "v", "g", "rate", "spike_buf"):
                torch.testing.assert_close(getattr(bm, name), getattr(bt, name), rtol=1e-5, atol=1e-4, msg=name)
            # reset() must re-arm the compact fast path
            bm.reset(); bt.reset()
            self.assertTrue(bm._fast_lif_ok and not bm._compact_synced)

    def test_async_h2d_smell_and_radiance_validation_guard(self):
        # Verify caller mutation of input arrays after non-blocking H2D cannot corrupt GPU inputs,
        # and mutating a trace_retina tensor invalidates _flyverse_valid_radiance.
        w, _ = world.make_room(0)
        dirs_b = np.zeros((10, 7, 3), dtype=np.float32); dirs_b[..., 0] = 1.0
        wts = np.full(7, 1.0 / 7.0, dtype=np.float32)
        rad = w.trace_retina(dirs_b, wts, np.array([-0.5, 0.0, 0.8]),
                             np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        self.assertEqual(getattr(rad, "_flyverse_valid_radiance", None), rad._version)
        # In-place mutation increments _version, invalidating the fast-path tag
        rad[0, 0] = -1.0
        self.assertNotEqual(getattr(rad, "_flyverse_valid_radiance", None), rad._version)
        # Verify FlyBrain._input safely isolates caller numpy buffer mutations
        fb = FlyBrain(graph(), device="mps", batch=1, seed=0)
        hz = np.array([[500.0]], dtype=np.float32)
        fb._input("test_async", np.array([0]), hz)
        hz[...] = 0.0  # immediate overwrite on CPU must not corrupt queued MPS copy
        torch.mps.synchronize()
        self.assertAlmostEqual(float(fb.brain.poisson_p[0, 0].cpu()), 500.0 * fb.brain.p.dt / 1000.0, places=6)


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


@unittest.skipUnless(HAVE, "Metal kernels need an MPS device")
class BiophysicalStackTests(unittest.TestCase):
    def _mono_graph(self):
        import pandas as pd
        import tempfile
        from pathlib import Path
        from flyverse import connectome as cn
        # 12 cells: 0..3 cb_intrinsic (ACh, GABA, DA, OA), 4..5 cb_intrinsic (5HT, ACh target),
        # 6..7 DNa02 L/R, 8..9 DNa03 L/R (descending_neuron), 10 vnc_motor (DLMn), 11 ol_intrinsic (frozen)
        rows = [
            dict(bodyId=1, type="TA", superclass="cb_intrinsic", nt="acetylcholine", somaSide="L"),
            dict(bodyId=2, type="TG", superclass="cb_intrinsic", nt="gaba", somaSide="L"),
            dict(bodyId=3, type="TDA", superclass="cb_intrinsic", nt="dopamine", somaSide="L"),
            dict(bodyId=4, type="TOA", superclass="cb_intrinsic", nt="octopamine", somaSide="L"),
            dict(bodyId=5, type="THT", superclass="cb_intrinsic", nt="serotonin", somaSide="L"),
            dict(bodyId=6, type="POST", superclass="cb_intrinsic", nt="acetylcholine", somaSide="L"),
            dict(bodyId=7, type="DNa02", superclass="descending_neuron", nt="acetylcholine", somaSide="L"),
            dict(bodyId=8, type="DNa02", superclass="descending_neuron", nt="acetylcholine", somaSide="R"),
            dict(bodyId=9, type="DNa03", superclass="descending_neuron", nt="acetylcholine", somaSide="L"),
            dict(bodyId=10, type="DNa03", superclass="descending_neuron", nt="acetylcholine", somaSide="R"),
            dict(bodyId=11, type="DLMn", superclass="vnc_motor", subclass="wm", nt="acetylcholine", somaSide="L"),
            dict(bodyId=12, type="Mi1", superclass="ol_intrinsic", nt="acetylcholine", somaSide="L"),
        ]
        n = pd.DataFrame(rows)
        n["class"] = ""; n["subclass"] = n.get("subclass", pd.Series([""] * len(n))).fillna("")
        n["sign"] = np.array([cn.NT_SIGN[x] for x in n.nt], dtype=np.float32)
        # Edges (post, pre, signed_w, raw_count): monoamine edges carry 0 in W and non-zero raw count
        edges = [
            (5, 0, 25.0, 25.0), (5, 1, -20.0, 20.0),          # E + I onto POST
            (5, 2, 0.0, 30.0), (5, 3, 0.0, 35.0), (5, 4, 0.0, 25.0),   # DA / OA / 5HT onto POST
            (6, 5, 30.0, 30.0), (7, 5, 15.0, 15.0), (8, 5, 25.0, 25.0), (9, 5, 10.0, 10.0),
            (10, 6, 20.0, 20.0), (11, 0, 10.0, 10.0),
        ]
        post = [e[0] for e in edges]; pre = [e[1] for e in edges]
        W = sp.csr_matrix((np.array([e[2] for e in edges], np.float32), (post, pre)), shape=(len(n), len(n)))
        W.sort_indices()
        # Align raw counts with sorted CSR order
        cnt_map = {(e[0], e[1]): e[3] for e in edges}
        coo = W.tocoo()
        counts = np.array([cnt_map[(int(r), int(q))] for r, q in zip(coo.row, coo.col)], dtype=np.float32)
        c = cn.Connectome(n, W, pd.Series(np.arange(len(n)), index=n.bodyId))
        tmp = tempfile.TemporaryDirectory()
        table = Path(tmp.name) / "rec.csv"
        cols = ["malecns_type", "transmitter", "fast_sign", "fast_gain_class", "slow_sign", "slow_gain_class",
                "fast_sign_abs", "fast_gain_class_abs", "slow_sign_abs", "slow_gain_class_abs",
                "fast_sign_nonmda", "fast_gain_class_nonmda", "tier"]
        trows = [
            ["POST", "dopamine", 0, "none", 1, "high", 0, "none", 1, "high", 0, "none", "exact"],
            ["POST", "octopamine", 0, "none", 1, "high", 0, "none", 1, "high", 0, "none", "exact"],
            ["POST", "serotonin", 0, "none", -1, "mid", 0, "none", -1, "mid", 0, "none", "exact"],
        ]
        pd.DataFrame(trows, columns=cols).to_csv(table, index=False)
        rs = cn.receptor_signs(c, table_path=table, net_rule="abs", counts=counts)
        return c, rs, table, tmp

    def test_shunting_split_monoamine_metal_matches_torch_and_oa_preserves_inhibition(self):
        c, rs, table, tmp = self._mono_graph()
        try:
            lp = LIFParams.biophysical(receptor_table=str(table), input_norm_alpha=0.0, path_gain=[],
                                       type_path_gain=[], same_type_gain=1.0, bg_drive_mv=1.8, bg_noise_mv=2.5)
            bm = Brain(c, lp, device="mps", seed=13, batch=1, metal_kernels=True, receptor=rs)
            bt = Brain(c, lp, device="mps", seed=13, batch=1, metal_kernels=False, receptor=rs)
            self.assertTrue(bm.metal and bm._compact_csc_ok and bm._c_mono_ok)
            self.assertFalse(bt.metal)
            for br in (bm, bt):
                br.record_activity = True
                br.freeze([11]); br.prune([11])
                br.set_poisson([0, 1, 2, 3, 4], [250.0, 180.0, 220.0, 260.0, 190.0])
            bm._ack_active_write("poisson_p")
            bm.step(40); bt.step(40)
            self.assertTrue(bm._fast_lif_ok and bm._compact_synced)
            for name in ("spikes", "spike_counts", "refrac"):
                torch.testing.assert_close(getattr(bm, name), getattr(bt, name), rtol=0, atol=0, msg=name)
            for name in ("v", "g", "g_exc", "g_inh", "g_slow", "g_slow_cls", "rate", "adapt", "res", "spike_buf"):
                torch.testing.assert_close(getattr(bm, name), getattr(bt, name), rtol=1e-4, atol=1e-4, msg=name)
            # Central-brain bg_scope leaves vnc_motor (cell 10) untouched by bg_drive/bg_noise
            self.assertEqual(float(bm._bg_mask[10]), 0.0)
            self.assertEqual(float(bm._bg_mask[5]), 1.0)
            # OA modulates excitatory conductance ONLY: with pure inhibition and high OA, membrane stays hyperpolarized
            bm.reset(); bt.reset()
            self.assertTrue(bm._fast_lif_ok and not bm._compact_synced)
            self.assertEqual(float(bm.g_exc.abs().sum() + bm.g_inh.abs().sum()), 0.0)
            idx_oa = bm.slow_classes.index("octopamine")
            for br in (bm, bt):
                br.g_inh[0, 5] = 0.8
                br.g_slow_cls[idx_oa, 0, 5] = 5.0
                br.g_slow[0, 5] = 5.0
            bm.step(5); bt.step(5)
            # External edit invalidated compact fast path and fell back cleanly matching Torch
            self.assertFalse(bm._fast_lif_ok)
            self.assertLess(float(bm.v[0, 5]), lp.v_rest + lp.bg_drive_mv)
            torch.testing.assert_close(bm.v, bt.v, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(bm.g_inh, bt.g_inh, rtol=1e-5, atol=1e-5)
            # FlyBrain state_dict / load_state_dict round-trip for biophysical LIFParams
            fb = FlyBrain(c, device="mps", seed=7, lif_params=lp, optic=None)
            fb.brain.set_poisson([0, 2, 3], 200.0)
            fb.step(10.0)
            saved = fb.state_dict()
            self.assertIn("g_exc", saved["brain"]); self.assertIn("g_inh", saved["brain"])
            fb.step(10.0); expected = fb.brain.v.clone()
            fb.load_state_dict(saved); fb.step(10.0)
            torch.testing.assert_close(fb.brain.v, expected, rtol=1e-5, atol=1e-5)
        finally:
            tmp.cleanup()

    def test_steering_pool_readout_and_locomotion_sign(self):
        from flyverse import body, motor
        c, _, _, tmp = self._mono_graph()
        try:
            sg = motor.steering_groups(c, allow_missing_vnc=True)
            b = Brain(c, LIFParams(receptor_model=None), device="mps", seed=0)
            b.rate[0, 6] = 20.0   # DNa02_L
            b.rate[0, 7] = 5.0    # DNa02_R
            b.rate[0, 8] = 16.0   # DNa03_L
            b.rate[0, 9] = 4.0    # DNa03_R
            st = motor.read_steering(b, sg)
            self.assertAlmostEqual(st["DNa02"][0], 20.0, places=5)
            self.assertAlmostEqual(st["DNa02"][1], 5.0, places=5)
            self.assertAlmostEqual(st["DNa03"][0], 16.0, places=5)
            self.assertAlmostEqual(st["DNa03"][1], 4.0, places=5)
            loco_raw = body.Locomotion()
            loco_pool = body.Locomotion(use_steering_pool=True)
            mr = motor.read_motor(b, motor.motor_groups(c, allow_missing_vnc=True), motor.wing_groups(c, allow_missing_vnc=True))
            mr2, st2 = motor.read_motor_and_steering(b, motor.motor_groups(c, allow_missing_vnc=True),
                                                     motor.wing_groups(c, allow_missing_vnc=True), sg)
            self.assertEqual(mr, mr2)
            for k in st:
                np.testing.assert_allclose(st[k], st2[k], rtol=1e-5, atol=1e-5)
            cmd_raw = loco_raw.readout(mr)
            cmd_pool = loco_pool.readout(mr, steering=st)
            self.assertNotIn("steer_pool", cmd_raw["rates"])
            self.assertIn("steer_pool", cmd_pool["rates"])
            # L > R => positive (left) yaw, stronger when DNa03_L also fires
            self.assertGreater(cmd_pool["yaw"], 0.0)
            want_pool = 0.40 * (20.0 - 5.0) + 0.25 * (16.0 - 4.0)
            self.assertAlmostEqual(cmd_pool["rates"]["steer_pool"], want_pool, places=5)
        finally:
            tmp.cleanup()

    def test_optic_half_integer_sell16_parity(self):
        from flyverse.optic import _try_sell16
        rng = np.random.default_rng(55)
        rows, cols = 400, 400
        # 75,000 draws -> >55,000 unique half-integer scaled entries (mimicking receptor_gain 0.5 / 1.0 / 1.5)
        r = rng.integers(0, rows, size=75_000)
        q = rng.integers(0, cols, size=75_000)
        rs = rng.uniform(0.01, 0.1, size=rows).astype(np.float32)
        half_w = rng.choice([-1.5, -1.0, -0.5, 0.5, 1.0, 1.5], size=75_000).astype(np.float32)
        M = sp.csr_matrix((half_w * rs[r], (r, q)), shape=(rows, cols), dtype=np.float32)
        M.sum_duplicates(); M.sort_indices()
        # Re-normalize after sum_duplicates so entries are exact half-integers * rs[row]
        rid = np.repeat(np.arange(rows, dtype=np.int32), np.diff(M.indptr))
        M.data = (np.rint(M.data / (0.5 * rs[rid])) * 0.5 * rs[rid]).astype(np.float32)
        sell = _try_sell16(M, rs, "mps")
        self.assertIsNotNone(sell)
        x = torch.randn(1, cols, dtype=torch.float32)
        y = sell.matvec(x.to("mps")).cpu()
        ref = torch.from_numpy((M @ x.numpy()[0]).astype(np.float32))[None]
        torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
