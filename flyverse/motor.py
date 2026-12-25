"""Named neural readouts. Rates are Hz; no behavioral gains or world geometry live here."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import numpy as np
from .connectome import Connectome, NotAvailable

@dataclass
class MotorGroups:
    fwd_dn: np.ndarray
    back_dn: np.ndarray
    turn_L: np.ndarray
    turn_R: np.ndarray
    opto_L: np.ndarray
    opto_R: np.ndarray
    wind_ipsi_L: np.ndarray     # DNp18 (+ DNge016, DNge175, DNg05_a, DNp19): fire on the side the wind comes from
    wind_ipsi_R: np.ndarray
    wind_contra_L: np.ndarray   # DNp33, DNg99: fire on the side away from the wind
    wind_contra_R: np.ndarray
    pn: np.ndarray              # antennal-lobe projection neurons: the odour signal that gates upwind turning
    leg_L: np.ndarray
    leg_R: np.ndarray
    proboscis: np.ndarray
    names: dict = field(default_factory=dict)
    pn_glom: np.ndarray = None  # glomerulus id of each PN
    pn_names: np.ndarray = None
    lh_odour: dict = None       # channel -> lateral-horn cell indices (LH_ODOUR_CHANNELS)


# Lateral-horn populations that report fruit odours in the model, found by screening every LH / MB-output / DN
# type at fruit and plume-free sites with heading-matched controls (NOTES, session 8). The LH is odour-tuned:
# the mixed-fruit table (blueberries dominant) selected one set (~23 Hz next to fruit, ~5 plume-free), a lone
# apple another (LHPD4d1 20.6 Hz at 8 cm, 12.5 at 40 cm, 3.4 plume-free -- graded with distance). Each is a
# channel with its own baseline; a gate reads the strongest. LHPD5c1 appears in both.
LH_ODOUR_CHANNELS = {
    "berry": ["LHPD4d2_b", "LHPD4a2", "LHAV3k1", "LHAV3h1", "LHPD5c1", "LHAD1f2"],
    "apple": ["LHPD4d1", "LHAV4a1_a", "LHAV4a1_b", "LHCENT12_a", "LHPD2a1"],
}
LH_ODOUR_TYPES = LH_ODOUR_CHANNELS["berry"]      # backwards compatibility


def motor_groups(c: Connectome, *, allow_missing_vnc=False) -> MotorGroups:
    if not allow_missing_vnc:
        c.require("vnc")
    fwd_types = ["DNp09", "DNa01", "DNa03", "DNb01", "DNa04"]
    g = MotorGroups(
        fwd_dn=c.select(type=fwd_types),
        back_dn=c.select(type="MDN"),
        turn_L=c.select(type="DNa02", somaSide="L"),
        turn_R=c.select(type="DNa02", somaSide="R"),
        # optomotor: the populations whose L - R flips sign under sustained imposed yaw (scripts/screen_rotation.py):
        # HSN / HSE (the horizontal-system tangential cells) and DNp20. DNp04 + LPT27/30, used until session 8,
        # do not flip (d' 0.1-0.5) and are driven by walking instead.
        opto_L=c.select(type=["DNp20", "HSN", "HSE"], somaSide="L"),
        opto_R=c.select(type=["DNp20", "HSN", "HSE"], somaSide="R"),
        wind_ipsi_L=c.select(type=["DNp18", "DNge016", "DNge175", "DNg05_a", "DNp19"], somaSide="L"),
        wind_ipsi_R=c.select(type=["DNp18", "DNge016", "DNge175", "DNg05_a", "DNp19"], somaSide="R"),
        wind_contra_L=c.select(type=["DNp33", "DNg99"], somaSide="L"),
        wind_contra_R=c.select(type=["DNp33", "DNg99"], somaSide="R"),
        # uniglomerular PNs only: the multiglomerular M_ types (275 cells, many GABAergic) are not a glomerulus
        # and burst to 150 Hz from antennal-lobe activity alone
        pn=c.select(type="~^(?!M_)[^_]+_(l2PN|adPN|lPN|lvPN|ilPN|ivPN|vPN)"),
        leg_L=c.select(superclass="vnc_motor", subclass=["fl", "ml", "hl"], somaSide="L"),
        leg_R=c.select(superclass="vnc_motor", subclass=["fl", "ml", "hl"], somaSide="R"),
        proboscis=c.select(type="MN9"),
    )
    gl = np.array([t.split("_")[0] for t in c.neurons.type.to_numpy()[g.pn]])
    g.pn_names, g.pn_glom = np.unique(gl, return_inverse=True)
    g.lh_odour = {name: c.select(type=types) for name, types in LH_ODOUR_CHANNELS.items()}
    g.names = {"fwd_dn": fwd_types, "back_dn": ["MDN"], "turn": ["DNa02 L/R"], "opto": ["DNp20, HSN, HSE L/R"], "leg": ["leg MNs L/R"], "proboscis": ["MN9"]}
    return g


@dataclass
class WingGroups:
    gf: np.ndarray          # giant fibre DNp01 (escape takeoff)
    ttm: np.ndarray         # TTMn: tergotrochanteral "jump" muscle motor neurons
    power: np.ndarray       # DLMn + DVMn: indirect flight power muscles (wingbeat)
    steer_L: np.ndarray     # direct steering muscle MNs (b1-3, i1-2, iii1/3, hg1-4, ps1-2, tp1-2, tpn) left
    steer_R: np.ndarray
    haltere: np.ndarray


STEERING_MN_TYPES = "~^(b[123]|i[12]|iii[13]|hg[1-4]|ps[12]|tp[12]|tpn) MN$"   # MaleCNS names; other releases alias into them
POWER_MN_TYPES = "~^(DLMn|DVMn)"


def _no_silent_empty_wing_group(c: Connectome, wm, **groups) -> None:
    """A wing group that is empty while the graph carries wing motor neurons whose type names this selection does not
    recognise is a type-vocabulary mismatch, not an absent population: raise rather than read zero rates for it
    (CONNECTOME_BACKENDS_SPEC section 2.3, "rather than a silent empty group"; connectome_backends_review B1 --
    BANC v888 names the steering and power MNs without the MaleCNS ' MN' / 'DLMn' notation, so both groups came back
    empty and `read_motor` reported zero wing rates on a graph that has every one of those cells). Graphs with no
    `vnc_motor`/`wm` cells at all (the synthetic test graphs, small subsets, FAFB) are not this case and pass."""
    if not len(wm):
        return
    known = np.unique(np.concatenate([np.intersect1d(g, wm) for g in groups.values()] or [np.empty(0, np.int64)]))
    unnamed = np.setdiff1d(wm, known)
    if not len(unnamed):
        return
    for name, idx in groups.items():
        if len(idx):
            continue
        names = sorted(set(c.neurons.type.fillna("?").to_numpy()[unnamed].tolist()))
        raise NotAvailable(
            f"dataset {c.dataset} has no {name} wing motor neurons under the MaleCNS type names: "
            f"{len(unnamed)} of {len(wm)} vnc_motor/wm cells carry type names this selection does not recognise "
            f"({', '.join(names[:8])}{', ...' if len(names) > 8 else ''}). Map them to their MaleCNS type names in "
            "flyverse/data/type_aliases.csv (CONNECTOME_BACKENDS_SPEC section 3); never by a regex here.")


def wing_groups(c: Connectome, *, allow_missing_vnc=False) -> WingGroups:
    if not allow_missing_vnc:
        c.require("vnc")
    wm = c.select(superclass="vnc_motor", subclass="wm")
    steer = c.select(superclass="vnc_motor", subclass="wm", type=STEERING_MN_TYPES)
    power = c.select(type=POWER_MN_TYPES)
    _no_silent_empty_wing_group(c, wm, steering=steer, power=power)
    side = c.neurons.somaSide.to_numpy()
    return WingGroups(
        gf=c.select(type="DNp01"),
        ttm=c.select(type="TTMn"),
        power=power,
        steer_L=steer[side[steer] == "L"], steer_R=steer[side[steer] == "R"],
        haltere=c.select(superclass="vnc_motor", subclass="hm"),
    )


def haltere_side_groups(c: Connectome) -> dict:
    """The haltere motor-neuron group (WingGroups.haltere: superclass vnc_motor, subclass hm) split by somaSide, for the
    opt-in side-split readout `read_haltere_sides`. On the shipped cache 16 cells = 8 L / 8 R (hi2 MN x2 per side,
    MNhm42, MNhm03, hDVM MN, MNhm43, hi1 MN, hiii2 MN x1 per side); every instance carries an _L / _R suffix and
    somaSide agrees. Cells without a side are in neither group (reported as `unsided`)."""
    c.require("vnc")
    h = c.select(superclass="vnc_motor", subclass="hm")
    side = c.neurons.somaSide.fillna("").to_numpy()[h]
    return {"L": h[side == "L"], "R": h[side == "R"], "unsided": h[(side != "L") & (side != "R")]}


def read_haltere_sides(brain, groups: dict):
    """Opt-in side-split haltere MN readout: (haltere_L, haltere_R), each the mean `rate` of the side's cells -- scalars
    for B = 1, (B,) arrays otherwise -- read from the brain's current rate tensor, i.e. the same quantity
    `read_motor`'s `MotorRates.haltere` averages over both sides. It lives beside `MotorRates` rather than on it:
    `MotorRates` is hashed field-by-field by tests/test_bit_identity.py's golden, so a new field there would move the
    recorded digest of the shipped path (an owner decision); this function touches nothing unless called."""
    import torch
    out = []
    for s in ("L", "R"):
        idx = np.asarray(groups[s])
        if not len(idx):
            v = torch.zeros(brain.B, dtype=brain.rate.dtype, device=brain.rate.device)
        else:
            v = brain.rate[:, brain._idx(idx)].mean(dim=1)
        v = v.detach().cpu().numpy()
        out.append(float(v[0]) if brain.B == 1 else v.copy())
    return tuple(out)


# 2026 hierarchical steering DN pool (Feng et al., bioRxiv 2026; Liao et al. 2026; Rayshubskiy et al., Neuron 2025;
# Yang et al., Cell 2024). All 5 populations share identical sign convention (somaSide L > R => left turn, +yaw).
STEERING_DN_TYPES = ("DNa02", "DNa01", "DNa03", "DNa11", "DNg13")
STEERING_DN_WEIGHTS = (0.40, 0.20, 0.25, 0.20, 0.15)


def steering_groups(c: Connectome, *, allow_missing_vnc: bool = False) -> dict:
    """Opt-in 5-DN hierarchical steering groups split by somaSide, for `read_steering`."""
    if not allow_missing_vnc:
        c.require("vnc")
    return {
        "L": {t: c.select(type=t, somaSide="L") for t in STEERING_DN_TYPES},
        "R": {t: c.select(type=t, somaSide="R") for t in STEERING_DN_TYPES},
    }


def read_steering(brain, groups: dict) -> dict:
    """Opt-in hierarchical steering DN readout: {type_name: (rate_L, rate_R)} in Hz (scalars for B=1, (B,) otherwise).
    Lives beside `MotorRates` so `MotorRates` fields and tests/test_bit_identity.py stay untouched."""
    import torch
    names = tuple(groups["L"].keys())
    raw = [np.asarray(groups[side][t], dtype=np.int64) for side in ("L", "R") for t in names]
    key = (names, tuple((a.shape, a.tobytes()) for a in raw))
    cached = getattr(brain, "_steering_idx_cache", None)
    if cached is None or cached[0] != key:
        counts = [len(a) for a in raw]
        flat = np.concatenate(raw) if sum(counts) else np.empty(0, dtype=np.int64)
        idx_t = torch.as_tensor(flat, device=brain.device, dtype=torch.long) if len(flat) else None
        slices = []
        pos = 0
        for cnt in counts:
            slices.append((pos, pos + cnt))
            pos += cnt
        brain._steering_idx_cache = (key, idx_t, slices, names)
    _, idx_t, slices, names = brain._steering_idx_cache
    if idx_t is None:
        z = 0.0 if brain.B == 1 else np.zeros(brain.B, dtype=np.float32)
        return {t: (z, z.copy() if isinstance(z, np.ndarray) else z) for t in names}
    vals = brain.rate[:, idx_t].detach().cpu().numpy()
    b1 = brain.B == 1
    n_t = len(names)
    out = {}
    for i, t in enumerate(names):
        sL, eL = slices[i]
        sR, eR = slices[n_t + i]
        vL = vals[:, sL:eL].mean(axis=1) if eL > sL else np.zeros(brain.B, dtype=np.float32)
        vR = vals[:, sR:eR].mean(axis=1) if eR > sR else np.zeros(brain.B, dtype=np.float32)
        out[t] = (float(vL[0]), float(vR[0])) if b1 else (vL.copy(), vR.copy())
    return out


@dataclass(frozen=True)
class MotorRates:
    """Independent CPU snapshot: scalars for B=1, arrays (B,) otherwise. Missing groups read zero."""
    fwd_dn: float | np.ndarray = 0.0
    back_dn: float | np.ndarray = 0.0
    turn_L: float | np.ndarray = 0.0
    turn_R: float | np.ndarray = 0.0
    opto_L: float | np.ndarray = 0.0
    opto_R: float | np.ndarray = 0.0
    wind_ipsi_L: float | np.ndarray = 0.0
    wind_ipsi_R: float | np.ndarray = 0.0
    wind_contra_L: float | np.ndarray = 0.0
    wind_contra_R: float | np.ndarray = 0.0
    leg_L: float | np.ndarray = 0.0
    leg_R: float | np.ndarray = 0.0
    proboscis: float | np.ndarray = 0.0
    gf: float | np.ndarray = 0.0
    ttm: float | np.ndarray = 0.0
    power: float | np.ndarray = 0.0
    steer_L: float | np.ndarray = 0.0
    steer_R: float | np.ndarray = 0.0
    haltere: float | np.ndarray = 0.0
    lh_odour: dict = field(default_factory=dict)         # channel -> mean rate (Hz) of its LH population
    pn_glomeruli: dict = field(default_factory=dict)
    pn_glom_cells: dict = field(default_factory=dict)   # PNs per glomerulus (the PN gate ignores tiny ones)
    time_ms: float = 0.0

    def row(self, index: int = 0) -> MotorRates:
        arrays = [getattr(self, f.name) for f in fields(self) if isinstance(getattr(self, f.name), np.ndarray)]
        arrays += [v for v in self.pn_glomeruli.values() if isinstance(v, np.ndarray)]
        batch = len(arrays[0]) if arrays else 1
        if index < 0 or index >= batch:
            raise IndexError(index)
        def at(value):
            if np.isscalar(value):
                return value
            return float(value[index])
        return MotorRates(**{f.name: ({k: at(v) for k, v in self.pn_glomeruli.items()}
                            if f.name == "pn_glomeruli" else self.time_ms if f.name == "time_ms"
                            else dict(self.pn_glom_cells) if f.name == "pn_glom_cells"
                            else {k: at(v) for k, v in self.lh_odour.items()} if f.name == "lh_odour"
                            else at(getattr(self, f.name))) for f in fields(self)})


def read_motor(brain, groups: MotorGroups | None = None, wings: WingGroups | None = None) -> MotorRates:
    """Gather every readout from one rate snapshot, including batched brains."""
    groups = groups if groups is not None else motor_groups(brain.c)
    wings = wings if wings is not None else wing_groups(brain.c)
    if getattr(brain, "cuda", False) or getattr(brain, "metal", False):
        return _read_cuda_motor(brain, groups, wings)
    rates = brain.rate_np()[None] if brain.B == 1 else brain.rate.detach().cpu().numpy()

    def scalar_or_batch(value):
        return float(value[0]) if brain.B == 1 else value.copy()

    def mean(idx):
        return scalar_or_batch(rates[:, idx].mean(axis=1) if len(idx) else np.zeros(brain.B))

    values = {name: mean(getattr(groups, name)) for name in (
        "fwd_dn", "back_dn", "turn_L", "turn_R", "opto_L", "opto_R", "wind_ipsi_L", "wind_ipsi_R",
        "wind_contra_L", "wind_contra_R", "leg_L", "leg_R", "proboscis")}
    values.update({f.name: mean(getattr(wings, f.name)) for f in fields(wings)})
    values["lh_odour"] = {name: mean(idx) for name, idx in (groups.lh_odour or {}).items()}
    gloms = groups.pn_names
    pn = rates[:, groups.pn]
    if len(gloms):
        counts = np.bincount(groups.pn_glom)
        means = np.stack([np.bincount(groups.pn_glom, weights=row) / np.maximum(counts, 1) for row in pn])
        values["pn_glomeruli"] = {name: scalar_or_batch(means[:, i]) for i, name in enumerate(gloms)}
        values["pn_glom_cells"] = {name: int(counts[i]) for i, name in enumerate(gloms)}
    return MotorRates(**values, time_ms=brain.t)


_MOTOR_FIELDS = ("fwd_dn", "back_dn", "turn_L", "turn_R", "opto_L", "opto_R", "wind_ipsi_L", "wind_ipsi_R",
                 "wind_contra_L", "wind_contra_R", "leg_L", "leg_R", "proboscis")
_WING_FIELDS = tuple(f.name for f in fields(WingGroups))


def read_motor_and_steering(brain, groups: MotorGroups | None = None, wings: WingGroups | None = None,
                            steering: dict | None = None) -> tuple[MotorRates, dict | None]:
    """Gather MotorRates and optional 5-DN steering rates in a single GPU reduction/sync when on Metal/CUDA."""
    if steering is None:
        return read_motor(brain, groups, wings), None
    groups = groups if groups is not None else motor_groups(brain.c)
    wings = wings if wings is not None else wing_groups(brain.c)
    if getattr(brain, "cuda", False) or getattr(brain, "metal", False):
        return _read_cuda_motor(brain, groups, wings, steering=steering)
    return read_motor(brain, groups, wings), read_steering(brain, steering)


def _read_cuda_motor(brain, groups, wings, steering: dict | None = None):
    """One small GPU reduction and one transfer; full rates stay at diagnostic cadence."""
    import torch
    from . import cuda, metal
    channels = list((groups.lh_odour or {}).items())                 # per-channel LH populations (LH_ODOUR_CHANNELS)
    raw = [np.asarray(getattr(groups, name)) for name in _MOTOR_FIELDS]
    raw += [np.asarray(getattr(wings, name)) for name in _WING_FIELDS]
    raw += [np.asarray(idx) for _, idx in channels]
    steer_names = tuple(steering["L"].keys()) if steering is not None else ()
    steer_raw = ([np.asarray(steering[side][t]) for side in ("L", "R") for t in steer_names]
                 if steering is not None else [])
    gloms = groups.pn_names
    pn_arr = np.asarray(groups.pn)
    pn_glom_arr = np.asarray(groups.pn_glom) if groups.pn_glom is not None else np.empty(0, dtype=np.int64)
    gloms_key = tuple(gloms.tolist()) if len(gloms) else ()
    # Selectors are public and may be edited by experiments. Hash raw selector bytes + shape + dtype so edits
    # (including in-place writes) immediately rebuild the packed index table without re-splitting PN glomeruli per frame.
    key = (tuple((a.dtype.str, a.shape, a.tobytes()) for a in raw),
           tuple(ch for ch, _ in channels),
           steer_names,
           tuple((a.dtype.str, a.shape, a.tobytes()) for a in steer_raw),
           (pn_arr.dtype.str, pn_arr.shape, pn_arr.tobytes()),
           (pn_glom_arr.dtype.str, pn_glom_arr.shape, pn_glom_arr.tobytes()),
           gloms_key)
    cached = getattr(brain, "_cuda_motor_groups", None)
    if cached is None or cached[0] != key:
        indices = list(raw)
        if len(gloms):
            if pn_glom_arr.size == pn_arr.size and (not pn_glom_arr.size or (int(pn_glom_arr.min()) >= 0 and int(pn_glom_arr.max()) < len(gloms))):
                order = np.argsort(pn_glom_arr, kind="stable")
                counts = np.bincount(pn_glom_arr, minlength=len(gloms))
                pn_groups = np.split(pn_arr[order], np.cumsum(counts[:-1])) if len(gloms) > 1 else [pn_arr[order]]
            else:
                pn_groups = [pn_arr[pn_glom_arr == i] for i in range(len(gloms))]
                counts = [len(g) for g in pn_groups]
            indices.extend(pn_groups)
            pn_cells = {name: int(counts[i]) for i, name in enumerate(gloms)}
        else:
            pn_cells = {}
        if steer_raw:
            indices.extend(steer_raw)
        if any(idx.ndim != 1 or (idx.size and (not np.issubdtype(idx.dtype, np.integer) or
                (idx < 0).any() or (idx >= brain.n).any())) for idx in indices):
            raise ValueError("motor groups must be vectors of connectome indices")
        indices = [idx.astype(np.int32, copy=False) for idx in indices]
        flat = np.concatenate(indices)
        ptr = torch.tensor(np.r_[0, np.cumsum([len(idx) for idx in indices])], device=brain.device, dtype=torch.int32)
        idx = torch.tensor(flat, device=brain.device, dtype=torch.int32)
        base_names = _MOTOR_FIELDS + _WING_FIELDS
        ch_names = tuple(ch for ch, _ in channels)
        brain._cuda_motor_groups = (key, ptr, idx, base_names, ch_names, gloms_key, pn_cells, steer_names)
    _, ptr, idx, base_names, ch_names, gloms_key, pn_cells, steer_names = brain._cuda_motor_groups
    backend = cuda if getattr(brain, "cuda", False) else metal
    means = backend.group_means(ptr, idx, brain.rate, brain.spikes).cpu().numpy()
    brain._cuda_spike_total = ((brain.step_count, brain.t, brain.spikes._version), means[:, -1].copy())
    b1 = brain.B == 1
    row0 = means[0] if b1 else None
    n_base = len(base_names)
    n_ch = len(ch_names)
    n_gl = len(gloms_key)
    if b1:
        values = {name: float(row0[i]) for i, name in enumerate(base_names)}
        values["lh_odour"] = {ch: float(row0[n_base + i]) for i, ch in enumerate(ch_names)}
        values["pn_glomeruli"] = {g: float(row0[n_base + n_ch + i]) for i, g in enumerate(gloms_key)}
    else:
        values = {name: means[:, i].copy() for i, name in enumerate(base_names)}
        values["lh_odour"] = {ch: means[:, n_base + i].copy() for i, ch in enumerate(ch_names)}
        values["pn_glomeruli"] = {g: means[:, n_base + n_ch + i].copy() for i, g in enumerate(gloms_key)}
    values["pn_glom_cells"] = dict(pn_cells)
    mr = MotorRates(**values, time_ms=brain.t)
    if steering is None:
        return mr
    off = n_base + n_ch + n_gl
    n_st = len(steer_names)
    if b1:
        st_out = {t: (float(row0[off + i]), float(row0[off + n_st + i])) for i, t in enumerate(steer_names)}
    else:
        st_out = {t: (means[:, off + i].copy(), means[:, off + n_st + i].copy()) for i, t in enumerate(steer_names)}
    return mr, st_out
