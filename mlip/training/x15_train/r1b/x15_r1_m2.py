"""X15 R1: M2 layer losses, convention (A) (protocol section 15, user 2026-10-19 "用(A)，开始R1吧").

No mace-scf source is edited; everything here is a monkeypatch / registered loss used by train_r1.py.
Requires x15_patches (M1, data patch, layer_dz, weighted_mse_layer_charge) to be importable.

Definitions
-----------
Layers from molID (cation layer La/Ca/O/F = 0, anion layer Fe/As = 1). For atom i in layer l of a graph,
r_i = minimum-image z offset from the layer centre (x15_patches.layer_dz: mean of the layer's min-image z).
SPATIAL half-layer moments of the model's Gaussian multipoles (sigma = 1.5 A), cut at the layer centre:
    M_up(l) = sum_i q_i [r_i Phi(r_i/s) + s phi(r_i/s)] + d_z,i Phi(r_i/s)
    M_lo(l) = sum_i q_i [r_i Phi(-r_i/s) - s phi(r_i/s)] + d_z,i Phi(-r_i/s)
(Phi/phi standard normal CDF/PDF; M_up + M_lo = sum q r + d_z.) d_z = density_coefficients[:, 2] (e3nn (y,z,x);
F1 calibration: physical dipole per unit coefficient cD = 1.003).
INDUCED moments (option (a)): M_ind = M(stack) - M(isolated cation layer) - M(isolated anion layer); the three
graphs are in the same batch and the same forward pass, so gradients flow through all three.
Per-gap pair (the cell has two equal gaps; cation upper half faces anion lower half, anion upper faces the
periodic image of the cation lower half):
    P_A = M_ind,cat,up + M_ind,an,lo ,   P_B = -(M_ind,an,up + M_ind,cat,lo)
Label (DFT, X4 Q_ind/delta_ind, values copied from eval_r0.py QIND/DIND):
    P_ref = (Q_ind / 2) (h_c + h_a + delta_ind),  h_c/h_a = half thickness of the cation/anion layer (outer
    atomic plane to layer centre) from the stack geometry. Equivalent to Delta phi_ind = Q_ind (g - delta_ind)/(2 eps0 A).
Losses (registered in mace_scf loss._LOSS_FUNCTIONS):
  "layer_charge"       (x15_patches, unchanged) per labelled stack sum_l (Q_l - Qref_l)^2, Qref = [Q_ind, -Q_ind]
  "layer_pair_moment"  per labelled stack (P_A - P_ref)^2 + (P_B - P_ref)^2   (units (e A)^2)
Both: mean over the graphs of the batch of weight * per-config value (weight 0 for every non-labelled graph).
"""
import json
import logging
import math

import numpy as np
import torch
from mace.tools.scatter import scatter_sum

import x15_patches as P
import mace_scf.electrostatics.loss as LOSS
import mace_scf.data.new_atomic_data as NAD

SIGMA = 1.5
LABELS = {}          # name -> dict (filled by load_labels)
ROLE = {"none": 0, "stack": 1, "iso_cation": 2, "iso_anion": 3}
STATE = {"training_step": False, "skipped_eval_stacks": 0}
RECORD = []          # per training step: per-stack diagnostics (filled while STATE["training_step"])


def load_labels(path):
    """m2_labels.json from build_m2_labels.py: {stacks: {name: {...}}}"""
    lab = json.load(open(path))
    LABELS.clear()
    for gid, (name, s) in enumerate(sorted(lab["stacks"].items())):
        LABELS[name] = dict(role=ROLE["stack"], group=gid, Q=s["Q_ind"], P=s["P_ref"], name=name)
        LABELS[s["iso_cation"]] = dict(role=ROLE["iso_cation"], group=gid, name=s["iso_cation"])
        LABELS[s["iso_anion"]] = dict(role=ROLE["iso_anion"], group=gid, name=s["iso_anion"])
    return lab


GROUP_NAME = lambda gid: next(v["name"] for v in LABELS.values() if v["group"] == gid and v["role"] == ROLE["stack"])


# ----------------------------------------------------------------------------- data path
def _from_config_r1(cls, config, *args, **kwargs):
    d = P._from_config_with_layer_refs(cls, config, *args, **kwargs)
    dt = torch.get_default_dtype()
    name = config.properties.get("x15_name")
    lab = LABELS.get(name) if name is not None else None
    role, group, Pref, pw = 0, -1, 0.0, 0.0
    d.layer_ref_weight = torch.tensor(0.0, dtype=dt)             # R1: layer refs ONLY from the label table
    d.layer_charge_ref = torch.zeros((1, P.M2_CONFIG["num_layers"]), dtype=dt)
    if lab is not None:
        role, group = lab["role"], lab["group"]
        if role == ROLE["stack"]:
            d.layer_charge_ref = torch.tensor([[lab["Q"], -lab["Q"]]], dtype=dt)
            d.layer_ref_weight = torch.tensor(1.0, dtype=dt)
            Pref, pw = lab["P"], 1.0
    d.m2_role = torch.tensor(float(role), dtype=dt)
    d.m2_group = torch.tensor(float(group), dtype=dt)
    d.m2_pair_ref = torch.tensor(float(Pref), dtype=dt)
    d.m2_pair_weight = torch.tensor(float(pw), dtype=dt)
    return d


def apply_data_patch_r1():
    NAD.ExtAtomicData.from_config = classmethod(_from_config_r1)


# ----------------------------------------------------------------------------- spatial half moments
def spatial_half_moments(ref, density, sigma=SIGMA):
    """[n_graphs, 2L], order [l0_lo, l0_up, l1_lo, l1_up], spatial cut at each layer centre."""
    gl, L = P._layer_index(ref)
    num_graphs = ref["ptr"].numel() - 1
    r = P.layer_dz(ref)
    t = r / sigma
    Phi = 0.5 * (1.0 + torch.erf(t / math.sqrt(2.0)))
    phi = torch.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)
    q, dz = density[:, 0], density[:, 2]
    up = q * (r * Phi + sigma * phi) + dz * Phi
    lo = q * (r * (1.0 - Phi) - sigma * phi) + dz * (1.0 - Phi)
    lo = scatter_sum(lo, gl, dim=0, dim_size=num_graphs * L).view(num_graphs, L)
    up = scatter_sum(up, gl, dim=0, dim_size=num_graphs * L).view(num_graphs, L)
    return torch.stack([lo, up], dim=-1).view(num_graphs, 2 * L)


def induced_pairs(ref, density):
    """returns (stack_rows, P_A, P_B, M_all) for the weighted stacks of the batch whose partners are present."""
    M = spatial_half_moments(ref, density)
    G = M.shape[0]
    role = ref["m2_role"].view(-1).round().long()
    grp = ref["m2_group"].view(-1).round().long()
    w = ref["m2_pair_weight"].view(-1)
    rows, A = [], []
    for s in range(G):
        if role[s] != ROLE["stack"] or w[s] <= 0:
            continue
        cat = [j for j in range(G) if grp[j] == grp[s] and role[j] == ROLE["iso_cation"]]
        an = [j for j in range(G) if grp[j] == grp[s] and role[j] == ROLE["iso_anion"]]
        if len(cat) != 1 or len(an) != 1:
            if STATE["training_step"]:
                raise RuntimeError(f"X15 M2: labelled stack (group {int(grp[s])}) without exactly one isolated cation and "
                                   f"anion partner in the training batch (found {len(cat)}, {len(an)})")
            STATE["skipped_eval_stacks"] += 1
            continue
        a = torch.zeros(G, dtype=M.dtype, device=M.device)
        a[s] = 1.0; a[cat[0]] = -1.0; a[an[0]] = -1.0
        rows.append(s); A.append(a)
    if not rows:
        return [], None, None, M
    Mi = torch.stack(A) @ M                                   # [n_stacks, 4]
    PA = Mi[:, 1] + Mi[:, 2]
    PB = -(Mi[:, 3] + Mi[:, 0])
    return rows, PA, PB, M


def weighted_mse_layer_pair_moment(ref, pred):
    dens = pred["density_coefficients"]
    G = ref["ptr"].numel() - 1
    w_all = ref["weight"].view(-1) * ref["m2_pair_weight"].view(-1)
    P._check_molid(ref, w_all)
    rows, PA, PB, _ = induced_pairs(ref, dens)
    if not rows:
        return torch.zeros((), dtype=dens.dtype, device=dens.device)
    idx = torch.tensor(rows, device=dens.device)
    Pref = ref["m2_pair_ref"].view(-1)[idx]
    per = (PA - Pref) ** 2 + (PB - Pref) ** 2
    if STATE["training_step"]:
        Q = P.layer_charges(ref, dens)[idx, 0]
        for k, s in enumerate(rows):
            RECORD.append(dict(group=int(ref["m2_group"].view(-1)[s].round()), Q=float(Q[k].detach()),
                               Qref=float(ref["layer_charge_ref"].view(-1, 2)[s, 0]),
                               PA=float(PA[k].detach()), PB=float(PB[k].detach()), Pref=float(Pref[k])))
    return torch.sum(w_all[idx] * per) / G                    # = mean over graphs, non-labelled contribute 0


def apply_losses_r1():
    LOSS._LOSS_FUNCTIONS["layer_charge"] = P.weighted_mse_layer_charge
    LOSS._LOSS_FUNCTIONS["layer_pair_moment"] = weighted_mse_layer_pair_moment


# ----------------------------------------------------------------------------- batching (option (a))
class GroupedBatchSampler(torch.utils.data.Sampler):
    """Every config exactly once per epoch; each labelled stack + its two isolated layers in ONE batch.
    Packing (batch_size 4): each triplet gets one randomly drawn single config; the remaining singles are
    shuffled into batches of 4. With 8 triplets and 360 configs every batch has exactly 4 graphs (90 batches),
    the same batch structure as R0. Batch order is shuffled. RNG: torch.Generator(seed + epoch)."""

    def __init__(self, dataset, batch_size, seed):
        self.bs, self.seed, self.epoch = int(batch_size), int(seed), 0
        role = [int(round(float(d.m2_role))) for d in dataset]
        grp = [int(round(float(d.m2_group))) for d in dataset]
        self.triplets, used = [], set()
        for i, r in enumerate(role):
            if r == ROLE["stack"] and float(dataset[i].m2_pair_weight) > 0:
                c = [j for j in range(len(dataset)) if grp[j] == grp[i] and role[j] == ROLE["iso_cation"]]
                a = [j for j in range(len(dataset)) if grp[j] == grp[i] and role[j] == ROLE["iso_anion"]]
                if len(c) != 1 or len(a) != 1:
                    raise RuntimeError(f"labelled stack {i}: partners missing from the training set ({c}, {a})")
                self.triplets.append([i, c[0], a[0]]); used.update([i, c[0], a[0]])
        self.singles = [i for i in range(len(dataset)) if i not in used]
        if self.bs < 3:
            raise ValueError("batch size must be >= 3 for option (a)")
        self.n = len(dataset)

    def _batches(self, epoch):
        g = torch.Generator(); g.manual_seed(self.seed + epoch)
        singles = [self.singles[i] for i in torch.randperm(len(self.singles), generator=g).tolist()]
        batches = []
        for t in self.triplets:
            b = list(t)
            while len(b) < self.bs and singles:
                b.append(singles.pop())
            batches.append(b)
        for k in range(0, len(singles), self.bs):
            batches.append(singles[k:k + self.bs])
        order = torch.randperm(len(batches), generator=g).tolist()
        return [batches[i] for i in order]

    def __iter__(self):
        b = self._batches(self.epoch)
        self.epoch += 1
        return iter(b)

    def __len__(self):
        return len(self._batches(self.epoch))


def patch_train_loader(seed):
    """Wrap mace.tools.torch_geometric.dataloader.DataLoader: the TRAIN loader of run_train.py (shuffle=True,
    drop_last=True, dataset containing labelled stacks) gets the GroupedBatchSampler; every other loader is unchanged."""
    import mace.tools.torch_geometric.dataloader as DLM
    Orig = DLM.DataLoader
    info = {"made": 0, "sampler": None}

    class R1DataLoader(Orig):
        def __init__(self, dataset, batch_size=1, shuffle=False, **kw):
            is_train = shuffle and kw.get("drop_last", False) and kw.get("sampler") is None and \
                any(int(round(float(getattr(d, "m2_role", 0)))) == ROLE["stack"] for d in dataset)
            if is_train:
                kw.pop("drop_last"); kw.pop("sampler", None)
                smp = GroupedBatchSampler(dataset, batch_size, seed)
                info["made"] += 1; info["sampler"] = smp
                logging.info(f"X15 R1: grouped train batch sampler: {len(smp.triplets)} triplets, {len(smp.singles)} singles, "
                             f"{len(smp)} batches/epoch")
                super().__init__(dataset, batch_size=1, shuffle=False, batch_sampler=smp, **kw)
            else:
                super().__init__(dataset, batch_size=batch_size, shuffle=shuffle, **kw)

    DLM.DataLoader = R1DataLoader
    return info


def apply_all_r1(labels_path, seed):
    P.apply_all()                    # M1 + layer-ref data patch + M2/M3 (atom-based) registrations
    load_labels(labels_path)
    apply_data_patch_r1()            # overrides the data patch: refs only from the label table
    apply_losses_r1()
    return patch_train_loader(seed)
