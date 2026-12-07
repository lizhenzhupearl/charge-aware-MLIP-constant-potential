"""X15 R1b variant (c): OneBodyVariableUpdate + MLPNonLinearity + the atom's CURRENT charge as an extra MLP input.

User approval 2026-10-20 ("(a) 也批准，修好SCF后一起测", i.e. "(a) is also approved; test it together after the SCF is fixed"). Monkeypatch only: the class is registered as
mace_scf.electrostatics.field_blocks.OneBodyChargeStateUpdate so that --fixedpoint_update_config can name it
(check_args resolves class names with getattr(field_blocks, name)). No mace-scf source file is edited.

Where the charge comes from: FixedPointCore.scf_step already passes `total_charges` to the update block, and every
call site used here passes the CURRENT density there (identical tensor to charge_density_in):
  M1 / M1b evaluate (p, p); linearize_solve.py (density, density) x2; FixedPointWrapper post-solve check and
  _forward_direct (density, density); original fixed_point_scf loops (charge_density). No update block in mace-scf
  2955ca0 reads it. So no scf_step patch is needed; linearize_solve differentiates through the new input
  automatically because the same tensor is passed for both arguments.
Model: invariant descriptors x (C = 64 channels, as in OneBodyVariableUpdate) -> MLP([x, s*q_i]) with
  q_i = total_charges[i, 0] (e), s = CHARGE_INPUT_SCALE = 1.0 / e (fixed, documented; the descriptors are O(1) and
  atomic charges here are O(0.1-1) e). The MLP is e3nn FullyConnectedNet([C+1, 64, 64, C], mysilu), i.e. exactly
  MLPNonLinearity with one extra input column.
Exactness vs (b): e3nn scales layer weights by 1/sqrt(fan_in); copying (b)'s first-layer weights multiplied by
  sqrt((C+1)/C) into rows 0..C-1 and zeroing row C reproduces (b) to rounding (unit test (i) in tests_c.py).
"""
import torch
from e3nn import nn as e3nn_nn
import mace_scf.electrostatics.field_blocks as FB

CHARGE_INPUT_SCALE = 1.0


class ChargeAugMLP(torch.nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.mlp = e3nn_nn.FullyConnectedNet([channels + 1, 64, 64, channels], FB.mysilu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class OneBodyChargeStateUpdate(FB.OneBodyVariableUpdate):
    def _setup(self, potential_embedding_cls=FB.BiasedLinearPotentialEmbedding, nonlinearity_cls=None,
               num_elements=None, charge_input_scale: float = CHARGE_INPUT_SCALE, **kwargs):
        # build exactly as OneBodyVariableUpdate with the identity nonlinearity, then attach the augmented MLP
        super()._setup(potential_embedding_cls=potential_embedding_cls, nonlinearity_cls=FB.NoNonLinearity,
                       num_elements=num_elements, **kwargs)
        channels = self.node_feats_irreps.count(FB.o3.Irrep(0, 1))
        self.nonlinearity = ChargeAugMLP(channels)
        self.register_buffer("charge_input_scale", torch.tensor(float(charge_input_scale)))

    def forward(self, node_attrs, node_feats, edge_attrs, edge_feats, edge_index, potential_features,
                local_charges, total_charges):
        mixed_feats = self.potential_embedding(potential_features, node_feats, node_attrs)
        invariant_descriptors = self.dot_products(node_feats, mixed_feats)
        q = total_charges[:, 0:1] * self.charge_input_scale
        nonlin_feats = self.nonlinearity(torch.cat([invariant_descriptors, q], dim=-1))
        new_feats = self.tp_out(node_feats, nonlin_feats)
        return self.element_select_out(new_feats, node_attrs)


FB.OneBodyChargeStateUpdate = OneBodyChargeStateUpdate

UPDATE_CONFIGS = {
    "linear": None,   # mace-scf default (OneBodyVariableUpdate + BiasedLinearPotentialEmbedding + NoNonLinearity)
    "mlp": {"type": "OneBodyVariableUpdate", "potential_embedding_cls": "BiasedLinearPotentialEmbedding",
            "nonlinearity_cls": "MLPNonLinearity"},
    "charge": {"type": "OneBodyChargeStateUpdate", "potential_embedding_cls": "BiasedLinearPotentialEmbedding",
               "nonlinearity_cls": "MLPNonLinearity"},
}


def copy_b_into_c(model_b, model_c):
    """load (b)'s weights into (c) with the extra-input row zeroed (exact-reproduction test)."""
    sb = model_b.state_dict(); sc = model_c.state_dict()
    out = {}
    for k, v in sc.items():
        if k.startswith("field_dependent_charges_map.nonlinearity."):
            kb = k.replace("field_dependent_charges_map.nonlinearity.mlp.", "field_dependent_charges_map.nonlinearity.mlp.")
            vb = sb[kb]
            if v.shape != vb.shape:                    # first layer: [C+1, 64] vs [C, 64]
                C = vb.shape[0]
                nv = torch.zeros_like(v)
                nv[:C] = vb * ((C + 1) / C) ** 0.5
                out[k] = nv
            else:
                out[k] = vb.clone()
        elif k in sb:
            out[k] = sb[k].clone()
        else:
            out[k] = v                                  # e.g. charge_input_scale buffer
    model_c.load_state_dict(out)
