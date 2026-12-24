from __future__ import annotations

import torch

from hypermas.llm.profiles import ALL_MODEL_NAMES, SKIP_TOKEN
from hypermas.models.hypergraph import HyperedgeBuilder
from hypermas.models.selector import RoleMixtureSelector
from hypermas.models.verifier import CalibratedSkillVerifier, VerifierSample


def test_selector_gradients_flow_through_bilinear_and_pos_embeddings():
    torch.manual_seed(0)
    sel = RoleMixtureSelector(embed_dim=32, hidden_dim=16, pos_dim=8, num_proposers=2, use_bilinear=True)
    role_names = ["Decomposer", "Solver", "CodeCalculator", "Verifier", "Synthesizer"]
    h_qr = torch.randn(5, 32)
    mod_embs = torch.randn(len(ALL_MODEL_NAMES), 32)

    assigns, lp, ent = sel(role_names, h_qr, mod_embs, sample=True, min_active_roles=2)
    assert len(assigns) == 5
    active = [a for a in assigns if a.active]
    assert len(active) >= 2
    for a in active:
        assert a.synthesizer_model != SKIP_TOKEN
        assert len(a.proposer_models) >= 1


    loss = -lp - 0.01 * ent
    loss.backward()
    assert sel.pos_embedding.weight.grad is not None
    assert sel.pos_embedding.weight.grad.abs().sum().item() > 0.0


def test_hyperedge_builder_dedup_and_gradients():
    torch.manual_seed(1)
    sel = RoleMixtureSelector(embed_dim=32, hidden_dim=16, pos_dim=8, num_proposers=2)
    hb = HyperedgeBuilder(embed_dim=32, node_dim=16, hidden_dim=16, use_group_attention=True)
    role_names = ["R0", "R1", "R2", "R3", "R4"]
    q_emb = torch.randn(32)
    h_qr = torch.randn(5, 32)
    mod_embs = torch.randn(len(ALL_MODEL_NAMES), 32)

    assigns, _, _ = sel(role_names, h_qr, mod_embs, sample=True, min_active_roles=3)
    active = [a for a in assigns if a.active]
    active_h_qr = h_qr[[a.role_index for a in active]]
    active_m = torch.stack([mod_embs[a.active_model_indices].mean(dim=0) for a in active])

    edges, edge_lp, edge_ent, aff = hb(q_emb, active, active_h_qr, active_m, top_k=2, sample=True)
    assert len(edges) >= 1
    seen = set()
    for e in edges:
        key = tuple(sorted(e.member_roles))
        assert key not in seen
        seen.add(key)
        assert len(e.member_roles) >= 2
        assert e.aggregator_role in e.member_roles

    loss = -edge_lp - 0.01 * edge_ent
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in hb.parameters())
    assert has_grad


def test_calibrated_verifier_learns_separable_confidence():
    torch.manual_seed(42)
    ver = CalibratedSkillVerifier(embed_dim=16, hidden_dim=32, use_intrinsic_signals=True)
    samples = []
    for i in range(30):
        good = i < 20
        q = torch.randn(16) + (1.0 if good else -1.0)
        o = q + 0.1 * torch.randn(16)
        h = torch.ones(16) / 4.0
        intrinsic = [1.0, 1.0, 1.0, 1.0, 1.0, 0.3] if good else [1.0, 1.0, 0.0, 0.5, 0.0, 0.8]
        samples.append(VerifierSample(q, o, h, 0.9, 1.5, 0.8 if good else 0.4, intrinsic, 1.0 if good else 0.0))

    stats = ver.fit_samples(samples, epochs=40, lr=5e-3)
    assert stats["n"] == 30.0
    assert ver.trained
    t_cal, b_cal = ver.calibrate_on_validation(samples[:12])
    assert 0.3 <= t_cal <= 3.5

    c_good = ver.predict_confidence(samples[0].q_emb, samples[0].out_emb, samples[0].skill_emb, 0.9, 1.5, 0.85, samples[0].intrinsic)
    c_bad = ver.predict_confidence(samples[-1].q_emb, samples[-1].out_emb, samples[-1].skill_emb, 0.9, 1.5, 0.35, samples[-1].intrinsic)
    c_trunc = ver.predict_confidence(samples[0].q_emb, samples[0].out_emb, samples[0].skill_emb, 0.9, 1.5, 0.85, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert c_good > c_bad
    assert c_trunc < 0.2
