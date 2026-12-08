"""Pure-PyTorch CPU verification suite and golden tensor dumper for Qwen4-35B-A3B (BF16).

Runs strictly on CPU (no GPU/HPU) and:
1. Verifies GDN chunkwise-64 WY vs exact FP32 recurrent update on real Layer 0 weights (T=37 and T=135).
2. Verifies QSA dense equivalence (T=128) and QSA sparse boundary (T=2056 + decode step 2056) on real Layer 3 weights.
3. Runs streaming 40-layer prefill + greedy decode on a real chat prompt (reasoning_effort="off").
4. Runs MTP multi-step self-drafting (steps 0..3) and 1-step teacher-forced MTP (ungrouped 8192 vs grouped 2048).
5. Writes raw binary golden tensors (*.bin) and manifest.json to reference/goldens/.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List

import psutil
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_ref import (
    FullAttnCache,
    GDNState,
    Qwen4StreamingModel,
    apply_partial_rope,
    compute_rope_cos_sin,
    full_attn_forward,
    hc_prepare,
    init_gdn_state,
    linear_attn_forward,
    qwen4_rms_norm,
)

MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B"))
GOLDENS_DIR = os.path.join(SCRIPT_DIR, "goldens")
PROMPT_TEXT = "Explain why 2+2=4 in one short sentence."


def rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e9


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    denom = bf.norm().item()
    return (af - bf).norm().item() / max(denom, 1e-12)


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def save_raw_tensor(tensor: torch.Tensor, filename: str, description: str) -> Dict[str, Any]:
    """Write contiguous raw little-endian binary bytes and verify round-trip."""
    os.makedirs(GOLDENS_DIR, exist_ok=True)
    path = os.path.join(GOLDENS_DIR, filename)
    t = tensor.detach().cpu().contiguous()

    if t.dtype == torch.bfloat16:
        raw = t.view(torch.uint16).numpy().tobytes()
        dtype_str = "bfloat16"
        elem_bytes = 2
    elif t.dtype == torch.float32:
        raw = t.numpy().tobytes()
        dtype_str = "float32"
        elem_bytes = 4
    elif t.dtype == torch.int32:
        raw = t.numpy().tobytes()
        dtype_str = "int32"
        elem_bytes = 4
    else:
        raise ValueError(f"Unsupported golden dtype: {t.dtype}")

    expected_nbytes = t.numel() * elem_bytes
    assert len(raw) == expected_nbytes, f"Byte size mismatch for {filename}: {len(raw)} vs {expected_nbytes}"

    with open(path, "wb") as f:
        f.write(raw)

    # Verify read-back matches exact bytes
    with open(path, "rb") as f:
        rb = f.read()
    assert rb == raw, f"Round-trip read-back mismatch for {filename}"

    sha256 = hashlib.sha256(raw).hexdigest()
    tf = t.float()
    return {
        "file": filename,
        "path": path,
        "shape": list(t.shape),
        "dtype": dtype_str,
        "numel": int(t.numel()),
        "nbytes": len(raw),
        "sha256": sha256,
        "min": float(tf.min().item()),
        "max": float(tf.max().item()),
        "mean": float(tf.mean().item()),
        "l2_norm": float(tf.norm().item()),
        "description": description,
    }


@torch.no_grad()
def verify_gdn_chunk_vs_recurrent(model: Qwen4StreamingModel, prompt_ids: List[int]) -> Dict[str, Any]:
    """Verify GDN chunkwise-64 WY vs exact FP32 recurrent on real Layer 0 weights."""
    print("\n=== [1/4] Verifying GDN chunkwise-64 vs exact recurrent (real Layer 0 weights) ===")
    cfg = model.cfg
    l0_w = model.store.load_prefix("model.language_model.layers.0.")

    # (A) Real prompt embedding -> attn_hc.prepare -> Layer 0 linear_attn (T=len(prompt_ids))
    ids = torch.tensor([prompt_ids], dtype=torch.int64)
    X0 = model.embed(ids).repeat(1, 1, cfg.hc_count)
    x_in_real, _ = hc_prepare(
        X0,
        l0_w["attn_hyper_connection.hc_norm.weight"],
        l0_w["attn_hyper_connection.input_mix_weight_down.weight"],
        l0_w["attn_hyper_connection.input_mix_weight_up.weight"],
        hc_count=cfg.hc_count,
        hidden_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
    )

    st_rec_a = init_gdn_state(1, cfg)
    st_chk_a = init_gdn_state(1, cfg)
    out_rec_a, st_rec_a = linear_attn_forward(x_in_real, l0_w, st_rec_a, cfg, mode="recurrent")
    out_chk_a, st_chk_a = linear_attn_forward(x_in_real, l0_w, st_chk_a, cfg, mode="chunkwise")

    a_out_max = max_abs(out_chk_a, out_rec_a)
    a_out_rel = rel_l2(out_chk_a, out_rec_a)
    a_s_max = max_abs(st_chk_a.recurrent_state, st_rec_a.recurrent_state)
    a_s_rel = rel_l2(st_chk_a.recurrent_state, st_rec_a.recurrent_state)
    assert torch.equal(st_chk_a.conv_state, st_rec_a.conv_state), "GDN conv_state mismatch!"
    print(
        f"  Real prompt (T={len(prompt_ids)}, zero init): "
        f"out max_abs={a_out_max:.3e} rel_L2={a_out_rel:.3e} | "
        f"S max_abs={a_s_max:.3e} rel_L2={a_s_rel:.3e}"
    )

    # (B) Multi-chunk test (T=135 = 64 + 64 + 7) starting from non-zero initial state!
    torch.manual_seed(42)
    x_syn = torch.randn(1, 135, cfg.hidden_size, dtype=torch.bfloat16) * 0.5
    init_conv = torch.randn(1, 8192, 3, dtype=torch.bfloat16) * 0.1
    init_S = torch.randn(1, 32, 128, 128, dtype=torch.float32) * 0.05

    st_rec_b = GDNState(conv_state=init_conv.clone(), recurrent_state=init_S.clone())
    st_chk_b = GDNState(conv_state=init_conv.clone(), recurrent_state=init_S.clone())
    out_rec_b, st_rec_b = linear_attn_forward(x_syn, l0_w, st_rec_b, cfg, mode="recurrent")
    out_chk_b, st_chk_b = linear_attn_forward(x_syn, l0_w, st_chk_b, cfg, mode="chunkwise")

    b_out_max = max_abs(out_chk_b, out_rec_b)
    b_out_rel = rel_l2(out_chk_b, out_rec_b)
    b_s_max = max_abs(st_chk_b.recurrent_state, st_rec_b.recurrent_state)
    b_s_rel = rel_l2(st_chk_b.recurrent_state, st_rec_b.recurrent_state)
    assert torch.equal(st_chk_b.conv_state, st_rec_b.conv_state), "GDN multi-chunk conv_state mismatch!"
    print(
        f"  Multi-chunk (T=135, non-zero init): "
        f"out max_abs={b_out_max:.3e} rel_L2={b_out_rel:.3e} | "
        f"S max_abs={b_s_max:.3e} rel_L2={b_s_rel:.3e}"
    )

    # Assert strict < 1e-4 agreement on FP32 state and output
    # Note: out is BF16 (quantization step ~1e-3 for O(1) values), so also check FP32 core_attn_out directly!
    # Wait: check whether BF16 out itself already passes < 1e-4 or check FP32 core_attn_out too!
    from qwen4_ref import gdn_chunkwise, gdn_recurrent
    # Direct FP32 core GDN comparison on T=135 with real Layer 0 projections
    qkv_raw = F.linear(x_syn, l0_w["linear_attn.in_proj_qkv.weight"])
    b_raw = F.linear(x_syn, l0_w["linear_attn.in_proj_b.weight"])
    a_raw = F.linear(x_syn, l0_w["linear_attn.in_proj_a.weight"])
    x_conv = torch.cat([init_conv, qkv_raw.transpose(1, 2)], dim=-1)
    mq = F.silu(F.conv1d(x_conv, l0_w["linear_attn.conv1d.weight"], groups=8192).transpose(1, 2))
    q, k, v = torch.split(mq, [2048, 2048, 4096], dim=-1)
    q = q.view(1, 135, 16, 128).repeat_interleave(2, dim=-2).float()
    k = k.view(1, 135, 16, 128).repeat_interleave(2, dim=-2).float()
    v = v.view(1, 135, 32, 128).float()
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (128 ** -0.5)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(b_raw.float())
    g = -torch.exp(l0_w["linear_attn.A_log"].float()) * F.softplus(a_raw.float() + l0_w["linear_attn.dt_bias"].float())

    core_rec, S_rec = gdn_recurrent(q, k, v, g, beta, initial_state=init_S)
    core_chk, S_chk = gdn_chunkwise(q, k, v, g, beta, initial_state=init_S, chunk_size=64)
    core_max = max_abs(core_chk, core_rec)
    core_rel = rel_l2(core_chk, core_rec)
    S_max = max_abs(S_chk, S_rec)
    S_rel = rel_l2(S_chk, S_rec)
    print(
        f"  FP32 core GDN (T=135, 3 chunks): "
        f"core_out max_abs={core_max:.3e} rel_L2={core_rel:.3e} | "
        f"S max_abs={S_max:.3e} rel_L2={S_rel:.3e}"
    )

    assert core_max < 1e-4, f"FP32 GDN chunk vs recurrent core_out max_abs={core_max} >= 1e-4!"
    assert S_max < 1e-4, f"FP32 GDN chunk vs recurrent S max_abs={S_max} >= 1e-4!"
    assert a_s_max < 1e-4, f"Real prompt GDN S max_abs={a_s_max} >= 1e-4!"

    del l0_w
    gc.collect()
    return {
        "real_prompt_T": len(prompt_ids),
        "real_prompt_bf16_out_max_abs": a_out_max,
        "real_prompt_bf16_out_rel_l2": a_out_rel,
        "real_prompt_fp32_state_max_abs": a_s_max,
        "real_prompt_fp32_state_rel_l2": a_s_rel,
        "multichunk_T135_bf16_out_max_abs": b_out_max,
        "multichunk_T135_bf16_out_rel_l2": b_out_rel,
        "multichunk_T135_fp32_core_out_max_abs": core_max,
        "multichunk_T135_fp32_core_out_rel_l2": core_rel,
        "multichunk_T135_fp32_state_max_abs": S_max,
        "multichunk_T135_fp32_state_rel_l2": S_rel,
    }


@torch.no_grad()
def verify_qsa_dense_and_sparse_boundary(model: Qwen4StreamingModel) -> Dict[str, Any]:
    """Verify QSA dense equivalence (T=128) and QSA sparse boundary (T=2056) on real Layer 3 weights."""
    print("\n=== [2/4] Verifying QSA dense equivalence (T=128) & sparse boundary (T=2056) on Layer 3 ===")
    cfg = model.cfg
    l3_w = model.store.load_prefix("model.language_model.layers.3.")

    # (A) Dense equivalence at T=128 (< 2051 -> all causal blocks fit in 512 budget)
    torch.manual_seed(123)
    x128 = torch.randn(1, 128, cfg.hidden_size, dtype=torch.bfloat16) * 0.5
    pos128 = torch.arange(128, dtype=torch.int64)
    out_qsa128, _, mask128 = full_attn_forward(x128, pos128, l3_w, FullAttnCache(), cfg, force_dense=False, return_mask=True)
    out_den128, _, dmask128 = full_attn_forward(x128, pos128, l3_w, FullAttnCache(), cfg, force_dense=True, return_mask=True)

    assert torch.equal(mask128, dmask128), "QSA T=128 mask != causal tril mask!"
    diff128 = max_abs(out_qsa128, out_den128)
    assert diff128 == 0.0, f"QSA T=128 vs dense mismatch: {diff128}"
    print(f"  QSA T=128 vs dense: mask_exact=True, max_abs={diff128:.3e}")

    # (B) Sparse boundary at T=2056 (+ decode step at t=2056 -> total L=2057)
    torch.manual_seed(456)
    x2057 = torch.randn(1, 2057, cfg.hidden_size, dtype=torch.bfloat16) * 0.5
    x2056 = x2057[:, :2056, :]
    pos2056 = torch.arange(2056, dtype=torch.int64)

    t0 = time.time()
    out_sp, cache_sp, mask_sp = full_attn_forward(x2056, pos2056, l3_w, FullAttnCache(), cfg, force_dense=False, return_mask=True)
    out_dn, _, _ = full_attn_forward(x2056, pos2056, l3_w, FullAttnCache(), cfg, force_dense=True, return_mask=True)
    t1 = time.time()

    # Check exact selected KV count at EVERY position t = 0..2055
    counts = mask_sp[0].sum(dim=-1).tolist()
    for t in range(2056):
        vis = (t + 1) // 4
        tail = (t + 1) % 4
        expected = min(512, vis) * 4 + tail
        assert counts[t] == expected, f"At t={t}: got {counts[t]} active tokens, expected {expected}"
        # Verify strict causality: no token > t selected
        if t < 2055:
            assert not bool(mask_sp[0, t, t + 1 :].any().item()), f"Non-causal token selected at t={t}!"
        # Verify tail tokens [4*vis .. t] are ALWAYS selected
        if tail > 0:
            assert bool(mask_sp[0, t, 4 * vis : t + 1].all().item()), f"Missing tail token at t={t}!"

    diff_prefix = max_abs(out_sp[:, :2051, :], out_dn[:, :2051, :])
    diff_sparse = max_abs(out_sp[:, 2051:, :], out_dn[:, 2051:, :])
    rel_sparse = rel_l2(out_sp[:, 2051:, :], out_dn[:, 2051:, :])
    assert diff_prefix == 0.0, f"Expected exact dense match for t<=2050, got {diff_prefix}"
    assert diff_sparse > 0.0, "Expected non-zero divergence from dense for t>=2051!"

    # Independently verify compact gather-based sparse GQA on t = 2051..2055 against mask-based sparse GQA!
    qg = F.linear(x2056[:, 2051:, :], l3_w["self_attn.q_proj.weight"]).view(1, 5, 16, 512)
    q_s, gate_s = torch.chunk(qg, 2, dim=-1)
    q_s = qwen4_rms_norm(q_s, l3_w["self_attn.q_norm.weight"], group_size=None, eps=cfg.rms_norm_eps)
    cos_s, sin_s = compute_rope_cos_sin(torch.arange(2051, 2056, dtype=torch.int64), cfg.rotary_dim, cfg.rope_theta)
    q_s = apply_partial_rope(q_s, cos_s, sin_s, cfg.rotary_dim)

    gather_outs = []
    for idx_i, t in enumerate(range(2051, 2056)):
        sel_idx = mask_sp[0, t].nonzero(as_tuple=False).squeeze(-1)  # [N_sel]
        k_sel = cache_sp.k_cache[:, sel_idx, :, :].transpose(1, 2).repeat_interleave(8, dim=1)  # [1, 16, N_sel, 256]
        v_sel = cache_sp.v_cache[:, sel_idx, :, :].transpose(1, 2).repeat_interleave(8, dim=1)
        qt = q_s[:, idx_i : idx_i + 1, :, :].transpose(1, 2)  # [1, 16, 1, 256]
        sc = torch.matmul(qt.float(), k_sel.float().transpose(-1, -2)) * (256 ** -0.5)
        aw = F.softmax(sc, dim=-1, dtype=torch.float32).to(torch.bfloat16)
        ao = torch.matmul(aw, v_sel).transpose(1, 2).contiguous()  # [1, 1, 16, 256]
        ao = (ao * torch.sigmoid(gate_s[:, idx_i : idx_i + 1].float())).to(torch.bfloat16).reshape(1, 1, 4096)
        gather_outs.append(F.linear(ao, l3_w["self_attn.o_proj.weight"]))
    out_gather = torch.cat(gather_outs, dim=1)
    gather_diff = max_abs(out_gather, out_sp[:, 2051:, :])
    gather_rel = rel_l2(out_gather, out_sp[:, 2051:, :])
    assert gather_diff <= 1e-2 and gather_rel < 1e-3, (
        f"Gather vs mask sparse GQA mismatch: max_abs={gather_diff}, rel_L2={gather_rel}"
    )

    # Verify incremental decode at t=2056 matches full T=2057 prefill!
    out_dec2056, _, mask_dec2056 = full_attn_forward(
        x2057[:, 2056:2057, :], torch.tensor([2056], dtype=torch.int64), l3_w, cache_sp, cfg, force_dense=False, return_mask=True
    )
    out_full2057, _, mask_full2057 = full_attn_forward(
        x2057, torch.arange(2057, dtype=torch.int64), l3_w, FullAttnCache(), cfg, force_dense=False, return_mask=True
    )
    assert int(mask_dec2056.sum().item()) == 2049, f"Expected 2049 active tokens at t=2056, got {int(mask_dec2056.sum().item())}"
    assert torch.equal(mask_dec2056[0, 0], mask_full2057[0, 2056]), "Decode t=2056 QSA mask != prefill T=2057 last row!"
    dec_diff = max_abs(out_dec2056[:, 0], out_full2057[:, 2056])
    dec_rel = rel_l2(out_dec2056[:, 0], out_full2057[:, 2056])
    assert dec_diff <= 1e-2 and dec_rel < 1e-3, f"Decode t=2056 vs full prefill T=2057 mismatch: {dec_diff} / {dec_rel}"

    boundary_counts = {str(t): counts[t] for t in [2047, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055]}
    boundary_counts["2056"] = int(mask_dec2056.sum().item())
    print(
        f"  QSA T=2056 ({t1-t0:.2f}s): prefix(<=2050) vs dense max_abs={diff_prefix:.3e} | "
        f"sparse(>=2051) vs dense max_abs={diff_sparse:.4f} rel_L2={rel_sparse:.4f}"
    )
    print(f"  Boundary active KV counts (t=2047..2056): {boundary_counts}")
    print(f"  Mask vs compact-gather sparse GQA (t=2051..2055): max_abs={gather_diff:.3e} rel_L2={gather_rel:.3e}")
    print(f"  Incremental decode t=2056 vs prefill T=2057: mask_exact=True, max_abs={dec_diff:.3e} rel_L2={dec_rel:.3e}")

    del l3_w
    gc.collect()
    return {
        "dense_T128_max_abs": diff128,
        "sparse_T2056_prefix_le2050_vs_dense_max_abs": diff_prefix,
        "sparse_T2056_ge2051_vs_dense_max_abs": diff_sparse,
        "sparse_T2056_ge2051_vs_dense_rel_l2": rel_sparse,
        "sparse_T2056_mask_vs_gather_max_abs": gather_diff,
        "sparse_T2056_mask_vs_gather_rel_l2": gather_rel,
        "decode_t2056_vs_prefill_T2057_max_abs": dec_diff,
        "decode_t2056_vs_prefill_T2057_rel_l2": dec_rel,
        "boundary_active_kv_counts": boundary_counts,
    }


@torch.no_grad()
def main() -> None:
    t_start = time.time()
    print(f"Loading tokenizer from {MODEL_DIR} (CPU only, RSS={rss_gb():.2f} GB)...")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    messages = [{"role": "user", "content": PROMPT_TEXT}]
    prompt_ids = tok.apply_chat_template(
        messages, add_generation_prompt=True, reasoning_effort="off", tokenize=True
    )
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids["input_ids"]
    prompt_ids = [int(x) for x in prompt_ids]
    T = len(prompt_ids)
    print(f"Prompt ({T} tokens): {tok.decode(prompt_ids)!r}")

    model = Qwen4StreamingModel(MODEL_DIR)

    # 1. GDN verification
    gdn_report = verify_gdn_chunk_vs_recurrent(model, prompt_ids)

    # 2. QSA verification
    qsa_report = verify_qsa_dense_and_sparse_boundary(model)

    # 3. Streaming 40-layer prefill + 6 greedy decode steps
    print("\n=== [3/4] Running 40-layer streaming prefill + 6 greedy decode steps ===")
    state = model.init_state(batch_size=1)
    inp = torch.tensor([prompt_ids], dtype=torch.int64)

    tp0 = time.time()
    prefill_out = model.forward(inp, state, capture_layers={0, 1, 3, 39}, gdn_mode="chunkwise")
    tp1 = time.time()

    prefill_logits_last = prefill_out["logits"][0, 0].contiguous()  # [248320] fp32
    hc_prefill = prefill_out["hc_hidden"].clone()                    # [1, T, 8192] bf16
    prefill_final_x = prefill_out["final_x"].clone()                 # [1, T, 2048] bf16
    prefill_cap = prefill_out["captured"]

    d0 = int(torch.argmax(prefill_logits_last).item())
    print(
        f"  Prefill done in {tp1-tp0:.2f}s (RSS={rss_gb():.2f} GB) -> "
        f"d0={d0} ({tok.decode([d0])!r}, logit={prefill_logits_last[d0]:.2f})"
    )

    # Run 6 greedy decode steps (produces d1..d6, total 7 generated tokens; first 4 tokens d0..d3 saved in decode_tok_ids)
    num_decode_steps = 6
    gen_ids = [d0]
    backbone_hc_steps = [hc_prefill]
    decode_step0_cap = None
    decode_step0_logits = None

    cur_tok = d0
    for step in range(num_decode_steps):
        ts0 = time.time()
        cap_set = {0, 1, 3, 39} if step == 0 else None
        step_out = model.forward(
            torch.tensor([[cur_tok]], dtype=torch.int64),
            state,
            capture_layers=cap_set,
            gdn_mode="recurrent",
        )
        ts1 = time.time()
        logits = step_out["logits"][0, 0].contiguous()
        nxt = int(torch.argmax(logits).item())
        gen_ids.append(nxt)
        backbone_hc_steps.append(step_out["hc_hidden"].clone())
        if step == 0:
            decode_step0_cap = step_out["captured"]
            decode_step0_logits = logits.clone()
        print(
            f"  Decode step {step} ({ts1-ts0:.2f}s, RSS={rss_gb():.2f} GB): "
            f"in={cur_tok}({tok.decode([cur_tok])!r}) -> pred={nxt}({tok.decode([nxt])!r}, logit={logits[nxt]:.2f})"
        )
        cur_tok = nxt

    gen_text = tok.decode(gen_ids)
    print(f"  Generated {len(gen_ids)} greedy tokens: {gen_ids} -> {gen_text!r}")

    # 4. MTP verification (multi-step self-drafting steps 0..3 + 1-step teacher-forced ungrouped vs grouped)
    print("\n=== [4/4] Verifying MTP (step 0..3 self-drafting + 1-step ungrouped 8192 vs grouped 2048) ===")
    all_hc = torch.cat(backbone_hc_steps, dim=1)  # [1, T + num_decode_steps, 8192]
    full_seq = prompt_ids + gen_ids

    # 4a. Multi-step self-drafting from prefill (steps 0..3, predicting d1, d2, d3, d4)
    mtp_cache = FullAttnCache()
    mtp_ids_0 = torch.tensor([prompt_ids[1:] + [d0]], dtype=torch.int64)
    mtp_pos_0 = torch.arange(0, T, dtype=torch.int64)
    mtp_logits_seq0, mtp_mh_seq0, mtp_cache = model.mtp_step(
        mtp_ids_0, hc_prefill, mtp_pos_0, mtp_cache, pre_fc_hidden_group_size=None
    )

    mtp_step0_logits = mtp_logits_seq0[0, -1].contiguous()            # [248320] fp32
    mtp_step0_multi_hidden = mtp_mh_seq0[:, -1:, :].contiguous()      # [1, 1, 8192] bf16

    mtp_self_draft_steps = []
    cur_logits = mtp_step0_logits
    cur_mh = mtp_step0_multi_hidden
    mtp_step1_logits = None

    for k in range(4):
        pred = int(torch.argmax(cur_logits).item())
        gt = gen_ids[k + 1]
        gt_rank = int((cur_logits > cur_logits[gt]).sum().item())
        mtp_self_draft_steps.append({
            "step": k,
            "draft_id": pred,
            "draft_text": tok.decode([pred]),
            "backbone_id": gt,
            "backbone_text": tok.decode([gt]),
            "exact_match": pred == gt,
            "backbone_gt_rank": gt_rank,
            "draft_logit": float(cur_logits[pred].item()),
            "backbone_gt_logit": float(cur_logits[gt].item()),
        })
        print(
            f"  MTP self-draft step {k}: draft={pred}({tok.decode([pred])!r}) "
            f"vs backbone={gt}({tok.decode([gt])!r}) match={pred == gt} gt_rank={gt_rank}"
        )
        if k < 3:
            nxt_logits_seq, cur_mh, mtp_cache = model.mtp_step(
                torch.tensor([[pred]], dtype=torch.int64),
                cur_mh,
                torch.tensor([T + k], dtype=torch.int64),
                mtp_cache,
                pre_fc_hidden_group_size=None,
            )
            cur_logits = nxt_logits_seq[0, -1].contiguous()
            if k == 0:
                mtp_step1_logits = cur_logits.clone()

    self_draft_matches = sum(1 for x in mtp_self_draft_steps if x["exact_match"])
    print(f"  MTP 4-step self-drafting exact matches (from prefill): {self_draft_matches}/4")

    # 4b. 1-step teacher-forced MTP across all 6 decode steps: compare ungrouped 8192 vs grouped 2048
    mtp_1step_comp = {}
    for label, gs in [("ungrouped_8192", None), ("grouped_2048", 2048)]:
        ids_tf = torch.tensor([full_seq[1 : T + num_decode_steps + 1]], dtype=torch.int64)
        pos_tf = torch.arange(0, T + num_decode_steps, dtype=torch.int64)
        l_tf, mh_tf, _ = model.mtp_step(
            ids_tf, all_hc[:, : T + num_decode_steps, :], pos_tf, FullAttnCache(), pre_fc_hidden_group_size=gs
        )
        gen_logits = l_tf[0, T - 1 : T - 1 + num_decode_steps]  # predicts gen_ids[1..num_decode_steps]
        targets = torch.tensor(gen_ids[1 : num_decode_steps + 1], dtype=torch.int64)
        preds = gen_logits.argmax(dim=-1).tolist()
        matches = sum(int(p == g) for p, g in zip(preds, gen_ids[1 : num_decode_steps + 1]))
        nll = float(F.cross_entropy(gen_logits, targets).item())
        cos_mh = float(F.cosine_similarity(
            mh_tf[0, T - 1 : T - 1 + num_decode_steps - 1].float(),
            all_hc[0, T : T + num_decode_steps - 1].float(),
            dim=-1,
        ).mean().item())
        mtp_1step_comp[label] = {
            "exact_matches": matches,
            "total": num_decode_steps,
            "gen_nll": nll,
            "mean_cos_mh_vs_x39": cos_mh,
            "preds": preds,
        }
        print(
            f"  MTP 1-step across {num_decode_steps} decode tokens [{label}]: "
            f"{matches}/{num_decode_steps} exact, NLL={nll:.4f}, cos(mh, X39)={cos_mh:.4f}"
        )

    assert self_draft_matches >= 2, f"Expected >=2/4 self-draft matches, got {self_draft_matches}"
    assert mtp_1step_comp["ungrouped_8192"]["exact_matches"] >= 5, "Expected >=5/6 1-step MTP matches!"

    # 5. Dump all golden binary tensors + manifest.json
    print(f"\n=== Dumping golden binaries to {GOLDENS_DIR} ===")
    files_meta: Dict[str, Any] = {}

    files_meta["prompt_ids"] = save_raw_tensor(
        torch.tensor(prompt_ids, dtype=torch.int32),
        "prompt_ids.i32.bin",
        "Chat-templated prompt token IDs (reasoning_effort='off')",
    )
    files_meta["prefill_embed"] = save_raw_tensor(
        prefill_cap["embed"].to(torch.bfloat16),
        "prefill_embed.bf16.bin",
        "Token embeddings embed_tokens(prompt_ids) [1, T, 2048]",
    )
    files_meta["prefill_ple_l1_e_ple"] = save_raw_tensor(
        prefill_cap["ple_l1_e_ple"].to(torch.bfloat16),
        "prefill_ple_l1_e_ple.bf16.bin",
        "Layer 1 PLE raw 16x128 n-gram table lookup E_ple [1, T, 2048]",
    )
    files_meta["prefill_ple_l1"] = save_raw_tensor(
        prefill_cap["ple_l1_out"].to(torch.bfloat16),
        "prefill_ple_l1.bf16.bin",
        "Layer 1 PLE output PLE_out added to X before attn_hyper_connection [1, T, 8192]",
    )
    files_meta["prefill_after_l0"] = save_raw_tensor(
        prefill_cap["after_l0"].to(torch.bfloat16),
        "prefill_after_l0.bf16.bin",
        "4-branch residual X after Layer 0 (GDN + MoE) [1, T, 8192]",
    )
    files_meta["prefill_after_l1"] = save_raw_tensor(
        prefill_cap["after_l1"].to(torch.bfloat16),
        "prefill_after_l1.bf16.bin",
        "4-branch residual X after Layer 1 (PLE + GDN + MoE) [1, T, 8192]",
    )
    files_meta["prefill_after_l3"] = save_raw_tensor(
        prefill_cap["after_l3"].to(torch.bfloat16),
        "prefill_after_l3.bf16.bin",
        "4-branch residual X after Layer 3 (FullAttn/QSA + MoE) [1, T, 8192]",
    )
    files_meta["prefill_after_l39"] = save_raw_tensor(
        prefill_cap["after_l39"].to(torch.bfloat16),
        "prefill_after_l39.bf16.bin",
        "4-branch residual X after Layer 39 (final decoder layer) [1, T, 8192]",
    )
    files_meta["prefill_final_x"] = save_raw_tensor(
        prefill_final_x.to(torch.bfloat16),
        "prefill_final_x.bf16.bin",
        "Final hyper_connection_mixer output fed straight to lm_head [1, T, 2048]",
    )
    files_meta["prefill_logits_last"] = save_raw_tensor(
        prefill_logits_last.to(torch.float32),
        "prefill_logits_last.f32.bin",
        "Prefill last-token FP32 logits [248320]; argmax = d0",
    )

    # 4 greedy decode step tokens: [d0, d1, d2, d3] (inputs to decode steps 0..3; d1..d4 are outputs)
    files_meta["decode_tok_ids"] = save_raw_tensor(
        torch.tensor(gen_ids[:4], dtype=torch.int32),
        "decode_tok_ids.i32.bin",
        "First 4 greedy generated token IDs [d0, d1, d2, d3] (inputs to decode steps 0..3)",
    )
    for lidx in [0, 1, 3, 39]:
        files_meta[f"decode_step0_after_l{lidx}"] = save_raw_tensor(
            decode_step0_cap[f"after_l{lidx}"].to(torch.bfloat16),
            f"decode_step0_after_l{lidx}.bf16.bin",
            f"Decode step 0 (feeding d0={d0} at pos={T}) residual X after Layer {lidx} [1, 1, 8192]",
        )
    files_meta["decode_step0_logits"] = save_raw_tensor(
        decode_step0_logits.to(torch.float32),
        "decode_step0_logits.f32.bin",
        f"Decode step 0 (feeding d0={d0} at pos={T}) FP32 logits [248320]; argmax = d1",
    )

    files_meta["mtp_step0_logits"] = save_raw_tensor(
        mtp_step0_logits.to(torch.float32),
        "mtp_step0_logits.f32.bin",
        "MTP step 0 last-position FP32 logits [248320] (predicting d1 from X_39 and [p_1..p_{T-1}, d0])",
    )
    files_meta["mtp_step1_logits"] = save_raw_tensor(
        mtp_step1_logits.to(torch.float32),
        "mtp_step1_logits.f32.bin",
        "MTP step 1 self-drafting FP32 logits [248320] (predicting d2 from mtp_step0_multi_hidden and draft_0)",
    )
    files_meta["mtp_step0_multi_hidden"] = save_raw_tensor(
        mtp_step0_multi_hidden.to(torch.bfloat16),
        "mtp_step0_multi_hidden.bf16.bin",
        "MTP step 0 last-position multi_hidden [1, 1, 8192] fed as hc_hidden into MTP step 1",
    )

    manifest = {
        "model_dir": MODEL_DIR,
        "dtype": "bfloat16",
        "prompt_text": PROMPT_TEXT,
        "reasoning_effort": "off",
        "prompt_len": T,
        "prompt_ids": prompt_ids,
        "prompt_decoded": tok.decode(prompt_ids),
        "prefill_pred_token_id": d0,
        "decode_tok_ids_saved": gen_ids[:4],
        "decode_step_inputs": gen_ids[:num_decode_steps],
        "decode_step_outputs": gen_ids[1 : num_decode_steps + 1],
        "all_generated_ids": gen_ids,
        "all_generated_tokens": [tok.decode([t]) for t in gen_ids],
        "all_generated_text": gen_text,
        "verification": {
            "gdn_chunk_vs_recurrent": gdn_report,
            "qsa_dense_and_sparse": qsa_report,
            "mtp_self_draft_steps_0_to_3": mtp_self_draft_steps,
            "mtp_self_draft_exact_matches": f"{self_draft_matches}/4",
            "mtp_1step_comparison": mtp_1step_comp,
        },
        "files": files_meta,
        "peak_rss_gb_end": rss_gb(),
        "total_runtime_sec": time.time() - t_start,
    }

    manifest_path = os.path.join(GOLDENS_DIR, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote {len(files_meta)} golden .bin files + {manifest_path}")
    print(f"Total runtime: {time.time() - t_start:.2f}s | End RSS: {rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
