#!/usr/bin/env python3
"""Golden tensor dumper & verification suite for Qwen4-35B-A3B-Dflash2 (100% CPU-only).

Dumps C++-readable raw `.bin` tensors + `.pt` bundle + `manifest.json` + experiment
results JSON into `fp8/reference/golden/dflash2/`:
  - Prefill context KV (all 5 DFlash2 layers) on the canonical `T=16` prompt
  - Round 0 block-8 drafting (`[anchor_0, MASK x 7]`) with target taps, all 5 layer
    intermediates, final norm, top-16 candidates + unary logits, CandidateSelector
    hidden & edge scores `[7, 16, 16]`, and selected 7 draft tokens
  - Live 40L target verification of Round 0 + context KV append of accepted tokens
  - Round 1 block-8 drafting (`[anchor_1, MASK x 7]`) with all 5 layer intermediates,
    top-16 candidates, selector edge scores, selected 7 draft tokens, and target verify
  - Fixed-candidate-ID Gaudi2 FP8 parity audit & consolidated A/B experiment results

Run strictly on CPU with:
  HABANA_VISIBLE_MODULES="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      python3 fp8/reference/dump_dflash2_golden_cpu.py
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import qwen4_ref as qr  # noqa: E402
import qwen4_dflash2_ref as df2  # noqa: E402

torch.set_num_threads(48)

GOLDEN_DIR = SCRIPT_DIR / "golden" / "dflash2"
SCRATCH_DIR = SCRIPT_DIR / "golden" / "dflash2_scratch"

# Canonical T=16 prompt shared with `fp8/reference/golden/manifest.json`
PROMPT_TEXT = "The capital of France is Paris, and the capital of Japan is Tokyo. The"
PROMPT_TOKENS = [760, 6511, 314, 9338, 369, 11751, 11, 321, 279, 6511, 314, 6124, 369, 25358, 13, 561]

_DTYPE_NAMES = {
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.uint8: "uint8",
}

_NP_DTYPES = {
    "bf16": np.uint16,
    "fp32": np.float32,
    "fp16": np.float16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
}


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def tensor_metrics(ref: torch.Tensor, test: torch.Tensor) -> dict[str, float]:
    r = ref.float().reshape(-1)
    t = test.float().reshape(-1)
    diff = (r - t).abs()
    r_norm = r.norm().item()
    t_norm = t.norm().item()
    return {
        "rel_l2": diff.norm().item() / max(r_norm, 1e-12),
        "cos_sim": float(torch.dot(r, t).item() / max(r_norm * t_norm, 1e-12)) if r_norm > 0 and t_norm > 0 else 1.0,
        "max_abs": float(diff.max().item()),
    }


def save_raw_tensor(
    tensor: torch.Tensor,
    rel_path: str,
    base_dir: Path,
    manifest_entries: dict[str, Any],
    pt_store: dict[str, torch.Tensor],
    key: str,
) -> None:
    t = tensor.detach().cpu().contiguous()
    out_path = base_dir / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if t.dtype == torch.bfloat16:
        raw_bytes = t.view(torch.uint16).numpy().tobytes()
    else:
        raw_bytes = t.numpy().tobytes()
    out_path.write_bytes(raw_bytes)

    pt_store[key] = t
    tf = t.float() if t.numel() > 0 else torch.zeros(1)
    manifest_entries[key] = {
        "file": rel_path,
        "dtype": _DTYPE_NAMES[t.dtype],
        "shape": list(t.shape),
        "numel": int(t.numel()),
        "nbytes": len(raw_bytes),
        "min": float(tf.min().item()) if t.numel() > 0 else 0.0,
        "max": float(tf.max().item()) if t.numel() > 0 else 0.0,
        "l2_norm": float(tf.norm().item()) if t.numel() > 0 else 0.0,
    }


def dump_round_captures(
    prefix: str,
    cap: dict[str, Any],
    base_dir: Path,
    manifest_entries: dict[str, Any],
    pt_store: dict[str, torch.Tensor],
) -> None:
    """Dump all inputs, 5-layer intermediates, top-16 candidates, selector scores, and drafts for one round."""
    save_raw_tensor(cap["input_ids"].to(torch.int32), f"raw/{prefix}_input_ids.bin", base_dir, manifest_entries, pt_store, f"{prefix}.input_ids")
    save_raw_tensor(cap["positions"].to(torch.int32), f"raw/{prefix}_positions.bin", base_dir, manifest_entries, pt_store, f"{prefix}.positions")
    save_raw_tensor(cap["embed"], f"raw/{prefix}_embed.bin", base_dir, manifest_entries, pt_store, f"{prefix}.embed")

    for li, lcap in cap["layers"].items():
        for field in (
            "attn_in_norm",
            "attn_conv_pre",
            "q",
            "k_q",
            "v_q",
            "attn_ctx",
            "attn_out",
            "attn_conv_post",
            "residual_after_attn",
            "mlp_in_norm",
            "mlp_conv_pre",
            "mlp_out",
            "mlp_conv_post",
            "layer_out",
        ):
            save_raw_tensor(
                lcap[field],
                f"raw/{prefix}_L{li}_{field}.bin",
                base_dir,
                manifest_entries,
                pt_store,
                f"{prefix}.L{li}.{field}",
            )

    save_raw_tensor(cap["final_norm_hidden"], f"raw/{prefix}_final_norm_hidden.bin", base_dir, manifest_entries, pt_store, f"{prefix}.final_norm_hidden")
    save_raw_tensor(cap["draft_hidden"], f"raw/{prefix}_draft_hidden.bin", base_dir, manifest_entries, pt_store, f"{prefix}.draft_hidden")
    save_raw_tensor(cap["candidate_ids"].to(torch.int32), f"raw/{prefix}_candidate_ids.bin", base_dir, manifest_entries, pt_store, f"{prefix}.candidate_ids")
    save_raw_tensor(cap["unary_logits"].to(torch.float32), f"raw/{prefix}_unary_logits.bin", base_dir, manifest_entries, pt_store, f"{prefix}.unary_logits")
    save_raw_tensor(cap["selector_hidden"], f"raw/{prefix}_selector_hidden.bin", base_dir, manifest_entries, pt_store, f"{prefix}.selector_hidden")
    save_raw_tensor(cap["edge_scores"].to(torch.float32), f"raw/{prefix}_edge_scores.bin", base_dir, manifest_entries, pt_store, f"{prefix}.edge_scores")
    save_raw_tensor(cap["selected_draft_tokens"].to(torch.int32), f"raw/{prefix}_selected_draft_tokens.bin", base_dir, manifest_entries, pt_store, f"{prefix}.selected_draft_tokens")
    save_raw_tensor(cap["selected_viterbi"].to(torch.int32), f"raw/{prefix}_selected_viterbi.bin", base_dir, manifest_entries, pt_store, f"{prefix}.selected_viterbi")
    save_raw_tensor(cap["selected_unary"].to(torch.int32), f"raw/{prefix}_selected_unary.bin", base_dir, manifest_entries, pt_store, f"{prefix}.selected_unary")


def dump_ctx_append(
    prefix: str,
    cap: dict[str, Any],
    base_dir: Path,
    manifest_entries: dict[str, Any],
    pt_store: dict[str, torch.Tensor],
) -> None:
    save_raw_tensor(cap["concat_taps"], f"raw/{prefix}_concat_taps.bin", base_dir, manifest_entries, pt_store, f"{prefix}.concat_taps")
    save_raw_tensor(cap["context_positions"].to(torch.int32), f"raw/{prefix}_positions.bin", base_dir, manifest_entries, pt_store, f"{prefix}.positions")
    save_raw_tensor(cap["context_states"], f"raw/{prefix}_context_states.bin", base_dir, manifest_entries, pt_store, f"{prefix}.context_states")
    save_raw_tensor(cap["normed_context_states"], f"raw/{prefix}_normed_context_states.bin", base_dir, manifest_entries, pt_store, f"{prefix}.normed_context_states")
    for li in range(5):
        save_raw_tensor(cap[f"k_ctx_L{li}"], f"raw/{prefix}_k_ctx_L{li}.bin", base_dir, manifest_entries, pt_store, f"{prefix}.k_ctx_L{li}")
        save_raw_tensor(cap[f"v_ctx_L{li}"], f"raw/{prefix}_v_ctx_L{li}.bin", base_dir, manifest_entries, pt_store, f"{prefix}.v_ctx_L{li}")


def validate_golden_dir(base_dir: Path, manifest: dict[str, Any], pt_store: dict[str, torch.Tensor]) -> None:
    """Validate every `.bin` tensor against manifest and `.pt` bundle (exact bytes, zero NaN/Inf)."""
    entries = manifest["tensors"]
    n_checked = 0
    for key, info in entries.items():
        path = base_dir / info["file"]
        assert path.exists(), f"Missing golden file: {path}"
        raw = path.read_bytes()
        assert len(raw) == info["nbytes"], f"{key}: expected {info['nbytes']} bytes, got {len(raw)}"

        ref_t = pt_store[key]
        assert list(ref_t.shape) == info["shape"], f"{key}: shape mismatch"
        if info["numel"] > 0:
            arr = np.frombuffer(raw, dtype=_NP_DTYPES[info["dtype"]]).reshape(info["shape"])
            if info["dtype"] == "bf16":
                reloaded = torch.from_numpy(arr.copy()).view(torch.bfloat16)
            else:
                reloaded = torch.from_numpy(arr.copy())
            assert torch.equal(reloaded, ref_t), f"{key}: bit-exact reload mismatch!"
            rf = reloaded.float()
            assert not torch.isnan(rf).any().item(), f"{key}: contains NaN!"
            assert not torch.isinf(rf).any().item(), f"{key}: contains Inf!"
        n_checked += 1
    print(f"[Validation] PASS: {n_checked}/{len(entries)} golden `.bin` tensors verified bit-exact with 0 NaN/Inf.", flush=True)


@torch.no_grad()
def run_fixed_cand_fp8_audit(
    target: qr.Qwen4ReferenceRunner,
    dflash_bf16: df2.Qwen4DFlash2Model,
    lm_head_w: torch.Tensor,
    prefill_taps: torch.Tensor,
    anchor_0: int,
) -> dict[str, Any]:
    """Check Gaudi2 FP8 parity on Round 0 both end-to-end and with fixed `candidate_ids`."""
    lm_head_fp8_deq, _, _ = qr.quantize_gaudi2_fp8_per_channel(lm_head_w, max_val=240.0, out_dtype=torch.bfloat16)
    dflash_fp8_proj = df2.Qwen4DFlash2Model(
        checkpoint_dir=df2.DEFAULT_DFLASH2_CHECKPOINT_DIR,
        embed_tokens_fn=target.embed_tokens,
        lm_head_weight=lm_head_w,
        weight_transform=df2.make_gaudi2_fp8_dflash2_transform(quantize_projections=True, quantize_codebooks=False),
    )
    dflash_fp8_all = df2.Qwen4DFlash2Model(
        checkpoint_dir=df2.DEFAULT_DFLASH2_CHECKPOINT_DIR,
        embed_tokens_fn=target.embed_tokens,
        lm_head_weight=lm_head_fp8_deq,
        weight_transform=df2.make_gaudi2_fp8_dflash2_transform(quantize_projections=True, quantize_codebooks=True),
    )

    pos = torch.arange(prefill_taps.shape[0], dtype=torch.int64)
    kv_ref = dflash_bf16.init_kv_state()
    dflash_bf16.append_context(prefill_taps, pos, kv_ref)
    ref = dflash_bf16.draft_block(anchor_0, kv_ref)

    audit: dict[str, Any] = {}
    for name, mod, lmw in [
        ("fp8_proj_bf16_lmhead_bf16_cb", dflash_fp8_proj, lm_head_w),
        ("fp8_proj_fp8_lmhead_bf16_cb", dflash_fp8_proj, lm_head_fp8_deq),
        ("fp8_proj_fp8_lmhead_fp8_cb", dflash_fp8_all, lm_head_fp8_deq),
    ]:
        kv = mod.init_kv_state()
        mod.append_context(prefill_taps, pos, kv)
        out = mod.draft_block(anchor_0, kv, lm_head_weight=lmw)
        # Score edges on the SAME candidate_ids as BF16 ref to isolate quantization error from rank-15/16 swaps
        fixed_scores, _ = mod.candidate_selector.score_edges(
            ref["candidate_ids"].unsqueeze(0),
            out["logits"].gather(-1, ref["candidate_ids"]).float().unsqueeze(0),
            out["draft_hidden"].unsqueeze(0),
            torch.tensor([anchor_0], dtype=torch.int64),
        )
        audit[name] = {
            "selected_tokens": out["selected_tokens"].tolist(),
            "ref_selected_tokens": ref["selected_tokens"].tolist(),
            "draft_token_agree": int((out["selected_tokens"] == ref["selected_tokens"]).sum().item()),
            "draft_hidden": tensor_metrics(ref["draft_hidden"], out["draft_hidden"]),
            "logits": tensor_metrics(ref["logits"], out["logits"]),
            "edge_scores_fixed_cands": tensor_metrics(ref["edge_scores"], fixed_scores[0]),
        }
    return audit


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(qr.DEFAULT_CHECKPOINT_DIR, trust_remote_code=True)

    # Verify PROMPT_TOKENS match tokenizer exactly
    enc = tok.encode(PROMPT_TEXT, add_special_tokens=False)
    assert enc == PROMPT_TOKENS, f"Token mismatch: {enc} vs {PROMPT_TOKENS}"
    print(f"Canonical T={len(PROMPT_TOKENS)} prompt verified: {PROMPT_TEXT!r}", flush=True)

    tap_layers_set = set(df2.CANONICAL_TAP_CAPTURE_LAYERS)  # {20, 24, 28, 32, 36}

    manifest_entries: dict[str, Any] = {}
    pt_store: dict[str, torch.Tensor] = {}

    with qr.Qwen4ReferenceRunner(qr.DEFAULT_CHECKPOINT_DIR, cache_lm_head=True) as target:
        lm_head_w = target.loader.get_tensor("lm_head.weight")
        dflash = df2.Qwen4DFlash2Model(
            checkpoint_dir=df2.DEFAULT_DFLASH2_CHECKPOINT_DIR,
            embed_tokens_fn=target.embed_tokens,
            lm_head_weight=lm_head_w,
        )

        # Verify mask token embedding in target checkpoint
        mask_id = dflash.config.mask_token_id
        mask_emb = target.embed_tokens(torch.tensor([mask_id], dtype=torch.int64))[0]
        print(
            f"Target embed_tokens[{mask_id}] (<|MASK|>): norm={mask_emb.float().norm().item():.6f}, "
            f"nnz={int((mask_emb != 0).sum().item())}/{mask_emb.numel()}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 1. Target Prefill (T=16) + DFlash2 Context Prefill KV
        # ------------------------------------------------------------------
        t_state = target.init_state(with_mtp=False)
        p_toks = torch.tensor(PROMPT_TOKENS, dtype=torch.int64)
        t_p = time.time()
        prefill_out = target.forward(
            p_toks,
            t_state,
            compute_logits=True,
            logits_last_only=True,
            gdn_mode="chunk",
            capture_layers=tap_layers_set,
        )
        anchor_0 = int(prefill_out["logits"][-1].argmax().item())
        print(
            f"Target prefill (T=16) done in {time.time() - t_p:.1f}s | anchor_0={anchor_0} ({tok.decode([anchor_0])!r})",
            flush=True,
        )

        prefill_taps = df2.extract_canonical_dflash2_taps(prefill_out["captures"])  # [16, 10240]
        kv_df = dflash.init_kv_state()
        prefill_ctx_cap: dict[str, Any] = {}
        dflash.append_context(prefill_taps, torch.arange(len(PROMPT_TOKENS), dtype=torch.int64), kv_df, capture=prefill_ctx_cap)

        save_raw_tensor(p_toks.to(torch.int32), "raw/prompt_tokens.bin", GOLDEN_DIR, manifest_entries, pt_store, "prompt_tokens")
        save_raw_tensor(mask_emb, "raw/mask_token_embed.bin", GOLDEN_DIR, manifest_entries, pt_store, "mask_token_embed")
        # Save individual 5 target taps (L20, L24, L28, L32, L36 attn_in) as well as concatenated [16, 10240]
        for slot, cap_lid in enumerate(df2.CANONICAL_TAP_CAPTURE_LAYERS):
            save_raw_tensor(
                prefill_out["captures"][cap_lid]["attn_in"],
                f"raw/prefill_tap_slot{slot}_L{cap_lid}_attn_in.bin",
                GOLDEN_DIR,
                manifest_entries,
                pt_store,
                f"prefill.tap_slot{slot}_L{cap_lid}_attn_in",
            )
        dump_ctx_append("prefill_ctx", prefill_ctx_cap, GOLDEN_DIR, manifest_entries, pt_store)

        # ------------------------------------------------------------------
        # 2. Round 0: Block-8 DFlash2 Drafting (`[anchor_0, MASK x 7]`)
        # ------------------------------------------------------------------
        r0_cap: dict[str, Any] = {}
        r0_out = dflash.draft_block(anchor_token_id=anchor_0, kv_state=kv_df, selector_mode="greedy", capture=r0_cap)
        r0_drafts = r0_out["selected_tokens"].tolist()
        print(
            f"Round 0 drafted 7 tokens: {r0_drafts} -> {tok.decode([anchor_0] + r0_drafts)!r}",
            flush=True,
        )
        dump_round_captures("round0", r0_cap, GOLDEN_DIR, manifest_entries, pt_store)

        # ------------------------------------------------------------------
        # 3. Live 40L Target Verification of Round 0 (`[anchor_0, d0..d6]`)
        # ------------------------------------------------------------------
        snap_before_r0 = t_state.clone()
        r0_verify_block = torch.tensor([anchor_0] + r0_drafts, dtype=torch.int64)
        t_v0 = time.time()
        v0_out = target.forward(
            r0_verify_block,
            t_state,
            compute_logits=True,
            logits_last_only=False,
            gdn_mode="recurrent",
            capture_layers=tap_layers_set,
        )
        v0_preds = v0_out["logits"].argmax(dim=-1).tolist()
        r0_accepted_drafts = 0
        for j in range(7):
            if r0_drafts[j] == v0_preds[j]:
                r0_accepted_drafts += 1
            else:
                break
        r0_emitted = 1 + r0_accepted_drafts
        anchor_1 = v0_preds[r0_accepted_drafts]
        print(
            f"Round 0 target verify done in {time.time() - t_v0:.1f}s | accepted_drafts={r0_accepted_drafts}/7 "
            f"(emitted={r0_emitted}) | target_preds={v0_preds} | anchor_1={anchor_1} ({tok.decode([anchor_1])!r})",
            flush=True,
        )

        # Roll back target state if partial acceptance and advance by exact `r0_emitted` valid tokens
        if r0_accepted_drafts < 7:
            t_state = snap_before_r0
            target.forward(
                r0_verify_block[:r0_emitted],
                t_state,
                compute_logits=False,
                gdn_mode="recurrent",
                capture_layers=None,
            )

        # Append the `r0_emitted` accepted target taps at positions [16 .. 16 + r0_emitted - 1] to DFlash2 KV
        r0_append_taps = df2.extract_canonical_dflash2_taps(v0_out["captures"])[:r0_emitted]
        r0_append_pos = torch.arange(kv_df.ctx_len, kv_df.ctx_len + r0_emitted, dtype=torch.int64)
        r0_append_cap: dict[str, Any] = {}
        dflash.append_context(r0_append_taps, r0_append_pos, kv_df, capture=r0_append_cap)
        dump_ctx_append("round0_ctx_append", r0_append_cap, GOLDEN_DIR, manifest_entries, pt_store)
        save_raw_tensor(
            torch.tensor(v0_preds, dtype=torch.int32),
            "raw/round0_target_verify_preds.bin",
            GOLDEN_DIR,
            manifest_entries,
            pt_store,
            "round0.target_verify_preds",
        )

        # ------------------------------------------------------------------
        # 4. Round 1: Block-8 DFlash2 Drafting (`[anchor_1, MASK x 7]`)
        # ------------------------------------------------------------------
        r1_cap: dict[str, Any] = {}
        r1_out = dflash.draft_block(anchor_token_id=anchor_1, kv_state=kv_df, selector_mode="greedy", capture=r1_cap)
        r1_drafts = r1_out["selected_tokens"].tolist()
        print(
            f"Round 1 drafted 7 tokens (ctx_len={kv_df.ctx_len}): {r1_drafts} -> {tok.decode([anchor_1] + r1_drafts)!r}",
            flush=True,
        )
        dump_round_captures("round1", r1_cap, GOLDEN_DIR, manifest_entries, pt_store)

        # Live 40L target verification of Round 1
        r1_verify_block = torch.tensor([anchor_1] + r1_drafts, dtype=torch.int64)
        t_v1 = time.time()
        v1_out = target.forward(
            r1_verify_block,
            t_state,
            compute_logits=True,
            logits_last_only=False,
            gdn_mode="recurrent",
            capture_layers=None,
        )
        v1_preds = v1_out["logits"].argmax(dim=-1).tolist()
        r1_accepted_drafts = 0
        for j in range(7):
            if r1_drafts[j] == v1_preds[j]:
                r1_accepted_drafts += 1
            else:
                break
        r1_emitted = 1 + r1_accepted_drafts
        anchor_2 = v1_preds[r1_accepted_drafts]
        print(
            f"Round 1 target verify done in {time.time() - t_v1:.1f}s | accepted_drafts={r1_accepted_drafts}/7 "
            f"(emitted={r1_emitted}) | target_preds={v1_preds} | anchor_2={anchor_2} ({tok.decode([anchor_2])!r})",
            flush=True,
        )
        save_raw_tensor(
            torch.tensor(v1_preds, dtype=torch.int32),
            "raw/round1_target_verify_preds.bin",
            GOLDEN_DIR,
            manifest_entries,
            pt_store,
            "round1.target_verify_preds",
        )

        # ------------------------------------------------------------------
        # 5. Fixed-candidate-ID Gaudi2 FP8 audit on golden Round 0
        # ------------------------------------------------------------------
        r0_fp8_audit = run_fixed_cand_fp8_audit(target, dflash, lm_head_w, prefill_taps, anchor_0)
        print("\n[Golden Round 0 Gaudi2 FP8 fixed-candidate audit]:", flush=True)
        for k, v in r0_fp8_audit.items():
            print(
                f"  {k:<32} | agree={v['draft_token_agree']}/7 | "
                f"hid_L2={v['draft_hidden']['rel_l2']:.4f} cos={v['draft_hidden']['cos_sim']:.6f} | "
                f"logits_L2={v['logits']['rel_l2']:.4f} cos={v['logits']['cos_sim']:.6f} | "
                f"edge_fixed_L2={v['edge_scores_fixed_cands']['rel_l2']:.4f} cos={v['edge_scores_fixed_cands']['cos_sim']:.6f}",
                flush=True,
            )

    # Save `.pt` bundle and `manifest.json`
    pt_path = GOLDEN_DIR / "golden_dflash2.pt"
    torch.save(pt_store, pt_path)

    manifest: dict[str, Any] = {
        "model": "Qwen4-35B-A3B-Dflash2",
        "target_checkpoint_dir": qr.DEFAULT_CHECKPOINT_DIR,
        "dflash2_checkpoint_dir": df2.DEFAULT_DFLASH2_CHECKPOINT_DIR,
        "canonical_tap_definition": {
            "mode": df2.CANONICAL_TAP_MODE,
            "target_layer_ids": list(df2.CANONICAL_TARGET_LAYER_IDS),
            "captured_attn_in_layers": list(df2.CANONICAL_TAP_CAPTURE_LAYERS),
            "formula": "concat([L(l+1).attn_hyper_connection.mix(layer_out[l]) for l in [19, 23, 27, 31, 35]], dim=-1)",
            "hidden_norm": "unshifted RMSNorm (use_gemma_norm=false, eps=1e-6)",
            "selector_path_algorithm": "greedy_walk (upstream vLLM/Gaudi select_path_reference)",
        },
        "mask_token_id": df2.DFlash2Config.from_checkpoint().mask_token_id,
        "block_size": 8,
        "num_draft_steps": 7,
        "prompt_text": PROMPT_TEXT,
        "prompt_tokens": PROMPT_TOKENS,
        "round0": {
            "ctx_len_before": len(PROMPT_TOKENS),
            "anchor_token_id": anchor_0,
            "draft_tokens": r0_drafts,
            "target_verify_preds": v0_preds,
            "accepted_drafts": r0_accepted_drafts,
            "emitted_tokens": r0_emitted,
            "next_anchor_token_id": anchor_1,
            "decoded_block": tok.decode([anchor_0] + r0_drafts),
        },
        "round1": {
            "ctx_len_before": len(PROMPT_TOKENS) + r0_emitted,
            "anchor_token_id": anchor_1,
            "draft_tokens": r1_drafts,
            "target_verify_preds": v1_preds,
            "accepted_drafts": r1_accepted_drafts,
            "emitted_tokens": r1_emitted,
            "next_anchor_token_id": anchor_2,
            "decoded_block": tok.decode([anchor_1] + r1_drafts),
        },
        "pt_bundles": ["golden_dflash2.pt"],
        "tensors": manifest_entries,
    }
    manifest_path = GOLDEN_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Merge multi-prompt A/B experiment results if present
    exp_out: dict[str, Any] = {"golden_round0_fp8_fixed_cand_audit": r0_fp8_audit}
    mp_json = SCRATCH_DIR / "multiprompt_ab_results.json"
    if mp_json.exists():
        exp_out["multiprompt_ab_and_fp8"] = json.loads(mp_json.read_text(encoding="utf-8"))
    exp_path = GOLDEN_DIR / "dflash2_experiment_results.json"
    exp_path.write_text(json.dumps(exp_out, indent=2), encoding="utf-8")

    # Bit-exact validation of all dumped files
    validate_golden_dir(GOLDEN_DIR, manifest, pt_store)
    print(
        f"Done! Dumped {len(manifest_entries)} tensors to {GOLDEN_DIR} "
        f"(peak RSS={rss_gib():.2f} GiB, wall={time.time() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
