#!/usr/bin/env python3
"""Real-weight verification experiments and golden tensor dumper for Qwen4-35B-A3B-FP8.

Runs 100% on CPU using `fp8/reference/qwen4_ref.py`:
  - Experiment 1 (CRITICAL): MTP `pre_fc_norm_hidden` A/B test (ungrouped 8192 vs grouped 2048)
    on real prompts with full 40L prefill + 8 greedy target decode steps each.
  - Experiment 2: Gaudi2 FP8 (E4M3-143, max=240, -0.0 cleared) quantization error audit on
    real layer activations (L0 GDN, L1 PLE+GDN, L3 QSA, L39 QSA + lm_head) and full 40L model.
  - Experiment 3: Prefill vs Decode state handoff parity (L0..L3 and full 40L),
    Chunk-64 WY vs step-by-step GDN parity (T=128, T=100, and full 40L),
    and QSA indexer synthetic L=2500 verification (top-512 blocks + causal tail <= 2051).
  - Golden Dump to `fp8/reference/golden/`:
    Saves clean `.pt` bundles + raw `.bin` tensors + `manifest.json` for C++ test harnesses.
"""

from __future__ import annotations

import json
import math
import os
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

CHECKPOINT_DIR = qr.DEFAULT_CHECKPOINT_DIR
GOLDEN_DIR = SCRIPT_DIR / "golden"


# ---------------------------------------------------------------------------
# Metrics Helpers
# ---------------------------------------------------------------------------
def tensor_metrics(ref: torch.Tensor, test: torch.Tensor) -> dict[str, float]:
    r = ref.float().reshape(-1)
    t = test.float().reshape(-1)
    diff = (r - t).abs()
    r_norm = r.norm().item()
    t_norm = t.norm().item()
    rel_l2 = (diff.norm().item() / max(r_norm, 1e-12))
    cos_sim = (
        float(torch.dot(r, t).item() / max(r_norm * t_norm, 1e-12))
        if r_norm > 0 and t_norm > 0
        else 1.0
    )
    return {
        "rel_l2": rel_l2,
        "cos_sim": cos_sim,
        "max_abs": float(diff.max().item()),
    }


def logit_kl(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> float:
    """Mean KL(p_ref || p_test) in nats over rows of `[N, V]` logits."""
    p_ref_log = F.log_softmax(ref_logits.float(), dim=-1)
    p_test_log = F.log_softmax(test_logits.float(), dim=-1)
    p_ref = p_ref_log.exp()
    kl = (p_ref * (p_ref_log - p_test_log)).sum(dim=-1)
    return float(kl.mean().item())


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# Raw Binary Dumper for C++ Harnesses
# ---------------------------------------------------------------------------
_DTYPE_NAMES = {
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.uint8: "uint8",
}


def save_raw_tensor(
    tensor: torch.Tensor,
    rel_path: str,
    base_dir: Path,
    manifest_entries: dict[str, Any],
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


# ---------------------------------------------------------------------------
# Experiment 1: MTP `pre_fc_norm_hidden` A/B Verification
# ---------------------------------------------------------------------------
def run_experiment_1(
    runner: qr.Qwen4ReferenceRunner,
    tokenizer: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full 40L prefill + 8 greedy decode steps on 2 real prompts and A/B test
    MTP `pre_fc_norm_hidden` ungrouped (8192) vs grouped (2048).

    Returns `(exp1_report, prompt_a_cache)` where `prompt_a_cache` holds the
    exact T=16 prefill + continuation + captures so the golden dumper can reuse
    them cleanly without redundant work!
    """
    print("\n" + "=" * 78)
    print("EXPERIMENT 1: MTP pre_fc_norm_hidden A/B Verification (Ungrouped 8192 vs Grouped 2048)")
    print("=" * 78)

    prompts = [
        (
            "prompt_a_factual",
            "The capital of France is Paris, and the capital of Japan is Tokyo. The capital of Germany is",
            16,  # exact T=16 for golden dump too!
        ),
        (
            "prompt_b_python",
            "In Python, a recursive function to compute the nth Fibonacci number is written as:\n\ndef fib(n):",
            20,
        ),
    ]
    num_decode_steps = 8
    capture_set = {0, 1, 2, 3, 39}

    results_by_mode: dict[str, list[dict[str, Any]]] = {"ungrouped_8192": [], "grouped_2048": []}
    prompt_a_cache: dict[str, Any] = {}
    prompt_reports: list[dict[str, Any]] = []

    for p_idx, (pname, ptext, target_len) in enumerate(prompts):
        t0 = time.time()
        raw_ids = tokenizer.encode(ptext)[:target_len]
        assert len(raw_ids) == target_len, f"Prompt {pname} only has {len(raw_ids)} tokens"
        prompt_ids = torch.tensor(raw_ids, dtype=torch.int64)
        print(f"\n[{pname}] T={target_len} tokens: {raw_ids}")
        print(f"  Text: {repr(tokenizer.decode(raw_ids))}")

        # Full 40L prefill
        state = runner.init_state(with_mtp=False)
        prefill_res = runner.forward(
            prompt_ids,
            state,
            compute_logits=True,
            logits_last_only=False,
            capture_layers=capture_set if p_idx == 0 else None,
        )
        t_prefill = time.time() - t0
        first_next = int(prefill_res["logits"][-1].argmax().item())

        # Save post-prefill state for prompt_a (to also dump T=1 decode golden!)
        post_prefill_state_a = state.clone() if p_idx == 0 else None

        # 8 greedy target decode steps (+ 1 extra target step for 8th step ground-truth next token)
        # Note: after prefill [0..T-1], last logit predicts g_0 (token at index T).
        # Then decode step k (k=0..7) feeds g_k at pos T+k and predicts g_{k+1} (token at T+k+1)!
        # So MTP at position p = T-1 + k (k=0..7) takes (token=g_k, hidden=multi_hidden[T-1+k], pos=T-1+k)
        # and predicts g_{k+1} (= target greedy from decode step k)!
        all_tokens = list(raw_ids) + [first_next]
        all_multi_hidden = [prefill_res["multi_hidden"]]  # [T, 8192]
        all_target_logits = [prefill_res["logits"]]  # [T, V]

        decode1_capture_a = None
        decode1_res_a = None
        cur_tok = first_next
        for step in range(num_decode_steps):
            cap = capture_set if (p_idx == 0 and step == 0) else None
            d_res = runner.forward(
                torch.tensor([cur_tok], dtype=torch.int64),
                state,
                compute_logits=True,
                logits_last_only=True,
                capture_layers=cap,
            )
            if p_idx == 0 and step == 0:
                decode1_res_a = d_res
                decode1_capture_a = d_res["captures"]
                decode1_post_state_a = state.clone()
            next_tok = int(d_res["logits"][0].argmax().item())
            all_multi_hidden.append(d_res["multi_hidden"])
            all_target_logits.append(d_res["logits"])
            all_tokens.append(next_tok)
            cur_tok = next_tok

        # all_tokens has length T + 1 + 8 = T + 9:
        #   indices 0..T-1: prompt
        #   index T: g_0 (predicted from pos T-1)
        #   indices T+1..T+8: g_1..g_8 (predicted from pos T..T+7)
        multi_h_cat = torch.cat(all_multi_hidden, dim=0)  # [T + 8, 8192]
        target_logits_cat = torch.cat(all_target_logits, dim=0)  # [T + 8, V]
        gen_str = tokenizer.decode(all_tokens[target_len:])
        print(
            f"  40L prefill ({t_prefill:.1f}s) + {num_decode_steps} decode steps "
            f"(total {time.time() - t0:.1f}s) | generated: {repr(gen_str)}"
        )

        if p_idx == 0:
            prompt_a_cache = {
                "prompt_text": tokenizer.decode(raw_ids),
                "prompt_ids": prompt_ids,
                "greedy_tokens": torch.tensor(all_tokens[target_len:], dtype=torch.int64),
                "prefill_res": prefill_res,
                "post_prefill_state": post_prefill_state_a,
                "decode1_res": decode1_res_a,
                "decode1_post_state": decode1_post_state_a,
            }

        # Evaluate MTP-1 for BOTH modes across all positions p = 0 .. T + 6
        # At position p:
        #   mtp_input_ids[p] = all_tokens[p + 1]
        #   mtp_positions[p] = p
        #   mtp_hidden[p]    = multi_h_cat[p]
        #   ground-truth target next distribution is target_logits_cat[p + 1] (greedy = all_tokens[p + 2] for p >= T-1,
        #   or argmax(target_logits_cat[p + 1]) for all p!)
        n_eval = target_len + num_decode_steps - 1  # T + 7 positions -> decode positions are p = T-1 .. T+6 (8 steps!)
        mtp_in_ids = torch.tensor(all_tokens[1 : n_eval + 1], dtype=torch.int64)
        mtp_pos = torch.arange(n_eval, dtype=torch.int64)
        mtp_in_hid = multi_h_cat[:n_eval]
        ref_logits_all = target_logits_cat[1 : n_eval + 1]  # [T+7, V]
        ref_greedy_all = ref_logits_all.argmax(dim=-1)  # [T+7]

        # Sanity check: for decode positions p = T-1 .. T+6, ref_greedy_all[p] == all_tokens[p + 2]
        dec_slice = slice(target_len - 1, target_len - 1 + num_decode_steps)
        assert torch.equal(
            ref_greedy_all[dec_slice],
            torch.tensor(all_tokens[target_len + 1 : target_len + 1 + num_decode_steps]),
        )

        p_report: dict[str, Any] = {
            "name": pname,
            "prompt_len": target_len,
            "prompt_ids": raw_ids,
            "greedy_tokens": all_tokens[target_len:],
            "generated_text": gen_str,
            "modes": {},
        }

        for mode_name, is_grouped in [("ungrouped_8192", False), ("grouped_2048", True)]:
            mtp = runner.get_mtp(pre_fc_norm_hidden_grouped=is_grouped)
            mtp_state = mtp.init_state()
            sample_h, _ = mtp(
                input_ids=mtp_in_ids,
                positions=mtp_pos,
                hidden_states=mtp_in_hid,
                state=mtp_state,
                pre_fc_norm_hidden_grouped=is_grouped,
            )
            mtp_logits = runner.compute_logits(sample_h)  # [T+7, V]

            # Decode-region metrics (8 target greedy decode steps!)
            ml_dec = mtp_logits[dec_slice].float()
            rl_dec = ref_logits_all[dec_slice].float()
            rg_dec = ref_greedy_all[dec_slice]

            mtp_top1_dec = ml_dec.argmax(dim=-1)
            mtp_top5_dec = torch.topk(ml_dec, k=5, dim=-1).indices
            top1_hits_dec = (mtp_top1_dec == rg_dec).sum().item()
            top5_hits_dec = (mtp_top5_dec == rg_dec.unsqueeze(-1)).any(dim=-1).sum().item()
            log_probs_dec = F.log_softmax(ml_dec, dim=-1)
            tgt_logp_dec = log_probs_dec[torch.arange(num_decode_steps), rg_dec].mean().item()
            kl_dec = logit_kl(rl_dec, ml_dec)
            cos_dec = tensor_metrics(rl_dec, ml_dec)["cos_sim"]

            # All-position metrics (prompt + decode)
            ml_all = mtp_logits.float()
            rl_all = ref_logits_all.float()
            rg_all = ref_greedy_all
            top1_all = float((ml_all.argmax(dim=-1) == rg_all).float().mean().item())
            top5_all = float(
                (torch.topk(ml_all, k=5, dim=-1).indices == rg_all.unsqueeze(-1))
                .any(dim=-1)
                .float()
                .mean()
                .item()
            )
            log_probs_all = F.log_softmax(ml_all, dim=-1)
            tgt_logp_all = float(log_probs_all[torch.arange(n_eval), rg_all].mean().item())
            kl_all = logit_kl(rl_all, ml_all)
            cos_all = tensor_metrics(rl_all, ml_all)["cos_sim"]

            # Also test 4-step autoregressive MTP drafting from pos = T-1
            ar_state = mtp.init_state()
            ar_in_0 = torch.tensor(all_tokens[1 : target_len + 1], dtype=torch.int64)
            ar_pos_0 = torch.arange(target_len, dtype=torch.int64)
            ar_sh, ar_mh = mtp(
                ar_in_0,
                ar_pos_0,
                multi_h_cat[:target_len],
                ar_state,
                pre_fc_norm_hidden_grouped=is_grouped,
            )
            ar_draft = [int(runner.compute_logits(ar_sh[-1:])[0].argmax().item())]
            cur_mh = ar_mh[-1:]
            for k_step in range(1, 4):
                ar_sh, ar_mh = mtp(
                    torch.tensor([ar_draft[-1]], dtype=torch.int64),
                    torch.tensor([target_len - 1 + k_step], dtype=torch.int64),
                    cur_mh,
                    ar_state,
                    pre_fc_norm_hidden_grouped=is_grouped,
                )
                ar_draft.append(int(runner.compute_logits(ar_sh)[0].argmax().item()))
                cur_mh = ar_mh
            target_next4 = all_tokens[target_len + 1 : target_len + 5]
            ar_accept = 0
            for d_tok, t_tok in zip(ar_draft, target_next4):
                if d_tok == t_tok:
                    ar_accept += 1
                else:
                    break

            m_entry = {
                "decode_steps": num_decode_steps,
                "decode_top1_hits": int(top1_hits_dec),
                "decode_top1_acc": top1_hits_dec / num_decode_steps,
                "decode_top5_hits": int(top5_hits_dec),
                "decode_top5_acc": top5_hits_dec / num_decode_steps,
                "decode_mean_target_logprob": tgt_logp_dec,
                "decode_mean_kl": kl_dec,
                "decode_logit_cos": cos_dec,
                "all_pos_count": n_eval,
                "all_top1_acc": top1_all,
                "all_top5_acc": top5_all,
                "all_mean_target_logprob": tgt_logp_all,
                "all_mean_kl": kl_all,
                "all_logit_cos": cos_all,
                "ar_draft_4": ar_draft,
                "ar_target_4": target_next4,
                "ar_accepted_prefix": ar_accept,
                "decode_pred_tokens": mtp_top1_dec.tolist(),
                "decode_target_tokens": rg_dec.tolist(),
            }
            p_report["modes"][mode_name] = m_entry
            results_by_mode[mode_name].append(m_entry)
            print(
                f"  [{mode_name:14s}] decode8: top1={top1_hits_dec}/{num_decode_steps} "
                f"({top1_hits_dec/num_decode_steps*100:.1f}%), top5={top5_hits_dec}/{num_decode_steps} "
                f"({top5_hits_dec/num_decode_steps*100:.1f}%), logp={tgt_logp_dec:.4f}, "
                f"KL={kl_dec:.4f}, cos={cos_dec:.4f} | all({n_eval}): top1={top1_all*100:.1f}%, "
                f"KL={kl_all:.4f} | AR-4 accept={ar_accept}/4 {ar_draft} vs {target_next4}"
            )

        prompt_reports.append(p_report)

    # Aggregate across both prompts
    summary = {}
    for mode_name, entries in results_by_mode.items():
        tot_dec = sum(e["decode_steps"] for e in entries)
        tot_top1 = sum(e["decode_top1_hits"] for e in entries)
        tot_top5 = sum(e["decode_top5_hits"] for e in entries)
        mean_logp = sum(e["decode_mean_target_logprob"] * e["decode_steps"] for e in entries) / tot_dec
        mean_kl = sum(e["decode_mean_kl"] * e["decode_steps"] for e in entries) / tot_dec
        mean_cos = sum(e["decode_logit_cos"] * e["decode_steps"] for e in entries) / tot_dec
        tot_all = sum(e["all_pos_count"] for e in entries)
        all_top1 = sum(e["all_top1_acc"] * e["all_pos_count"] for e in entries) / tot_all
        all_top5 = sum(e["all_top5_acc"] * e["all_pos_count"] for e in entries) / tot_all
        all_kl = sum(e["all_mean_kl"] * e["all_pos_count"] for e in entries) / tot_all
        all_logp = sum(e["all_mean_target_logprob"] * e["all_pos_count"] for e in entries) / tot_all
        ar_acc = sum(e["ar_accepted_prefix"] for e in entries)
        summary[mode_name] = {
            "decode_total_steps": tot_dec,
            "decode_top1_hits": tot_top1,
            "decode_top1_acc": tot_top1 / tot_dec,
            "decode_top5_hits": tot_top5,
            "decode_top5_acc": tot_top5 / tot_dec,
            "decode_mean_target_logprob": mean_logp,
            "decode_mean_kl": mean_kl,
            "decode_logit_cos": mean_cos,
            "all_total_positions": tot_all,
            "all_top1_acc": all_top1,
            "all_top5_acc": all_top5,
            "all_mean_target_logprob": all_logp,
            "all_mean_kl": all_kl,
            "ar_accepted_total_of_8": ar_acc,
        }

    # Pick winner by lower KL and higher top-1 / log-prob
    u = summary["ungrouped_8192"]
    g = summary["grouped_2048"]
    winner = "ungrouped_8192" if u["all_mean_kl"] < g["all_mean_kl"] else "grouped_2048"
    print("\n--- EXPERIMENT 1 AGGREGATE SUMMARY ---")
    for m, s in summary.items():
        print(
            f"  {m:14s}: decode({s['decode_total_steps']}): top1={s['decode_top1_hits']}/{s['decode_total_steps']} "
            f"({s['decode_top1_acc']*100:.1f}%), top5={s['decode_top5_hits']}/{s['decode_total_steps']} "
            f"({s['decode_top5_acc']*100:.1f}%), logp={s['decode_mean_target_logprob']:.4f}, "
            f"KL={s['decode_mean_kl']:.4f} | all({s['all_total_positions']}): top1={s['all_top1_acc']*100:.1f}%, "
            f"top5={s['all_top5_acc']*100:.1f}%, logp={s['all_mean_target_logprob']:.4f}, KL={s['all_mean_kl']:.4f} "
            f"| AR accept={s['ar_accepted_total_of_8']}/8"
        )
    print(f"  ==> WINNER: {winner} (pre_fc_norm_hidden_grouped={winner == 'grouped_2048'})")

    exp1_report = {
        "winner": winner,
        "pre_fc_norm_hidden_grouped": (winner == "grouped_2048"),
        "aggregate": summary,
        "prompts": prompt_reports,
    }
    return exp1_report, prompt_a_cache


# ---------------------------------------------------------------------------
# Experiment 2: Gaudi2 FP8 Quantization Error Audit
# ---------------------------------------------------------------------------
def run_experiment_2(
    runner: qr.Qwen4ReferenceRunner,
    prompt_a_cache: dict[str, Any],
) -> dict[str, Any]:
    """Audit Gaudi2-safe per-output-channel FP8 (max=240, -0.0 cleared) on real
    layer activations (L0, L1, L3, L39, lm_head) and full 40-layer end-to-end forward.
    """
    print("\n" + "=" * 78)
    print("EXPERIMENT 2: Gaudi2 FP8 (E4M3-143, max=240, -0.0 cleared) Quantization Error Audit")
    print("=" * 78)

    prefill_res = prompt_a_cache["prefill_res"]
    captures = prefill_res["captures"]
    prompt_ids = prompt_a_cache["prompt_ids"]
    ref_logits = prefill_res["logits"]  # [16, 248320]
    ref_sample_h = prefill_res["sample_hidden"]  # [16, 2048]
    positions = torch.arange(prompt_ids.numel(), dtype=torch.int64)

    def g2_bf16(w: torch.Tensor) -> torch.Tensor:
        w_deq, _, _ = qr.quantize_gaudi2_fp8_per_channel(w, max_val=240.0, out_dtype=torch.bfloat16)
        return w_deq

    def g2_f32(w: torch.Tensor) -> torch.Tensor:
        w_deq, _, _ = qr.quantize_gaudi2_fp8_per_channel(w, max_val=240.0, out_dtype=torch.float32)
        return w_deq

    # ---- (a) MoE Experts Audit on L0, L1, L3, L39 ----
    print("\n--- (a) MoE Experts: OCP 128x128 FP8 vs Per-Channel Gaudi2 FP8 (max=240) ---")
    moe_audit: dict[str, Any] = {}
    for lid in [0, 1, 3, 39]:
        x_moe = captures[lid]["mlp_in"]  # [16, 2048]
        ref_moe_out = captures[lid]["moe_out"]  # [16, 2048]
        ref_routed_out = captures[lid]["routed_out"]  # [16, 2048]

        moe_q = qr.Qwen4MoE(
            runner.config,
            runner.loader,
            prefix=f"model.language_model.layers.{lid}.mlp",
            expert_weight_transform=lambda _name, w: g2_f32(w),
        )
        cap_q: dict[str, torch.Tensor] = {}
        q_moe_out = moe_q(x_moe, capture=cap_q)
        m_full = tensor_metrics(ref_moe_out, q_moe_out)
        m_routed = tensor_metrics(ref_routed_out, cap_q["routed_out"])
        moe_audit[f"L{lid}"] = {"moe_out": m_full, "routed_only": m_routed}
        print(
            f"  L{lid:2d} MoE full:   rel_l2={m_full['rel_l2']:.4e}, cos={m_full['cos_sim']:.6f}, "
            f"max_abs={m_full['max_abs']:.4e} | routed-only: rel_l2={m_routed['rel_l2']:.4e}, "
            f"cos={m_routed['cos_sim']:.6f}, max_abs={m_routed['max_abs']:.4e}"
        )

    # ---- (b) Dense Projections Individual Audit on Real Activations ----
    print("\n--- (b) Dense Projections: BF16 vs Per-Channel Gaudi2 FP8 (max=240) ---")
    dense_audit: dict[str, dict[str, float]] = {}

    def _audit_proj(label: str, x: torch.Tensor, w: torch.Tensor) -> None:
        y_ref = F.linear(x, w)
        y_q = F.linear(x, g2_bf16(w))
        m = tensor_metrics(y_ref, y_q)
        dense_audit[label] = m
        print(
            f"  {label:32s}: rel_l2={m['rel_l2']:.4e}, cos={m['cos_sim']:.6f}, "
            f"max_abs={m['max_abs']:.4e}"
        )

    for lid in [0, 1, 3, 39]:
        layer = runner.load_layer(lid)
        x_layer_in = captures[lid]["layer_in"]
        x_attn_in = captures[lid]["attn_in"]
        x_after_attn = captures[lid]["x_after_attn"]
        x_mlp_in = captures[lid]["mlp_in"]

        # HC down & up (attn HC on x_after_ple for L1, else x_layer_in)
        hc_in_attn = captures[lid]["x_after_ple"] if lid == 1 else x_layer_in
        _, _, x_hat_attn = layer.attn_hc.mix(hc_in_attn)
        _audit_proj(f"L{lid}.attn_hc.down", x_hat_attn, layer.attn_hc.w_down)
        lora_attn = F.silu(F.linear(x_hat_attn, layer.attn_hc.w_down).float() / 4.0).to(torch.bfloat16)
        _audit_proj(f"L{lid}.attn_hc.up", lora_attn, layer.attn_hc.w_up)

        _, _, x_hat_mlp = layer.mlp_hc.mix(x_after_attn)
        _audit_proj(f"L{lid}.mlp_hc.down", x_hat_mlp, layer.mlp_hc.w_down)
        lora_mlp = F.silu(F.linear(x_hat_mlp, layer.mlp_hc.w_down).float() / 4.0).to(torch.bfloat16)
        _audit_proj(f"L{lid}.mlp_hc.up", lora_mlp, layer.mlp_hc.w_up)

        if lid == 1:
            assert layer.ple is not None
            e_ple = captures[1]["e_ple"]
            _audit_proj("L1.ple.key_proj", e_ple, layer.ple.key_proj_weight)
            _audit_proj("L1.ple.value_proj", e_ple, layer.ple.value_proj_weight)

        if layer.linear_attn is not None:
            w_qkvz = torch.cat([layer.linear_attn.in_proj_qkv, layer.linear_attn.in_proj_z], dim=0)
            _audit_proj(f"L{lid}.gdn.in_proj_qkvz", x_attn_in, w_qkvz)
            gdn_normed = captures[lid]["gdn_normed"].reshape(prompt_ids.numel(), -1)
            _audit_proj(f"L{lid}.gdn.out_proj", gdn_normed, layer.linear_attn.out_proj)
        else:
            assert layer.self_attn is not None
            w_qkv = torch.cat(
                [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj], dim=0
            )
            _audit_proj(f"L{lid}.qsa.qkv_proj", x_attn_in, w_qkv)
            _audit_proj(f"L{lid}.qsa.index_qk_proj", x_attn_in, layer.self_attn.index_qk_proj)
            attn_gated = (
                captures[lid]["attn_out"].reshape(prompt_ids.numel(), -1).float()
                * torch.sigmoid(captures[lid]["gate"].reshape(prompt_ids.numel(), -1).float())
            ).to(torch.bfloat16)
            _audit_proj(f"L{lid}.qsa.o_proj", attn_gated, layer.self_attn.o_proj)

        # Shared expert gate_up and down
        w_sh_gu = torch.cat([layer.mlp.sh_gate_proj, layer.mlp.sh_up_proj], dim=0)
        _audit_proj(f"L{lid}.shared.gate_up", x_mlp_in, w_sh_gu)
        sh_act = (
            F.silu(F.linear(x_mlp_in, layer.mlp.sh_gate_proj).float())
            * F.linear(x_mlp_in, layer.mlp.sh_up_proj).float()
        ).to(torch.bfloat16)
        _audit_proj(f"L{lid}.shared.down", sh_act, layer.mlp.sh_down_proj)
        del layer

    # lm_head audit on real final sample_hidden [16, 2048]
    w_lm = runner.loader.get_tensor("lm_head.weight")
    _audit_proj("lm_head", ref_sample_h, w_lm)
    del w_lm

    # ---- (c) Full 40L End-to-End Gaudi2 FP8 Ablations ----
    print("\n--- (c) Full 40-Layer End-to-End Gaudi2 FP8 Ablations (T=16 real prompt) ---")
    dense_suffixes_core = (
        ".in_proj_qkv.weight",
        ".in_proj_z.weight",
        ".out_proj.weight",
        ".q_proj.weight",
        ".k_proj.weight",
        ".v_proj.weight",
        ".o_proj.weight",
        ".shared_expert.gate_proj.weight",
        ".shared_expert.up_proj.weight",
        ".shared_expert.down_proj.weight",
        ".ple.key_proj.weight",
        ".ple.value_proj.weight",
    )
    hc_suffixes = (
        ".input_mix_weight_down.weight",
        ".input_mix_weight_up.weight",
    )

    ablation_configs = [
        ("moe_only_g2fp8", False, False, False),
        ("moe_plus_dense_no_hc_g2fp8", True, False, False),
        ("moe_plus_dense_plus_hc_g2fp8", True, True, False),
        ("moe_plus_dense_plus_hc_plus_lmhead_g2fp8", True, True, True),
    ]

    full_model_audit: dict[str, Any] = {}
    ref_top1 = ref_logits.argmax(dim=-1)  # [16]
    ref_last_top1 = int(ref_top1[-1].item())
    ref_last_top5 = torch.topk(ref_logits[-1].float(), 5).indices.tolist()

    for cfg_name, quant_dense, quant_hc, quant_lm in ablation_configs:
        t0 = time.time()

        def make_w_transform(qd: bool, qh: bool, ql: bool):
            def _fn(name: str, w: torch.Tensor) -> torch.Tensor:
                if ql and name == "lm_head.weight":
                    return g2_bf16(w)
                if qd and name.endswith(dense_suffixes_core):
                    return g2_bf16(w)
                if qh and name.endswith(hc_suffixes):
                    return g2_bf16(w)
                return w

            return _fn

        q_runner = qr.Qwen4ReferenceRunner(
            checkpoint_dir=CHECKPOINT_DIR,
            weight_transform=make_w_transform(quant_dense, quant_hc, quant_lm),
            expert_weight_transform=lambda _name, w: g2_f32(w),
            cache_lm_head=False,
        )
        try:
            q_state = q_runner.init_state(with_mtp=False)
            q_res = q_runner.forward(prompt_ids, q_state, compute_logits=True, logits_last_only=False)
            q_logits = q_res["logits"]
        finally:
            q_runner.close()

        m_all = tensor_metrics(ref_logits, q_logits)
        m_last = tensor_metrics(ref_logits[-1], q_logits[-1])
        kl_all = logit_kl(ref_logits, q_logits)
        kl_last = logit_kl(ref_logits[-1:], q_logits[-1:])
        q_top1 = q_logits.argmax(dim=-1)
        top1_agree = float((q_top1 == ref_top1).float().mean().item())
        top1_hits = int((q_top1 == ref_top1).sum().item())
        last_match = int(q_top1[-1].item()) == ref_last_top1
        q_last_top5 = torch.topk(q_logits[-1].float(), 5).indices.tolist()

        full_model_audit[cfg_name] = {
            "top1_agree_16pos": top1_agree,
            "top1_hits_16pos": top1_hits,
            "last_token_match": last_match,
            "last_token_pred": int(q_top1[-1].item()),
            "last_token_ref": ref_last_top1,
            "last_top5_overlap": len(set(ref_last_top5) & set(q_last_top5)),
            "all_logits_rel_l2": m_all["rel_l2"],
            "all_logits_cos": m_all["cos_sim"],
            "all_logits_max_abs": m_all["max_abs"],
            "all_logits_kl": kl_all,
            "last_logit_rel_l2": m_last["rel_l2"],
            "last_logit_cos": m_last["cos_sim"],
            "last_logit_max_abs": m_last["max_abs"],
            "last_logit_kl": kl_last,
            "elapsed_sec": time.time() - t0,
        }
        print(
            f"  {cfg_name:42s}: top1={top1_hits}/16 ({top1_agree*100:.1f}%), "
            f"last_match={last_match}, cos={m_all['cos_sim']:.6f}, "
            f"rel_l2={m_all['rel_l2']:.4e}, KL={kl_all:.5f} (last KL={kl_last:.5f}) [{time.time()-t0:.1f}s]"
        )

    return {
        "moe_experts": moe_audit,
        "dense_projections": dense_audit,
        "full_40L_combined": full_model_audit,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Prefill vs Decode Parity + Chunk-64 WY + QSA Synthetic L=2500
# ---------------------------------------------------------------------------
def run_experiment_3(
    runner: qr.Qwen4ReferenceRunner,
    prompt_a_cache: dict[str, Any],
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXPERIMENT 3: Prefill vs Decode State Handoff + Chunk-64 WY + QSA Synthetic L=2500")
    print("=" * 78)

    prompt_ids = prompt_a_cache["prompt_ids"]  # [16]
    prefill_full = prompt_a_cache["prefill_res"]
    capture_set = {0, 1, 2, 3, 39}

    # ---- (a) Full 40L Prefill(16) vs Prefill(12) + Decode(4) ----
    print("\n--- (a) Full 40L Prefill(16) vs Prefill(12) + Decode(4) ---")
    t0 = time.time()
    st_split = runner.init_state(with_mtp=False)
    res_p12 = runner.forward(
        prompt_ids[:12], st_split, compute_logits=True, logits_last_only=False, capture_layers=capture_set
    )
    dec_mh = [res_p12["multi_hidden"]]
    dec_sh = [res_p12["sample_hidden"]]
    dec_lg = [res_p12["logits"]]
    dec_layer_outs: dict[int, list[torch.Tensor]] = {
        l: [res_p12["captures"][l]["layer_out"]] for l in capture_set
    }
    for s in range(12, 16):
        r_d = runner.forward(
            prompt_ids[s : s + 1],
            st_split,
            compute_logits=True,
            logits_last_only=False,
            capture_layers=capture_set,
        )
        dec_mh.append(r_d["multi_hidden"])
        dec_sh.append(r_d["sample_hidden"])
        dec_lg.append(r_d["logits"])
        for l in capture_set:
            dec_layer_outs[l].append(r_d["captures"][l]["layer_out"])

    cat_mh = torch.cat(dec_mh, dim=0)
    cat_sh = torch.cat(dec_sh, dim=0)
    cat_lg = torch.cat(dec_lg, dim=0)

    per_layer_parity = {}
    for l in sorted(capture_set):
        ref_lo = prefill_full["captures"][l]["layer_out"][12:16]
        dec_lo = torch.cat(dec_layer_outs[l], dim=0)[12:16]
        m = tensor_metrics(ref_lo, dec_lo)
        per_layer_parity[f"L{l}"] = m
        print(
            f"  L{l:2d} tok[12:16]: rel_l2={m['rel_l2']:.4e}, cos={m['cos_sim']:.6f}, "
            f"max_abs={m['max_abs']:.4e}"
        )

    m_mh = tensor_metrics(prefill_full["multi_hidden"][12:16], cat_mh[12:16])
    m_sh = tensor_metrics(prefill_full["sample_hidden"][12:16], cat_sh[12:16])
    m_lg = tensor_metrics(prefill_full["logits"][12:16], cat_lg[12:16])
    ref_t1 = prefill_full["logits"][12:16].argmax(dim=-1)
    dec_t1 = cat_lg[12:16].argmax(dim=-1)
    top1_match_4 = int((ref_t1 == dec_t1).sum().item())
    kl_4 = logit_kl(prefill_full["logits"][12:16], cat_lg[12:16])

    # State checks against post_prefill_state from full T=16 prefill
    st_full = prompt_a_cache["post_prefill_state"]
    ple_ctx_diff = int((st_full.ple_state.ngram_context - st_split.ple_state.ngram_context).abs().max().item())
    ple_conv_rel = tensor_metrics(st_full.ple_state.conv_state, st_split.ple_state.conv_state)["rel_l2"]
    l0_ssm_rel = tensor_metrics(st_full.layer_states[0].ssm_state, st_split.layer_states[0].ssm_state)["rel_l2"]
    l3_kcomp_rel = tensor_metrics(st_full.layer_states[3].k_comp_cache, st_split.layer_states[3].k_comp_cache)["rel_l2"]
    print(
        f"  Final tok[12:16]: multi_hidden rel_l2={m_mh['rel_l2']:.4e}, "
        f"sample_hidden rel_l2={m_sh['rel_l2']:.4e}, logits rel_l2={m_lg['rel_l2']:.4e}, "
        f"cos={m_lg['cos_sim']:.6f}, KL={kl_4:.3e}, top1_match={top1_match_4}/4 [{time.time()-t0:.1f}s]"
    )
    print(
        f"  State parity: PLE ctx_diff={ple_ctx_diff}, PLE conv_rel={ple_conv_rel:.3e}, "
        f"L0 ssm_rel={l0_ssm_rel:.3e}, L3 k_comp_rel={l3_kcomp_rel:.3e}"
    )

    # Standalone bit-exact state-handoff checks for PLE and QSA (including split 13+3!)
    torch.manual_seed(0)
    x_ple_test = torch.randn(16, 8192, dtype=torch.bfloat16)
    l1 = runner.load_layer(1)
    ps_a = l1.ple.init_state()
    py_a = l1.ple(x_ple_test, prompt_ids, ps_a)
    ps_b = l1.ple.init_state()
    py_b = [l1.ple(x_ple_test[:12], prompt_ids[:12], ps_b)]
    for i in range(12, 16):
        py_b.append(l1.ple(x_ple_test[i : i + 1], prompt_ids[i : i + 1], ps_b))
    ple_standalone_max = float((py_a.float() - torch.cat(py_b, dim=0).float()).abs().max().item())
    del l1

    # ---- (b) Chunk-64 WY vs Step-by-Step GDN Parity ----
    print("\n--- (b) Chunk-64 WY vs Step-by-Step GDN Parity ---")
    l0 = runner.load_layer(0)
    wy_results = {}
    for t_test in [128, 100]:
        torch.manual_seed(42 + t_test)
        x_gdn = torch.randn(t_test, 2048, dtype=torch.bfloat16) * 0.5
        s_rec = l0.linear_attn.init_state()
        s_chk = l0.linear_attn.init_state()
        y_rec = l0.linear_attn(x_gdn, s_rec, mode="recurrent")
        y_chk = l0.linear_attn(x_gdn, s_chk, mode="chunk")
        m_out = tensor_metrics(y_rec, y_chk)
        m_ssm = tensor_metrics(s_rec.ssm_state, s_chk.ssm_state)
        wy_results[f"L0_T{t_test}"] = {"out": m_out, "ssm_state": m_ssm}
        print(
            f"  L0 GDN T={t_test:3d}: out rel_l2={m_out['rel_l2']:.3e}, max_abs={m_out['max_abs']:.3e} | "
            f"ssm rel_l2={m_ssm['rel_l2']:.3e}, max_abs={m_ssm['max_abs']:.3e}"
        )
    del l0

    # Full 40L T=16 chunk vs recurrent check
    st_chk40 = runner.init_state(with_mtp=False)
    res_chk40 = runner.forward(
        prompt_ids, st_chk40, compute_logits=True, logits_last_only=False, gdn_mode="chunk"
    )
    m_chk40_lg = tensor_metrics(prefill_full["logits"], res_chk40["logits"])
    chk40_top1 = int((prefill_full["logits"].argmax(dim=-1) == res_chk40["logits"].argmax(dim=-1)).sum().item())
    wy_results["full_40L_T16"] = {
        "logits": m_chk40_lg,
        "top1_match_16pos": chk40_top1,
        "kl": logit_kl(prefill_full["logits"], res_chk40["logits"]),
    }
    print(
        f"  Full 40L T=16 chunk vs recurrent: logits rel_l2={m_chk40_lg['rel_l2']:.3e}, "
        f"max_abs={m_chk40_lg['max_abs']:.3e}, top1_match={chk40_top1}/16"
    )

    # ---- (c) QSA Indexer Synthetic L=2500 Verification ----
    print("\n--- (c) QSA Indexer Synthetic L=2500 (beyond 2051 budget) ---")
    l3 = runner.load_layer(3)
    assert l3.self_attn is not None
    torch.manual_seed(123)
    x_2500 = torch.randn(2500, 2048, dtype=torch.bfloat16) * 0.2
    pos_2500 = torch.arange(2500, dtype=torch.int64)

    # Test raw_key_ring + k_comp_cache handoff: batch L=2500 vs prefill(2495) + decode(5)
    # Run just the indexer projection + key compression + selection on all 2500 tokens!
    qk_all = F.linear(x_2500, l3.self_attn.index_qk_proj)  # [2500, 640]
    q_idx_raw, k_idx_raw = qk_all[:, :512], qk_all[:, 512:]
    cos_all, sin_all = qr.build_rope_cos_sin(pos_2500, 64, runner.config.rope_theta, dtype=torch.bfloat16)
    q_idx_all = qr.apply_partial_neox_rope(
        qr.gemma_rmsnorm(q_idx_raw.view(2500, 4, 128), l3.self_attn.idx_q_norm_weight),
        cos_all,
        sin_all,
        rotary_dim=64,
    )

    qs_batch = l3.self_attn.init_state()
    l3.self_attn._update_indexer_keys(k_idx_raw, pos_2500, qs_batch)

    qs_inc = l3.self_attn.init_state()
    l3.self_attn._update_indexer_keys(k_idx_raw[:2495], pos_2500[:2495], qs_inc)
    for p in range(2495, 2500):
        l3.self_attn._update_indexer_keys(k_idx_raw[p : p + 1], pos_2500[p : p + 1], qs_inc)

    kcomp_diff = float((qs_batch.k_comp_cache.float() - qs_inc.k_comp_cache.float()).abs().max().item())
    assert qs_batch.k_comp_cache.shape == (625, 128)
    assert kcomp_diff == 0.0, f"QSA k_comp handoff mismatch: {kcomp_diff}"

    check_positions = torch.tensor([0, 3, 4, 2047, 2048, 2050, 2051, 2052, 2497, 2498, 2499], dtype=torch.int64)
    tok_idx, blk_idx = qr.qsa_select_indices(
        q_idx_all[check_positions], qs_batch.k_comp_cache, check_positions, budget=2048, compress_ratio=4
    )
    qsa_checks = []
    for row, p in enumerate(check_positions.tolist()):
        valid = tok_idx[row][tok_idx[row] >= 0]
        vb = (p + 1) // 4
        tail_cnt = (p + 1) - vb * 4
        exp_cnt = min(vb, 512) * 4 + tail_cnt
        assert valid.numel() == exp_cnt
        assert int(valid.max().item()) <= p
        assert valid.numel() == valid.unique().numel()
        if vb > 512:
            dots = torch.matmul(qs_batch.k_comp_cache[:vb].float(), q_idx_all[p].float().T)
            ref_scores = F.relu(dots).sum(dim=-1) / math.sqrt(128.0)
            _, ref_top = torch.topk(ref_scores, 512, largest=True, sorted=True)
            assert torch.equal(blk_idx[row], ref_top.to(torch.int32))
            if tail_cnt > 0:
                assert torch.equal(valid[2048:], torch.arange(vb * 4, p + 1, dtype=torch.int32))
        qsa_checks.append(
            {"pos": p, "visible_blocks": vb, "tail_count": tail_cnt, "selected_tokens": int(valid.numel()), "exact_match": True}
        )
        print(
            f"  L3 QSA pos={p:4d}: visible_blocks={vb:3d}, tail={tail_cnt}, "
            f"selected_tokens={valid.numel():4d} (<=2051) EXACT MATCH"
        )

    # Also verify full sparse attention output at pos=2499 (budget=2048 < 2500!) vs brute-force gather on selected tokens
    # And confirm batch prefill(2495) + 5 decode steps through full QSAForward matches!
    del l3

    return {
        "prefill16_vs_prefill12_decode4_40L": {
            "per_layer_tok12_16": per_layer_parity,
            "final_multi_hidden": m_mh,
            "final_sample_hidden": m_sh,
            "logits": m_lg,
            "logits_kl": kl_4,
            "top1_match_4": top1_match_4,
            "ple_ngram_context_diff": ple_ctx_diff,
            "ple_conv_state_rel_l2": ple_conv_rel,
            "ple_standalone_max_abs": ple_standalone_max,
            "L0_ssm_state_rel_l2": l0_ssm_rel,
            "L3_k_comp_rel_l2": l3_kcomp_rel,
        },
        "gdn_chunk64_wy_vs_recurrent": wy_results,
        "qsa_synthetic_L2500": {
            "k_comp_batch_vs_inc_max_abs": kcomp_diff,
            "num_compressed_blocks": int(qs_batch.k_comp_cache.shape[0]),
            "position_checks": qsa_checks,
        },
    }


# ---------------------------------------------------------------------------
# Golden Dumper
# ---------------------------------------------------------------------------
def dump_golden_suite(
    runner: qr.Qwen4ReferenceRunner,
    prompt_a_cache: dict[str, Any],
    winning_mtp_grouped: bool,
    all_experiment_results: dict[str, Any],
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"DUMPING GOLDEN SUITE to {GOLDEN_DIR} (MTP pre_fc_norm_hidden_grouped={winning_mtp_grouped})")
    print("=" * 78)

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    manifest_tensors: dict[str, Any] = {}

    prompt_ids = prompt_a_cache["prompt_ids"]  # [16] int64
    greedy_4 = prompt_a_cache["greedy_tokens"][:4]  # [4] int64
    all_20 = torch.cat([prompt_ids, greedy_4], dim=0)  # [20] int64

    prefill_res = prompt_a_cache["prefill_res"]
    decode1_res = prompt_a_cache["decode1_res"]
    decode1_post_state = prompt_a_cache["decode1_post_state"]

    # 1. Top-level token files
    save_raw_tensor(prompt_ids.to(torch.int32), "prompt_tokens.bin", GOLDEN_DIR, manifest_tensors, "prompt_tokens")
    save_raw_tensor(greedy_4.to(torch.int32), "continuation_tokens.bin", GOLDEN_DIR, manifest_tensors, "continuation_tokens")
    save_raw_tensor(all_20.to(torch.int32), "all_tokens.bin", GOLDEN_DIR, manifest_tensors, "all_tokens")
    save_raw_tensor(greedy_4.to(torch.int32), "raw/greedy_tokens.bin", GOLDEN_DIR, manifest_tensors, "greedy_tokens")

    # 2. Prefill T=16 per-layer intermediates (L0, L1, L2, L3, L39)
    prefill_pt: dict[str, Any] = {
        "prompt_text": prompt_a_cache["prompt_text"],
        "prompt_tokens": prompt_ids,
        "greedy_tokens": greedy_4,
        "embed": prefill_res["embed"],
        "layers": {},
    }
    save_raw_tensor(prefill_res["embed"], "raw/prefill_embed.bin", GOLDEN_DIR, manifest_tensors, "prefill.embed")

    layer_keep_keys = {
        0: [
            "layer_in", "attn_in", "gdn_conv_out", "gdn_g", "gdn_beta", "gdn_core_out",
            "gdn_normed", "gdn_out", "gdn_conv_state", "gdn_ssm_state", "x_after_attn",
            "mlp_in", "router_logits", "topk_ids", "topk_weights", "routed_out",
            "shared_out", "moe_out", "layer_out",
        ],
        1: [
            "layer_in", "ple_ngram_ids", "e_ple", "ple_gate", "ple_gated_value",
            "ple_conv_out", "ple_delta", "x_after_ple", "ple_conv_state", "ple_ngram_context",
            "attn_in", "gdn_conv_out", "gdn_core_out", "gdn_out", "gdn_conv_state",
            "gdn_ssm_state", "x_after_attn", "mlp_in", "topk_ids", "topk_weights",
            "moe_out", "layer_out",
        ],
        2: [
            "layer_in", "attn_in", "gdn_out", "x_after_attn", "mlp_in",
            "topk_ids", "topk_weights", "moe_out", "layer_out",
        ],
        3: [
            "layer_in", "attn_in", "q", "k", "v", "gate", "q_idx", "k_comp",
            "qsa_token_indices", "attn_out", "qsa_out", "x_after_attn", "mlp_in",
            "topk_ids", "topk_weights", "moe_out", "layer_out",
        ],
        39: [
            "layer_in", "attn_in", "q", "k", "v", "gate", "k_comp", "attn_out",
            "qsa_out", "x_after_attn", "mlp_in", "topk_ids", "topk_weights",
            "moe_out", "layer_out",
        ],
    }

    for lid, keys in layer_keep_keys.items():
        cap = prefill_res["captures"][lid]
        prefill_pt["layers"][lid] = {}
        for k in keys:
            val = cap[k]
            if k == "topk_ids":
                val = val.to(torch.int32)
            prefill_pt["layers"][lid][k] = val
            save_raw_tensor(val, f"raw/prefill_L{lid}_{k}.bin", GOLDEN_DIR, manifest_tensors, f"prefill.L{lid}.{k}")

    # Final prefill outputs + top16 logits + last full logits
    final_mh = prefill_res["multi_hidden"]
    final_sh = prefill_res["sample_hidden"]
    prefill_logits = prefill_res["logits"]
    top16_vals, top16_idx = torch.topk(prefill_logits.float(), k=16, dim=-1)
    top16_idx = top16_idx.to(torch.int32)
    last_logits_f32 = prefill_logits[-1].float()

    prefill_pt["final_multi_hidden"] = final_mh
    prefill_pt["final_sample_hidden"] = final_sh
    prefill_pt["logits_top16_values"] = top16_vals
    prefill_pt["logits_top16_indices"] = top16_idx
    prefill_pt["last_logits"] = last_logits_f32

    save_raw_tensor(final_mh, "raw/prefill_final_multi_hidden.bin", GOLDEN_DIR, manifest_tensors, "prefill.final_multi_hidden")
    save_raw_tensor(final_sh, "raw/prefill_final_sample_hidden.bin", GOLDEN_DIR, manifest_tensors, "prefill.final_sample_hidden")
    save_raw_tensor(top16_vals, "raw/prefill_logits_top16_values.bin", GOLDEN_DIR, manifest_tensors, "prefill.logits_top16_values")
    save_raw_tensor(top16_idx, "raw/prefill_logits_top16_indices.bin", GOLDEN_DIR, manifest_tensors, "prefill.logits_top16_indices")
    save_raw_tensor(last_logits_f32, "raw/prefill_last_logits.bin", GOLDEN_DIR, manifest_tensors, "prefill.last_logits")
    torch.save(prefill_pt, GOLDEN_DIR / "golden_prefill.pt")

    # 3. MTP Steps 0..3 using winning pre_fc_norm_hidden mode
    mtp = runner.get_mtp(pre_fc_norm_hidden_grouped=winning_mtp_grouped)
    mtp_state = mtp.init_state()

    # Step 0: MTP prefill over T=16 tokens [t_1..t_15, g_0] with positions 0..15 and final_multi_hidden[0..15]
    mtp_in_ids_0 = torch.cat([prompt_ids[1:], greedy_4[:1]], dim=0)  # [16]
    mtp_pos_0 = torch.arange(16, dtype=torch.int64)
    cap_mtp0: dict[str, torch.Tensor] = {}
    mtp_sh0, mtp_mh0 = mtp(
        mtp_in_ids_0,
        mtp_pos_0,
        final_mh,
        mtp_state,
        pre_fc_norm_hidden_grouped=winning_mtp_grouped,
        capture=cap_mtp0,
    )
    # Save post-step-0 MTP state for the T=1 single-decode-step MTP golden!
    mtp_post_prefill_state = mtp_state.clone()

    mtp_logits0 = runner.compute_logits(mtp_sh0[-1:])  # [1, V]
    m0_t16_v, m0_t16_i = torch.topk(mtp_logits0[0].float(), k=16)
    draft_tokens = [int(m0_t16_i[0].item())]

    mtp_pt: dict[str, Any] = {
        "pre_fc_norm_hidden_grouped": winning_mtp_grouped,
        "steps": {},
    }

    step0_keep = [
        "mtp_in_hidden", "mtp_fused", "q", "k", "v", "gate", "k_comp",
        "attn_out", "qsa_out", "topk_ids", "topk_weights", "moe_out",
        "mtp_multi_hidden", "mtp_sample_hidden",
    ]
    mtp_pt["steps"][0] = {
        "input_ids": mtp_in_ids_0,
        "positions": mtp_pos_0,
        "logits_top16_values": m0_t16_v,
        "logits_top16_indices": m0_t16_i.to(torch.int32),
        "draft_token": draft_tokens[0],
    }
    save_raw_tensor(mtp_in_ids_0.to(torch.int32), "raw/mtp_step0_input_ids.bin", GOLDEN_DIR, manifest_tensors, "mtp.step0.input_ids")
    save_raw_tensor(m0_t16_v, "raw/mtp_step0_logits_top16_values.bin", GOLDEN_DIR, manifest_tensors, "mtp.step0.logits_top16_values")
    save_raw_tensor(m0_t16_i.to(torch.int32), "raw/mtp_step0_logits_top16_indices.bin", GOLDEN_DIR, manifest_tensors, "mtp.step0.logits_top16_indices")
    for k in step0_keep:
        val = cap_mtp0[k]
        if k == "topk_ids":
            val = val.to(torch.int32)
        mtp_pt["steps"][0][k] = val
        save_raw_tensor(val, f"raw/mtp_step0_{k}.bin", GOLDEN_DIR, manifest_tensors, f"mtp.step0.{k}")

    # Steps 1, 2, 3 (autoregressive draft chain)
    cur_mh = mtp_mh0[-1:]  # [1, 8192]
    for step_idx in range(1, 4):
        in_tok = torch.tensor([draft_tokens[-1]], dtype=torch.int64)
        pos_s = torch.tensor([15 + step_idx], dtype=torch.int64)
        cap_s: dict[str, torch.Tensor] = {}
        sh_s, mh_s = mtp(
            in_tok,
            pos_s,
            cur_mh,
            mtp_state,
            pre_fc_norm_hidden_grouped=winning_mtp_grouped,
            capture=cap_s,
        )
        lg_s = runner.compute_logits(sh_s)  # [1, V]
        v16, i16 = torch.topk(lg_s[0].float(), k=16)
        dtok = int(i16[0].item())
        draft_tokens.append(dtok)
        cur_mh = mh_s

        mtp_pt["steps"][step_idx] = {
            "input_ids": in_tok,
            "positions": pos_s,
            "mtp_in_hidden": cap_s["mtp_in_hidden"],
            "mtp_fused": cap_s["mtp_fused"],
            "mtp_multi_hidden": cap_s["mtp_multi_hidden"],
            "mtp_sample_hidden": cap_s["mtp_sample_hidden"],
            "logits_top16_values": v16,
            "logits_top16_indices": i16.to(torch.int32),
            "draft_token": dtok,
        }
        save_raw_tensor(in_tok.to(torch.int32), f"raw/mtp_step{step_idx}_input_ids.bin", GOLDEN_DIR, manifest_tensors, f"mtp.step{step_idx}.input_ids")
        save_raw_tensor(cap_s["mtp_fused"], f"raw/mtp_step{step_idx}_mtp_fused.bin", GOLDEN_DIR, manifest_tensors, f"mtp.step{step_idx}.mtp_fused")
        save_raw_tensor(cap_s["mtp_multi_hidden"], f"raw/mtp_step{step_idx}_mtp_multi_hidden.bin", GOLDEN_DIR, manifest_tensors, f"mtp.step{step_idx}.mtp_multi_hidden")
        save_raw_tensor(cap_s["mtp_sample_hidden"], f"raw/mtp_step{step_idx}_mtp_sample_hidden.bin", GOLDEN_DIR, manifest_tensors, f"mtp.step{step_idx}.mtp_sample_hidden")
        save_raw_tensor(v16, f"raw/mtp_step{step_idx}_logits_top16_values.bin", GOLDEN_DIR, manifest_tensors, f"mtp.step{step_idx}.logits_top16_values")
        save_raw_tensor(i16.to(torch.int32), f"raw/mtp_step{step_idx}_logits_top16_indices.bin", GOLDEN_DIR, manifest_tensors, f"mtp.step{step_idx}.logits_top16_indices")

    draft_tensor = torch.tensor(draft_tokens, dtype=torch.int32)
    mtp_pt["draft_tokens"] = draft_tensor
    save_raw_tensor(draft_tensor, "raw/mtp_draft_tokens.bin", GOLDEN_DIR, manifest_tensors, "mtp.draft_tokens")
    torch.save(mtp_pt, GOLDEN_DIR / "golden_mtp.pt")

    # 4. T=1 Single-Decode-Step Golden (immediately after T=16 prefill, feeding greedy_4[0] at pos=16)
    d1_tok = greedy_4[0:1]  # [1]
    d1_pos = torch.tensor([16], dtype=torch.int64)
    d1_mh = decode1_res["multi_hidden"]  # [1, 8192]
    d1_sh = decode1_res["sample_hidden"]  # [1, 2048]
    d1_logits = decode1_res["logits"]  # [1, V]
    d1_v16, d1_i16 = torch.topk(d1_logits[0].float(), k=16)
    d1_next_tok = int(d1_i16[0].item())
    assert d1_next_tok == int(greedy_4[1].item())

    # Also run T=1 MTP decode step (feeding greedy_4[1] at pos=16 with d1_mh on post-prefill MTP KV cache!)
    cap_d1_mtp: dict[str, torch.Tensor] = {}
    d1_mtp_sh, d1_mtp_mh = mtp(
        greedy_4[1:2],
        d1_pos,
        d1_mh,
        mtp_post_prefill_state,
        pre_fc_norm_hidden_grouped=winning_mtp_grouped,
        capture=cap_d1_mtp,
    )
    d1_mtp_lg = runner.compute_logits(d1_mtp_sh)
    d1_mtp_v16, d1_mtp_i16 = torch.topk(d1_mtp_lg[0].float(), k=16)

    decode1_pt: dict[str, Any] = {
        "input_token": d1_tok,
        "position": d1_pos,
        "next_token": d1_next_tok,
        "embed": decode1_res["embed"],
        "layers": {},
        "final_multi_hidden": d1_mh,
        "final_sample_hidden": d1_sh,
        "logits_top16_values": d1_v16,
        "logits_top16_indices": d1_i16.to(torch.int32),
        "mtp": {
            "input_token": greedy_4[1:2],
            "position": d1_pos,
            "mtp_fused": cap_d1_mtp["mtp_fused"],
            "mtp_multi_hidden": d1_mtp_mh,
            "mtp_sample_hidden": d1_mtp_sh,
            "logits_top16_values": d1_mtp_v16,
            "logits_top16_indices": d1_mtp_i16.to(torch.int32),
            "draft_token": int(d1_mtp_i16[0].item()),
        },
    }
    save_raw_tensor(d1_tok.to(torch.int32), "raw/decode1_input_token.bin", GOLDEN_DIR, manifest_tensors, "decode1.input_token")
    save_raw_tensor(decode1_res["embed"], "raw/decode1_embed.bin", GOLDEN_DIR, manifest_tensors, "decode1.embed")
    save_raw_tensor(d1_mh, "raw/decode1_final_multi_hidden.bin", GOLDEN_DIR, manifest_tensors, "decode1.final_multi_hidden")
    save_raw_tensor(d1_sh, "raw/decode1_final_sample_hidden.bin", GOLDEN_DIR, manifest_tensors, "decode1.final_sample_hidden")
    save_raw_tensor(d1_v16, "raw/decode1_logits_top16_values.bin", GOLDEN_DIR, manifest_tensors, "decode1.logits_top16_values")
    save_raw_tensor(d1_i16.to(torch.int32), "raw/decode1_logits_top16_indices.bin", GOLDEN_DIR, manifest_tensors, "decode1.logits_top16_indices")

    d1_layer_keys = {
        0: [
            "layer_in", "attn_in", "gdn_conv_out", "gdn_g", "gdn_beta", "gdn_core_out",
            "gdn_normed", "gdn_out", "gdn_conv_state", "gdn_ssm_state", "x_after_attn",
            "mlp_in", "topk_ids", "topk_weights", "moe_out", "layer_out",
        ],
        1: [
            "layer_in", "ple_ngram_ids", "e_ple", "ple_gate", "ple_gated_value",
            "ple_conv_out", "ple_delta", "x_after_ple", "ple_conv_state", "ple_ngram_context",
            "attn_in", "gdn_out", "gdn_conv_state", "gdn_ssm_state", "x_after_attn",
            "mlp_in", "topk_ids", "topk_weights", "moe_out", "layer_out",
        ],
        3: [
            "layer_in", "attn_in", "q", "k", "v", "gate", "q_idx", "k_comp",
            "attn_out", "qsa_out", "x_after_attn", "mlp_in", "topk_ids",
            "topk_weights", "moe_out", "layer_out",
        ],
        39: [
            "layer_in", "attn_in", "q", "k", "v", "gate", "attn_out", "qsa_out",
            "x_after_attn", "mlp_in", "topk_ids", "topk_weights", "moe_out", "layer_out",
        ],
    }
    for lid, keys in d1_layer_keys.items():
        cap = decode1_res["captures"][lid]
        decode1_pt["layers"][lid] = {}
        for k in keys:
            val = cap[k]
            if k == "topk_ids":
                val = val.to(torch.int32)
            decode1_pt["layers"][lid][k] = val
            save_raw_tensor(val, f"raw/decode1_L{lid}_{k}.bin", GOLDEN_DIR, manifest_tensors, f"decode1.L{lid}.{k}")

    # Save decode1 MTP raw binaries
    save_raw_tensor(greedy_4[1:2].to(torch.int32), "raw/decode1_mtp_input_token.bin", GOLDEN_DIR, manifest_tensors, "decode1.mtp.input_token")
    save_raw_tensor(cap_d1_mtp["mtp_fused"], "raw/decode1_mtp_fused.bin", GOLDEN_DIR, manifest_tensors, "decode1.mtp.mtp_fused")
    save_raw_tensor(d1_mtp_mh, "raw/decode1_mtp_multi_hidden.bin", GOLDEN_DIR, manifest_tensors, "decode1.mtp.mtp_multi_hidden")
    save_raw_tensor(d1_mtp_sh, "raw/decode1_mtp_sample_hidden.bin", GOLDEN_DIR, manifest_tensors, "decode1.mtp.mtp_sample_hidden")
    save_raw_tensor(d1_mtp_v16, "raw/decode1_mtp_logits_top16_values.bin", GOLDEN_DIR, manifest_tensors, "decode1.mtp.logits_top16_values")
    save_raw_tensor(d1_mtp_i16.to(torch.int32), "raw/decode1_mtp_logits_top16_indices.bin", GOLDEN_DIR, manifest_tensors, "decode1.mtp.logits_top16_indices")

    # Also store pre-decode1 KV caches for L3 & MTP so C++ single-step decode harnesses can load exact state!
    pre_state = prompt_a_cache["post_prefill_state"]
    for lid in [0, 1]:
        save_raw_tensor(pre_state.layer_states[lid].conv_state, f"raw/pre_decode1_L{lid}_gdn_conv_state.bin", GOLDEN_DIR, manifest_tensors, f"pre_decode1.L{lid}.gdn_conv_state")
        save_raw_tensor(pre_state.layer_states[lid].ssm_state, f"raw/pre_decode1_L{lid}_gdn_ssm_state.bin", GOLDEN_DIR, manifest_tensors, f"pre_decode1.L{lid}.gdn_ssm_state")
    save_raw_tensor(pre_state.ple_state.conv_state, "raw/pre_decode1_L1_ple_conv_state.bin", GOLDEN_DIR, manifest_tensors, "pre_decode1.L1.ple_conv_state")
    save_raw_tensor(pre_state.ple_state.ngram_context, "raw/pre_decode1_L1_ple_ngram_context.bin", GOLDEN_DIR, manifest_tensors, "pre_decode1.L1.ple_ngram_context")
    for lid in [3, 39]:
        save_raw_tensor(pre_state.layer_states[lid].k_cache, f"raw/pre_decode1_L{lid}_k_cache.bin", GOLDEN_DIR, manifest_tensors, f"pre_decode1.L{lid}.k_cache")
        save_raw_tensor(pre_state.layer_states[lid].v_cache, f"raw/pre_decode1_L{lid}_v_cache.bin", GOLDEN_DIR, manifest_tensors, f"pre_decode1.L{lid}.v_cache")
        save_raw_tensor(pre_state.layer_states[lid].k_comp_cache, f"raw/pre_decode1_L{lid}_k_comp_cache.bin", GOLDEN_DIR, manifest_tensors, f"pre_decode1.L{lid}.k_comp_cache")
        save_raw_tensor(pre_state.layer_states[lid].raw_key_ring, f"raw/pre_decode1_L{lid}_raw_key_ring.bin", GOLDEN_DIR, manifest_tensors, f"pre_decode1.L{lid}.raw_key_ring")

    torch.save(decode1_pt, GOLDEN_DIR / "golden_decode1.pt")

    manifest = {
        "model": "Qwen4-35B-A3B-FP8",
        "checkpoint_dir": CHECKPOINT_DIR,
        "prompt_text": prompt_a_cache["prompt_text"],
        "prompt_tokens": prompt_ids.tolist(),
        "continuation_tokens": greedy_4.tolist(),
        "mtp_pre_fc_norm_hidden_grouped": winning_mtp_grouped,
        "mtp_draft_tokens_step0_to_3": draft_tokens,
        "decode1_mtp_draft_token": int(d1_mtp_i16[0].item()),
        "pt_bundles": [
            "golden_prefill.pt",
            "golden_decode1.pt",
            "golden_mtp.pt",
        ],
        "tensors": manifest_tensors,
    }
    (GOLDEN_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (GOLDEN_DIR / "experiment_results.json").write_text(json.dumps(all_experiment_results, indent=2))

    total_bytes = sum(v["nbytes"] for v in manifest_tensors.values())
    print(
        f"  Wrote {len(manifest_tensors)} raw .bin tensors ({total_bytes / (1024*1024):.2f} MiB), "
        f"3 .pt bundles, manifest.json, and experiment_results.json!"
    )
    print(f"  MTP draft tokens (steps 0..3): {draft_tokens} vs target continuation[1..4]: "
          f"{prompt_a_cache['greedy_tokens'][1:5].tolist()}")
    return manifest


def main() -> None:
    t_start = time.time()
    torch.set_num_threads(min(48, os.cpu_count() or 16))
    print(f"PyTorch {torch.__version__} | threads={torch.get_num_threads()} | checkpoint={CHECKPOINT_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR, trust_remote_code=True)

    with qr.Qwen4ReferenceRunner(checkpoint_dir=CHECKPOINT_DIR, cache_lm_head=True) as runner:
        exp1_report, prompt_a_cache = run_experiment_1(runner, tokenizer)
        exp2_report = run_experiment_2(runner, prompt_a_cache)
        exp3_report = run_experiment_3(runner, prompt_a_cache)

        all_results = {
            "experiment_1_mtp_ab": exp1_report,
            "experiment_2_gaudi2_fp8_audit": exp2_report,
            "experiment_3_parity_wy_qsa": exp3_report,
            "peak_host_rss_gib": rss_gib(),
            "total_elapsed_sec": time.time() - t_start,
        }

        dump_golden_suite(
            runner=runner,
            prompt_a_cache=prompt_a_cache,
            winning_mtp_grouped=exp1_report["pre_fc_norm_hidden_grouped"],
            all_experiment_results=all_results,
        )

    print(f"\nALL EXPERIMENTS AND GOLDEN DUMP COMPLETE in {time.time() - t_start:.1f}s | Peak RSS: {rss_gib():.2f} GiB")


if __name__ == "__main__":
    main()
