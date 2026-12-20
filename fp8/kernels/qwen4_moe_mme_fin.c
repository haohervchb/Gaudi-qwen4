// SPDX-License-Identifier: Apache-2.0
// Split L1I-resident (<32 KiB) ELF for 1-Plan FP8 MME MoE ScatterAdd + Fused Finalize (+sh_out -> BF16) (op=2).
#define Q4_FMO_OP_MASK 0x04
#include "qwen4_moe_mme_ops.c"
