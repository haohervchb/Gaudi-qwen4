// SPDX-License-Identifier: Apache-2.0
// Split L1I-resident (<32 KiB) ELF for 1-Plan FP8 MME MoE SwiGLU+Quant + Overlapped ScatterAdd (op=1).
#define Q4_FMO_OP_MASK 0x02
#include "qwen4_moe_mme_ops.c"
