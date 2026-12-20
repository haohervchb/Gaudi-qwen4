// SPDX-License-Identifier: Apache-2.0
// Prefill v10 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Fused `pv_acc(k) + gather(k+2)` BF16-V variant (`opt_pf_v10_qsa_pv_gather_bf16.o`).
#define V10PG_UPCAST_V 1
#include "opt_pf_v10_qsa_pv_gather_impl.h"
