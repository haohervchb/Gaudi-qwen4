// SPDX-License-Identifier: Apache-2.0
// Minimal 256-byte TPC no-op kernel used once after ELF upload to guarantee
// hardware TPC I-cache invalidation (`tpc_cmd = 0x0f` + `tpc_execute = 1`)
// across all 24 TPCs before running keep-warm / I$-prefetch plans.
void main(tensor dummy) {
    (void)dummy;
}
