// SPDX-License-Identifier: Apache-2.0
// Card 6 (module_id=6) Hardware Parity & Benchmark Suite for Mission B.1:
//   1. qwen4_gqa_dec_v2_{direct,split,merge}.o (Block-64 Butterfly + 128-MAC/cy BF16-Acc32 PV + 4-tok aligned Split-KV)
//   2. Head-to-head vs baseline qwen4_gqa_dec_{direct,split,merge}.o (HBM-ECB+pin_shadow vs host_code)
//   3. Cross-ABI drop-in check (v2_split.o + baseline merge.o)
//   4. MME Q8_K{512,1024,2048} Union-Sparse R=8 speculative verify (exact per-token QSA + causal tail!)

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace ep4_direct;
using namespace qwen4_direct;

constexpr int kD = 256;
constexpr int kHq = 16;
constexpr int kHkv = 2;
constexpr int kGqa = 8;
constexpr int kQDim = kHq * kD; // 4096
constexpr float kScale = 0.0625f;

inline uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline DirectTpcTensor mk_1d(uint64_t addr, uint32_t d0, DType dt) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 1;
    t.sizes[0] = d0;
    return t;
}
inline DirectTpcTensor mk_2d(uint64_t addr, uint32_t d0, uint32_t d1, DType dt) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 2;
    t.sizes[0] = d0; t.sizes[1] = d1;
    return t;
}
inline DirectTpcTensor mk_3d(uint64_t addr, uint32_t d0, uint32_t d1, uint32_t d2, DType dt) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 3;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
    return t;
}
inline DirectTpcTensor mk_4d(uint64_t addr, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, DType dt) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 4;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3;
    return t;
}

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    int nans = 0;
};

Metrics compare_bf16_vs_f32(const uint16_t* got_bf, const float* ref, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, maxa = 0.0;
    int nans = 0;
    for (size_t i = 0; i < n; ++i) {
        float g = bf16_to_f32(got_bf[i]);
        float r = ref[i];
        if (!std::isfinite(g)) { ++nans; continue; }
        double d = static_cast<double>(g) - static_cast<double>(r);
        dot += static_cast<double>(g) * static_cast<double>(r);
        na += static_cast<double>(g) * static_cast<double>(g);
        nb += static_cast<double>(r) * static_cast<double>(r);
        diff2 += d * d;
        maxa = std::max(maxa, std::abs(d));
    }
    Metrics m;
    m.nans = nans;
    m.max_abs = maxa;
    m.rel_l2 = std::sqrt(diff2 / std::max(nb, 1e-30));
    m.cos_sim = dot / std::max(std::sqrt(na * nb), 1e-30);
    return m;
}

void cpu_ref_gqa_dec(
    int R, int cap, bool is_sparse, bool skip_gate, bool q_grouped,
    const uint16_t* q_bf,
    const uint16_t* k_bf,
    const uint16_t* v_bf,
    const int32_t* req_meta,
    const int32_t* top_blks,
    const uint16_t* gate_bf,
    std::vector<float>& out_f32)
{
    out_f32.assign(static_cast<size_t>(R) * kQDim, 0.0f);
    for (int r = 0; r < R; ++r) {
        int n_blocks   = req_meta[r * 4 + 0];
        int tail_start = req_meta[r * 4 + 1];
        int total_toks = req_meta[r * 4 + 3];
        int blk_toks   = n_blocks * 4;
        if (total_toks <= 0) continue;

        std::vector<int> slots(total_toks);
        for (int t = 0; t < total_toks; ++t) {
            if (!is_sparse) {
                slots[t] = t;
            } else if (t < blk_toks) {
                int b = top_blks[r * 512 + (t >> 2)];
                slots[t] = b * 4 + (t & 3);
            } else {
                slots[t] = tail_start + (t - blk_toks);
            }
        }

        for (int kvg = 0; kvg < kHkv; ++kvg) {
            const uint16_t* k_g = k_bf + static_cast<size_t>(kvg) * cap * kD;
            const uint16_t* v_g = v_bf + static_cast<size_t>(kvg) * cap * kD;
            for (int h = 0; h < kGqa; ++h) {
                int hq = kvg * kGqa + h;
                const uint16_t* q_row = q_grouped
                    ? (q_bf + ((static_cast<size_t>(kvg) * R + r) * kGqa + h) * kD)
                    : (q_bf + (static_cast<size_t>(r) * kHq + hq) * kD);

                std::vector<float> qf(kD);
                for (int d = 0; d < kD; ++d) qf[d] = bf16_to_f32(q_row[d]);

                std::vector<double> scores(total_toks);
                double mx = -1e30;
                for (int t = 0; t < total_toks; ++t) {
                    const uint16_t* kr = k_g + static_cast<size_t>(slots[t]) * kD;
                    double acc = 0.0;
                    for (int d = 0; d < kD; ++d) acc += static_cast<double>(qf[d]) * static_cast<double>(bf16_to_f32(kr[d]));
                    scores[t] = acc * kScale;
                    if (scores[t] > mx) mx = scores[t];
                }
                std::vector<double> probs(total_toks);
                double sum = 0.0;
                for (int t = 0; t < total_toks; ++t) {
                    probs[t] = std::exp(scores[t] - mx);
                    sum += probs[t];
                }
                double inv_sum = 1.0 / std::max(sum, 1e-30);
                std::vector<double> o(kD, 0.0);
                for (int t = 0; t < total_toks; ++t) {
                    double p = probs[t] * inv_sum;
                    const uint16_t* vr = v_g + static_cast<size_t>(slots[t]) * kD;
                    for (int d = 0; d < kD; ++d) o[d] += p * static_cast<double>(bf16_to_f32(vr[d]));
                }
                float* dst = out_f32.data() + static_cast<size_t>(r) * kQDim + hq * kD;
                const uint16_t* g_row = gate_bf + static_cast<size_t>(r) * kQDim + hq * kD;
                for (int d = 0; d < kD; ++d) {
                    double val = o[d];
                    if (!skip_gate) {
                        double gv = static_cast<double>(bf16_to_f32(g_row[d]));
                        val *= 1.0 / (1.0 + std::exp(-gv));
                    }
                    dst[d] = static_cast<float>(val);
                }
            }
        }
    }
}

struct UnionBuild {
    std::vector<int32_t> u_blks;
    std::vector<int32_t> q_pos;
    std::vector<uint32_t> q_blk_mask;
    int U = 0;
    int max_q_pos = 0;
};

UnionBuild build_union_r8(
    int Rq, int U_pad,
    const int32_t* req_meta,
    const int32_t* top_blks,
    const std::vector<int32_t>& q_positions)
{
    UnionBuild ub;
    ub.q_pos = q_positions;
    ub.q_blk_mask.assign(static_cast<size_t>(Rq) * 64, 0u);
    ub.max_q_pos = 0;
    for (int r = 0; r < Rq; ++r) ub.max_q_pos = std::max(ub.max_q_pos, q_positions[r]);

    std::vector<int32_t> all_blks;
    all_blks.reserve(static_cast<size_t>(Rq) * 514);
    for (int r = 0; r < Rq; ++r) {
        int nb = req_meta[r * 4 + 0];
        int tail_start = req_meta[r * 4 + 1];
        int tail_cnt   = req_meta[r * 4 + 2];
        for (int i = 0; i < nb; ++i) all_blks.push_back(top_blks[r * 512 + i]);
        if (tail_cnt > 0) all_blks.push_back(tail_start >> 2);
    }
    std::sort(all_blks.begin(), all_blks.end());
    all_blks.erase(std::unique(all_blks.begin(), all_blks.end()), all_blks.end());
    ub.U = static_cast<int>(all_blks.size());

    ub.u_blks.assign(U_pad, -1);
    std::unordered_map<int32_t, int> blk2idx;
    blk2idx.reserve(ub.U * 2);
    for (int i = 0; i < ub.U && i < U_pad; ++i) {
        ub.u_blks[i] = all_blks[i];
        blk2idx[all_blks[i]] = i;
    }
    for (int r = 0; r < Rq; ++r) {
        uint32_t* mrow = ub.q_blk_mask.data() + static_cast<size_t>(r) * 64;
        int nb = req_meta[r * 4 + 0];
        int tail_start = req_meta[r * 4 + 1];
        int tail_cnt   = req_meta[r * 4 + 2];
        for (int i = 0; i < nb; ++i) {
            auto it = blk2idx.find(top_blks[r * 512 + i]);
            if (it != blk2idx.end()) {
                int idx = it->second;
                mrow[idx >> 5] |= (1u << (idx & 31));
            }
        }
        if (tail_cnt > 0) {
            auto it = blk2idx.find(tail_start >> 2);
            if (it != blk2idx.end()) {
                int idx = it->second;
                mrow[idx >> 5] |= (1u << (idx & 31));
            }
        }
    }
    return ub;
}

double bench_plan(DirectPlan& pl, int warmup = 10, int iters = 100) {
    for (int i = 0; i < warmup; ++i) pl.run();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) pl.run();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

} // namespace

int main() {
    constexpr int kModId = 6;
    assert_allowed_module_id(kModId);
    ModuleFileLock lock(kModId);

    std::printf("=== Qwen4 GQA Decode v2 + MME Q8 Union-Sparse Hardware Parity & Bench (Card %d) ===\n", kModId);

    DeviceSession sess(qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json"), kModId, false);
    DirectRuntime rt(sess.id());

    const std::string kdir = qwen4_direct::bf16_path("kernels/build/");
    const std::string mdir = qwen4_direct::bf16_path("direct/mme_descs_gdnv2/");

    uint64_t k_base_direct = rt.load_tpc_elf(kdir + "qwen4_gqa_dec_direct.o");
    uint64_t k_base_split  = rt.load_tpc_elf(kdir + "qwen4_gqa_dec_split.o");
    uint64_t k_base_merge  = rt.load_tpc_elf(kdir + "qwen4_gqa_dec_merge.o");
    uint64_t k_v2_direct   = rt.load_tpc_elf(kdir + "qwen4_gqa_dec_v2_direct.o");
    uint64_t k_v2_split    = rt.load_tpc_elf(kdir + "qwen4_gqa_dec_v2_split.o");
    uint64_t k_v2_merge    = rt.load_tpc_elf(kdir + "qwen4_gqa_dec_v2_merge.o");
    uint64_t k_qsa_gather  = rt.load_tpc_elf(kdir + "qwen4_qsa_pf_gather.o");
    uint64_t k_qsa_fstep   = rt.load_tpc_elf(kdir + "qwen4_qsa_pf_fused_step.o");

    MmeTemplate m_qk_512  = MmeTemplate::load_dir(mdir + "gqa_qk_f32_Q8_K512");
    MmeTemplate m_pv_512  = MmeTemplate::load_dir(mdir + "gqa_pv_f32_Q8_K512");
    MmeTemplate m_qk_1024 = MmeTemplate::load_dir(mdir + "gqa_qk_f32_Q8_K1024");
    MmeTemplate m_pv_1024 = MmeTemplate::load_dir(mdir + "gqa_pv_f32_Q8_K1024");
    MmeTemplate m_qk_2048 = MmeTemplate::load_dir(mdir + "gqa_qk_f32_Q8_K2048");
    MmeTemplate m_pv_2048 = MmeTemplate::load_dir(mdir + "gqa_pv_f32_Q8_K2048");

    constexpr int kCap = 131072;
    constexpr int kMaxR = 8;
    constexpr int kMaxSplits = 16;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    std::vector<uint16_t> h_q(kMaxR * kQDim);
    std::vector<uint16_t> h_q_grp(kMaxR * kQDim);
    std::vector<uint16_t> h_gate(kMaxR * kQDim);
    std::vector<uint16_t> h_k(static_cast<size_t>(kHkv) * kCap * kD);
    std::vector<uint16_t> h_v(static_cast<size_t>(kHkv) * kCap * kD);

    for (auto& x : h_q) x = f32_to_bf16(dist(rng));
    for (auto& x : h_gate) x = f32_to_bf16(dist(rng) * 3.0f);
    uint32_t st = 1234567u;
    for (size_t i = 0; i < h_k.size(); ++i) {
        st = st * 1664525u + 1013904223u;
        h_k[i] = f32_to_bf16((static_cast<float>((st >> 8) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f) * 0.6f);
        st = st * 1664525u + 1013904223u;
        h_v[i] = f32_to_bf16((static_cast<float>((st >> 8) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f) * 0.6f);
    }

    auto make_q_grouped = [&](int R) {
        for (int r = 0; r < R; ++r) {
            for (int kvg = 0; kvg < 2; ++kvg) {
                for (int h = 0; h < 8; ++h) {
                    const uint16_t* src = h_q.data() + (r * 16 + kvg * 8 + h) * kD;
                    uint16_t* dst = h_q_grp.data() + ((kvg * R + r) * 8 + h) * kD;
                    std::memcpy(dst, src, kD * sizeof(uint16_t));
                }
            }
        }
    };

    DeviceMem d_q(sess.id(), h_q.size() * 2);
    DeviceMem d_q_grp(sess.id(), h_q.size() * 2);
    DeviceMem d_gate(sess.id(), h_gate.size() * 2);
    DeviceMem d_k(sess.id(), h_k.size() * 2);
    DeviceMem d_v(sess.id(), h_v.size() * 2);
    DeviceMem d_meta(sess.id(), kMaxR * 4 * 4);
    DeviceMem d_blks(sess.id(), kMaxR * 512 * 4);
    DeviceMem d_out(sess.id(), kMaxR * kQDim * 2);
    DeviceMem d_part_o(sess.id(), static_cast<size_t>(2 * kMaxR) * kMaxSplits * 8 * kD * 4);
    DeviceMem d_part_m(sess.id(), static_cast<size_t>(2 * kMaxR) * kMaxSplits * 8 * 4);
    DeviceMem d_part_l(sess.id(), static_cast<size_t>(2 * kMaxR) * kMaxSplits * 8 * 4);

    rt.upload_sync(h_q.data(), d_q.addr(), h_q.size() * 2);
    rt.upload_sync(h_gate.data(), d_gate.addr(), h_gate.size() * 2);
    rt.upload_sync(h_k.data(), d_k.addr(), h_k.size() * 2);
    rt.upload_sync(h_v.data(), d_v.addr(), h_v.size() * 2);

    auto make_sparse_meta = [&](int R, int seq_base, int extra_union_blks,
                                std::vector<int32_t>& meta, std::vector<int32_t>& blks,
                                std::vector<int32_t>& q_pos) {
        meta.assign(R * 4, 0);
        blks.assign(R * 512, 0);
        q_pos.resize(R);
        int max_blk = (seq_base - 4) >> 2;
        std::vector<int32_t> pool(max_blk);
        for (int i = 0; i < max_blk; ++i) pool[i] = i;
        std::mt19937 grng(1000 + seq_base + extra_union_blks * 17);
        std::shuffle(pool.begin(), pool.end(), grng);

        std::vector<int32_t> base512(pool.begin(), pool.begin() + 512);
        std::sort(base512.begin(), base512.end());

        int tail_blk = max_blk;
        for (int r = 0; r < R; ++r) {
            int tcnt = (r % 3) + 1;
            q_pos[r] = tail_blk * 4 + tcnt - 1;
            meta[r * 4 + 0] = 512;
            meta[r * 4 + 1] = tail_blk * 4;
            meta[r * 4 + 2] = tcnt;
            meta[r * 4 + 3] = 512 * 4 + tcnt;

            std::vector<int32_t> b = base512;
            if (extra_union_blks > 0 && r > 0) {
                int per_r = (extra_union_blks + (R - 2)) / (R - 1);
                int off = 512 + (r - 1) * per_r;
                int cnt = std::min(per_r, std::min(512, extra_union_blks - (r - 1) * per_r));
                for (int j = 0; j < cnt; ++j) {
                    if (off + j < max_blk) b[j] = pool[off + j];
                }
                std::sort(b.begin(), b.end());
            }
            for (int i = 0; i < 512; ++i) blks[r * 512 + i] = b[i];
        }
    };

    auto build_dec_plan = [&](bool use_v2, bool use_split, bool cross_base_merge, bool host_code,
                              int R, int n_splits, bool is_sparse, bool skip_gate, bool q_grouped) {
        auto pl = std::make_unique<DirectPlan>(rt);
        pl->set_host_code(host_code);
        uint32_t fl_base = (is_sparse ? 8u : 0u) | (skip_gate ? 16u : 0u) | (q_grouped ? 32u : 0u);
        uint64_t q_va = q_grouped ? d_q_grp.addr() : d_q.addr();
        DirectTpcTensor q_t = q_grouped
            ? mk_4d(q_va, kD, 8, R, 2, DType::BF16)
            : mk_3d(q_va, kD, 16, R, DType::BF16);
        DirectTpcTensor k_t = mk_3d(d_k.addr(), kD, kCap, 2, DType::BF16);
        DirectTpcTensor v_t = mk_3d(d_v.addr(), kD, kCap, 2, DType::BF16);
        DirectTpcTensor m_t = mk_2d(d_meta.addr(), 4, R, DType::I32);
        DirectTpcTensor b_t = mk_2d(d_blks.addr(), 512, R, DType::I32);
        DirectTpcTensor g_t = mk_2d(d_gate.addr(), kQDim, R, DType::BF16);
        DirectTpcTensor o_t = mk_2d(d_out.addr(), kQDim, R, DType::BF16);
        uint32_t ns = static_cast<uint32_t>(use_split ? n_splits : 1);
        DirectTpcTensor po_t = mk_4d(d_part_o.addr(), kD, 8, ns, 2u * R, DType::F32);
        DirectTpcTensor pm_t = mk_3d(d_part_m.addr(), 8, ns, 2u * R, DType::F32);
        DirectTpcTensor pl_t = mk_3d(d_part_l.addr(), 8, ns, 2u * R, DType::F32);
        std::array<DirectTpcTensor, 10> ts = {q_t, k_t, v_t, m_t, b_t, g_t, o_t, po_t, pm_t, pl_t};

        if (!use_split) {
            std::array<uint32_t, 3> srfs = {f32_bits(kScale), 1u, fl_base | 0u};
            pl->add_tpc(use_v2 ? k_v2_direct : k_base_direct, ts, srfs, 2u * R, 24u, -1, 0u, -1);
        } else {
            uint32_t rows1 = 2u * R * ns;
            uint32_t sig1  = std::min<uint32_t>(rows1, 24u);
            std::array<uint32_t, 3> srfs1 = {f32_bits(kScale), ns, fl_base | 1u};
            pl->add_tpc(use_v2 ? k_v2_split : k_base_split, ts, srfs1, rows1, 24u, -1, 0u, 0);

            std::array<uint32_t, 3> srfs2 = {f32_bits(kScale), ns, (skip_gate ? 16u : 0u) | 2u};
            uint64_t merge_isa = (use_v2 && !cross_base_merge) ? k_v2_merge : k_base_merge;
            pl->add_tpc(merge_isa, ts, srfs2, 2u * R, 24u, 0, sig1, -1);
        }
        pl->prepare();
        if (!host_code) pl->pin_shadow();
        return pl;
    };

    int n_pass = 0, n_fail = 0;
    auto check_case = [&](const char* name, bool use_v2, bool use_split, bool cross_base_merge,
                          int R, int n_splits, bool is_sparse, int dense_toks, int seq_base,
                          bool skip_gate, bool q_grouped) {
        std::vector<int32_t> meta(R * 4, 0), blks(R * 512, 0), q_pos(R, 0);
        if (!is_sparse) {
            for (int r = 0; r < R; ++r) meta[r * 4 + 3] = dense_toks - (R - 1 - r);
        } else {
            make_sparse_meta(R, seq_base, 40, meta, blks, q_pos);
        }
        make_q_grouped(R);
        rt.upload_sync(h_q_grp.data(), d_q_grp.addr(), static_cast<size_t>(R) * kQDim * 2);
        rt.upload_sync(meta.data(), d_meta.addr(), meta.size() * 4);
        rt.upload_sync(blks.data(), d_blks.addr(), blks.size() * 4);

        std::vector<float> ref;
        cpu_ref_gqa_dec(R, kCap, is_sparse, skip_gate, q_grouped,
                        q_grouped ? h_q_grp.data() : h_q.data(),
                        h_k.data(), h_v.data(), meta.data(), blks.data(), h_gate.data(), ref);

        auto pl = build_dec_plan(use_v2, use_split, cross_base_merge, false, R, n_splits, is_sparse, skip_gate, q_grouped);
        pl->run();

        std::vector<uint16_t> got(static_cast<size_t>(R) * kQDim);
        rt.download_sync(d_out.addr(), got.data(), got.size() * 2);
        auto m = compare_bf16_vs_f32(got.data(), ref.data(), ref.size());
        bool ok = (m.nans == 0 && m.cos_sim >= 0.99999 && m.rel_l2 < 5e-3);
        std::printf("  [%s] %-42s cos=%.7f rel=%.2e max=%.2e nan=%d\n",
                    ok ? "PASS" : "FAIL", name, m.cos_sim, m.rel_l2, m.max_abs, m.nans);
        if (ok) ++n_pass; else ++n_fail;
    };

    std::printf("\n--- 1. PARITY VERIFICATION (qwen4_gqa_dec_v2) ---\n");
    check_case("v2_direct R=1 dense=256 gate=1",      true, false, false, 1, 1, false,  256,   256, false, false);
    check_case("v2_direct R=1 dense=2051 gate=0",     true, false, false, 1, 1, false, 2051,  2051, true,  false);
    check_case("v2_direct R=8 sparse@16K gate=1 grp", true, false, false, 8, 1, true,     0, 16384, false, true);
    check_case("v2_split  R=1 ns=12 dense=2051",      true, true,  false, 1,12, false, 2051,  2051, false, false);
    check_case("v2_split  R=1 ns=12 sparse@16K",      true, true,  false, 1,12, true,     0, 16384, false, false);
    check_case("v2_split  R=2 ns=6  sparse@16K",      true, true,  false, 2, 6, true,     0, 16384, false, false);
    check_case("v2_split  R=4 ns=3  sparse@16K",      true, true,  false, 4, 3, true,     0, 16384, false, false);
    check_case("v2_split  R=8 ns=3  sparse@131K",     true, true,  false, 8, 3, true,     0,131072, false, false);
    check_case("v2_split  R=8 ns=3  skip_gate=1",     true, true,  false, 8, 3, true,     0, 16384, true,  false);
    check_case("CROSS-ABI v2_split + base_merge R=8", true, true,  true,  8, 3, true,     0, 16384, false, false);

    std::printf("\n--- 2. HEAD-TO-HEAD BENCHMARK: Baseline vs v2 (QSA Sparse 2051 tok @ 16K & 131K) ---\n");
    for (int seq_base : {16384, 131072}) {
        std::printf("  [seq = %d]\n", seq_base);
        struct Cfg { int R; int ns; const char* lbl; };
        Cfg cfgs[] = {
            {1, 12, "R=1 ns=12"},
            {2,  6, "R=2 ns=6 "},
            {4,  3, "R=4 ns=3 "},
            {8,  3, "R=8 ns=3 "},
            {8,  2, "R=8 ns=2 "},
            {8,  1, "R=8 dir  "},
        };
        for (auto& c : cfgs) {
            std::vector<int32_t> meta, blks, q_pos;
            make_sparse_meta(c.R, seq_base, 40, meta, blks, q_pos);
            rt.upload_sync(meta.data(), d_meta.addr(), meta.size() * 4);
            rt.upload_sync(blks.data(), d_blks.addr(), blks.size() * 4);

            bool sp = (c.ns > 1);
            auto pl_b_hc  = build_dec_plan(false, sp, false, true,  c.R, c.ns, true, false, false);
            auto pl_b_hbm = build_dec_plan(false, sp, false, false, c.R, c.ns, true, false, false);
            auto pl_v_hc  = build_dec_plan(true,  sp, false, true,  c.R, c.ns, true, false, false);
            auto pl_v_hbm = build_dec_plan(true,  sp, false, false, c.R, c.ns, true, false, false);

            double us_b_hc  = bench_plan(*pl_b_hc);
            double us_b_hbm = bench_plan(*pl_b_hbm);
            double us_v_hc  = bench_plan(*pl_v_hc);
            double us_v_hbm = bench_plan(*pl_v_hbm);
            std::printf("    %s | base(hc)=%6.1fus base(hbm)=%6.1fus | v2(hc)=%6.1fus v2(hbm)=%6.1fus (10L=%.2fms) | speedup=%.2fx\n",
                        c.lbl, us_b_hc, us_b_hbm, us_v_hc, us_v_hbm, us_v_hbm * 10.0 / 1000.0, us_b_hc / us_v_hbm);
        }
    }

    // ---- 3. MME Q8_K{512,1024,2048} Union-Sparse R=8 Parity & Benchmark ----
    std::printf("\n--- 3. MME Q8_K{512,1024,2048} Union-Sparse R=8 Speculative Verify ---\n");
    constexpr uint32_t kRq = 8;
    constexpr uint32_t kRows = 8 * kRq; // 64
    uint64_t sram_off = 0;
    auto sram_alloc = [&](size_t bytes) {
        sram_off = (sram_off + 255u) & ~255u;
        uint64_t va = rt.sram_base() + sram_off;
        sram_off += bytes;
        return va;
    };
    uint64_t s_k_gath = sram_alloc(4ULL * 2 * 2048 * 256 * 2);
    uint64_t s_v_gath = sram_alloc(4ULL * 2 * 2048 * 256 * 2);
    uint64_t s_s[2]   = { sram_alloc(2ULL * kRows * 2048 * 4), sram_alloc(2ULL * kRows * 2048 * 4) };
    uint64_t s_p[2]   = { sram_alloc(2ULL * kRows * 2048 * 2), sram_alloc(2ULL * kRows * 2048 * 2) };
    uint64_t s_pv[2]  = { sram_alloc(2ULL * kRows * 256 * 4),  sram_alloc(2ULL * kRows * 256 * 4) };
    uint64_t s_oacc   = sram_alloc(2ULL * kRows * 256 * 4);
    uint64_t s_q_sl   = sram_alloc(2ULL * kRq * 8 * 256 * 2);
    uint64_t s_tp     = sram_alloc(4ULL * 2048 * 4);
    uint64_t s_qp     = sram_alloc(kRq * 4);
    uint64_t s_mask   = sram_alloc(kRq * 64 * 4);
    uint64_t s_m      = sram_alloc(2ULL * kRows * 4);
    uint64_t s_l      = sram_alloc(2ULL * kRows * 4);
    uint64_t s_al[2]  = { sram_alloc(2ULL * kRows * 4), sram_alloc(2ULL * kRows * 4) };
    std::printf("  MME Q8 SRAM footprint: %.2f MiB (limit 48 MiB)\n", sram_off / (1024.0 * 1024.0));

    // Coherent PCIe host-mapped metadata buffer (zero H2D DMA latency!)
    constexpr size_t kMetaTotal = 65536;
    void* meta_raw = nullptr;
    if (posix_memalign(&meta_raw, 4096, kMetaTotal) != 0 || !meta_raw) {
        std::fprintf(stderr, "posix_memalign failed\n");
        return 1;
    }
    std::memset(meta_raw, 0, kMetaTotal);
    uint64_t meta_va = rt.map_host_pcie(meta_raw, kMetaTotal);
    DeviceMem d_meta_fallback;
    bool use_pcie = (meta_va != 0ull);
    if (!use_pcie) {
        d_meta_fallback = DeviceMem(sess.id(), kMetaTotal);
        meta_va = d_meta_fallback.addr();
    }
    constexpr size_t kOffUblks = 0;
    constexpr size_t kOffQpos  = 16384;
    constexpr size_t kOffQmask = 20480;
    uint64_t va_ublks = meta_va + kOffUblks;
    uint64_t va_qpos  = meta_va + kOffQpos;
    uint64_t va_qmask = meta_va + kOffQmask;
    std::printf("  Metadata path: %s\n", use_pcie ? "PCIe zero-copy coherent host_pcie" : "HBM fallback");

    auto build_mme_q8_plan = [&](uint32_t Ck, uint32_t n_tiles, bool host_code, int max_q_pos) {
        uint32_t tile_shift = (Ck == 512u) ? 7u : (Ck == 1024u ? 8u : 9u);
        uint32_t blk_per_tile = Ck >> 2;
        uint32_t U_pad = n_tiles * blk_per_tile;
        const MmeTemplate& m_qk = (Ck == 512u) ? m_qk_512 : (Ck == 1024u ? m_qk_1024 : m_qk_2048);
        const MmeTemplate& m_pv = (Ck == 512u) ? m_pv_512 : (Ck == 1024u ? m_pv_1024 : m_pv_2048);
        const uint32_t sc_qk = m_qk.signal_count;
        const uint32_t sc_pv = m_pv.signal_count;
        const bool same_mme_mask = (m_qk.engine_mask == m_pv.engine_mask);

        auto pl = std::make_unique<DirectPlan>(rt);
        pl->set_host_code(host_code);

        // Stage 0: 24-TPC gather K/V/tok_pos/q_pos/q_blk_mask/q_slice -> SRAM (signals SOB 0, +24u)
        std::array<DirectTpcTensor, 12> tg = {
            mk_3d(d_k.addr(), kD, kCap, 2, DType::BF16),
            mk_3d(d_v.addr(), kD, kCap, 2, DType::BF16),
            mk_1d(va_ublks, U_pad, DType::I32),
            mk_1d(va_qpos, kRq, DType::I32),
            mk_2d(va_qmask, 64, kRq, DType::I32),
            mk_3d(d_q.addr(), kD, 16, kRq, DType::BF16),
            mk_4d(s_k_gath, kD, Ck, 2, n_tiles, DType::BF16),
            mk_4d(s_v_gath, kD, Ck, 2, n_tiles, DType::BF16),
            mk_2d(s_tp, Ck, n_tiles, DType::I32),
            mk_4d(s_q_sl, kD, 8, kRq, 2, DType::BF16),
            mk_1d(s_qp, kRq, DType::I32),
            mk_2d(s_mask, 64, kRq, DType::I32),
        };
        uint32_t cfg_word = 1u | (n_tiles << 8) | (tile_shift << 16);
        std::array<uint32_t, 4> sg = {kRq, 0u, cfg_word, static_cast<uint32_t>(max_q_pos)};
        pl->add_tpc(k_qsa_gather, tg, sg, U_pad, 24u, -1, 0u, 0);

        const uint64_t tile_bytes = uint64_t(2) * Ck * kD * 2ull;
        auto emit_fs = [&](uint32_t sm_tile, uint32_t cur, uint32_t prev_pv,
                           bool do_pv, bool pv_first, bool do_sm, bool sm_first, bool pv_final,
                           int wait_sob, uint32_t wait_target, int sig_sob) {
            std::array<DirectTpcTensor, 13> tf = {
                mk_3d(s_s[cur], Ck, kRows, 2, DType::F32),
                mk_1d(s_qp, kRq, DType::I32),
                mk_2d(s_tp, Ck, n_tiles, DType::I32),
                mk_2d(s_mask, 64, kRq, DType::I32),
                mk_3d(s_pv[prev_pv], kD, kRows, 2, DType::F32),
                mk_3d(s_al[prev_pv], 1, kRows, 2, DType::F32),
                mk_2d(d_gate.addr(), kQDim, kRq, DType::BF16),
                mk_3d(s_p[cur], Ck, kRows, 2, DType::BF16),
                mk_3d(s_m, 1, kRows, 2, DType::F32),
                mk_3d(s_l, 1, kRows, 2, DType::F32),
                mk_3d(s_al[cur], 1, kRows, 2, DType::F32),
                mk_3d(s_oacc, kD, kRows, 2, DType::F32),
                mk_2d(d_out.addr(), kQDim, kRq, DType::BF16),
            };
            uint32_t fl = (sm_first ? 1u : 0u) | (do_pv ? 4u : 0u) | (pv_first ? 8u : 0u)
                        | (do_sm ? 16u : 0u) | (pv_final ? 32u : 0u);
            std::array<uint32_t, 3> sf = {f32_bits(kScale), sm_tile, fl};
            pl->add_tpc(k_qsa_fstep, tf, sf, 4u * kRq, 24u, wait_sob, wait_target, sig_sob);
        };

        if (n_tiles == 1u) {
            pl->add_mme(m_qk, s_q_sl, s_k_gath, s_s[0], 0ull, 0, 24u, 1);
            emit_fs(0u, 0u, 0u, false, false, true, true, false, 1, sc_qk, 2);
            pl->add_mme(m_pv, s_p[0], s_v_gath, s_pv[0], 0ull, 2, 24u, 3);
            emit_fs(0u, 0u, 0u, true, true, false, false, true, 3, sc_pv, -1);
        } else {
            // Exact Jchen DirectAttnCore 2-stage MME/TPC overlap schedule!
            pl->add_mme(m_qk, s_q_sl, s_k_gath, s_s[0], 0ull, 0, 24u, 1);
            emit_fs(0u, 0u, 0u, false, false, true, true, false, 1, sc_qk, 2);
            pl->add_mme(m_qk, s_q_sl, s_k_gath + tile_bytes, s_s[1], 0ull, 1, sc_qk, 2);

            int prev_sob = 2;
            uint32_t prev_target = 24u + sc_qk;
            int next_sob = 3;
            for (uint32_t t = 1u; t < n_tiles; ++t) {
                uint32_t cur  = t & 1u;
                uint32_t prev = (t - 1u) & 1u;
                int cur_sob = next_sob++;
                bool do_pv = (t >= 2u);
                bool pv_first = (t == 2u);
                emit_fs(t, cur, cur, do_pv, pv_first, true, false, false, prev_sob, prev_target, cur_sob);

                pl->add_mme(m_pv, s_p[prev], s_v_gath + uint64_t(t - 1u) * tile_bytes, s_pv[prev], 0ull,
                            prev_sob, prev_target, cur_sob);
                uint32_t next_target = 24u + sc_pv;
                if (t + 1u < n_tiles) {
                    pl->add_mme(m_qk, s_q_sl, s_k_gath + uint64_t(t + 1u) * tile_bytes, s_s[prev], 0ull,
                                same_mme_mask ? -1 : prev_sob, same_mme_mask ? 0u : prev_target, cur_sob);
                    next_target += sc_qk;
                }
                prev_sob = cur_sob;
                prev_target = next_target;
            }
            uint32_t p_prev = (n_tiles - 2u) & 1u;
            uint32_t p_last = (n_tiles - 1u) & 1u;
            int ep_sob = next_sob++;
            emit_fs(0u, p_prev, p_prev, true, (n_tiles == 2u), false, false, false, prev_sob, prev_target, ep_sob);
            pl->add_mme(m_pv, s_p[p_last], s_v_gath + uint64_t(n_tiles - 1u) * tile_bytes, s_pv[p_last], 0ull,
                        prev_sob, prev_target, ep_sob);
            emit_fs(0u, p_last, p_last, true, false, false, false, true, ep_sob, 24u + sc_pv, -1);
        }

        pl->prepare();
        if (!host_code) pl->pin_shadow();
        return pl;
    };

    struct MmeCase {
        const char* lbl;
        int extra_blks;
        uint32_t Ck;
        uint32_t n_tiles;
        int seq_base;
    };
    MmeCase mcases[] = {
        {"U<=512  (1xK2048, exact 512 blks) @16K",    0, 2048, 1,  16384},
        {"U<=640  (5xK512)                  @16K",   80,  512, 5,  16384},
        {"U<=768  (3xK1024)                 @16K",  180, 1024, 3,  16384},
        {"U<=1024 (2xK2048)                 @16K",  180, 2048, 2,  16384},
        {"U<=1024 (2xK2048)                 @131K", 180, 2048, 2, 131072},
        {"U<=1536 (3xK2048)                 @131K", 700, 2048, 3, 131072},
        {"U<=2048 (4xK2048)                 @131K",1300, 2048, 4, 131072},
    };
    for (auto& mc : mcases) {
        std::vector<int32_t> meta, blks, q_pos;
        make_sparse_meta(kRq, mc.seq_base, mc.extra_blks, meta, blks, q_pos);
        if (mc.extra_blks == 0) {
            for (uint32_t r = 0; r < kRq; ++r) {
                meta[r * 4 + 2] = 0;
                meta[r * 4 + 3] = 512 * 4;
                q_pos[r] = mc.seq_base - 1;
            }
        }
        int U_pad = static_cast<int>(mc.n_tiles * (mc.Ck >> 2));

        auto tc0 = std::chrono::steady_clock::now();
        UnionBuild ub;
        for (int it = 0; it < 100; ++it) ub = build_union_r8(kRq, U_pad, meta.data(), blks.data(), q_pos);
        auto tc1 = std::chrono::steady_clock::now();
        double cpu_us = std::chrono::duration<double, std::micro>(tc1 - tc0).count() / 100.0;

        auto* base_p = static_cast<uint8_t*>(meta_raw);
        std::memcpy(base_p + kOffUblks, ub.u_blks.data(), U_pad * 4);
        std::memcpy(base_p + kOffQpos,  ub.q_pos.data(), kRq * 4);
        std::memcpy(base_p + kOffQmask, ub.q_blk_mask.data(), kRq * 64 * 4);
        if (!use_pcie) rt.upload_sync(meta_raw, meta_va, kMetaTotal);

        std::vector<float> ref;
        cpu_ref_gqa_dec(kRq, kCap, true, false, false, h_q.data(), h_k.data(), h_v.data(),
                        meta.data(), blks.data(), h_gate.data(), ref);

        auto pl_mme_hbm = build_mme_q8_plan(mc.Ck, mc.n_tiles, false, ub.max_q_pos);
        auto pl_mme_hc  = build_mme_q8_plan(mc.Ck, mc.n_tiles, true,  ub.max_q_pos);
        pl_mme_hbm->run();

        std::vector<uint16_t> got(kRq * kQDim);
        rt.download_sync(d_out.addr(), got.data(), got.size() * 2);
        auto m = compare_bf16_vs_f32(got.data(), ref.data(), ref.size());
        bool ok = (m.nans == 0 && m.cos_sim >= 0.99999 && m.rel_l2 < 5e-3);
        if (ok) ++n_pass; else ++n_fail;

        double us_hbm = bench_plan(*pl_mme_hbm);
        double us_hc  = bench_plan(*pl_mme_hc);
        std::printf("  [%s] %-38s U=%4d | cpu=%.1fus gpu(hc)=%5.1fus gpu(hbm)=%5.1fus (10L=%.2fms) | cos=%.7f rel=%.2e\n",
                    ok ? "PASS" : "FAIL", mc.lbl, ub.U, cpu_us, us_hc, us_hbm,
                    (us_hbm + cpu_us) * 10.0 / 1000.0, m.cos_sim, m.rel_l2);
    }

    if (use_pcie) rt.unmap_host_pcie(meta_va);
    std::free(meta_raw);

    std::printf("\nSUMMARY: %d PASS, %d FAIL\n", n_pass, n_fail);
    return (n_fail == 0) ? 0 : 1;
}
