// SPDX-License-Identifier: Apache-2.0
// Card 1 (`module_id = 1`, NUMA 0) 512K (`MAX_PAGES_PER_SEQ = 2048`, `524,288` tokens = `131,072` QSA blocks)
// Dynamic Paged KV Parity & Cold-HBM Benchmark Suite for `bf16/kernels/build_paged512k/`:
//   T1. qwen4_attn_paged_qkv.o         (sub=0/1; B=16 K=4 up to pos=524,280; B=1 K=512 prefill @ 523,776..524,287;
//                                       B=8 K=0 packed var-len up to 524,280; shuffled 2,048-page table; FP64 ref)
//   T2. qwen4_attn_paged_split.o + qwen4_attn_batch_merge.o
//                                      (B=16 K=4 w/ Slot 17@500K & Slot 63@524,280; B=64 K=1 up to 524,287;
//                                       shuffled 2,048-page table; mixed dense+sparse; FP64 ref)
//   T3. qwen4_kblk_paged_gather.o      (shuffled 2,048-page table: 256K, 512K full 131,072 blks, partial page 2047
//                                       boundary + zero-fill padding; 0 bit mismatches!)
//   T4. qwen4_qsa_pf_gather_paged_v2.o (bit-exact vs non-paged build_qsapf_256k/qwen4_qsa_pf_gather_v2.o at 512K
//                                       max_q_pos=524,285 shuffled 2,048-page table; q_mode=1,2,5 + bench)
//   Part 2: Cold-HBM Benchmark of qwen4_kblk_paged_gather.o at 32K, 256K, and 512K (131,072 blks -> < 40 us target!)

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ep4_direct;

namespace {
constexpr int kTargetModuleId      = 1;
const std::string kScalCfgPath = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
const std::string kPagedDir = qwen4_direct::bf16_path("kernels/build_paged512k/");
const std::string kBasePfDir = qwen4_direct::bf16_path("kernels/build_qsapf_256k/");
constexpr float kEps               = 1.0e-6f;
constexpr int kMaxSlots            = 64;
constexpr int kPageSize            = 256;
constexpr int kBlksPerPage         = 64;
constexpr int kMaxPagesPerSeq      = 2048;   // 524,288 tokens (512K!)
constexpr int kMaxToks512K         = kMaxPagesPerSeq * kPageSize;    // 524,288
constexpr int kMaxBlks512K         = kMaxPagesPerSeq * kBlksPerPage; // 131,072

inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float bf16_round_f32(float x) { return bf16_to_f32(f32_to_bf16(x)); }
inline uint32_t f32_bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
inline double sig64(double x) {
    if (x >= 0.0) { double e = std::exp(-x); return 1.0 / (1.0 + e); }
    double e = std::exp(x);
    return e / (1.0 + e);
}

inline DirectTpcTensor t1(uint64_t a, DType dt, uint32_t d0) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; return t;
}
inline DirectTpcTensor t2(uint64_t a, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1; return t;
}
inline DirectTpcTensor t3(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 3;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; return t;
}
inline DirectTpcTensor t4(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 4;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; return t;
}

template <class T>
void h2d(DirectRuntime& rt, const std::vector<T>& src, uint64_t dst) {
    rt.upload_sync(src.data(), dst, src.size() * sizeof(T));
}
template <class T>
std::vector<T> d2h(DirectRuntime& rt, uint64_t src, size_t count) {
    std::vector<T> out(count);
    rt.download_sync(src, out.data(), count * sizeof(T));
    return out;
}

double bench_plan_us(DirectPlan& pl, int warmup = 5, int iters = 30) {
    for (int i = 0; i < warmup; ++i) pl.run();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) ts.push_back(pl.run());
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

struct ErrMetrics { double rel_l2 = 0.0, max_abs = 0.0, cos_sim = 1.0; size_t nan_inf = 0; };
ErrMetrics cmp_bf16_f64(const uint16_t* got, const double* ref, size_t n) {
    ErrMetrics m{};
    double se = 0.0, sr = 0.0, sg = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float gf = bf16_to_f32(got[i]);
        if (!std::isfinite(gf)) { ++m.nan_inf; continue; }
        double g = gf, r = ref[i], d = std::abs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        se += d * d; sr += r * r; sg += g * g; dot += g * r;
    }
    m.rel_l2  = (sr > 1e-30) ? std::sqrt(se / sr) : std::sqrt(se);
    m.cos_sim = (sr > 1e-30 && sg > 1e-30) ? (dot / std::sqrt(sr * sg)) : 1.0;
    return m;
}
template <typename T>
size_t count_mm(const T* a, const T* b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) ++bad;
    return bad;
}
void fill_bf16(std::vector<uint16_t>& v, std::mt19937& rng, float lo = -1.2f, float hi = 1.2f) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = f32_to_bf16(d(rng));
}
void fill_f32(std::vector<float>& v, std::mt19937& rng, float lo = -1.2f, float hi = 1.2f) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = d(rng);
}
std::vector<int32_t> shuffled_slots(int B, std::mt19937& rng) {
    std::vector<int32_t> perm(kMaxSlots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    perm.resize(B);
    return perm;
}

void build_rope_tables(std::vector<float>& cos_tab, std::vector<float>& sin_tab, int max_pos) {
    cos_tab.resize(size_t(max_pos) * 32);
    sin_tab.resize(size_t(max_pos) * 32);
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < 32; ++i) {
            double theta = double(p) / std::pow(10000000.0, double(2 * i) / 64.0);
            cos_tab[size_t(p) * 32 + i] = float(std::cos(theta));
            sin_tab[size_t(p) * 32 + i] = float(std::sin(theta));
        }
    }
}

void ref_norm_rope_d256(const uint16_t* x_bf, const float* w_f32, const float* cos32, const float* sin32,
                        float eps, uint16_t* out_bf) {
    double x[256], ss = 0.0;
    for (int i = 0; i < 256; ++i) { x[i] = bf16_to_f32(x_bf[i]); ss += x[i] * x[i]; }
    double rrms = 1.0 / std::sqrt(ss / 256.0 + double(eps));
    double n[256];
    for (int i = 0; i < 256; ++i) n[i] = bf16_round_f32(float(x[i] * rrms * double(w_f32[i])));
    for (int i = 0; i < 32; ++i) {
        double c = cos32[i], s = sin32[i];
        out_bf[i]      = f32_to_bf16(float(n[i] * c - n[i + 32] * s));
        out_bf[i + 32] = f32_to_bf16(float(n[i + 32] * c + n[i] * s));
    }
    for (int i = 64; i < 256; ++i) out_bf[i] = f32_to_bf16(float(n[i]));
}

void ref_norm_rope_d128(const double* x, const float* w_f32, const float* cos32, const float* sin32,
                        float eps, uint16_t* out_bf) {
    double ss = 0.0;
    for (int i = 0; i < 128; ++i) ss += x[i] * x[i];
    double rrms = 1.0 / std::sqrt(ss / 128.0 + double(eps));
    double n[128];
    for (int i = 0; i < 128; ++i) n[i] = bf16_round_f32(float(x[i] * rrms * double(w_f32[i])));
    for (int i = 0; i < 32; ++i) {
        double c = cos32[i], s = sin32[i];
        out_bf[i]      = f32_to_bf16(float(n[i] * c - n[i + 32] * s));
        out_bf[i + 32] = f32_to_bf16(float(n[i + 32] * c + n[i] * s));
    }
    for (int i = 64; i < 128; ++i) out_bf[i] = f32_to_bf16(float(n[i]));
}

// =========================================================================
// T1: qwen4_attn_paged_qkv.o (512K shuffled 2,048-page table; sub=0 & sub=1)
// =========================================================================
int test_paged_qkv_512k(DirectRuntime& rt, synDeviceId dev, uint64_t isa_qkv, uint64_t d_dummy,
                        const std::vector<float>& cos_tab, const std::vector<float>& sin_tab,
                        uint64_t d_cos, uint64_t d_sin, std::mt19937& rng) {
    int fails = 0;
    std::vector<float> qw(256), kw(256), iqw(128), ikw(128);
    fill_f32(qw, rng, 0.5f, 1.5f); fill_f32(kw, rng, 0.5f, 1.5f);
    fill_f32(iqw, rng, 0.5f, 1.5f); fill_f32(ikw, rng, 0.5f, 1.5f);
    DeviceMem d_qw(dev, 256 * 4), d_kw(dev, 256 * 4), d_iqw(dev, 128 * 4), d_ikw(dev, 128 * 4);
    h2d(rt, qw, d_qw.addr()); h2d(rt, kw, d_kw.addr()); h2d(rt, iqw, d_iqw.addr()); h2d(rt, ikw, d_ikw.addr());

    // Full 512K physical pool: 2,048 pages = 524,288 tokens (512 MiB K + 512 MiB V + 32 MiB k_blk)
    DeviceMem d_kc(dev, size_t(2) * kMaxToks512K * 256 * 2);
    DeviceMem d_vc(dev, size_t(2) * kMaxToks512K * 256 * 2);
    DeviceMem d_kb(dev, size_t(kMaxBlks512K) * 128 * 2);

    // Distinct shuffled 2,048-page permutation per slot!
    std::vector<int32_t> pt(size_t(kMaxSlots) * kMaxPagesPerSeq);
    for (int sl = 0; sl < kMaxSlots; ++sl) {
        std::vector<int32_t> perm(kMaxPagesPerSeq);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::copy(perm.begin(), perm.end(), pt.begin() + size_t(sl) * kMaxPagesPerSeq);
    }
    DeviceMem d_pt(dev, pt.size() * 4);
    h2d(rt, pt, d_pt.addr());

    struct Case {
        const char* name;
        int B, K_srf, q_grp, pingpong_tail;
        std::vector<int> row_lens, pos_starts;
    };
    std::vector<Case> cases = {
        {"B=16 K=4 up to 524,284", 16, 4, 0, 1,
         std::vector<int>(16, 4),
         {0, 254, 1021, 65534, 131070, 200000, 262141, 300000,
          350000, 400000, 450000, 500000, 512000, 520000, 524030, 524284}},
        {"B=1 K=512 PF@523,776..524,287", 1, 512, 1, 1, {512}, {523776}},
        {"B=8 K=0 packed var-len 512K", 8, 0, 0, 1,
         {1, 4, 3, 2, 5, 1, 4, 2},
         {255, 262142, 399999, 500000, 511998, 524031, 524280, 524286}},
    };

    for (const auto& tc : cases) {
        const int B = tc.B;
        int R = 0; for (int rl : tc.row_lens) R += rl;
        auto slots = shuffled_slots(B, rng);
        // Ensure zero physical page collisions across active slots' touched logical pages in this batch
        // (reassign distinct physical pages for touched (slot, lp) pairs)
        std::vector<int32_t> pt_case = pt;
        int next_pp = 0;
        for (int b = 0; b < B; ++b) {
            int p0 = tc.pos_starts[b], p1 = p0 + tc.row_lens[b] - 1;
            for (int lp = (p0 >> 8); lp <= (p1 >> 8); ++lp) {
                pt_case[size_t(slots[b]) * kMaxPagesPerSeq + lp] = (2047 - (next_pp * 13) % 2048);
                ++next_pp;
            }
        }
        // Guarantee strict uniqueness of touched phys_pages
        {
            std::vector<int32_t> uniq_perm(kMaxPagesPerSeq);
            std::iota(uniq_perm.begin(), uniq_perm.end(), 0);
            std::shuffle(uniq_perm.begin(), uniq_perm.end(), rng);
            int idx = 0;
            for (int b = 0; b < B; ++b) {
                int p0 = tc.pos_starts[b], p1 = p0 + tc.row_lens[b] - 1;
                for (int lp = (p0 >> 8); lp <= (p1 >> 8); ++lp)
                    pt_case[size_t(slots[b]) * kMaxPagesPerSeq + lp] = uniq_perm[idx++];
            }
        }
        h2d(rt, pt_case, d_pt.addr());

        std::vector<int32_t> sm(size_t(B) * 8, 0);
        int ro = 0;
        for (int b = 0; b < B; ++b) {
            sm[b * 8 + 0] = slots[b];
            sm[b * 8 + 1] = tc.pos_starts[b];
            sm[b * 8 + 2] = ro;
            sm[b * 8 + 3] = tc.row_lens[b];
            sm[b * 8 + 4] = b & 1;
            ro += tc.row_lens[b];
        }

        std::vector<uint16_t> qg(size_t(R) * 8192), kv(size_t(R) * 1024), idx_qk(size_t(R) * 640);
        std::vector<uint16_t> kt_in(size_t(kMaxSlots) * 2 * 3 * 128);
        fill_bf16(qg, rng, -1.0f, 1.0f); fill_bf16(kv, rng, -1.0f, 1.0f);
        fill_bf16(idx_qk, rng, -1.0f, 1.0f); fill_bf16(kt_in, rng, -1.0f, 1.0f);

        DeviceMem d_qg(dev, qg.size() * 2), d_kv(dev, kv.size() * 2), d_iqk(dev, idx_qk.size() * 2);
        DeviceMem d_sm(dev, sm.size() * 4), d_kt(dev, kt_in.size() * 2);
        DeviceMem d_qo(dev, size_t(R) * 16 * 256 * 2), d_go(dev, size_t(R) * 4096 * 2);
        DeviceMem d_qio(dev, size_t(R) * 4 * 128 * 2);
        h2d(rt, qg, d_qg.addr()); h2d(rt, kv, d_kv.addr()); h2d(rt, idx_qk, d_iqk.addr());
        h2d(rt, sm, d_sm.addr()); h2d(rt, kt_in, d_kt.addr());

        {
            DirectPlan pl(rt);
            uint32_t sigs = std::min(uint32_t(R), 24u);
            std::array<DirectTpcTensor, 12> t0 = {
                t2(d_qg.addr(), DType::BF16, 8192, R), t2(d_kv.addr(), DType::BF16, 1024, R),
                t1(d_qw.addr(), DType::F32, 256), t1(d_kw.addr(), DType::F32, 256),
                t2(d_cos, DType::F32, 32, kMaxToks512K), t2(d_sin, DType::F32, 32, kMaxToks512K),
                t2(d_sm.addr(), DType::I32, 8, B), t2(d_pt.addr(), DType::I32, kMaxPagesPerSeq, kMaxSlots),
                tc.q_grp ? t4(d_qo.addr(), DType::BF16, 256, 8, R, 2) : t3(d_qo.addr(), DType::BF16, 256, 16, R),
                t2(d_go.addr(), DType::BF16, 4096, R),
                t3(d_kc.addr(), DType::BF16, 256, kMaxToks512K, 2),
                t3(d_vc.addr(), DType::BF16, 256, kMaxToks512K, 2),
            };
            std::array<uint32_t, 4> s0 = {f32_bits(kEps), uint32_t(B), uint32_t(tc.K_srf), uint32_t(tc.q_grp ? 4u : 0u)};
            pl.add_tpc(isa_qkv, t0, s0, uint32_t(R), 24u, -1, 0u, 0);

            std::array<DirectTpcTensor, 12> t1_arr = {
                t2(d_iqk.addr(), DType::BF16, 640, R), t1(d_iqw.addr(), DType::F32, 128),
                t1(d_ikw.addr(), DType::F32, 128), t4(d_kt.addr(), DType::BF16, 128, 3, 2, kMaxSlots),
                t2(d_cos, DType::F32, 32, kMaxToks512K), t2(d_sin, DType::F32, 32, kMaxToks512K),
                t2(d_sm.addr(), DType::I32, 8, B), t2(d_pt.addr(), DType::I32, kMaxPagesPerSeq, kMaxSlots),
                t3(d_qio.addr(), DType::BF16, 128, 4, R), t2(d_kb.addr(), DType::BF16, 128, kMaxBlks512K),
                t4(d_kt.addr(), DType::BF16, 128, 3, 2, kMaxSlots), t1(d_dummy, DType::BF16, 128),
            };
            std::array<uint32_t, 4> s1 = {f32_bits(kEps), uint32_t(B), uint32_t(tc.K_srf),
                                          1u | (tc.pingpong_tail ? 8u : 0u)};
            pl.add_tpc(isa_qkv, t1_arr, s1, uint32_t(R), 24u, 0, sigs, -1);
            pl.prepare();
            pl.run();
        }

        auto qo_got  = d2h<uint16_t>(rt, d_qo.addr(), size_t(R) * 16 * 256);
        auto go_got  = d2h<uint16_t>(rt, d_go.addr(), size_t(R) * 4096);
        auto qio_got = d2h<uint16_t>(rt, d_qio.addr(), size_t(R) * 4 * 128);
        auto kto_got = d2h<uint16_t>(rt, d_kt.addr(), kt_in.size());

        // Read back ONLY touched pages of k_cache, v_cache, k_blk_pool (fast & exact!)
        double q_max = 0, k_max = 0, qi_max = 0, kb_max = 0;
        size_t g_bad = 0, v_bad = 0, kt_bad = 0;
        std::vector<uint16_t> kv_row(256), kb_row(128);
        for (int b = 0; b < B; ++b) {
            int sl = slots[b], ps = sm[b * 8 + 1], roff = sm[b * 8 + 2], rl = sm[b * 8 + 3], tcur = sm[b * 8 + 4];
            for (int k = 0; k < rl; ++k) {
                int r = roff + k, pos = ps + k;
                int pp = pt_case[size_t(sl) * kMaxPagesPerSeq + (pos >> 8)];
                int ptok = (pp << 8) | (pos & 255);
                const float* c32 = &cos_tab[size_t(pos) * 32];
                const float* s32 = &sin_tab[size_t(pos) * 32];

                for (int h = 0; h < 16; ++h) {
                    uint16_t qref[256];
                    ref_norm_rope_d256(&qg[size_t(r) * 8192 + h * 512], qw.data(), c32, s32, kEps, qref);
                    const uint16_t* qp = tc.q_grp
                        ? &qo_got[((size_t(h >> 3) * R + r) * 8 + (h & 7)) * 256]
                        : &qo_got[(size_t(r) * 16 + h) * 256];
                    for (int i = 0; i < 256; ++i)
                        q_max = std::max(q_max, std::abs(double(bf16_to_f32(qp[i])) - bf16_to_f32(qref[i])));
                    g_bad += count_mm(&qg[size_t(r) * 8192 + h * 512 + 256], &go_got[size_t(r) * 4096 + h * 256], 256);
                }
                for (int kh = 0; kh < 2; ++kh) {
                    uint16_t kref[256];
                    ref_norm_rope_d256(&kv[size_t(r) * 1024 + kh * 256], kw.data(), c32, s32, kEps, kref);
                    uint64_t off_bytes = (size_t(kh) * kMaxToks512K + ptok) * 256ull * 2ull;
                    rt.download_sync(d_kc.addr() + off_bytes, kv_row.data(), 256 * 2);
                    for (int i = 0; i < 256; ++i)
                        k_max = std::max(k_max, std::abs(double(bf16_to_f32(kv_row[i])) - bf16_to_f32(kref[i])));
                    rt.download_sync(d_vc.addr() + off_bytes, kv_row.data(), 256 * 2);
                    v_bad += count_mm(&kv[size_t(r) * 1024 + 512 + kh * 256], kv_row.data(), 256);
                }
                for (int h = 0; h < 4; ++h) {
                    double qx[128];
                    for (int i = 0; i < 128; ++i) qx[i] = bf16_to_f32(idx_qk[size_t(r) * 640 + h * 128 + i]);
                    uint16_t qiref[128];
                    ref_norm_rope_d128(qx, iqw.data(), c32, s32, kEps, qiref);
                    const uint16_t* qip = &qio_got[(size_t(r) * 4 + h) * 128];
                    for (int i = 0; i < 128; ++i)
                        qi_max = std::max(qi_max, std::abs(double(bf16_to_f32(qip[i])) - bf16_to_f32(qiref[i])));
                }
                if ((pos & 3) == 3) {
                    int g = pos >> 2, base_p = g << 2;
                    double mean[128] = {0};
                    for (int m = 0; m < 4; ++m) {
                        int gp = base_p + m;
                        const uint16_t* src = (gp < ps)
                            ? &kt_in[((size_t(sl) * 2 + tcur) * 3 + m) * 128]
                            : &idx_qk[size_t(roff + (gp - ps)) * 640 + 512];
                        for (int i = 0; i < 128; ++i) mean[i] += bf16_to_f32(src[i]);
                    }
                    for (int i = 0; i < 128; ++i) mean[i] = bf16_round_f32(float(mean[i] * 0.25));
                    uint16_t kbref[128];
                    ref_norm_rope_d128(mean, ikw.data(), &cos_tab[size_t(base_p) * 32],
                                       &sin_tab[size_t(base_p) * 32], kEps, kbref);
                    int ppb = pt_case[size_t(sl) * kMaxPagesPerSeq + (g >> 6)];
                    int phys_blk = (ppb << 6) | (g & 63);
                    rt.download_sync(d_kb.addr() + size_t(phys_blk) * 128ull * 2ull, kb_row.data(), 128 * 2);
                    for (int i = 0; i < 128; ++i)
                        kb_max = std::max(kb_max, std::abs(double(bf16_to_f32(kb_row[i])) - bf16_to_f32(kbref[i])));
                }
            }
            int end_pos = ps + rl, rem = end_pos & 3, tail_base = end_pos - rem;
            int tail_dst = tc.pingpong_tail ? (tcur ^ 1) : tcur;
            for (int m = 0; m < rem; ++m) {
                int gp = tail_base + m;
                const uint16_t* exp_p = (gp < ps)
                    ? &kt_in[((size_t(sl) * 2 + tcur) * 3 + m) * 128]
                    : &idx_qk[size_t(roff + (gp - ps)) * 640 + 512];
                kt_bad += count_mm(exp_p, &kto_got[((size_t(sl) * 2 + tail_dst) * 3 + m) * 128], 128);
            }
        }
        bool ok = (g_bad == 0 && v_bad == 0 && kt_bad == 0 &&
                   q_max < 0.05 && k_max < 0.05 && qi_max < 0.05 && kb_max < 0.05);
        if (!ok) ++fails;
        printf("  [%s] T1 PAGED-QKV 512K %-28s : q=%.2e k=%.2e qi=%.2e kb=%.2e copy_bad=%zu/%zu/%zu\n",
               ok ? "PASS" : "FAIL", tc.name, q_max, k_max, qi_max, kb_max, g_bad, v_bad, kt_bad);
    }
    return fails;
}

// =========================================================================
// T2: qwen4_attn_paged_split.o + qwen4_attn_batch_merge.o (512K shuffled 2,048-page table!)
// =========================================================================
int test_paged_split_merge_512k(DirectRuntime& rt, synDeviceId dev,
                                uint64_t isa_split, uint64_t isa_merge, uint64_t d_dummy,
                                std::mt19937& rng) {
    int fails = 0;
    // Full 512K K & V pools: 2,048 pages = 524,288 toks = 512 MiB K + 512 MiB V = 1.0 GiB
    std::vector<uint16_t> k_pool(size_t(2) * kMaxToks512K * 256);
    std::vector<uint16_t> v_pool(size_t(2) * kMaxToks512K * 256);
    {
        uint32_t s = 0x13579bdfu;
        for (size_t i = 0; i < k_pool.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            k_pool[i] = f32_to_bf16((float(int32_t(s >> 8)) / float(1 << 23)) * 0.45f);
            s = s * 1664525u + 1013904223u;
            v_pool[i] = f32_to_bf16((float(int32_t(s >> 8)) / float(1 << 23)) * 0.45f);
        }
    }
    DeviceMem d_kpool(dev, k_pool.size() * 2), d_vpool(dev, v_pool.size() * 2);
    h2d(rt, k_pool, d_kpool.addr()); h2d(rt, v_pool, d_vpool.addr());

    std::vector<int32_t> page_table(size_t(kMaxSlots) * kMaxPagesPerSeq);
    for (int sl = 0; sl < kMaxSlots; ++sl) {
        std::vector<int32_t> perm(kMaxPagesPerSeq);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::copy(perm.begin(), perm.end(), page_table.begin() + size_t(sl) * kMaxPagesPerSeq);
    }
    DeviceMem d_pt(dev, page_table.size() * 4);
    h2d(rt, page_table, d_pt.addr());

    struct SplitCase {
        const char* name;
        int B, K_srf, n_splits;
        std::vector<int> row_lens, pos_starts, forced_slots;
    };
    std::vector<SplitCase> cases;
    {
        SplitCase c{"B=16 K=4 Slot17@500K+S63@524K", 16, 4, 3, {}, {}, {}};
        int ps_arr[16] = {64, 250, 1020, 2045, 2049, 2055, 16384, 65536,
                          131072, 262140, 350000, 420000, 480000, 500000, 520000, 524280};
        auto sls = shuffled_slots(16, rng);
        auto it17 = std::find(sls.begin(), sls.end(), 17);
        if (it17 != sls.end()) std::swap(*it17, sls[13]); else sls[13] = 17;
        auto it63 = std::find(sls.begin(), sls.end(), 63);
        if (it63 != sls.end()) std::swap(*it63, sls[15]); else sls[15] = 63;
        for (int b = 0; b < 16; ++b) {
            c.row_lens.push_back(4); c.pos_starts.push_back(ps_arr[b]); c.forced_slots.push_back(sls[b]);
        }
        cases.push_back(c);
    }
    {
        SplitCase c{"B=64 K=1 all-64 mix -> 524,287", 64, 1, 2, {}, {}, {}};
        auto sls = shuffled_slots(64, rng);
        for (int b = 0; b < 64; ++b) {
            c.row_lens.push_back(1);
            int p = (b < 16) ? (37 + b * 121) : (b < 32) ? (2052 + (b - 16) * 8191) : (260000 + (b - 32) * 8500);
            c.pos_starts.push_back(std::min(p, 524287));
            c.forced_slots.push_back(sls[b]);
        }
        cases.push_back(c);
    }

    const float scale = 1.0f / std::sqrt(256.0f);
    for (const auto& tc : cases) {
        const int B = tc.B, sp_cnt = tc.n_splits;
        int R = 0; for (int rl : tc.row_lens) R += rl;

        std::vector<int32_t> slot_meta(size_t(B) * 8, 0), meta_qsa(size_t(R) * 4, 0), blk_ids(size_t(R) * 512, 0);
        int ro = 0;
        for (int b = 0; b < B; ++b) {
            slot_meta[b * 8 + 0] = tc.forced_slots[b];
            slot_meta[b * 8 + 1] = tc.pos_starts[b];
            slot_meta[b * 8 + 2] = ro;
            slot_meta[b * 8 + 3] = tc.row_lens[b];
            for (int k = 0; k < tc.row_lens[b]; ++k) {
                int r = ro + k, pos = tc.pos_starts[b] + k;
                if (pos >= 2051) {
                    int tail_len = 512 + (pos & 3), tail_start = pos + 1 - tail_len;
                    int max_blk = tail_start >> 2, n_blks = std::min(512, max_blk);
                    meta_qsa[r * 4 + 0] = n_blks;
                    meta_qsa[r * 4 + 1] = tail_start;
                    meta_qsa[r * 4 + 2] = tail_len;
                    meta_qsa[r * 4 + 3] = n_blks * 4 + tail_len;
                    for (int bi = 0; bi < n_blks; ++bi)
                        blk_ids[size_t(r) * 512 + bi] = int32_t((int64_t(bi) * max_blk) / n_blks);
                }
            }
            ro += tc.row_lens[b];
        }

        std::vector<uint16_t> q_in(size_t(R) * 16 * 256), gate_in(size_t(R) * 4096);
        fill_bf16(q_in, rng, -0.8f, 0.8f); fill_bf16(gate_in, rng, -2.0f, 2.0f);

        DeviceMem d_q(dev, q_in.size() * 2), d_gate(dev, gate_in.size() * 2);
        DeviceMem d_mq(dev, meta_qsa.size() * 4), d_bi(dev, blk_ids.size() * 4), d_sm(dev, slot_meta.size() * 4);
        DeviceMem d_po(dev, size_t(2 * R) * sp_cnt * 8 * 256 * 4);
        DeviceMem d_pm(dev, size_t(2 * R) * sp_cnt * 8 * 4), d_pl(dev, size_t(2 * R) * sp_cnt * 8 * 4);
        DeviceMem d_out(dev, size_t(R) * 4096 * 2);
        h2d(rt, q_in, d_q.addr()); h2d(rt, gate_in, d_gate.addr());
        h2d(rt, meta_qsa, d_mq.addr()); h2d(rt, blk_ids, d_bi.addr()); h2d(rt, slot_meta, d_sm.addr());

        {
            DirectPlan pl(rt);
            uint32_t grid_sp = uint32_t(2 * R * sp_cnt), grid_mg = uint32_t(2 * R);
            uint32_t sp_sigs = std::min(grid_sp, 24u);
            std::array<DirectTpcTensor, 11> ts_sp = {
                t3(d_q.addr(),     DType::BF16, 256, 16, R),
                t3(d_kpool.addr(), DType::BF16, 256, kMaxToks512K, 2),
                t3(d_vpool.addr(), DType::BF16, 256, kMaxToks512K, 2),
                t2(d_mq.addr(),    DType::I32,  4, R),
                t2(d_bi.addr(),    DType::I32,  512, R),
                t2(d_sm.addr(),    DType::I32,  8, B),
                t2(d_pt.addr(),    DType::I32,  kMaxPagesPerSeq, kMaxSlots),
                t1(d_dummy,        DType::F32,  64),
                t4(d_po.addr(),    DType::F32,  256, 8, sp_cnt, 2 * R),
                t3(d_pm.addr(),    DType::F32,  8, sp_cnt, 2 * R),
                t3(d_pl.addr(),    DType::F32,  8, sp_cnt, 2 * R),
            };
            std::array<uint32_t, 4> srfs_sp = {f32_bits(scale), uint32_t(sp_cnt), uint32_t(tc.K_srf), 1u};
            pl.add_tpc(isa_split, ts_sp, srfs_sp, grid_sp, 24u, -1, 0u, 0);

            std::array<DirectTpcTensor, 10> ts_mg = {
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_gate.addr(), DType::BF16, 4096, R),
                t2(d_out.addr(),  DType::BF16, 4096, R),
                t4(d_po.addr(),   DType::F32,  256, 8, sp_cnt, 2 * R),
                t3(d_pm.addr(),   DType::F32,  8, sp_cnt, 2 * R),
                t3(d_pl.addr(),   DType::F32,  8, sp_cnt, 2 * R),
            };
            std::array<uint32_t, 4> srfs_mg = {f32_bits(scale), uint32_t(sp_cnt), uint32_t(tc.K_srf), 2u};
            pl.add_tpc(isa_merge, ts_mg, srfs_mg, grid_mg, 24u, 0, sp_sigs, -1);
            pl.prepare();
            pl.run();
        }
        auto out_got = d2h<uint16_t>(rt, d_out.addr(), size_t(R) * 4096);

        std::vector<double> out_ref(size_t(R) * 4096, 0.0);
        ro = 0;
        for (int b = 0; b < B; ++b) {
            int sl = tc.forced_slots[b];
            for (int k = 0; k < tc.row_lens[b]; ++k) {
                int r = ro + k, pos = tc.pos_starts[b] + k;
                std::vector<int> phys_toks;
                if (pos < 2051) {
                    phys_toks.reserve(pos + 1);
                    for (int t = 0; t <= pos; ++t) {
                        int pp = page_table[size_t(sl) * kMaxPagesPerSeq + (t >> 8)];
                        phys_toks.push_back((pp << 8) | (t & 255));
                    }
                } else {
                    int n_blks = meta_qsa[r * 4 + 0], tail_start = meta_qsa[r * 4 + 1], tail_len = meta_qsa[r * 4 + 2];
                    phys_toks.reserve(n_blks * 4 + tail_len);
                    for (int bi = 0; bi < n_blks; ++bi) {
                        int blk = blk_ids[size_t(r) * 512 + bi];
                        int pp = page_table[size_t(sl) * kMaxPagesPerSeq + (blk >> 6)];
                        int p0 = (pp << 8) | ((blk & 63) << 2);
                        for (int j = 0; j < 4; ++j) phys_toks.push_back(p0 + j);
                    }
                    for (int j = 0; j < tail_len; ++j) {
                        int lt = tail_start + j;
                        int pp = page_table[size_t(sl) * kMaxPagesPerSeq + (lt >> 8)];
                        phys_toks.push_back((pp << 8) | (lt & 255));
                    }
                }
                const int N = int(phys_toks.size());
                std::vector<double> scores(N);
                for (int h = 0; h < 16; ++h) {
                    int kvg = h >> 3;
                    const uint16_t* qp = &q_in[(size_t(r) * 16 + h) * 256];
                    double qf[256], mx = -1e30;
                    for (int d = 0; d < 256; ++d) qf[d] = bf16_to_f32(qp[d]);
                    for (int j = 0; j < N; ++j) {
                        const uint16_t* kp = &k_pool[(size_t(kvg) * kMaxToks512K + phys_toks[j]) * 256];
                        double dot = 0.0;
                        for (int d = 0; d < 256; ++d) dot += qf[d] * bf16_to_f32(kp[d]);
                        scores[j] = dot * double(scale);
                        if (scores[j] > mx) mx = scores[j];
                    }
                    double sumw = 0.0;
                    for (int j = 0; j < N; ++j) { scores[j] = std::exp(scores[j] - mx); sumw += scores[j]; }
                    double inv = 1.0 / sumw, oacc[256] = {0};
                    for (int j = 0; j < N; ++j) {
                        double w = scores[j] * inv;
                        const uint16_t* vp = &v_pool[(size_t(kvg) * kMaxToks512K + phys_toks[j]) * 256];
                        for (int d = 0; d < 256; ++d) oacc[d] += w * bf16_to_f32(vp[d]);
                    }
                    const uint16_t* gp = &gate_in[size_t(r) * 4096 + h * 256];
                    for (int d = 0; d < 256; ++d)
                        out_ref[size_t(r) * 4096 + h * 256 + d] = oacc[d] * sig64(bf16_to_f32(gp[d]));
                }
            }
            ro += tc.row_lens[b];
        }
        auto m = cmp_bf16_f64(out_got.data(), out_ref.data(), out_ref.size());
        bool ok = (m.nan_inf == 0 && m.rel_l2 < 3e-3 && m.cos_sim >= 0.99999);
        if (!ok) ++fails;
        printf("  [%s] T2 PAGED-SPLIT 512K %-30s : rel=%.2e cos=%.6f max=%.2e NaN=%zu\n",
               ok ? "PASS" : "FAIL", tc.name, m.rel_l2, m.cos_sim, m.max_abs, m.nan_inf);
    }
    return fails;
}

// =========================================================================
// T3: qwen4_kblk_paged_gather.o (512K shuffled 2,048-page table -> 0 bit mismatches!)
// =========================================================================
int test_kblk_paged_gather_512k(DirectRuntime& rt, synDeviceId dev, uint64_t isa_kblk, std::mt19937& rng) {
    int fails = 0;
    std::vector<uint16_t> pool(size_t(kMaxBlks512K) * 128);
    {
        uint32_t s = 0x2468ace1u;
        for (size_t i = 0; i < pool.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            pool[i] = uint16_t((s >> 16) | 1u);
        }
    }
    const int slot_id = 41;
    std::vector<int32_t> pt(size_t(kMaxSlots) * kMaxPagesPerSeq, 0), perm(kMaxPagesPerSeq);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::copy(perm.begin(), perm.end(), pt.begin() + size_t(slot_id) * kMaxPagesPerSeq);

    DeviceMem d_pool(dev, pool.size() * 2), d_pt(dev, pt.size() * 4);
    h2d(rt, pool, d_pool.addr()); h2d(rt, pt, d_pt.addr());

    struct KblkCase { const char* name; int num_blks; int Nb_pad; };
    KblkCase cases[] = {
        {"256K (65,536 blks)",           65536,  65536},
        {"512K FULL (131,072 blks)",    131072, 131072},
        {"Partial pg2047 (131037->131072)", 131037, 131072},
        {"Zero-pad tail (125003->131072)",  125003, 131072},
    };
    for (auto tc : cases) {
        std::vector<uint16_t> init(size_t(tc.Nb_pad) * 128, 0x3f80u);
        DeviceMem d_out(dev, init.size() * 2);
        h2d(rt, init, d_out.addr());

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 3> ts = {
            t2(d_pool.addr(), DType::BF16, 128, kMaxBlks512K),
            t2(d_pt.addr(),   DType::I32,  kMaxPagesPerSeq, kMaxSlots),
            t2(d_out.addr(),  DType::BF16, 128, tc.Nb_pad),
        };
        std::array<uint32_t, 3> srfs = {uint32_t(slot_id), uint32_t(tc.num_blks), uint32_t(tc.Nb_pad)};
        pl.add_tpc(isa_kblk, ts, srfs, uint32_t((tc.Nb_pad + 63) >> 6), 24u);
        pl.prepare();
        pl.run();

        auto got = d2h<uint16_t>(rt, d_out.addr(), init.size());
        size_t copy_bad = 0, pad_bad = 0;
        for (int b = 0; b < tc.Nb_pad; ++b) {
            if (b < tc.num_blks) {
                int pp = pt[size_t(slot_id) * kMaxPagesPerSeq + (b >> 6)];
                int pb = (pp << 6) | (b & 63);
                copy_bad += count_mm(&got[size_t(b) * 128], &pool[size_t(pb) * 128], 128);
            } else {
                for (int i = 0; i < 128; ++i) if (got[size_t(b) * 128 + i] != 0) ++pad_bad;
            }
        }
        bool ok = (copy_bad == 0 && pad_bad == 0);
        if (!ok) ++fails;
        printf("  [%s] T3 KBLK-GATHER 512K %-31s : copy_bad=%zu pad_bad=%zu\n",
               ok ? "PASS" : "FAIL", tc.name, copy_bad, pad_bad);
    }
    return fails;
}

// =========================================================================
// T4: qwen4_qsa_pf_gather_paged_v2.o vs non-paged at 512K (max_q_pos=524,285, BIT-EXACT 0 mismatches!)
// =========================================================================
int test_qsa_pf_gather_paged_512k(DirectRuntime& rt, synDeviceId dev,
                                  uint64_t isa_base, uint64_t isa_paged, std::mt19937& rng) {
    int fails = 0;
    const int slot_id = 59, Rq = 512, tile_shift = 6, bpt = 64, n_tiles = 32, U_pad = n_tiles * bpt;

    std::vector<int32_t> pt(size_t(kMaxSlots) * kMaxPagesPerSeq, 0), perm(kMaxPagesPerSeq);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::copy(perm.begin(), perm.end(), pt.begin() + size_t(slot_id) * kMaxPagesPerSeq);

    const size_t kv_elems = size_t(2) * kMaxBlks512K * 1024; // 512 MiB each
    std::vector<uint16_t> k_lin(kv_elems), v_lin(kv_elems), k_pg(kv_elems), v_pg(kv_elems);
    {
        uint32_t s = 0x55aa33ccu;
        for (int kvg = 0; kvg < 2; ++kvg) {
            for (int lp = 0; lp < kMaxPagesPerSeq; ++lp) {
                int pp = perm[lp];
                size_t l_off = (size_t(kvg) * kMaxBlks512K + size_t(lp) * kBlksPerPage) * 1024;
                size_t p_off = (size_t(kvg) * kMaxBlks512K + size_t(pp) * kBlksPerPage) * 1024;
                for (size_t i = 0; i < size_t(kBlksPerPage) * 1024; ++i) {
                    s = s * 1664525u + 1013904223u; uint16_t kv_v = uint16_t((s >> 16) | 1u);
                    s = s * 1664525u + 1013904223u; uint16_t vv_v = uint16_t((s >> 16) | 1u);
                    k_lin[l_off + i] = kv_v; k_pg[p_off + i] = kv_v;
                    v_lin[l_off + i] = vv_v; v_pg[p_off + i] = vv_v;
                }
            }
        }
    }

    const int max_q_pos = 524285; // hits partial causal block 131,071 on page 2,047 + -1 padding!
    std::vector<int32_t> u_blk_ids(U_pad, -1);
    for (int u = 0; u < U_pad - 37; ++u) u_blk_ids[u] = (u == U_pad - 38) ? 131071 : ((u * 61) % 131071);

    std::vector<int32_t> q_pos_in(Rq);
    std::vector<uint32_t> q_mask_in(size_t(Rq) * 64);
    for (int q = 0; q < Rq; ++q) {
        q_pos_in[q] = (q << 20) | ((max_q_pos - Rq + 1 + q) & 0xFFFFF);
        for (int w = 0; w < 64; ++w) q_mask_in[size_t(q) * 64 + w] = uint32_t(q * 64 + w + 1);
    }
    std::vector<uint16_t> q_in_m1(size_t(Rq) * 16 * 256), q_in_m2(size_t(2) * Rq * 8 * 256);
    fill_bf16(q_in_m1, rng, -1.0f, 1.0f); fill_bf16(q_in_m2, rng, -1.0f, 1.0f);

    DeviceMem d_klin(dev, kv_elems * 2), d_vlin(dev, kv_elems * 2);
    DeviceMem d_kpg(dev, kv_elems * 2),  d_vpg(dev, kv_elems * 2);
    DeviceMem d_pt(dev, pt.size() * 4),  d_ub(dev, u_blk_ids.size() * 4);
    DeviceMem d_qp(dev, q_pos_in.size() * 4), d_qm(dev, q_mask_in.size() * 4);
    DeviceMem d_qm1(dev, q_in_m1.size() * 2), d_qm2(dev, q_in_m2.size() * 2);
    h2d(rt, k_lin, d_klin.addr()); h2d(rt, v_lin, d_vlin.addr());
    h2d(rt, k_pg,  d_kpg.addr());  h2d(rt, v_pg,  d_vpg.addr());
    h2d(rt, pt, d_pt.addr()); h2d(rt, u_blk_ids, d_ub.addr());
    h2d(rt, q_pos_in, d_qp.addr()); h2d(rt, q_mask_in, d_qm.addr());
    h2d(rt, q_in_m1, d_qm1.addr()); h2d(rt, q_in_m2, d_qm2.addr());

    const size_t sk_elems = size_t(n_tiles) * 2 * bpt * 1024;
    const size_t sq_elems = size_t(2) * Rq * 8 * 256;
    DeviceMem d_sk0(dev, sk_elems * 2), d_sv0(dev, sk_elems * 2), d_sb0(dev, U_pad * 4);
    DeviceMem d_sq0(dev, sq_elems * 2), d_sp0(dev, Rq * 4), d_sm0(dev, q_mask_in.size() * 4);
    DeviceMem d_sk1(dev, sk_elems * 2), d_sv1(dev, sk_elems * 2), d_sb1(dev, U_pad * 4);
    DeviceMem d_sq1(dev, sq_elems * 2), d_sp1(dev, Rq * 4), d_sm1(dev, q_mask_in.size() * 4);

    for (int qm : {1, 2, 5}) {
        const uint32_t cfg = uint32_t(qm) | (uint32_t(n_tiles) << 8) | (uint32_t(tile_shift) << 16);
        DirectTpcTensor q_tens = (qm == 1)
            ? t3(d_qm1.addr(), DType::BF16, 256, 16, Rq)
            : t4(d_qm2.addr(), DType::BF16, 256, 8, Rq, 2);

        DirectPlan p_base(rt);
        std::array<DirectTpcTensor, 12> ts0 = {
            t3(d_klin.addr(), DType::BF16, 1024, kMaxBlks512K, 2),
            t3(d_vlin.addr(), DType::BF16, 1024, kMaxBlks512K, 2),
            t1(d_ub.addr(),   DType::I32,  U_pad),
            t1(d_qp.addr(),   DType::I32,  Rq),
            t2(d_qm.addr(),   DType::I32,  64, Rq),
            q_tens,
            t4(d_sk0.addr(),  DType::BF16, 1024, bpt, 2, n_tiles),
            t4(d_sv0.addr(),  DType::BF16, 1024, bpt, 2, n_tiles),
            t2(d_sb0.addr(),  DType::I32,  bpt, n_tiles),
            t4(d_sq0.addr(),  DType::BF16, 256, 8, Rq, 2),
            t1(d_sp0.addr(),  DType::I32,  Rq),
            t2(d_sm0.addr(),  DType::I32,  64, Rq),
        };
        std::array<uint32_t, 5> srfs0 = {uint32_t(Rq), 0u, cfg, uint32_t(max_q_pos), f32_bits(1.0f)};
        p_base.add_tpc(isa_base, ts0, srfs0, uint32_t(U_pad), 24u);
        p_base.prepare(); p_base.run();

        DirectPlan p_pg(rt);
        std::array<DirectTpcTensor, 13> ts1 = {
            t3(d_kpg.addr(),  DType::BF16, 1024, kMaxBlks512K, 2),
            t3(d_vpg.addr(),  DType::BF16, 1024, kMaxBlks512K, 2),
            t1(d_ub.addr(),   DType::I32,  U_pad),
            t1(d_qp.addr(),   DType::I32,  Rq),
            t2(d_qm.addr(),   DType::I32,  64, Rq),
            q_tens,
            t2(d_pt.addr(),   DType::I32,  kMaxPagesPerSeq, kMaxSlots),
            t4(d_sk1.addr(),  DType::BF16, 1024, bpt, 2, n_tiles),
            t4(d_sv1.addr(),  DType::BF16, 1024, bpt, 2, n_tiles),
            t2(d_sb1.addr(),  DType::I32,  bpt, n_tiles),
            t4(d_sq1.addr(),  DType::BF16, 256, 8, Rq, 2),
            t1(d_sp1.addr(),  DType::I32,  Rq),
            t2(d_sm1.addr(),  DType::I32,  64, Rq),
        };
        std::array<uint32_t, 6> srfs1 = {uint32_t(Rq), 0u, cfg, uint32_t(max_q_pos), f32_bits(1.0f), uint32_t(slot_id)};
        p_pg.add_tpc(isa_paged, ts1, srfs1, uint32_t(U_pad), 24u);
        p_pg.prepare(); p_pg.run();

        auto sk0 = d2h<uint16_t>(rt, d_sk0.addr(), sk_elems);
        auto sv0 = d2h<uint16_t>(rt, d_sv0.addr(), sk_elems);
        auto sb0 = d2h<int32_t>(rt,  d_sb0.addr(), U_pad);
        auto sq0 = d2h<uint16_t>(rt, d_sq0.addr(), sq_elems);
        auto sp0 = d2h<int32_t>(rt,  d_sp0.addr(), Rq);
        auto sm0 = d2h<uint32_t>(rt, d_sm0.addr(), q_mask_in.size());
        auto sk1 = d2h<uint16_t>(rt, d_sk1.addr(), sk_elems);
        auto sv1 = d2h<uint16_t>(rt, d_sv1.addr(), sk_elems);
        auto sb1 = d2h<int32_t>(rt,  d_sb1.addr(), U_pad);
        auto sq1 = d2h<uint16_t>(rt, d_sq1.addr(), sq_elems);
        auto sp1 = d2h<int32_t>(rt,  d_sp1.addr(), Rq);
        auto sm1 = d2h<uint32_t>(rt, d_sm1.addr(), q_mask_in.size());

        size_t bk = count_mm(sk0.data(), sk1.data(), sk_elems), bv = count_mm(sv0.data(), sv1.data(), sk_elems);
        size_t bb = count_mm(sb0.data(), sb1.data(), U_pad),    bq = count_mm(sq0.data(), sq1.data(), sq_elems);
        size_t bp = count_mm(sp0.data(), sp1.data(), Rq),       bm = count_mm(sm0.data(), sm1.data(), q_mask_in.size());
        bool ok = (bk == 0 && bv == 0 && bb == 0 && bq == 0 && bp == 0 && bm == 0);
        if (!ok) ++fails;
        printf("  [%s] T4 PF-GATHER 512K q_mode=%d : mm(K/V/blk/Q/pos/msk)=%zu/%zu/%zu/%zu/%zu/%zu (cos=1.000000)\n",
               ok ? "PASS" : "FAIL", qm, bk, bv, bb, bq, bp, bm);
        if (qm == 2 || qm == 5) {
            double tb = bench_plan_us(p_base, 5, 30), tp = bench_plan_us(p_pg, 5, 30);
            printf("    [BENCH PF-GATHER 512K U=2048 Rq=512 q_mode=%d] non-paged=%.2f us  paged=%.2f us  delta=%+.2f us\n",
                   qm, tb, tp, tp - tb);
        }
    }
    return fails;
}

// =========================================================================
// PART 2: Cold-HBM Benchmark of qwen4_kblk_paged_gather.o at 32K, 256K, 512K (< 40 us target!)
// =========================================================================
int bench_kblk_512k_cold(DirectRuntime& rt, synDeviceId dev, uint64_t isa_kblk, std::mt19937& rng) {
    printf("\n==================== PART 2: COLD-HBM 512K kblk_paged_gather BENCHMARK ====================\n");
    const int n_rot = 4; // 4 x (32 MiB read + 32 MiB write) = 256 MiB >> 48 MiB L2!
    std::vector<int32_t> pt(size_t(kMaxSlots) * kMaxPagesPerSeq, 0), perm(kMaxPagesPerSeq);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::copy(perm.begin(), perm.end(), pt.begin());
    DeviceMem d_pt(dev, pt.size() * 4);
    h2d(rt, pt, d_pt.addr());

    std::vector<DeviceMem> pools, outs;
    pools.reserve(n_rot); outs.reserve(n_rot);
    for (int i = 0; i < n_rot; ++i) {
        pools.emplace_back(dev, size_t(kMaxBlks512K) * 128 * 2);
        outs.emplace_back(dev,  size_t(kMaxBlks512K) * 128 * 2);
    }

    int fails = 0;
    for (int nb : {8192, 65536, 131072}) {
        DirectPlan pl(rt);
        pl.set_host_code(false);
        uint32_t g = uint32_t((nb + 63) >> 6);
        uint32_t sigs = std::min(g, 24u);
        for (int i = 0; i < n_rot; ++i) {
            std::array<DirectTpcTensor, 3> ts = {
                t2(pools[i].addr(), DType::BF16, 128, kMaxBlks512K),
                t2(d_pt.addr(),     DType::I32,  kMaxPagesPerSeq, kMaxSlots),
                t2(outs[i].addr(),  DType::BF16, 128, nb),
            };
            std::array<uint32_t, 3> srfs = {0u, uint32_t(nb), uint32_t(nb)};
            pl.add_tpc(isa_kblk, ts, srfs, g, 24u,
                       (i == 0 ? -1 : i - 1), (i == 0 ? 0u : sigs), (i + 1 < n_rot ? i : -1));
        }
        pl.prepare();
        double us = bench_plan_us(pl, 5, 30) / double(n_rot);
        double bytes = double(nb) * 256.0 * 2.0;
        double gbps = (bytes / 1e9) / (us / 1e6);
        bool ok = (nb != 131072) || (us < 40.0);
        if (!ok) ++fails;
        printf("  [%s] [BENCH kblk_paged_gather COLD] Nb=%6d (%3dK) : %6.2f us/call  (%6.1f GB/s)%s\n",
               ok ? "PASS" : "FAIL", nb, (nb * 4) / 1024, us, gbps,
               (nb == 131072) ? "  [target < 40 us!]" : "");
    }
    return fails;
}

} // namespace

int main() {
    DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
    DirectRuntime rt(sess.id());
    printf("[INIT] Card %d ready: SRAM base=0x%llx size=%.1f MiB sob=%u\n",
           kTargetModuleId, (unsigned long long)rt.sram_base(),
           double(rt.sram_size()) / (1024.0 * 1024.0), rt.sob_count());

    uint64_t isa_qkv    = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_attn_paged_qkv.o");
    uint64_t isa_split  = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_attn_paged_split.o");
    uint64_t isa_merge  = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_attn_batch_merge.o");
    uint64_t isa_kblk   = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_kblk_paged_gather.o");
    uint64_t isa_pf_pg  = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_qsa_pf_gather_paged_v2.o");
    uint64_t isa_pf_ref = rt.load_tpc_elf(std::string(kBasePfDir) + "qwen4_qsa_pf_gather_v2.o");

    DeviceMem d_dummy(sess.id(), 65536);
    std::mt19937 rng(20261205u);
    std::vector<float> cos_tab, sin_tab;
    build_rope_tables(cos_tab, sin_tab, kMaxToks512K);
    DeviceMem d_cos(sess.id(), cos_tab.size() * 4), d_sin(sess.id(), sin_tab.size() * 4);
    h2d(rt, cos_tab, d_cos.addr()); h2d(rt, sin_tab, d_sin.addr());

    printf("\n==================== PART 1: 512K (2,048-PAGE SHUFFLED) PARITY ====================\n");
    int fails = 0;
    fails += test_paged_qkv_512k(rt, sess.id(), isa_qkv, d_dummy.addr(), cos_tab, sin_tab, d_cos.addr(), d_sin.addr(), rng);
    fails += test_paged_split_merge_512k(rt, sess.id(), isa_split, isa_merge, d_dummy.addr(), rng);
    fails += test_kblk_paged_gather_512k(rt, sess.id(), isa_kblk, rng);
    fails += test_qsa_pf_gather_paged_512k(rt, sess.id(), isa_pf_ref, isa_pf_pg, rng);
    fails += bench_kblk_512k_cold(rt, sess.id(), isa_kblk, rng);

    printf("\nSUMMARY: failures = %d\n", fails);
    return fails ? 1 : 0;
}
