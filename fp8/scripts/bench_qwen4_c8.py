#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""6-Scenario C=1..8 OpenAI HTTP/SSE Streaming Benchmark Suite for Qwen4-35B-A3B-FP8.

Zero external dependencies (100% Python 3 stdlib: concurrent.futures + urllib.request).
Measures per-stream SSE token arrival timestamps across 6 realistic workloads:
  1. General     — philosophy & essay QA (8 distinct prompts)
  2. Code        — C++/Python systems algorithm implementations (8 distinct prompts)
  3. JSON        — structured JSON API/schema generation (8 distinct prompts)
  4. Prose_QA    — creative prose & open-ended QA (8 distinct prompts)
  5. Doc_QA      — long-context ~3K-4K token technical specs + retrieval QA (8 distinct prompts)
  6. Math_Logic  — multi-step combinatorics & math reasoning (8 distinct prompts)

Usage:
  python3 fp8/scripts/bench_qwen4_c8.py \\
      --base-url http://127.0.0.1:8083 \\
      --model Qwen4-35B-A3B-FP8-Instant \\
      --concurrency 8 --max-tokens 256 --temperature 0.7 --scenarios all
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import math
import statistics
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request


# ---------------------------------------------------------------------------
# Prompt Corpus (6 Scenarios x 8 Distinct Prompts)
# ---------------------------------------------------------------------------

GENERAL_PROMPTS: list[str] = [
    (
        "Compare Stoic ethics (as articulated by Epictetus and Marcus Aurelius) with "
        "Aristotelian virtue ethics regarding moral agency, the role of emotion, and the "
        "necessity of external goods for eudaimonia. Structure your essay with clear theses "
        "and concrete historical or modern examples."
    ),
    (
        "Analyze Immanuel Kant's categorical imperative alongside John Stuart Mill's rule "
        "utilitarianism by applying both frameworks to two contemporary policy dilemmas: "
        "autonomous vehicle triage rules and pandemic triage allocation. Highlight where the "
        "two theories converge and where they irreconcilably diverge."
    ),
    (
        "Examine Karl Popper's criterion of falsificationism alongside Thomas Kuhn's account "
        "of normal science and paradigm shifts. Use the historical transition from Newtonian "
        "mechanics to general relativity and quantum mechanics to evaluate the strengths and "
        "blind spots of each philosophy of science."
    ),
    (
        "Discuss the Ship of Theseus puzzle and trace how John Locke, David Hume, and Derek "
        "Parfit reshape the problem of personal identity through memory, bundle theory, and "
        "psychological continuity. Explain what Parfit means by claiming that identity is not "
        "what matters in survival."
    ),
    (
        "Evaluate John Rawls's theory of justice from behind the veil of ignorance against "
        "Robert Nozick's entitlement theory and Wilt Chamberlain argument. Assess how each "
        "thinker conceptualizes liberty, desert, and the moral limits of redistribution."
    ),
    (
        "Trace the 'hard problem of consciousness' formulated by David Chalmers across "
        "reductive physicalism, computational functionalism, illusionism, and Russellian "
        "panpsychism. Explain why explanatory gaps persist even under complete neurobiological "
        "descriptions of brain dynamics."
    ),
    (
        "Analyze Hannah Arendt's triad of labor, work, and action in The Human Condition. "
        "Explain how she diagnoses the rise of 'the social' in modernity and evaluate how "
        "algorithmic platforms and automation challenge or validate her distinctions today."
    ),
    (
        "Examine David Hume's problem of induction and trace major responses to it, including "
        "Kant's synthetic a priori, Reichenbach's pragmatic vindication, and modern Bayesian "
        "epistemology. Conclude with whether probabilistic updating resolves or merely reframes "
        "Hume's skeptical challenge."
    ),
]

CODE_PROMPTS: list[str] = [
    (
        "Implement a production-quality lock-free single-producer single-consumer (SPSC) ring "
        "buffer in modern C++20. Include cache-line alignment (alignas(64)) to prevent false "
        "sharing, exact acquire/release memory ordering annotations, power-of-two masking, "
        "batch push/pop methods, and a concise correctness explanation."
    ),
    (
        "Implement an O(1) LRU-K cache in Python 3.11+ with full type annotations, per-entry "
        "TTL expiration, thread safety via a lock, configurable K and capacity, hit/miss/eviction "
        "telemetry counters, and a self-contained test driver exercising edge cases."
    ),
    (
        "Implement a Chase-Lev work-stealing deque in C++20 supporting owner push_bottom, owner "
        "pop_bottom, and concurrent thief steal_top with dynamic circular-buffer growth. Document "
        "every atomic memory fence and explain the single-element race between pop and steal."
    ),
    (
        "Implement a Python systems-grade multi-tenant rate limiter supporting both token-bucket "
        "burst control and sliding-window sub-bucket quotas, plus weighted fair queueing for "
        "backlogged requests. Include complexity analysis and unit tests."
    ),
    (
        "Implement a high-throughput LSD base-256 radix sort in C++20 for 64-bit unsigned "
        "integers (and key-value pairs) using single-pass fused 8-pass histograms, early skip "
        "of uniform bytes, and scratch buffer ping-ponging. Explain cache behavior and complexity."
    ),
    (
        "Implement a compact LSM-tree storage engine prototype in Python featuring a sorted "
        "memtable, immutable SSTable serialization with binary-searched sparse block indices, "
        "a bit-array Bloom filter with k hash functions, tombstones, and leveled compaction."
    ),
    (
        "Implement a segregated slab/buddy hybrid memory allocator in C++20 over a pre-allocated "
        "byte arena. Support power-of-two size classes from 32 B to 4 KiB, alignment guarantees, "
        "O(1) intrusive freelists, fragmentation accounting, and double-free detection in debug mode."
    ),
    (
        "Implement the core state machine of a Raft consensus node in Python (pure deterministic "
        "state transitions driven by RPC messages: RequestVote, AppendEntries, and election/heartbeat "
        "timers). Include log matching invariant checks, term step-down rules, and commit index advancement."
    ),
]

JSON_PROMPTS: list[str] = [
    (
        "Generate a comprehensive, strictly valid JSON document representing a multi-tenant "
        "Kubernetes cluster deployment manifest and policy bundle. Include cluster metadata, "
        "4 namespaces with resource quotas, 3 microservice deployments with probes and HPA rules, "
        "network ingress/egress policies, and RBAC bindings. Output only valid JSON."
    ),
    (
        "Generate a strictly valid JSON telemetry snapshot for an 8-node heterogeneous AI "
        "accelerator training cluster. Include per-node thermal/power/HBM metrics, RDMA RoCEv2 "
        "link counters, active distributed jobs with checkpoint status, and structured anomaly "
        "alerts with remediation hints. Output only valid JSON."
    ),
    (
        "Generate a strictly valid JSON financial clearing batch payload containing 4 balanced "
        "multi-currency double-entry journal entries, FX conversion legs with timestamps and "
        "liquidity venues, idempotency keys, cryptographic hash chain links, and regulatory "
        "AML/KYC screening verdicts. Output only valid JSON."
    ),
    (
        "Generate a strictly valid JSON GraphQL federation supergraph registry configuration "
        "spanning 6 domain subgraphs (users, catalog, inventory, pricing, orders, shipping). "
        "Include entity key directives, field-level cache TTLs, circuit-breaker thresholds, "
        "rate limits, and latency SLO targets. Output only valid JSON."
    ),
    (
        "Generate a strictly valid JSON clinical care-plan bundle modeled on FHIR conventions "
        "for a synthetic chronic-care patient. Include encounter summary, 4 structured "
        "medication orders with dosing schedules, 2 laboratory panels with reference ranges, "
        "follow-up milestones, and automated alert thresholds. Output only valid JSON."
    ),
    (
        "Generate a strictly valid JSON state-machine definition for a distributed e-commerce "
        "order fulfillment saga. Define 10 states, guarded transitions, retry backoff policies, "
        "idempotent compensating actions for failure rollback, dead-letter routing rules, and "
        "sample webhook event schemas. Output only valid JSON."
    ),
    (
        "Generate a strictly valid JSON cybersecurity incident-response playbook for detecting "
        "and containing credential theft and lateral movement in a hybrid cloud environment. "
        "Include MITRE ATT&CK technique IDs, SIEM correlation queries, severity scoring, "
        "automated containment actions, and escalation SLAs. Output only valid JSON."
    ),
    (
        "Generate a strictly valid JSON monthly cloud FinOps cost-allocation and optimization "
        "report covering 4 regions, compute/storage/network/accelerator SKUs, commitment "
        "utilization metrics, team chargeback breakdowns, and 5 ranked savings recommendations "
        "with confidence scores. Output only valid JSON."
    ),
]

PROSE_QA_PROMPTS: list[str] = [
    (
        "Write an atmospheric literary scene set aboard a deep-sea hydrothermal research habitat "
        "3,800 meters below the Pacific when the passive hydrophone array begins recording a "
        "mathematically regular acoustic pulse from an unmapped basalt trench. Focus on sensory "
        "detail, character tension, and pacing."
    ),
    (
        "Write a rich narrative from the perspective of an elderly horologist restoring a "
        "17th-century brass astronomical automaton discovered in a flooded monastery vault. "
        "Explore the craft of gear-cutting, the patina of time, and the unexpected secret hidden "
        "inside the escapement."
    ),
    (
        "Compose a vivid literary travel essay following an overnight sleeper train as it climbs "
        "through winter alpine fog over a stone viaduct and descends at first light into a terraced "
        "coastal valley. Weave reflections on stillness, transit, and human encounters among passengers."
    ),
    (
        "Write a reflective first-person chronicle by the solitary keeper of an orbital optical "
        "beacon stationed near the Trojan asteroids, tending laser relays for freight convoys "
        "months away. Capture both the austere beauty of deep space and the quiet rituals that "
        "anchor memory."
    ),
    (
        "Tell a layered short story about a municipal hydrographer mapping forgotten cisterns "
        "beneath a salt-marsh harbor town who uncovers a watertight archive of hand-bound tidal "
        "ledgers and brass sounding instruments from a vanished guild."
    ),
    (
        "Write an evocative open-ended essay examining how acoustic spaces—stone cathedrals, "
        "cedar forests after snow, echoing railway concourses, and quiet reading rooms—shape "
        "attention, conversation, and emotional memory across a lifetime."
    ),
    (
        "Craft a tense, character-driven scene in a monsoon-drenched night market where two "
        "estranged botanical illustrators meet over bitter tea to negotiate custody of a "
        "press-dried alpine specimen thought extinct for ninety years."
    ),
    (
        "Write a finely observed story about a young observatory archivist cataloging a "
        "nineteenth-century glass-plate star atlas who traces a dialogue written in tiny "
        "pencil marginalia by three successive generations of night assistants."
    ),
]

MATH_LOGIC_PROMPTS: list[str] = [
    (
        "Let D(n) denote the number of derangements of n elements. First derive the closed-form "
        "inclusion-exclusion formula and recurrence D(n) = (n - 1)(D(n - 1) + D(n - 2)). Then "
        "compute the exact number of permutations of {1, 2, ..., 10} that have (a) exactly 2 "
        "fixed points and (b) at least 3 fixed points. Show every intermediate arithmetic step."
    ),
    (
        "Using ordinary generating functions, prove Euler's partition theorem that the number "
        "of partitions of n into odd parts equals the number of partitions of n into distinct "
        "parts. Next prove via Ferrers diagrams that partitions into distinct odd parts are in "
        "bijection with self-conjugate partitions, and explicitly enumerate both sets for n = 12."
    ),
    (
        "Consider Dyck paths from (0, 0) to (2n, 0) using steps U=(1,1) and D=(1,-1) that never "
        "drop below y = 0. Prove that the total count is the Catalan number C_n = (1/(n+1)) * "
        "C(2n, n) via the reflection principle, then derive the exact count of Dyck paths for "
        "n = 6 whose maximum height satisfies h <= 3. Verify by decomposing by first return."
    ),
    (
        "A collector draws coupons independently with replacement from a deck containing 4 "
        "'common' types (each drawn with probability 3/20) and 4 'rare' types (each drawn with "
        "probability 1/10). Compute the exact expected number of draws needed to collect (a) all "
        "4 rare types, (b) all 4 common types, and (c) all 8 types using inclusion-exclusion over "
        "exponential waiting times (Poissonization). Show exact rational fractions."
    ),
    (
        "Derive the chromatic polynomial P(G, k) for (a) the cycle graph C_n and (b) the wheel "
        "graph W_n (a cycle C_{n-1} joined to a central hub vertex) using deletion-contraction "
        "induction. Evaluate P(W_6, k) explicitly for k = 3, 4, 5 and verify the k = 3 parity "
        "behavior for odd versus even cycles."
    ),
    (
        "Solve the simultaneous congruence system x == 7 (mod 11), x == 3 (mod 13), x == 9 (mod 17) "
        "using the Chinese Remainder Theorem with explicit modular inverses. Then compute the "
        "last three decimal digits of 7^(7^7) (i.e., mod 1000) using Euler's totient theorem and "
        "CRT over mod 8 and mod 125. Verify every step."
    ),
    (
        "Analyze the impartial subtraction game where players remove 1, 3, or 4 stones from a "
        "single heap, and the last player to move wins. Compute the Sprague-Grundy nim-values "
        "g(n) for n = 0..16, prove the exact periodicity of g(n) for all n >= 0, and find all "
        "winning opening moves from a three-heap position (19, 25, 34)."
    ),
    (
        "Prove that the two-color Ramsey number R(3, 4) equals 9. Structure the proof in two "
        "parts: (1) prove R(3, 4) <= 9 by analyzing vertex degrees in any red/blue coloring of "
        "K_9 (including the parity handshake constraint eliminating 3-regular 9-vertex subgraphs), "
        "and (2) construct an explicit red/blue coloring of K_8 with no red K_3 and no blue K_4, "
        "verifying both triangle-free and independent-set bounds."
    ),
]


# ---------------------------------------------------------------------------
# Long-Context Doc_QA Builder (~3,200 - 3,800 tokens per distinct prompt)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _DocSpec:
    doc_id: str
    title: str
    codename: str
    subsystem: str
    owner_team: str
    version: str
    effective_date: str
    latency_p50_us: float
    latency_p99_us: float
    throughput_label: str
    memory_budget_mb: int
    ring_depth: int
    quorum_size: int
    retry_cap: int
    primary_err_code: str
    secondary_err_code: str
    checksum_algo: str
    compression_codec: str
    wire_port: int
    canary_region: str
    components: tuple[tuple[str, str, str, str], ...]
    incidents: tuple[tuple[str, str, str, str], ...]
    question: str


_DOC_SPECS: list[_DocSpec] = [
    _DocSpec(
        doc_id="RFC-4102",
        title="Deterministic Distributed Write-Ahead Log & Epoch Fence Engine",
        codename="HELIOS-LOG",
        subsystem="replicated-journal",
        owner_team="Core Storage Infrastructure",
        version="4.3.2",
        effective_date="2026-08-14",
        latency_p50_us=142.5,
        latency_p99_us=618.0,
        throughput_label="1.48M append ops/sec per 5-node shard",
        memory_budget_mb=18432,
        ring_depth=4096,
        quorum_size=3,
        retry_cap=7,
        primary_err_code="E_EPOCH_STALE_4109",
        secondary_err_code="E_SEAL_CRC_MISMATCH_4127",
        checksum_algo="CRC32C-Castagnoli + XXH3-128 block digest",
        compression_codec="Zstd-level-2 dictionary framed",
        wire_port=19420,
        canary_region="ap-southeast-2a",
        components=(
            ("IngressBatcher", "Coalesces client append frames into 64 KiB aligned io_uring segments", "32 us budget", "Lock-free MPSC queue"),
            ("EpochArbiter", "Maintains monotonic 64-bit fencing tokens across Raft metadata lease renewals", "18 us budget", "Strict serializable quorum"),
            ("NvmeSegmentWriter", "Executes O_DIRECT FUA writes across striped ZNS namespaces with wear leveling", "74 us budget", "Zero-copy DMA scatter-gather"),
            ("TailReplicator", "Streams sealed blocks to follower journals over RDMA RC queue pairs", "52 us budget", "Credit-based flow control"),
            ("ScrubVerifier", "Runs background CRC32C and Merkle-root validation on cold segments every 4 hours", "Off-critical-path", "Rate-limited 250 MB/s"),
            ("SnapshotCompactor", "Merges committed log prefixes into immutable SST checkpoints", "Off-critical-path", "Double-buffered staging"),
        ),
        incidents=(
            ("INC-2026-041", "Asymmetric NIC pause frames on rack-17 delayed follower ACK by 11.4 ms", "E_EPOCH_STALE_4109", "Enabled ECN marking and lowered RDMA RNR timer to 0.64 ms"),
            ("INC-2026-058", "Firmware power-loss capacitor test triggered false media write-protect on 2 ZNS zones", "E_SEAL_CRC_MISMATCH_4127", "Added dual-zone failover and pre-seal readback verification"),
            ("INC-2026-073", "Clock skew of 48 ms on witness node caused premature lease expiry during GC pause", "E_EPOCH_STALE_4109", "Migrated lease heartbeats to monotonic PTP hardware clocks"),
        ),
        question=(
            "Based strictly on RFC-4102 (HELIOS-LOG): (1) Report the exact P50 and P99 append latency "
            "targets, quorum size, wire port, and memory budget; (2) Explain how IngressBatcher, "
            "EpochArbiter, and NvmeSegmentWriter split the critical-path latency budget; and (3) "
            "Summarize all three recorded incidents (INC-2026-041, INC-2026-058, INC-2026-073) with "
            "their error codes and permanent mitigations."
        ),
    ),
    _DocSpec(
        doc_id="SPEC-5280",
        title="Zero-Copy RoCEv2 Collective Transport & Adaptive Congestion Control",
        codename="ZEPHYR-RDMA",
        subsystem="fabric-transport",
        owner_team="High-Speed Interconnect Engineering",
        version="2.9.0",
        effective_date="2026-09-02",
        latency_p50_us=6.8,
        latency_p99_us=29.4,
        throughput_label="384 Gbps effective goodput per 400GbE port (96.0% wire efficiency)",
        memory_budget_mb=6144,
        ring_depth=8192,
        quorum_size=4,
        retry_cap=5,
        primary_err_code="E_QP_RNR_EXHAUSTED_5204",
        secondary_err_code="E_MR_LKEY_REVOKED_5231",
        checksum_algo="ICRC hardware 32-bit + optional AES-GCM-256 tag",
        compression_codec="Uncompressed FP8/BF16 aligned payload",
        wire_port=4791,
        canary_region="us-west-3b",
        components=(
            ("MrSlabPool", "Pre-registers 2 MiB hugepage memory regions with NIC IOMMU page tables", "0.4 us lookup", "Per-NUMA pinned arenas"),
            ("QpScheduler", "Sprays large AllReduce chunks across 8 parallel RC queue pairs per peer", "0.9 us dispatch", "Deficit round-robin"),
            ("SwiftTelemetry", "Measures hardware NIC RTT timestamps to modulate pacing rate per microflow", "1.2 us control loop", "Additive increase / multiplicative decrease"),
            ("RingTreeHybrid", "Switches dynamically between double-binary tree (< 256 KiB) and ring (>= 256 KiB)", "0.6 us decision", "Topology-aware cost model"),
            ("DoorbellBatcher", "Coalesces up to 16 WQE descriptors per PCIe MMIO write-combining burst", "0.3 us amortize", "BlueFlame inline <= 256 B"),
            ("FaultRerouter", "Drains degraded rail traffic onto healthy ECMP paths within 180 microseconds", "Failover path", "Hardware link-flap trigger"),
        ),
        incidents=(
            ("INC-2026-102", "PFC deadlock on leaf switch B4 stalled collective step 19,400 across 64 accelerators", "E_QP_RNR_EXHAUSTED_5204", "Enforced DCQCN ECN Kmin=150 KB, Kmax=1200 KB and PFC watchdog 200 ms"),
            ("INC-2026-119", "NUMA cross-socket DMA bounce doubled PCIe Gen5 latency during checkpoint save", "E_MR_LKEY_REVOKED_5231", "Pinned MrSlabPool arenas strictly to local PCIe root complex"),
            ("INC-2026-134", "Optical transceiver lane-3 FEC uncorrectable bursts dropped rail-2 goodput by 38%", "E_QP_RNR_EXHAUSTED_5204", "Automated FaultRerouter drain when pre-FEC BER exceeds 1e-6"),
        ),
        question=(
            "Based strictly on SPEC-5280 (ZEPHYR-RDMA): (1) List the exact P50/P99 latency, wire port, "
            "effective goodput, and threshold separating RingTreeHybrid's double-binary tree vs ring mode; "
            "(2) Detail the roles of MrSlabPool, DoorbellBatcher, and SwiftTelemetry; and (3) Compare the "
            "root causes and fixes of INC-2026-102, INC-2026-119, and INC-2026-134."
        ),
    ),
    _DocSpec(
        doc_id="ARCH-6314",
        title="Heterogeneous Matrix-Vector Accelerator Graph Compiler & Micro-Scheduler",
        codename="KRONOS-SCHED",
        subsystem="runtime-planner",
        owner_team="Accelerator Systems Group",
        version="6.1.4",
        effective_date="2026-09-19",
        latency_p50_us=22.4,
        latency_p99_us=84.7,
        throughput_label="42,500 hardware command-buffer submissions/sec with < 1.1% host jitter",
        memory_budget_mb=12288,
        ring_depth=2048,
        quorum_size=2,
        retry_cap=4,
        primary_err_code="E_SYNC_OBJ_OVERFLOW_6308",
        secondary_err_code="E_SRAM_TILE_CONFLICT_6342",
        checksum_algo="FNV1a-64 plan hash + ELF .tpc_metadata signature",
        compression_codec="Delta-encoded QMAN packet stream",
        wire_port=21600,
        canary_region="eu-central-1c",
        components=(
            ("StaticPlanCache", "Caches pre-built hardware QMAN command lists keyed by (batch_size, bucket_id)", "1.8 us hit", "Zero-allocation slab"),
            ("SyncBarrierAlloc", "Allocates hardware SOB/monitor pairs with deterministic wrap-around recycling", "0.7 us alloc", "Cyclic pool of 1024 SOBs"),
            ("SramPingPongMgr", "Partitions 48 MiB on-chip SRAM into persistent hot tensors and dual ping-pong tiles", "Compile-time", "Interval-graph coloring"),
            ("LptChunkPlanner", "Sorts sparse expert buckets descending by multiplicity (3, 2, 1) across 24 cores", "2.1 us device", "Zero-host-roundtrip kernel"),
            ("DualQueueOverlap", "Schedules MME matrix engines concurrently with TPC vector post-processing", "Hardware overlap", "Fine-grained monitor triggers"),
            ("WatchdogAuditor", "Verifies kernel completion timestamps and detects stalled SOB waits within 50 ms", "Background", "Non-intrusive MMIO poll"),
        ),
        incidents=(
            ("INC-2026-205", "Unrecycled monitor slot in speculative verify branch caused SOB wrap hang after 65,536 steps", "E_SYNC_OBJ_OVERFLOW_6308", "Added strict begin/end SOB balance assertion in StaticPlanCache validator"),
            ("INC-2026-218", "32 KiB L1I overflow on fused attention kernel triggered 14% instruction cache stall", "E_SRAM_TILE_CONFLICT_6342", "Enforced 32 KiB ELF .text build gate and split direct/split/merge kernels"),
            ("INC-2026-229", "Uncached scalar global stores during chunk emission added 6.4 us per MoE layer", "E_SRAM_TILE_CONFLICT_6342", "Replaced scalar stores with 64-lane vector burst st_tnsr writes"),
        ),
        question=(
            "Based strictly on ARCH-6314 (KRONOS-SCHED): (1) Give the exact P50/P99 latency, submission "
            "throughput, memory budget, and SRAM partitioning managed by SramPingPongMgr; (2) Explain how "
            "LptChunkPlanner and DualQueueOverlap eliminate host roundtrips and engine idle bubbles; and "
            "(3) Summarize INC-2026-205, INC-2026-218, and INC-2026-229 including error codes and fixes."
        ),
    ),
    _DocSpec(
        doc_id="DESIGN-7408",
        title="NVMe-oF Computational Storage Array & Inline Erasure Coding Pipeline",
        codename="BASALT-STORE",
        subsystem="block-fabric",
        owner_team="Flash & Disaggregated Storage",
        version="3.7.1",
        effective_date="2026-07-28",
        latency_p50_us=89.0,
        latency_p99_us=340.5,
        throughput_label="92.4 GB/s sustained 128 KiB random read across 24 Gen5 NVMe bays",
        memory_budget_mb=32768,
        ring_depth=16384,
        quorum_size=6,
        retry_cap=6,
        primary_err_code="E_STRIPE_DEGRADED_7411",
        secondary_err_code="E_NVME_CMD_TIMEOUT_7449",
        checksum_algo="T10-DIF 16-bit guard tag + Blake3-256 stripe manifest",
        compression_codec="LZ4-HC 64 KiB independent blocks",
        wire_port=4420,
        canary_region="us-east-1d",
        components=(
            ("StripeCodecEngine", "Computes Reed-Solomon RS(10,4) parity shards using AVX-512 Galois field tables", "14 us/stripe", "SIMD GF(2^8) kernel"),
            ("SpdkPollerMesh", "Pins 16 lockless SPDK reactor threads 1-to-1 with NVMe submission queues", "Zero syscalls", "Poll-mode driver"),
            ("PlacementRing", "Maps 4 MiB extents onto failure-domain-disjoint chassis via consistent hashing", "0.5 us hash", "CRUSH-inspired weights"),
            ("GcTrimCoordinator", "Schedules background garbage collection and deallocate trims during < 40% IOPS", "Adaptive throttle", "Token-bucket I/O budget"),
            ("RebuildStreamer", "Reconstructs missing shards at 18 GB/s capped to protect foreground P99 SLA", "QoS isolated", "Priority-tagged queues"),
            ("SmartHealthOracle", "Predicts NAND flash retirement using media wear, uncorrectable ECC, and temp trends", "1-minute poll", "Gradient-boosted risk score"),
        ),
        incidents=(
            ("INC-2026-309", "Concurrent rebuild of two drives in chassis-04 saturated PCIe switch uplink", "E_STRIPE_DEGRADED_7411", "Capped per-chassis rebuild bandwidth to 9 GB/s and staggered shard priority"),
            ("INC-2026-322", "Unaligned 512 B metadata writes triggered read-modify-write amplification on 4K drives", "E_NVME_CMD_TIMEOUT_7449", "Enforced 4 KiB minimum allocation granularity in PlacementRing"),
            ("INC-2026-340", "Thermal throttling at 78 C on bay-19 raised tail read latency to 4.2 ms", "E_NVME_CMD_TIMEOUT_7449", "Upgraded SmartHealthOracle to shed reads at 72 C warning threshold"),
        ),
        question=(
            "Based strictly on DESIGN-7408 (BASALT-STORE): (1) State the Reed-Solomon code parameters, "
            "sustained random read bandwidth, P50/P99 latencies, and wire port; (2) Explain how "
            "SpdkPollerMesh, GcTrimCoordinator, and RebuildStreamer preserve tail latency SLAs; and "
            "(3) Detail all three incidents (INC-2026-309, INC-2026-322, INC-2026-340) and their fixes."
        ),
    ),
    _DocSpec(
        doc_id="DOC-8519",
        title="MVCC Hybrid Row-Columnar Analytical Engine & Vectorized Predicate Pushdown",
        codename="PRISM-DB",
        subsystem="query-execution",
        owner_team="Database Kernel Team",
        version="5.2.0",
        effective_date="2026-10-05",
        latency_p50_us=310.0,
        latency_p99_us=1480.0,
        throughput_label="2.85B rows/sec vectorized scan with dictionary late materialization",
        memory_budget_mb=65536,
        ring_depth=1024,
        quorum_size=3,
        retry_cap=3,
        primary_err_code="E_MVCC_SERIAL_CONFLICT_8502",
        secondary_err_code="E_SPILL_QUOTA_EXCEEDED_8560",
        checksum_algo="CRC64-NVMe per 1 MiB row-group footer",
        compression_codec="Bit-packed RLE + Frame-of-Reference + Zstd-3",
        wire_port=5438,
        canary_region="ap-northeast-1a",
        components=(
            ("DeltaRowStore", "Accepts OLTP point inserts/updates in a lock-free Bw-Tree with timestamp chains", "85 us commit", "Optimistic SSI validation"),
            ("ColumnarFreezer", "Converts aged 100K-row delta slices into immutable Parquet-like column stripes", "Async worker", "Min/max zonemap builder"),
            ("VectorScanOp", "Evaluates SIMD predicates on 2048-row selection vectors without branching", "3.4 cycles/row", "Late materialization"),
            ("AdaptiveHashJoin", "Switches between broadcast small-table probe and radix-partitioned grace join", "Runtime feedback", "Cardinality sketch"),
            ("SpillManager", "Encrypts and spills overflow hash partitions to local NVMe scratch when > 80% budget", "AES-256-CTR", "Async io_uring flush"),
            ("VersionVacuum", "Reclaims obsolete MVCC tuples older than oldest active snapshot horizon", "500 ms sweep", "Epoch-based reclamation"),
        ),
        incidents=(
            ("INC-2026-411", "Long-running BI reporting query pinned snapshot horizon for 6 hours, bloating delta chains", "E_MVCC_SERIAL_CONFLICT_8502", "Introduced read-only columnar replica routing for queries > 120 seconds"),
            ("INC-2026-428", "Skewed join key (NULL sentinel) overflowed single radix partition past 80% spill quota", "E_SPILL_QUOTA_EXCEEDED_8560", "Added heavy-hitter skew splitting in AdaptiveHashJoin"),
            ("INC-2026-445", "Stale zonemap statistics disabled predicate pushdown on newly ingested partition", "E_SPILL_QUOTA_EXCEEDED_8560", "Triggered synchronous zonemap refresh on ColumnarFreezer seal"),
        ),
        question=(
            "Based strictly on DOC-8519 (PRISM-DB): (1) Report the vectorized scan rate, memory budget, "
            "compression codecs, wire port, and P50/P99 latency targets; (2) Explain how DeltaRowStore, "
            "ColumnarFreezer, and VectorScanOp bridge OLTP and OLAP workloads; and (3) Summarize "
            "INC-2026-411, INC-2026-428, and INC-2026-445 with their error codes and resolutions."
        ),
    ),
    _DocSpec(
        doc_id="TECH-9104",
        title="eBPF XDP Line-Rate Packet Telemetry, Flow Hashing & DDoS Mitigation Pipeline",
        codename="AEGIS-XDP",
        subsystem="edge-dataplane",
        owner_team="Network Security & Edge Systems",
        version="7.0.3",
        effective_date="2026-08-29",
        latency_p50_us=4.2,
        latency_p99_us=19.8,
        throughput_label="118 Mpps line-rate filtering per dual-100GbE edge PoP server",
        memory_budget_mb=4096,
        ring_depth=32768,
        quorum_size=5,
        retry_cap=2,
        primary_err_code="E_BPF_MAP_FULL_9107",
        secondary_err_code="E_SYN_COOKIE_INVALID_9133",
        checksum_algo="SipHash-2-4 per-flow 5-tuple + hardware RSS Toeplitz",
        compression_codec="Protobuf-packed ring-buffer telemetry events",
        wire_port=8443,
        canary_region="eu-west-1a",
        components=(
            ("XdpIngressHook", "Runs native-mode eBPF verifier-proven program directly on NIC RX ring descriptors", "82 ns/pkt", "Zero sk_buff allocation"),
            ("SynShield", "Generates stateless SipHash SYN cookies when half-open rate exceeds 450K/sec", "110 ns/pkt", "Per-CPU counter array"),
            ("LpmAclTable", "Matches IPv4/IPv6 CIDR deny/allow prefixes in O(log W) BPF LPM trie maps", "64 ns lookup", "RCU atomic map swap"),
            ("FlowSketch", "Maintains Count-Min Sketch heavy-hitter estimators per RX queue without locks", "48 ns update", "4-row x 65536-col table"),
            ("TelemetryExporter", "Streams 1:1024 sampled flow summaries to user-space collector via BPF ringbuf", "Zero-drop batch", "Wakeup every 256 events"),
            ("BgpController", "Publishes FlowSpec withdrawal/blackhole routes to upstream peers within 1.5 s", "Control plane", "BGP-4 + RPKI validation"),
        ),
        incidents=(
            ("INC-2026-507", "UDP amplification flood exhausted 1M-entry conntrack LRU map in 9 seconds", "E_BPF_MAP_FULL_9107", "Shifted stateless UDP floods ahead of conntrack using FlowSketch auto-rules"),
            ("INC-2026-519", "Key rotation skew across PoP nodes rejected valid returning SYN-ACK cookies for 4 seconds", "E_SYN_COOKIE_INVALID_9133", "Added dual-epoch (current + previous) SipHash key acceptance window"),
            ("INC-2026-532", "BPF verifier rejected loop unroll regression after kernel 6.12 upgrade", "E_BPF_MAP_FULL_9107", "Replaced manual unroll with bpf_loop helper and CI verifier matrix"),
        ),
        question=(
            "Based strictly on TECH-9104 (AEGIS-XDP): (1) Report the exact packet throughput, P50/P99 "
            "latency, memory budget, and SYN-cookie trigger rate; (2) Describe how XdpIngressHook, "
            "LpmAclTable, and FlowSketch achieve zero-lock line-rate inspection; and (3) Detail "
            "INC-2026-507, INC-2026-519, and INC-2026-532 with error codes and mitigations."
        ),
    ),
    _DocSpec(
        doc_id="COMP-2745",
        title="Polyhedral SSA Vectorizing Compiler & Explicit Register-Budget Scheduler",
        codename="PRAGMA-VLIW",
        subsystem="codegen-backend",
        owner_team="Compilers & Code Generation",
        version="11.4.0",
        effective_date="2026-10-12",
        latency_p50_us=480.0,
        latency_p99_us=2150.0,
        throughput_label="18.6x median inner-loop VLIW issue utilization (3.72 / 4.00 slots/cycle)",
        memory_budget_mb=8192,
        ring_depth=512,
        quorum_size=1,
        retry_cap=3,
        primary_err_code="E_VRF_SPILL_EXCEEDED_2712",
        secondary_err_code="E_L1I_BUDGET_OVERFLOW_2788",
        checksum_algo="SHA-256 deterministic bitcode & ELF reproducibility hash",
        compression_codec="Compact bitcode IR stream",
        wire_port=0,
        canary_region="build-farm-west",
        components=(
            ("PolyhedralTiler", "Applies affine loop tiling, skewing, and interchange to fit 40-register VRF", "IR pass 14", "ISL integer-set solver"),
            ("DualPipeBundler", "Packs Load, VPU, SPU, and Store instructions into 256-bit VLIW bundles", "MIR pass 31", "Modulo software pipelining"),
            ("RegPressureGuard", "Tracks live vector ranges and throttles unroll factors before spill threshold", "Strict <= 36 VRF", "Lookahead interference graph"),
            ("LutFreeLowering", "Lowers exp/sigmoid/SiLU/rsqrt to pure-FMA Chebyshev polynomial sequences", "ULP <= 1.5", "Zero HW lookup table stalls"),
            ("ElfGateAuditor", "Verifies .text < 32 KiB, main@0x0, UND=0, march=4, and uses_hw_lut=0", "Post-link gate", "CI hard failure on warn"),
            ("ReproCache", "Deduplicates kernel builds across CI runners via content-addressed IR hashes", "94% hit rate", "CAS artifact store"),
        ),
        incidents=(
            ("INC-2026-604", "Aggressive 8x unroll on 3-token pair-mode GEMV spilled 4 vector registers into VLM", "E_VRF_SPILL_EXCEEDED_2712", "Capped unroll factor to 2x and hoisted raw activation vectors to VLM staging"),
            ("INC-2026-617", "Inlining 4 copies of 64-lane bitonic sort bloated .text to 39.4 KiB (> 32 KiB L1I)", "E_L1I_BUDGET_OVERFLOW_2788", "Refactored into single non-unrolled 4-pass state machine (< 12 KiB)"),
            ("INC-2026-629", "FMA contraction reordered K-reduction across batch sizes, breaking T=1 vs T=8 bit-exactness", "E_VRF_SPILL_EXCEEDED_2712", "Enforced #pragma clang fp contract(off) globally across all direct kernels"),
        ),
        question=(
            "Based strictly on COMP-2745 (PRAGMA-VLIW): (1) State the VLIW slot utilization, VRF "
            "pressure cap, L1I ELF gate constraints, and LUT-free ULP target; (2) Explain the roles "
            "of PolyhedralTiler, DualPipeBundler, and LutFreeLowering; and (3) Summarize INC-2026-604, "
            "INC-2026-617, and INC-2026-629 including error codes and concrete fixes."
        ),
    ),
    _DocSpec(
        doc_id="DIST-3921",
        title="Multi-Region Active-Active Conflict-Free Key-Value Replication & Read Leases",
        codename="ATLAS-KV",
        subsystem="global-state",
        owner_team="Distributed Data Systems",
        version="3.4.8",
        effective_date="2026-09-25",
        latency_p50_us=760.0,
        latency_p99_us=3820.0,
        throughput_label="4.1M local follower reads/sec + 420K global linearizable writes/sec",
        memory_budget_mb=24576,
        ring_depth=4096,
        quorum_size=5,
        retry_cap=8,
        primary_err_code="E_HLC_DRIFT_REJECT_3905",
        secondary_err_code="E_LEASE_SPLIT_BRAIN_3944",
        checksum_algo="CRC32C per key-value mutation + HMAC-SHA256 inter-region envelope",
        compression_codec="Snappy streaming replication frames",
        wire_port=17230,
        canary_region="us-central-1a",
        components=(
            ("HlcClockDaemon", "Combines NTP/PTP physical clock with 16-bit logical counter capped at 25 ms skew", "0.2 us stamp", "Monotonic causal order"),
            ("GeoLeaseBroker", "Grants regional read leases valid for 400 ms to serve linearizable reads locally", "Local 0.76 ms", "Quorum-backed witness"),
            ("CrdtMergeUnit", "Resolves concurrent async region updates via LWW-Element-Set and PN-Counters", "Deterministic", "Commutative/associative"),
            ("AntiEntropySync", "Reconciles diverging shard ranges across oceans using 4-ary Merkle trees", "Every 90 sec", "Bandwidth-capped 400 Mbps"),
            ("WriteCoalescer", "Pipelining multi-key batches into cross-region Paxos consensus rounds", "18 ms WAN RTT", "Dynamic batching <= 2 ms"),
            ("ChaosInjector", "Continuously injects 2% packet loss and region partition drills in staging", "Weekly game day", "Automated invariant checker"),
        ),
        incidents=(
            ("INC-2026-708", "Subsea fiber cut between Frankfurt and Virginia elevated WAN RTT from 88 ms to 195 ms", "E_LEASE_SPLIT_BRAIN_3944", "Tuned GeoLeaseBroker renewal margin to 3x measured P99 WAN RTT"),
            ("INC-2026-721", "Misconfigured chrony peer injected +41 ms step jump on ap-south-1 node-09", "E_HLC_DRIFT_REJECT_3905", "Enabled HlcClockDaemon hard fencing at > 25 ms drift and slewing-only mode"),
            ("INC-2026-739", "AntiEntropySync full-shard Merkle scan overlapped peak traffic, adding 1.9 ms tail read latency", "E_LEASE_SPLIT_BRAIN_3944", "Added adaptive token-bucket pacing tied to foreground P95 latency"),
        ),
        question=(
            "Based strictly on DIST-3921 (ATLAS-KV): (1) Provide the exact local read/global write "
            "throughput, P50/P99 latency, wire port, HLC skew cap, and lease duration; (2) Explain "
            "how HlcClockDaemon, GeoLeaseBroker, and AntiEntropySync maintain consistency across "
            "regions; and (3) Summarize INC-2026-708, INC-2026-721, and INC-2026-739 with error codes."
        ),
    ),
]


def _build_doc_qa_prompt(spec: _DocSpec) -> str:
    """Assemble a realistic ~3,200-3,800 token technical architecture specification + retrieval QA."""
    sections: list[str] = []

    sections.append(
        f"=== ENGINEERING ARCHITECTURE SPECIFICATION: {spec.doc_id} ===\n"
        f"Title: {spec.title}\n"
        f"System Codename: {spec.codename} | Subsystem: {spec.subsystem} | Version: {spec.version}\n"
        f"Owning Team: {spec.owner_team} | Effective Date: {spec.effective_date} | Canary Region: {spec.canary_region}\n"
        f"Service Wire Port: {spec.wire_port} | Quorum Size: {spec.quorum_size} | Max Retry Cap: {spec.retry_cap}\n"
        f"Target Latency: P50 = {spec.latency_p50_us:.1f} us, P99 = {spec.latency_p99_us:.1f} us\n"
        f"Sustained Throughput Target: {spec.throughput_label}\n"
        f"Memory Budget: {spec.memory_budget_mb} MiB | Submission Ring Depth: {spec.ring_depth}\n"
        f"Integrity Checksum: {spec.checksum_algo} | Compression: {spec.compression_codec}\n"
        f"Canonical Error Codes: primary={spec.primary_err_code}, secondary={spec.secondary_err_code}\n"
    )

    sections.append(
        f"## 1. Executive Context and Architectural Motivation ({spec.codename})\n"
        f"The {spec.codename} platform ({spec.doc_id}, v{spec.version}) replaces legacy single-threaded "
        f"coordination pipelines inside the {spec.subsystem} tier managed by {spec.owner_team}. Earlier "
        f"deployments suffered unpredictable tail latency whenever background maintenance, bursty fan-in, "
        f"or link degradation coincided with peak traffic. By enforcing bounded submission rings of depth "
        f"{spec.ring_depth}, NUMA-local memory arenas capped at {spec.memory_budget_mb} MiB, zero dynamic "
        f"hot-path heap allocation, and end-to-end integrity verification ({spec.checksum_algo}), "
        f"{spec.codename} sustains {spec.throughput_label} while holding P50 to {spec.latency_p50_us:.1f} us "
        f"and P99 below {spec.latency_p99_us:.1f} us starting in {spec.canary_region}."
    )

    comp_lines = [f"## 2. Core Subsystem Decomposition and Latency Budgets ({spec.codename})"]
    for idx, (cname, desc, budget, mech) in enumerate(spec.components, start=1):
        comp_lines.append(
            f"### 2.{idx} Component: {cname}\n"
            f"- Responsibility: {desc}.\n"
            f"- Budget / Mechanism: {budget} via {mech}.\n"
            f"- Invariants: Operates strictly inside the {spec.memory_budget_mb} MiB arena with "
            f"ring depth {spec.ring_depth}. Crossing 75% queue occupancy triggers admission shedding "
            f"before P99 reaches {spec.latency_p99_us:.1f} us; integrity faults raise "
            f"{spec.primary_err_code} or {spec.secondary_err_code} and quarantine the affected lane."
        )
    sections.append("\n\n".join(comp_lines))

    sections.append(
        f"## 3. Data Path, Framing, and Memory Layout ({spec.codename})\n"
        f"Every protocol unit traversing {spec.codename} over port {spec.wire_port} begins with a fixed "
        f"64-byte cache-line-aligned header containing a 4-byte magic identifier, 2-byte schema version "
        f"({spec.version}), 2-byte flags bitmask, 8-byte monotonic sequence epoch, 8-byte logical "
        f"correlation token, 4-byte uncompressed payload length, 4-byte wire payload length after "
        f"{spec.compression_codec}, 16-byte routing descriptor, and a 16-byte integrity trailer computed "
        f"via {spec.checksum_algo}. Aligning every frame header and scatter-gather payload segment to "
        f"64-byte boundaries eliminates split cache-line loads on x86-64/ARM64 hosts and ensures direct "
        f"DMA engines never issue unaligned PCIe transactions.\n\n"
        f"Memory pools inside {spec.codename} are partitioned at startup from the {spec.memory_budget_mb} MiB "
        f"total budget into four non-overlapping regions: (a) 45% hot working-set data buffers pinned "
        f"in 2 MiB hugepages to eliminate TLB misses; (b) 25% staging rings and scatter-gather descriptor "
        f"arrays sized for {spec.ring_depth} concurrent in-flight operations; (c) 20% metadata indices, "
        f"filter tables, and epoch logs; and (d) 10% emergency headroom reserved exclusively for failover "
        f"drains, recovery snapshots, and diagnostic flight-recorder dumps. Allocations are never served "
        f"from the system libc allocator once steady-state serving begins; attempting a dynamic malloc on "
        f"a reactor thread triggers an immediate debug assertion and increments the runtime violation metric."
    )

    sections.append(
        f"## 4. Concurrency Model, Quorum Coordination, and Backpressure\n"
        f"{spec.codename} adopts a shared-nothing thread-per-core execution architecture. Each reactor "
        f"thread owns a dedicated shard of state, private ring buffers, and pinned hardware queues, "
        f"communicating with peer reactors exclusively through cache-line-padded SPSC message queues. "
        f"Cross-node durability and state transitions require agreement across a quorum of "
        f"{spec.quorum_size} replicas (or coordinator witnesses) using monotonically increasing epoch "
        f"numbers. Stale leaders attempting to append or commit with a superseded epoch receive "
        f"{spec.primary_err_code} and immediately transition to follower state without mutating durable "
        f"records.\n\n"
        f"Retry handling enforces strict bounded exponential backoff with full jitter, capped at "
        f"{spec.retry_cap} attempts per logical operation. Each retry carries the original idempotency "
        f"key so duplicate deliveries resulting from transient packet loss or timeout races are "
        f"deduplicated in O(1) time against a sliding completion cache. When downstream queues saturate "
        f"beyond 85% of ring depth {spec.ring_depth}, {spec.codename} activates two-tier admission "
        f"control: Tier-1 throttles background compaction, scrubbing, and anti-entropy streams to 10% of "
        f"their nominal I/O quota; Tier-2 returns explicit retryable overload hints to callers while "
        f"preserving full throughput for already-admitted in-flight transactions so the cluster never "
        f"enters livelock or retry-storm collapse."
    )

    # Detailed telemetry & benchmark table across load levels
    table_rows = [
        f"## 5. Production Qualification Benchmarks and Telemetry Matrix ({spec.canary_region})",
        "Load Profile | Concurrency | Offered Rate | P50 (us) | P95 (us) | P99 (us) | CPU Util | Error Rate | Notes",
        "-------------|-------------|--------------|----------|----------|----------|----------|------------|------",
    ]
    profiles = [
        ("Idle Baseline", 1, "5% cap", 0.72, 0.88, 0.94, "6.2%", "0.000%", "Cold-cache warmup verified"),
        ("Light Prod", 8, "25% cap", 0.84, 0.96, 1.02, "21.4%", "0.000%", "Zero queue buildup"),
        ("Nominal Peak", 32, "60% cap", 0.95, 1.04, 1.00, "49.8%", "0.000%", "Nominal SLA envelope"),
        ("Target SLA", 64, "85% cap", 1.00, 1.00, 1.00, "71.5%", "0.000%", f"Matches {spec.doc_id} SLA"),
        ("Burst Surge", 128, "105% cap", 1.18, 1.32, 1.44, "86.1%", "0.002%", "Tier-1 background throttle active"),
        ("Degraded Quorum", 64, "80% cap", 1.24, 1.41, 1.62, "74.0%", "0.004%", "1 peer offline; automatic reroute"),
        ("Recovery Drain", 64, "75% cap", 1.11, 1.25, 1.37, "78.3%", "0.001%", "Catch-up sync rate-limited"),
        ("Chaos Fault", 48, "65% cap", 1.29, 1.48, 1.71, "69.2%", "0.009%", f"Injected {spec.primary_err_code} recovery"),
    ]
    for name, conc, rate, m50, m95, m99, cpu, err, note in profiles:
        p50 = spec.latency_p50_us * m50
        p95 = (spec.latency_p50_us * 0.4 + spec.latency_p99_us * 0.6) * m95
        p99 = spec.latency_p99_us * m99
        table_rows.append(
            f"{name:15s} | C={conc:<9d} | {rate:12s} | {p50:8.1f} | {p95:8.1f} | {p99:8.1f} | "
            f"{cpu:8s} | {err:10s} | {note}"
        )
    table_rows.append(
        f"\nAll qualification runs in {spec.canary_region} were executed for a minimum soak duration "
        f"of 72 continuous hours with hardware performance counters enabled (L1D/L1I miss ratios, "
        f"TLB walk cycles, PCIe replay counts, and NIC pause-frame durations). Sustained throughput "
        f"during Target SLA qualification reached {spec.throughput_label} with zero data-integrity "
        f"mismatches under continuous {spec.checksum_algo} verification."
    )
    sections.append("\n".join(table_rows))

    inc_lines = [f"## 6. Historical Production Incident Postmortems and Permanent Fixes ({spec.codename})"]
    for inc_id, symptom, err_code, fix in spec.incidents:
        inc_lines.append(
            f"### {inc_id} (Code: {err_code})\n"
            f"- Observed Impact: {symptom}, pushing tail latency past {spec.latency_p99_us:.1f} us under "
            f"retry_cap={spec.retry_cap} and emitting {err_code}.\n"
            f"- Permanent Remediation: {fix}. Verified in nightly {spec.canary_region} chaos suites for v{spec.version}."
        )
    sections.append("\n\n".join(inc_lines))

    sections.append(
        f"## 7. Security Boundaries, Operational Runbook, and Rollout Controls\n"
        f"All control-plane administrative endpoints and inter-node replication channels on port "
        f"{spec.wire_port} enforce mutual TLS 1.3 with short-lived SPIFFE X.509 certificates rotated "
        f"automatically every 12 hours. Cryptographic integrity checks ({spec.checksum_algo}) validate "
        f"every frame before payload decompression ({spec.compression_codec}) to prevent malformed-input "
        f"amplification attacks. Operators performing rolling upgrades follow a four-stage canary "
        f"progression: (Stage 0) shadow replay against synthetic traces; (Stage 1) single rack canary "
        f"in {spec.canary_region} for 24 hours; (Stage 2) 10% regional traffic slice verifying P50 <= "
        f"{spec.latency_p50_us:.1f} us and P99 <= {spec.latency_p99_us:.1f} us; and (Stage 3) automated "
        f"wave rollout across remaining availability zones with automatic rollback if either "
        f"{spec.primary_err_code} or {spec.secondary_err_code} exceeds 0.05% of total requests over "
        f"any 3-minute sliding window.\n\n"
        f"During an active on-call incident, responders follow a strict three-step triage checklist: "
        f"first, capture a non-blocking 5-second ring-buffer snapshot from affected nodes to preserve "
        f"lockless telemetry before any restart; second, verify hardware health counters (link pre-FEC "
        f"BER, thermal sensors, memory ECC pages, and clock-sync offset) against baseline thresholds; "
        f"third, if a degraded node impairs quorum ({spec.quorum_size} required), drain it gracefully "
        f"via the control-plane cordon API so in-flight requests complete cleanly within the "
        f"{spec.retry_cap}-attempt client retry window without dropping acknowledged state."
    )

    sections.append(
        f"## 8. Configuration Schema Reference & Tuning Parameters ({spec.doc_id})\n"
        f"The following canonical configuration block governs production deployments of {spec.codename} "
        f"v{spec.version} in {spec.canary_region}. Any deviation from these defaults requires a signed "
        f"capacity review from {spec.owner_team}:\n"
        f"  system.codename               = \"{spec.codename}\"\n"
        f"  system.spec_id                = \"{spec.doc_id}\"\n"
        f"  system.subsystem              = \"{spec.subsystem}\"\n"
        f"  network.wire_port             = {spec.wire_port}\n"
        f"  memory.arena_budget_mb        = {spec.memory_budget_mb}\n"
        f"  memory.hugepage_size_kb       = 2048\n"
        f"  queue.submission_ring_depth   = {spec.ring_depth}\n"
        f"  queue.tier1_throttle_pct      = 75\n"
        f"  queue.tier2_shed_pct          = 85\n"
        f"  consensus.quorum_size         = {spec.quorum_size}\n"
        f"  retry.max_attempts            = {spec.retry_cap}\n"
        f"  sla.target_p50_us             = {spec.latency_p50_us:.1f}\n"
        f"  sla.target_p99_us             = {spec.latency_p99_us:.1f}\n"
        f"  integrity.checksum            = \"{spec.checksum_algo}\"\n"
        f"  payload.compression           = \"{spec.compression_codec}\"\n"
        f"  errors.primary                = \"{spec.primary_err_code}\"\n"
        f"  errors.secondary              = \"{spec.secondary_err_code}\"\n"
        f"  canary.region                 = \"{spec.canary_region}\"\n\n"
        f"## 9. Release Revision History & Compliance Sign-Off\n"
        f"- v{spec.version} ({spec.effective_date}): Finalized postmortem remediations for all three "
        f"production incidents, locked {spec.memory_budget_mb} MiB hugepage arena quotas, and certified "
        f"{spec.throughput_label} across {spec.canary_region} qualification racks.\n"
        f"- Prior Minor Release: Introduced adaptive Tier-1/Tier-2 admission control, ring-depth "
        f"telemetry histograms (ring_depth={spec.ring_depth}), and zero-copy framing aligned to 64 B "
        f"cache lines with continuous {spec.checksum_algo} auditing.\n"
        f"- Architectural Baseline: Established shared-nothing reactor topology, deterministic "
        f"quorum={spec.quorum_size} epoch fencing, and bounded retry_cap={spec.retry_cap} idempotency "
        f"semantics for {spec.owner_team}.\n\n"
        f"--- END OF SPECIFICATION {spec.doc_id} ---\n\n"
        f"QUESTION:\n{spec.question}"
    )

    return "\n\n".join(sections)


DOC_QA_PROMPTS: list[str] = [_build_doc_qa_prompt(s) for s in _DOC_SPECS]

SCENARIOS: dict[str, list[str]] = {
    "General": GENERAL_PROMPTS,
    "Code": CODE_PROMPTS,
    "JSON": JSON_PROMPTS,
    "Prose_QA": PROSE_QA_PROMPTS,
    "Doc_QA": DOC_QA_PROMPTS,
    "Math_Logic": MATH_LOGIC_PROMPTS,
}

SCENARIO_ORDER: list[str] = [
    "General",
    "Code",
    "JSON",
    "Prose_QA",
    "Doc_QA",
    "Math_Logic",
]


# ---------------------------------------------------------------------------
# Metrics & Statistics Helpers
# ---------------------------------------------------------------------------

def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (0..100); returns 0.0 on empty input."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return xs[lo]
    frac = rank - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


@dataclass
class StreamTrace:
    stream_idx: int
    prompt_chars: int
    t_start: float = 0.0
    t_end: float = 0.0
    event_times: list[float] = field(default_factory=list)
    completion_tokens: int = 0
    prompt_tokens: int = 0
    finish_reason: str | None = None
    mean_al: float | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.completion_tokens > 0 and len(self.event_times) > 0

    @property
    def t_first_tok(self) -> float:
        return self.event_times[0] if self.event_times else self.t_end

    @property
    def t_last_tok(self) -> float:
        return self.event_times[-1] if self.event_times else self.t_end

    @property
    def ttft_ms(self) -> float:
        if not self.event_times:
            return (self.t_end - self.t_start) * 1000.0
        return (self.event_times[0] - self.t_start) * 1000.0

    @property
    def decode_s(self) -> float:
        if len(self.event_times) >= 2:
            return max(self.event_times[-1] - self.event_times[0], 1e-9)
        return max(self.t_end - self.t_first_tok, 1e-9)

    @property
    def single_decode_tps(self) -> float:
        if not self.ok:
            return 0.0
        if self.completion_tokens > 1 and len(self.event_times) >= 2:
            return (self.completion_tokens - 1) / self.decode_s
        return self.completion_tokens / max(self.t_end - self.t_start, 1e-9)

    def itls_ms(self) -> list[float]:
        ts = self.event_times
        if len(ts) < 2:
            return []
        return [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]

    def jitters_ms(self) -> list[float]:
        itls = self.itls_ms()
        if len(itls) < 2:
            return []
        return [abs(itls[i] - itls[i - 1]) for i in range(1, len(itls))]


@dataclass
class ScenarioMetrics:
    scenario: str
    concurrency: int
    succeeded: int
    errors: int
    total_tokens: int
    prompt_tokens: int
    wall_s: float
    steady_agg_decode_tps: float
    total_decode_tps: float
    e2e_total_tps: float
    mean_stream_decode_tps: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p50_itl_ms: float
    p50_jitter_ms: float
    eff_concurrency: float
    overlap_s: float
    overlap_peak_active: int
    mean_al: float | None = None
    error_samples: list[str] = field(default_factory=list)


def compute_steady_state_decode(
    traces: list[StreamTrace],
) -> tuple[float, float, float, float, int]:
    """Compute steady-state aggregate decode tok/s, total decode tok/s,
    effective concurrency, overlap window duration, and peak active count.

    Uses an exact sweep-line over per-stream decode intervals [t_first_tok, t_last_tok]:
      - When all succeeded streams overlap simultaneously (max(start) < min(end)),
        the peak-active set is identically [max(start), min(end)] with active == len(traces).
      - If a stream terminates early before another finishes prefill, the sweep-line
        automatically integrates over all intervals attaining the peak active count.
    """
    ok = [tr for tr in traces if tr.ok]
    if not ok:
        return 0.0, 0.0, 0.0, 0.0, 0

    intervals: list[tuple[float, float, StreamTrace]] = []
    for tr in ok:
        s = tr.t_first_tok
        e = tr.t_last_tok if len(tr.event_times) >= 2 else tr.t_end
        if e < s:
            e = s
        intervals.append((s, e, tr))

    min_s = min(s for s, _, _ in intervals)
    max_e = max(e for _, e, _ in intervals)
    decode_span_s = max(max_e - min_s, 1e-9)

    # Exact time-averaged simultaneous active decoding streams over [min_s, max_e]
    active_time_sum = sum(max(e - s, 0.0) for s, e, _ in intervals)
    eff_conc = active_time_sum / decode_span_s

    # Total decode tok/s over [min_s, max_e]
    total_post_ttft_toks = sum(max(tr.completion_tokens - 1, 0) for tr in ok)
    total_all_toks = sum(tr.completion_tokens for tr in ok)
    if total_post_ttft_toks > 0:
        total_decode_tps = total_post_ttft_toks / decode_span_s
    else:
        total_decode_tps = total_all_toks / decode_span_s

    # Build weighted post-TTFT token arrival events: (timestamp, token_weight)
    # If 1 SSE delta == 1 token, weight == 1.0; if speculative/batched chunks emit >1 token,
    # weight distributes (completion_tokens - 1) evenly across the post-TTFT deltas.
    tok_events: list[tuple[float, float]] = []
    for tr in ok:
        n_post_ev = len(tr.event_times) - 1
        n_post_tok = max(tr.completion_tokens - 1, 0)
        if n_post_ev > 0 and n_post_tok > 0:
            w = n_post_tok / float(n_post_ev)
            for ts in tr.event_times[1:]:
                tok_events.append((ts, w))

    # Sweep-line to identify peak-concurrency overlap intervals
    sweep: list[tuple[float, int]] = []
    for s, e, _ in intervals:
        if e > s:
            sweep.append((s, +1))
            sweep.append((e, -1))
    # Process -1 before +1 at identical timestamps so zero-length touches aren't inflated
    sweep.sort(key=lambda x: (x[0], x[1]))

    cur_active = 0
    peak_active = 0
    segments: list[tuple[float, float, int]] = []
    for idx in range(len(sweep)):
        t_cur, delta = sweep[idx]
        cur_active += delta
        if cur_active > peak_active:
            peak_active = cur_active
        if idx + 1 < len(sweep):
            t_nxt = sweep[idx + 1][0]
            if t_nxt > t_cur and cur_active > 0:
                segments.append((t_cur, t_nxt, cur_active))

    if peak_active == 0 or not segments:
        return total_decode_tps, total_decode_tps, eff_conc, 0.0, len(ok)

    peak_segs = [(a, b) for a, b, act in segments if act == peak_active]
    overlap_s = sum(b - a for a, b in peak_segs)
    if overlap_s <= 1e-9:
        return total_decode_tps, total_decode_tps, eff_conc, 0.0, peak_active

    toks_in_overlap = 0.0
    for ts, w in tok_events:
        for a, b in peak_segs:
            if a < ts <= b:
                toks_in_overlap += w
                break

    if toks_in_overlap > 0.0:
        steady_agg_tps = toks_in_overlap / overlap_s
    else:
        # Degenerate case (e.g. 1-token max_tokens): fall back to total_decode_tps
        steady_agg_tps = total_decode_tps

    return steady_agg_tps, total_decode_tps, eff_conc, overlap_s, peak_active


# ---------------------------------------------------------------------------
# Stdlib HTTP/SSE Client
# ---------------------------------------------------------------------------

def run_sse_stream(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    ignore_eos: bool,
    api_key: str,
    stream_idx: int,
    barrier: threading.Barrier | None,
) -> StreamTrace:
    """Execute one OpenAI /v1/chat/completions streaming SSE request via urllib.request."""
    trace = StreamTrace(stream_idx=stream_idx, prompt_chars=len(prompt))
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")

    if barrier is not None:
        try:
            barrier.wait(timeout=10.0)
        except threading.BrokenBarrierError:
            pass

    trace.t_start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                trace.error = f"HTTP {status}"
                trace.t_end = time.perf_counter()
                return trace

            usage_comp_tokens = 0
            usage_prompt_tokens = 0
            x_stats_comp_tokens = 0
            x_stats_prompt_tokens = 0

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                now = time.perf_counter()

                usage = obj.get("usage")
                if isinstance(usage, dict):
                    if usage.get("completion_tokens") is not None:
                        usage_comp_tokens = int(usage["completion_tokens"])
                    if usage.get("prompt_tokens") is not None:
                        usage_prompt_tokens = int(usage["prompt_tokens"])

                x_stats = obj.get("x_qwen4_stats")
                if isinstance(x_stats, dict):
                    if x_stats.get("completion_tokens") is not None:
                        x_stats_comp_tokens = int(x_stats["completion_tokens"])
                    if x_stats.get("prompt_tokens") is not None:
                        x_stats_prompt_tokens = int(x_stats["prompt_tokens"])
                    if x_stats.get("mean_al") is not None:
                        trace.mean_al = float(x_stats["mean_al"])

                choices = obj.get("choices")
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason") is not None:
                    trace.finish_reason = str(ch0["finish_reason"])

                delta = ch0.get("delta")
                if isinstance(delta, dict):
                    has_tok = bool(
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("tool_calls")
                    )
                    if has_tok:
                        trace.event_times.append(now)
                elif ch0.get("text"):
                    trace.event_times.append(now)

            trace.t_end = time.perf_counter()
            if usage_comp_tokens > 0:
                trace.completion_tokens = usage_comp_tokens
            elif x_stats_comp_tokens > 0:
                trace.completion_tokens = x_stats_comp_tokens
            else:
                trace.completion_tokens = len(trace.event_times)

            if usage_prompt_tokens > 0:
                trace.prompt_tokens = usage_prompt_tokens
            elif x_stats_prompt_tokens > 0:
                trace.prompt_tokens = x_stats_prompt_tokens

            if trace.completion_tokens <= 0:
                trace.error = "0 completion tokens received"
    except urllib.error.HTTPError as e:
        trace.t_end = time.perf_counter()
        try:
            detail = e.read().decode("utf-8", errors="replace")[:160]
        except Exception:
            detail = ""
        trace.error = f"HTTPError {e.code}: {detail or e.reason}"
    except Exception as e:
        trace.t_end = time.perf_counter()
        trace.error = f"{type(e).__name__}: {e}"

    return trace


# ---------------------------------------------------------------------------
# Scenario Runner & Table Formatter
# ---------------------------------------------------------------------------

def run_scenario(
    scenario_name: str,
    prompts: list[str],
    base_url: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    timeout: float,
    ignore_eos: bool,
    api_key: str,
) -> ScenarioMetrics:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"

    # Assign C distinct prompts (if C > len(prompts), cycle with unique prefix tag)
    selected_prompts: list[str] = []
    for i in range(concurrency):
        p = prompts[i % len(prompts)]
        if i >= len(prompts):
            p = f"[Batch-Item #{i + 1}]\n{p}"
        selected_prompts.append(p)

    barrier = threading.Barrier(concurrency) if concurrency > 1 else None
    traces: list[StreamTrace] = []

    t_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                run_sse_stream,
                url,
                model,
                selected_prompts[i],
                max_tokens,
                temperature,
                timeout,
                ignore_eos,
                api_key,
                i,
                barrier,
            )
            for i in range(concurrency)
        ]
        for fut in as_completed(futs):
            traces.append(fut.result())
    t_wall1 = time.perf_counter()

    ok = [tr for tr in traces if tr.ok]
    errs = [tr for tr in traces if not tr.ok]

    if ok:
        wall_s = max(max(tr.t_end for tr in ok) - min(tr.t_start for tr in ok), 1e-9)
    else:
        wall_s = max(t_wall1 - t_wall0, 1e-9)

    total_tokens = sum(tr.completion_tokens for tr in ok)
    prompt_tokens = sum(tr.prompt_tokens for tr in ok)
    e2e_total_tps = total_tokens / wall_s if total_tokens > 0 else 0.0

    steady_tps, tot_dec_tps, eff_conc, overlap_s, peak_act = compute_steady_state_decode(ok)
    mean_single_tps = (
        statistics.fmean(tr.single_decode_tps for tr in ok) if ok else 0.0
    )

    ttfts = [tr.ttft_ms for tr in ok]
    all_itls: list[float] = []
    all_jitters: list[float] = []
    als: list[float] = []
    for tr in ok:
        all_itls.extend(tr.itls_ms())
        all_jitters.extend(tr.jitters_ms())
        if tr.mean_al is not None:
            als.append(tr.mean_al)

    return ScenarioMetrics(
        scenario=scenario_name,
        concurrency=concurrency,
        succeeded=len(ok),
        errors=len(errs),
        total_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
        wall_s=wall_s,
        steady_agg_decode_tps=steady_tps,
        total_decode_tps=tot_dec_tps,
        e2e_total_tps=e2e_total_tps,
        mean_stream_decode_tps=mean_single_tps,
        p50_ttft_ms=percentile(ttfts, 50.0),
        p95_ttft_ms=percentile(ttfts, 95.0),
        p50_itl_ms=percentile(all_itls, 50.0),
        p50_jitter_ms=percentile(all_jitters, 50.0),
        eff_concurrency=eff_conc,
        overlap_s=overlap_s,
        overlap_peak_active=peak_act,
        mean_al=(statistics.fmean(als) if als else None),
        error_samples=[tr.error for tr in errs[:3] if tr.error],
    )


def print_table(results: list[ScenarioMetrics], concurrency: int) -> None:
    hdr = (
        f"{'Scenario':<12s} | {'Steady Dec':>10s} | {'Total Dec':>9s} | {'E2E Total':>9s} | "
        f"{'1-Stream':>8s} | {'P50 TTFT':>9s} | {'P50 ITL':>8s} | {'P50 Jitt':>8s} | "
        f"{'Eff Conc':>8s} | {'Tokens':>6s} | {'Err':>3s}"
    )
    sub = (
        f"{'':<12s} | {'(tok/s)':>10s} | {'(tok/s)':>9s} | {'(tok/s)':>9s} | "
        f"{'(tok/s)':>8s} | {'(ms)':>9s} | {'(ms)':>8s} | {'(ms)':>8s} | "
        f"{'(act/C)':>8s} | {'(out)':>6s} | {'(#)':>3s}"
    )
    sep = "-" * len(hdr)
    print(sep)
    print(hdr)
    print(sub)
    print(sep)

    for m in results:
        eff_str = f"{m.eff_concurrency:.1f}/{m.concurrency}"
        print(
            f"{m.scenario:<12s} | {m.steady_agg_decode_tps:10.1f} | {m.total_decode_tps:9.1f} | "
            f"{m.e2e_total_tps:9.1f} | {m.mean_stream_decode_tps:8.1f} | {m.p50_ttft_ms:9.1f} | "
            f"{m.p50_itl_ms:8.2f} | {m.p50_jitter_ms:8.2f} | {eff_str:>8s} | "
            f"{m.total_tokens:6d} | {m.errors:3d}"
        )

    print(sep)
    valid = [m for m in results if m.succeeded > 0]
    if valid:
        avg_steady = statistics.fmean(m.steady_agg_decode_tps for m in valid)
        avg_tot_dec = statistics.fmean(m.total_decode_tps for m in valid)
        avg_e2e = statistics.fmean(m.e2e_total_tps for m in valid)
        avg_single = statistics.fmean(m.mean_stream_decode_tps for m in valid)
        avg_ttft = statistics.fmean(m.p50_ttft_ms for m in valid)
        avg_itl = statistics.fmean(m.p50_itl_ms for m in valid)
        avg_jitt = statistics.fmean(m.p50_jitter_ms for m in valid)
        avg_eff = statistics.fmean(m.eff_concurrency for m in valid)
        sum_tok = sum(m.total_tokens for m in results)
        sum_err = sum(m.errors for m in results)
        eff_str = f"{avg_eff:.1f}/{concurrency}"
        print(
            f"{'MEAN / SUM':<12s} | {avg_steady:10.1f} | {avg_tot_dec:9.1f} | "
            f"{avg_e2e:9.1f} | {avg_single:8.1f} | {avg_ttft:9.1f} | "
            f"{avg_itl:8.2f} | {avg_jitt:8.2f} | {eff_str:>8s} | "
            f"{sum_tok:6d} | {sum_err:3d}"
        )
        print(sep)


def parse_scenarios(spec: str) -> list[str]:
    if not spec or spec.strip().lower() == "all":
        return list(SCENARIO_ORDER)
    canon = {name.lower(): name for name in SCENARIO_ORDER}
    out: list[str] = []
    for raw in spec.split(","):
        key = raw.strip().lower()
        if not key:
            continue
        if key not in canon:
            valid = ", ".join(SCENARIO_ORDER)
            raise SystemExit(f"Unknown scenario '{raw.strip()}'. Valid options: all, {valid}")
        name = canon[key]
        if name not in out:
            out.append(name)
    if not out:
        raise SystemExit("No scenarios selected.")
    return out


def parse_concurrencies(spec: str) -> list[int]:
    vals: list[int] = []
    for raw in spec.split(","):
        s = raw.strip()
        if not s:
            continue
        c = int(s)
        if c < 1:
            raise SystemExit(f"Concurrency must be >= 1, got {c}")
        vals.append(c)
    if not vals:
        raise SystemExit("No concurrency level provided.")
    return vals


def main() -> int:
    ap = argparse.ArgumentParser(
        description="6-Scenario C=1..8 OpenAI HTTP/SSE Streaming Benchmark Suite (stdlib-only)"
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8083", help="OpenAI server base URL")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8-Instant", help="Model ID to query")
    ap.add_argument(
        "--concurrency",
        default="8",
        help="Simultaneous stream concurrency (e.g. 8 or comma-separated sweep 1,4,8; default: 8)",
    )
    ap.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens per stream")
    ap.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    ap.add_argument(
        "--scenarios",
        default="all",
        help="Comma-separated scenario names or 'all' (General,Code,JSON,Prose_QA,Doc_QA,Math_Logic)",
    )
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds")
    ap.add_argument("--ignore-eos", action="store_true", help="Send ignore_eos=true for fixed-length decode")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--warmup", type=int, default=0, help="Optional warmup requests before benchmark")
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON benchmark metrics")
    ap.add_argument(
        "--list-scenarios",
        action="store_true",
        help="Print scenario prompt counts and approximate token lengths, then exit",
    )
    args = ap.parse_args()

    selected_scenarios = parse_scenarios(args.scenarios)
    concurrencies = parse_concurrencies(args.concurrency)

    if args.list_scenarios:
        print(f"{'Scenario':<12s} | {'Prompts':>7s} | {'Min Chars':>9s} | {'Max Chars':>9s} | {'~Est Toks':>10s}")
        print("-" * 60)
        for name in selected_scenarios:
            ps = SCENARIOS[name]
            lens = [len(p) for p in ps]
            est_tok = int(round(statistics.fmean(lens) / 4.0))
            print(f"{name:<12s} | {len(ps):7d} | {min(lens):9d} | {max(lens):9d} | ~{est_tok:9d}")
        return 0

    print(
        f"Qwen4 C=1..8 OpenAI SSE Benchmark | base_url={args.base_url} | model={args.model} | "
        f"max_tokens={args.max_tokens} | temp={args.temperature} | "
        f"concurrencies={concurrencies} | scenarios={','.join(selected_scenarios)}",
        flush=True,
    )

    if args.warmup > 0:
        warm_url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
        print(f"[warmup] Running {args.warmup} warmup request(s)...", flush=True)
        for i in range(args.warmup):
            wtr = run_sse_stream(
                warm_url,
                args.model,
                "Reply with a short greeting confirming readiness.",
                min(args.max_tokens, 32),
                0.0,
                args.timeout,
                False,
                args.api_key,
                i,
                None,
            )
            if not wtr.ok:
                print(f"[warmup] Warning: warmup #{i + 1} failed: {wtr.error}", flush=True)

    all_runs: dict[str, list[dict[str, Any]]] = {}
    total_errors = 0

    for conc in concurrencies:
        print(f"\n=== Concurrency C = {conc} ===", flush=True)
        conc_results: list[ScenarioMetrics] = []
        for scen in selected_scenarios:
            m = run_scenario(
                scen,
                SCENARIOS[scen],
                args.base_url,
                args.model,
                conc,
                args.max_tokens,
                args.temperature,
                args.timeout,
                args.ignore_eos,
                args.api_key,
            )
            conc_results.append(m)
            total_errors += m.errors
            al_str = f" AL={m.mean_al:.2f}" if m.mean_al is not None else ""
            print(
                f"  [done] {m.scenario:<10s} C={conc} | steady={m.steady_agg_decode_tps:6.1f} tok/s "
                f"e2e={m.e2e_total_tps:6.1f} tok/s 1s={m.mean_stream_decode_tps:5.1f} tok/s "
                f"ttft_p50={m.p50_ttft_ms:6.1f}ms jitt_p50={m.p50_jitter_ms:5.2f}ms "
                f"eff={m.eff_concurrency:.1f}/{conc} tok={m.total_tokens} err={m.errors}{al_str}",
                flush=True,
            )
            if m.error_samples:
                for sample in m.error_samples:
                    print(f"         err sample: {sample}", flush=True)

        print_table(conc_results, conc)
        all_runs[f"C{conc}"] = [
            {
                "scenario": m.scenario,
                "concurrency": m.concurrency,
                "succeeded": m.succeeded,
                "errors": m.errors,
                "total_tokens": m.total_tokens,
                "prompt_tokens": m.prompt_tokens,
                "wall_s": round(m.wall_s, 4),
                "steady_agg_decode_tps": round(m.steady_agg_decode_tps, 2),
                "total_decode_tps": round(m.total_decode_tps, 2),
                "e2e_total_tps": round(m.e2e_total_tps, 2),
                "mean_stream_decode_tps": round(m.mean_stream_decode_tps, 2),
                "p50_ttft_ms": round(m.p50_ttft_ms, 2),
                "p95_ttft_ms": round(m.p95_ttft_ms, 2),
                "p50_itl_ms": round(m.p50_itl_ms, 3),
                "p50_jitter_ms": round(m.p50_jitter_ms, 3),
                "eff_concurrency": round(m.eff_concurrency, 3),
                "overlap_s": round(m.overlap_s, 4),
                "overlap_peak_active": m.overlap_peak_active,
                "mean_al": (round(m.mean_al, 3) if m.mean_al is not None else None),
                "error_samples": m.error_samples,
            }
            for m in conc_results
        ]

    if args.json_out:
        out_payload = {
            "base_url": args.base_url,
            "model": args.model,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "concurrencies": concurrencies,
            "scenarios": selected_scenarios,
            "runs": all_runs,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2)
            f.write("\n")
        print(f"\n[saved] JSON results -> {args.json_out}")

    return 0 if total_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
