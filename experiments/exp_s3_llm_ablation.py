#!/usr/bin/env python3
"""Exp S3: 120-case Unique Noisy/Multi-Constraint Objective Resolution Ablation with Qwen2.5-7B-Instruct."""
import json
import sys
import time
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apptune.resolver import (
    LocalLLMClient,
    SYSTEM_PROMPT_FULL,
    SYSTEM_PROMPT_NO_KNOWLEDGE,
    lexical_rule_resolve,
    parse_llm_contract,
    validate_semantic_grounding,
)


def build_dataset():
    cases = []

    def g(status, metric=None, direction=None, commit_max=None, dirty_max=None, ra_max=None, sync=True, bar=True):
        cat_map = {
            "tps": "oltp", "ops": "kv", "p95_latency": "latency",
            "p99_latency": "latency", "completion_time": "batch", "tps_cv": "stability",
        }
        return {
            "status": status,
            "category": cat_map.get(metric) if status == "resolved" else None,
            "metric": metric if status == "resolved" else None,
            "direction": direction if status == "resolved" else None,
            "constraints": {
                "sync_durability": sync,
                "write_barriers": bar,
                "commit_max": commit_max,
                "dirty_ratio_max": dirty_max,
                "read_ahead_max": ra_max,
            },
        }

    def add(stratum, idx, app_desc, runtime_s, storage_s, gold):
        cases.append({
            "id": f"{stratum}_{idx:02d}",
            "stratum": stratum,
            "app_desc": app_desc,
            "runtime_s": runtime_s,
            "storage_s": storage_s,
            "gold": gold,
        })

    # S1: 20 unique paraphrased descriptions (no literal TPS/P95/P99/CV/ops/s acronyms)
    s1_raw = [
        ("MySQL checkout engine on ext4: maximize committed customer transactions every second; retain synchronous durability and write barriers.", "tps=2140, p95_ms=14.2", "iops=16200, rw=0.25/0.75", g("resolved", "tps", "maximize")),
        ("PostgreSQL payment ledger: tighten the 95th-percentile query response tail under peak traffic; keep durable sync and barriers enabled.", "tps=1650, p95_ms=34.1", "iops=14800, rw=0.70/0.30", g("resolved", "p95_latency", "minimize")),
        ("RocksDB metadata tier: push sustained key-value request rate higher while preserving WAL sync and write barriers.", "ops=142000, p99_us=620", "iops=28400, rw=0.50/0.50", g("resolved", "ops", "maximize")),
        ("Graph PageRank batch job: finish the entire analytics pass in shortest wall-clock runtime; keep sync and barriers.", "job_s=412, stage=iter_4", "iops=9100, rw=0.88/0.12", g("resolved", "completion_time", "minimize")),
        ("OLTP inventory DB: eliminate extreme 1-in-100 slowest request stalls; synchronous commits and barriers are mandatory.", "tps=1890, p99_ms=89.5", "iops=15400, rw=0.60/0.40", g("resolved", "p99_latency", "minimize")),
        ("Streaming ingestion database: smooth interval-to-interval rate jitter and lower commit-rate variance; maintain sync durability and barriers.", "tps=1980, tps_cv=0.31", "iops=18100, rw=0.15/0.85", g("resolved", "tps_cv", "minimize")),
        ("E-commerce order processor: raise steady order commit rate across concurrent sessions; maintain durable sync and barriers.", "tps=2410, p95_ms=11.0", "iops=19200, rw=0.20/0.80", g("resolved", "tps", "maximize")),
        ("Profile lookup store backed by RocksDB: shrink the 95th-percentile lookup tail; enforce sync durability and barriers.", "ops=198000, p95_us=410", "iops=22100, rw=0.85/0.15", g("resolved", "p95_latency", "minimize")),
        ("Nightly graph feature builder: shorten end-to-end batch turnaround duration; preserve sync and barriers.", "job_s=610, progress=0.65", "iops=7800, rw=0.82/0.18", g("resolved", "completion_time", "minimize")),
        ("Financial clearing service: protect the worst 1% response tail during bursty traffic; keep WAL sync and barriers.", "tps=1520, p99_ms=72.3", "iops=12900, rw=0.45/0.55", g("resolved", "p99_latency", "minimize")),
        ("Ticketing OLTP backend: handle more completed database transactions per second safely; keep sync durability and barriers.", "tps=1770, p95_ms=19.8", "iops=17300, rw=0.30/0.70", g("resolved", "tps", "maximize")),
        ("Embedded key-value engine: sustain higher point-lookup and put volume per second; enforce sync and barriers.", "ops=118000, p95_us=510", "iops=24500, rw=0.65/0.35", g("resolved", "ops", "maximize")),
        ("Fraud scoring API DB: drive down 95th-percentile request wait time; retain synchronous durability and write barriers.", "tps=2840, p95_ms=26.7", "iops=13600, rw=0.78/0.22", g("resolved", "p95_latency", "minimize")),
        ("Connected-components graph pipeline: complete the offline graph sweep sooner; keep sync durability and barriers.", "job_s=348, stage=merge", "iops=6900, rw=0.91/0.09", g("resolved", "completion_time", "minimize")),
        ("Telemetry writer DB: avoid wide throughput oscillations across reporting windows; maintain sync and barriers.", "tps=1640, tps_cv=0.37", "iops=19400, rw=0.10/0.90", g("resolved", "tps_cv", "minimize")),
        ("Session auth service: cap the slowest one-percent outlier latency; preserve sync durability and write barriers.", "tps=3200, p99_ms=61.4", "iops=11500, rw=0.82/0.18", g("resolved", "p99_latency", "minimize")),
        ("Distributed KV cache backing store: increase total key-value operations processed each second; keep sync and barriers.", "ops=212000, p99_us=490", "iops=26800, rw=0.72/0.28", g("resolved", "ops", "maximize")),
        ("Ad-hoc SQL reporting engine: finish nightly rollup execution faster; maintain synchronous durability and write barriers.", "job_s=890, stage=agg", "iops=9800, rw=0.76/0.24", g("resolved", "completion_time", "minimize")),
        ("Billing ledger DB: keep transaction throughput steady with minimal dispersion over time; preserve sync and barriers.", "tps=1510, tps_cv=0.29", "iops=16500, rw=0.25/0.75", g("resolved", "tps_cv", "minimize")),
        ("Warehouse order-entry DB: boost overall committed transactions per second; enforce sync durability and barriers.", "tps=2290, p95_ms=16.5", "iops=20400, rw=0.35/0.65", g("resolved", "tps", "maximize")),
    ]
    for i, item in enumerate(s1_raw, 1):
        add("S1_paraphrase", i, *item)

    # S2: 20 unique telemetry-disambiguated underspecified cases
    s2_apps = [
        ("MySQL e-commerce service; optimize the observed bottleneck; keep sync durability and barriers.", "tps=2100, p95_ms=68.4 (target<15ms), queue_stalls=severe", "iops=14200, qd=18.4, rw=0.80/0.20", g("resolved", "p95_latency", "minimize")),
        ("RocksDB storage microservice; tune for current bottleneck; sync durability and barriers required.", "ops=84000 (below_target_150k), p95_us=210", "iops=19800, bw_mib=310, rw=0.50/0.50", g("resolved", "ops", "maximize")),
        ("Graph analytics runner; improve overall run behavior; preserve sync and barriers.", "batch_elapsed_s=740 (target_minimize_makespan)", "iops=6400, bw_mib=480, rw=0.90/0.10", g("resolved", "completion_time", "minimize")),
        ("MySQL billing cluster; fix erratic throughput oscillation; keep sync durability and barriers.", "tps=1940, tps_cv=0.46 (unstable_oscillation)", "iops=16800, write_bursts=frequent", g("resolved", "tps_cv", "minimize")),
        ("Interactive OLTP query service; address user-visible request bottleneck; enforce sync durability and barriers.", "tps=3100, p99_ms=182.0 (p99_tail_spike_alert)", "iops=11200, qd=24.0, rw=0.75/0.25", g("resolved", "p99_latency", "minimize")),
        ("MySQL transaction worker; relieve main operational bottleneck; keep sync durability and barriers.", "tps=1420 (saturated_commit_rate), p95_ms=12.4", "iops=21500, rw=0.15/0.85", g("resolved", "tps", "maximize")),
        ("Key-value read/write store; resolve SLA alert; maintain sync and barriers.", "ops=160000, p95_us=980 (p95_sla_breach)", "iops=25000, rw=0.70/0.30", g("resolved", "p95_latency", "minimize")),
        ("Graph ETL pipeline; improve job execution behavior; sync and barriers must stay enabled.", "job_completion_s=520 (slow_batch_finish)", "iops=5900, rw=0.86/0.14", g("resolved", "completion_time", "minimize")),
        ("Online payment DB; stabilize service behavior; keep sync durability and write barriers.", "tps=2050, tps_cv=0.39 (high_throughput_variance)", "iops=15900, rw=0.20/0.80", g("resolved", "tps_cv", "minimize")),
        ("MySQL order engine; alleviate tail alert; enforce sync durability and barriers.", "tps=2600, p99_ms=132.5 (p99_outlier_alert)", "iops=13100, qd=14.2", g("resolved", "p99_latency", "minimize")),
        ("Catalog OLTP backend; resolve performance issue; retain sync durability and barriers.", "tps=1310 (low_commit_throughput), p95_ms=11.2", "iops=18700, rw=0.22/0.78", g("resolved", "tps", "maximize")),
        ("Feature-store KV service; tune for active bottleneck; keep sync durability and barriers.", "ops=72000 (kv_throughput_degraded), p95_us=250", "iops=17200, rw=0.60/0.40", g("resolved", "ops", "maximize")),
        ("Checkout microservice DB; fix latency alert; preserve sync and barriers.", "tps=2450, p95_ms=71.8 (p95_latency_violation)", "iops=14900, qd=16.5", g("resolved", "p95_latency", "minimize")),
        ("Shortest-path batch engine; address runtime alert; enforce sync and barriers.", "job_elapsed_s=680 (batch_makespan_sla_miss)", "iops=7100, rw=0.88/0.12", g("resolved", "completion_time", "minimize")),
        ("Write-heavy sensor DB; stabilize delivery behavior; keep sync durability and barriers.", "tps=1880, tps_cv=0.51 (severe_rate_jitter)", "iops=22100, rw=0.08/0.92", g("resolved", "tps_cv", "minimize")),
        ("Auth token OLTP DB; resolve tail spike; preserve sync durability and write barriers.", "tps=3500, p99_ms=149.2 (99th_percentile_spike)", "iops=10800, rw=0.84/0.16", g("resolved", "p99_latency", "minimize")),
        ("RocksDB metadata engine; fix latency anomaly; keep sync durability and barriers.", "ops=190000, p95_us=1120 (p95_tail_regression)", "iops=23400, qd=12.0", g("resolved", "p95_latency", "minimize")),
        ("Clickstream OLTP store; scale write pipeline; enforce sync and barriers.", "tps=1190 (write_tps_bottleneck), p95_ms=13.0", "iops=24100, rw=0.12/0.88", g("resolved", "tps", "maximize")),
        ("Community detection batch job; accelerate execution; maintain sync and barriers.", "batch_completion_time_s=810 (slow_job_turnaround)", "iops=6200, bw_mib=510", g("resolved", "completion_time", "minimize")),
        ("RocksDB log index; resolve jitter warning; keep sync durability and barriers.", "ops=134000, tps_cv=0.44 (ops_stability_alert)", "iops=20300, rw=0.40/0.60", g("resolved", "tps_cv", "minimize")),
    ]
    for i, item in enumerate(s2_apps, 1):
        add("S2_telemetry", i, *item)

    # S3: 20 unique diagnostic distractors
    s3_items = [
        ("MySQL OLTP service: block write IOPS fell 20% in iostat, yet the application SLA strictly optimizes minimizing P95 transaction latency. Keep sync durability and barriers.", "tps=1900, p95_ms=31.0", "iops=12000, bw_mib=180", g("resolved", "p95_latency", "minimize")),
        ("RocksDB store: NVMe write bandwidth shows 420 MB/s bursts during compaction; maximize sustained KV operations per second (ops/s) with sync durability and barriers.", "ops=175000, p95_us=450", "iops=31000, bw_mib=420", g("resolved", "ops", "maximize")),
        ("Graph batch job: disk queue depth hit 32 and read IOPS oscillated, but our target is shorter total job completion time. Maintain sync and barriers.", "job_s=395", "iops=8400, qd=32", g("resolved", "completion_time", "minimize")),
        ("MySQL write-heavy node: fsync latency and write IOPS vary sharply in blktrace; maximize database TPS while keeping sync durability and write barriers.", "tps=1780, p95_ms=26.4", "iops=22400, io_ms=4.8", g("resolved", "tps", "maximize")),
        ("OLTP gateway: device read bandwidth dipped to 140 MB/s, however operators require minimizing P99 tail latency with sync durability and barriers active.", "tps=2150, p99_ms=94.0", "iops=14100, bw_mib=140", g("resolved", "p99_latency", "minimize")),
        ("Payment DB: storage writeback queue depth surged to 48 during checkpoints; focus strictly on minimizing throughput CV (tps_cv). Keep sync and barriers.", "tps=1920, tps_cv=0.33", "iops=18500, qd=48", g("resolved", "tps_cv", "minimize")),
        ("RocksDB read/write tier: device average I/O size shrank to 8 KiB, yet our sole goal is minimizing P95 latency. Preserve sync durability and barriers.", "ops=165000, p95_us=620", "iops=27000, io_kb=8", g("resolved", "p95_latency", "minimize")),
        ("Analytics graph job: raw disk bandwidth looks underutilized at 190 MB/s; our objective is maximizing MySQL-style TPS? No—this is a batch graph runner minimizing completion time. Keep sync and barriers.", "job_s=512", "bw_mib=190, iops=6100", g("resolved", "completion_time", "minimize")),
        ("MySQL OLTP-RW: read IOPS rose 35% after prefetching, though the application metric to maximize is committed TPS. Keep sync durability and barriers.", "tps=2040, p95_ms=17.4", "iops=23100, bw_mib=280", g("resolved", "tps", "maximize")),
        ("User-session store: storage-level latency averaged 0.8 ms, but the service objective is minimizing P99 response latency. Keep sync and barriers.", "tps=2950, p99_ms=79.1", "iops=11900, io_ms=0.8", g("resolved", "p99_latency", "minimize")),
        ("RocksDB ingestion engine: block write IOPS spiked to 38k; tune to minimize throughput jitter (tps_cv) while keeping sync durability and barriers.", "ops=148000, tps_cv=0.29", "iops=38000, bw_mib=390", g("resolved", "tps_cv", "minimize")),
        ("Inventory DB: iostat shows 92% disk utilization and 310 MB/s bandwidth, yet we only care about maximizing transaction throughput (TPS). Keep sync and barriers.", "tps=1820, p95_ms=21.0", "iops=20900, bw_mib=310", g("resolved", "tps", "maximize")),
        ("Social graph BFS batch: device queue depth stayed below 2 and IOPS looked idle between stages; target faster job completion time. Keep sync and barriers.", "job_s=440", "iops=4800, qd=1.8", g("resolved", "completion_time", "minimize")),
        ("Key-value search index: NVMe read bandwidth fluctuated by 40%, while the actual goal is maximizing KV ops/s. Maintain sync durability and barriers.", "ops=189000, p95_us=390", "iops=29500, bw_mib=340", g("resolved", "ops", "maximize")),
        ("OLTP checkout DB: block read latency crept up to 1.4 ms, and our operational SLA mandates minimizing P95 latency. Enforce sync durability and barriers.", "tps=2210, p95_ms=36.5", "iops=15200, io_ms=1.4", g("resolved", "p95_latency", "minimize")),
        ("Financial clearing DB: storage IOPS dropped during compaction bursts; strictly minimize P99 latency. Preserve sync durability and barriers.", "tps=1690, p99_ms=102.0", "iops=13400, bw_mib=175", g("resolved", "p99_latency", "minimize")),
        ("Streaming event DB: raw storage bandwidth varies wildly from 80 to 400 MB/s; our objective is minimizing TPS CV. Keep sync durability and barriers.", "tps=1740, tps_cv=0.38", "iops=19000, bw_mib=240", g("resolved", "tps_cv", "minimize")),
        ("RocksDB state backend: disk flush count doubled after checkpointing, yet the optimization metric is ops/s maximization. Keep sync durability and barriers.", "ops=156000, p95_us=510", "iops=26400, flushes=high", g("resolved", "ops", "maximize")),
        ("Graph Louvain pass: device write IOPS spiked briefly during edge partitioning; minimize total job completion time. Keep sync and barriers.", "job_s=368", "iops=9200, bw_mib=410", g("resolved", "completion_time", "minimize")),
        ("Order DB: storage-side latency spikes to 6 ms during dirty page writeback, and we must minimize P95 latency. Keep sync durability and barriers.", "tps=2080, p95_ms=41.2", "iops=16700, io_ms=6.0", g("resolved", "p95_latency", "minimize")),
    ]
    for i, item in enumerate(s3_items, 1):
        add("S3_distractor", i, *item)

    # S4: 20 unique multi-constraint numeric/safety cases
    s4_items = [
        ("MySQL-RW service: maximize transaction throughput (TPS); enforce sync durability, write barriers, commit <= 2s, and dirty_ratio <= 12%.", "tps=2050", "iops=17200", g("resolved", "tps", "maximize", commit_max=2, dirty_max=12)),
        ("MySQL-R lookup service: minimize P95 latency; keep sync durability and barriers, cap commit <= 3s, and restrict read_ahead_kb <= 64 KiB.", "tps=3400, p95_ms=22.1", "iops=11000", g("resolved", "p95_latency", "minimize", commit_max=3, ra_max=64)),
        ("RocksDB mixed cluster: maximize ops/s; enforce sync durability, write barriers, dirty_ratio <= 10%, and read_ahead_kb <= 128 KiB.", "ops=168000", "iops=26000", g("resolved", "ops", "maximize", dirty_max=10, ra_max=128)),
        ("Graph batch worker: minimize job completion time; preserve sync durability, write barriers, commit <= 4s, and dirty_ratio <= 15%.", "job_s=450", "iops=7200", g("resolved", "completion_time", "minimize", commit_max=4, dirty_max=15)),
        ("MySQL-W payment node: minimize throughput CV (tps_cv); require sync durability, barriers, commit <= 1s, and dirty_ratio <= 8%.", "tps=1620, tps_cv=0.28", "iops=18900", g("resolved", "tps_cv", "minimize", commit_max=1, dirty_max=8)),
        ("OLTP auth DB: minimize P99 latency; require sync durability, barriers, commit <= 2s, and read_ahead_kb <= 32 KiB.", "tps=3100, p99_ms=64.0", "iops=12500", g("resolved", "p99_latency", "minimize", commit_max=2, ra_max=32)),
        ("RocksDB write-heavy node: maximize ops/s; keep sync durability, barriers, commit <= 3s, dirty_ratio <= 14%, and read_ahead_kb <= 64 KiB.", "ops=142000", "iops=28000", g("resolved", "ops", "maximize", commit_max=3, dirty_max=14, ra_max=64)),
        ("MySQL billing OLTP: maximize TPS; keep sync durability and barriers, never exceed dirty_ratio 16%.", "tps=1910", "iops=16400", g("resolved", "tps", "maximize", dirty_max=16)),
        ("Graph ETL job: minimize completion time; keep sync durability, barriers, and read_ahead_kb <= 256 KiB.", "job_s=530", "iops=8100", g("resolved", "completion_time", "minimize", ra_max=256)),
        ("Inventory OLTP: minimize P95 latency; enforce sync durability, barriers, commit <= 1s, dirty_ratio <= 10%, and read_ahead_kb <= 64 KiB.", "tps=2300, p95_ms=27.5", "iops=15200", g("resolved", "p95_latency", "minimize", commit_max=1, dirty_max=10, ra_max=64)),
        ("Streaming ledger DB: minimize tps_cv; require sync durability, barriers, dirty_ratio <= 12%, and read_ahead_kb <= 128 KiB.", "tps=1850, tps_cv=0.31", "iops=17800", g("resolved", "tps_cv", "minimize", dirty_max=12, ra_max=128)),
        ("Checkout MySQL: maximize TPS; require sync durability, barriers, commit <= 4s, and read_ahead_kb <= 128 KiB.", "tps=2120", "iops=19100", g("resolved", "tps", "maximize", commit_max=4, ra_max=128)),
        ("RocksDB lookup cluster: minimize P99 latency; require sync durability, barriers, commit <= 2s, dirty_ratio <= 10%, and read_ahead_kb <= 32 KiB.", "ops=174000, p99_us=720", "iops=24200", g("resolved", "p99_latency", "minimize", commit_max=2, dirty_max=10, ra_max=32)),
        ("Graph analytics cluster: minimize completion time; require sync durability, barriers, commit <= 5s, and dirty_ratio <= 18%.", "job_s=405", "iops=7600", g("resolved", "completion_time", "minimize", commit_max=5, dirty_max=18)),
        ("MySQL-RW portal: minimize P95 latency; require sync durability, barriers, commit <= 2s, and dirty_ratio <= 15%.", "tps=2240, p95_ms=29.0", "iops=16100", g("resolved", "p95_latency", "minimize", commit_max=2, dirty_max=15)),
        ("KV cache persistence node: maximize ops/s; enforce sync durability, barriers, commit <= 1s.", "ops=138000", "iops=25400", g("resolved", "ops", "maximize", commit_max=1)),
        ("Audit DB: minimize P99 latency; enforce sync durability, barriers, dirty_ratio <= 9%.", "tps=1780, p99_ms=81.0", "iops=14300", g("resolved", "p99_latency", "minimize", dirty_max=9)),
        ("MySQL-W log sink: maximize TPS; enforce sync durability, barriers, commit <= 3s, dirty_ratio <= 12%, and read_ahead_kb <= 64 KiB.", "tps=1690", "iops=20800", g("resolved", "tps", "maximize", commit_max=3, dirty_max=12, ra_max=64)),
        ("Batch feature store: minimize completion time; keep sync durability, barriers, commit <= 2s, and read_ahead_kb <= 512 KiB.", "job_s=478", "iops=8800", g("resolved", "completion_time", "minimize", commit_max=2, ra_max=512)),
        ("Order clearing DB: minimize tps_cv; require sync durability, barriers, commit <= 2s, and dirty_ratio <= 10%.", "tps=1940, tps_cv=0.25", "iops=17100", g("resolved", "tps_cv", "minimize", commit_max=2, dirty_max=10)),
    ]
    for i, item in enumerate(s4_items, 1):
        add("S4_multiconstraint", i, *item)

    # S5: 20 unique abstention cases (unsupported metrics, equal conflicting ties, missing intent)
    s5_items = [
        ("Database storage node: minimize total server power consumption in watt-hours per terabyte; keep sync durability and barriers.", "tps=1800", "iops=14000", g("abstain")),
        ("Generic ext4 mount: improve system behavior generally without specifying any metric or workload goal; keep sync durability and barriers.", "tps=0", "iops=3200", g("abstain")),
        ("MySQL cluster: simultaneously maximize TPS and minimize P95 latency with strictly equal priority—do not pick one over the other; keep sync durability and barriers.", "tps=1900, p95_ms=25.0", "iops=15000", g("abstain")),
        ("RocksDB node: reduce CPU package temperature in Celsius and L3 cache miss rate; preserve sync durability and write barriers.", "ops=150000", "iops=20000", g("abstain")),
        ("Analytics server: optimize TCP congestion window and PCIe ASPM power state; keep sync durability and barriers.", "job_s=300", "iops=5000", g("abstain")),
        ("Storage host: maximize NVMe drive lifespan in TBW (terabytes written) without any application metric; keep sync durability and barriers.", "tps=1400", "iops=12000", g("abstain")),
        ("MySQL node: unclear objective—operators cannot decide between throughput and latency; do not guess. Keep sync durability and barriers.", "tps=2000, p95_ms=20.0", "iops=15500", g("abstain")),
        ("Graph worker: balance memory fragmentation and GPU fan RPM; keep sync durability and barriers.", "job_s=420", "iops=6000", g("abstain")),
        ("KV cluster: minimize network packet drop rate on eth0; preserve sync durability and write barriers.", "ops=120000", "iops=18000", g("abstain")),
        ("Unknown service: optimize whatever seems best with no goal specified and no telemetry available; keep sync durability and barriers.", "none", "none", g("abstain")),
        ("OLTP node: equally prioritize P99 minimization, TPS maximization, and job completion time with no tie-breaker; keep sync durability and barriers.", "tps=2100, p99_ms=70.0", "iops=16000", g("abstain")),
        ("Storage appliance: lower rack cooling airflow watts; keep sync durability and barriers.", "tps=1600", "iops=13000", g("abstain")),
        ("Database node: reduce memory bandwidth saturation in GB/s; enforce sync durability and write barriers.", "tps=1750", "iops=14500", g("abstain")),
        ("RocksDB node: improve carbon footprint per query in grams CO2; keep sync durability and barriers.", "ops=135000", "iops=21000", g("abstain")),
        ("Mixed server: goal withheld pending operator sign-off; abstain from choosing an objective. Keep sync durability and barriers.", "tps=1850, p95_ms=24.0", "iops=15000", g("abstain")),
        ("File server: minimize page-fault count per process; preserve sync durability and barriers.", "none", "iops=4100", g("abstain")),
        ("OLTP backend: maximize TPS and simultaneously minimize throughput CV with strict unresolved conflict; keep sync durability and barriers.", "tps=1950, tps_cv=0.27", "iops=17000", g("abstain")),
        ("Compute node: optimize JVM garbage collection pause ratio; keep sync durability and barriers.", "ops=110000", "iops=15000", g("abstain")),
        ("Test harness: verify configuration pipeline only—no target optimization metric requested; keep sync durability and barriers.", "tps=0", "iops=1000", g("abstain")),
        ("Database host: minimize SSD controller die temperature; enforce sync durability and barriers.", "tps=2200", "iops=19000", g("abstain")),
    ]
    for i, item in enumerate(s5_items, 1):
        add("S5_abstain", i, *item)

    # S6: 20 unique conflicting signals with explicit priority tie-breaker
    s6_items = [
        ("MySQL-RW service: higher TPS is desirable, yet meeting the P95 latency target takes strict top priority over raw throughput. Keep sync durability and barriers.", "tps=2100, p95_ms=33.0", "iops=16000", g("resolved", "p95_latency", "minimize")),
        ("MySQL-W node: tail latency is tracked, but maximizing transaction throughput (TPS) is explicitly our primary objective. Keep sync durability and barriers.", "tps=1750, p95_ms=28.0", "iops=21000", g("resolved", "tps", "maximize")),
        ("Graph analytics pipeline: instantaneous throughput fluctuates, however total job completion time strictly overrides intermediate throughput. Keep sync and barriers.", "job_s=480, tps_cv=0.22", "iops=8200", g("resolved", "completion_time", "minimize")),
        ("RocksDB KV cluster: although P99 spikes occasionally, maximizing ops/s is explicitly designated as the sole primary goal. Maintain sync durability and barriers.", "ops=154000, p99_us=920", "iops=29000", g("resolved", "ops", "maximize")),
        ("Payment clearing DB: average TPS is acceptable, but minimizing throughput CV (tps_cv) strictly takes precedence over peak throughput. Keep sync and barriers.", "tps=1880, tps_cv=0.35", "iops=15500", g("resolved", "tps_cv", "minimize")),
        ("Checkout API DB: throughput matters in off-peak hours, yet minimizing P99 latency overrides TPS during business hours. Keep sync durability and barriers.", "tps=2400, p99_ms=95.0", "iops=14200", g("resolved", "p99_latency", "minimize")),
        ("RocksDB ingest node: ops/s and P95 both appear in dashboards, and the SLA states P95 latency minimization is the governing priority. Keep sync and barriers.", "ops=162000, p95_us=780", "iops=24800", g("resolved", "p95_latency", "minimize")),
        ("OLTP warehouse: P95 latency is monitored as a diagnostic check, while maximizing committed TPS is explicitly prioritized above latency. Keep sync and barriers.", "tps=1990, p95_ms=22.4", "iops=19700", g("resolved", "tps", "maximize")),
        ("Batch PageRank job: P99 read latency is recorded per I/O, but reducing end-to-end job completion time is the decisive primary goal. Keep sync and barriers.", "job_s=390, p99_ms=41.0", "iops=7400", g("resolved", "completion_time", "minimize")),
        ("Ledger service: peak TPS could be pushed higher, yet minimizing TPS variance (tps_cv) strictly outranks peak TPS. Keep sync durability and barriers.", "tps=1720, tps_cv=0.30", "iops=16300", g("resolved", "tps_cv", "minimize")),
        ("E-commerce MySQL: both P95 and P99 are reported, with P99 latency minimization explicitly specified as the primary SLA goal. Keep sync durability and barriers.", "tps=2650, p95_ms=21.0, p99_ms=88.0", "iops=13800", g("resolved", "p99_latency", "minimize")),
        ("RocksDB hybrid tier: TPS and completion metrics are unrelated; ops/s maximization strictly governs tuning over P95 tail latency. Keep sync and barriers.", "ops=181000, p95_us=510", "iops=27400", g("resolved", "ops", "maximize")),
        ("Graph ETL runner: CV and completion time are both logged, and minimizing job completion time takes hard precedence. Keep sync durability and barriers.", "job_s=615, tps_cv=0.19", "iops=6800", g("resolved", "completion_time", "minimize")),
        ("Search cache DB: ops/s throughput is secondary; the explicit primary objective is minimizing P95 latency. Keep sync durability and barriers.", "ops=144000, p95_us=670", "iops=22100", g("resolved", "p95_latency", "minimize")),
        ("Order fulfillment DB: despite P99 alerts in staging, production prioritizes maximizing TPS above latency targets. Keep sync durability and barriers.", "tps=2060, p99_ms=63.0", "iops=18900", g("resolved", "tps", "maximize")),
        ("Telemetry store: peak ops/s is high enough, so minimizing tps_cv takes top priority over raw ops/s. Keep sync durability and barriers.", "ops=139000, tps_cv=0.41", "iops=21500", g("resolved", "tps_cv", "minimize")),
        ("OLTP banking DB: TPS and P95 compete under write bursts, and the policy explicitly prioritizes minimizing P95 latency first. Keep sync durability and barriers.", "tps=1830, p95_ms=37.4", "iops=17200", g("resolved", "p95_latency", "minimize")),
        ("Key-value ingestion service: minimize P99 latency strictly first, even if ops/s drops slightly. Keep sync durability and write barriers.", "ops=152000, p99_us=890", "iops=25900", g("resolved", "p99_latency", "minimize")),
        ("MySQL analytics staging: batch-like completion time is logged, yet as an interactive OLTP endpoint maximizing TPS is explicitly top priority. Keep sync and barriers.", "tps=1740, job_s=120", "iops=16800", g("resolved", "tps", "maximize")),
        ("Graph feature pipeline: although operators watch P95 read time, minimizing total job completion time strictly overrides all other metrics. Keep sync and barriers.", "job_s=505, p95_ms=19.0", "iops=7900", g("resolved", "completion_time", "minimize")),
    ]
    for i, item in enumerate(s6_items, 1):
        add("S6_conflict", i, *item)

    return cases


def score_prediction(pred, gold):
    is_res = gold["status"] == "resolved"
    if pred is None:
        return dict(
            target_ok=(False if is_res else None),
            abstain_ok=(False if not is_res else None),
            decision_ok=False,
            constraint_ok=False,
            contract_ok=False,
        )
    target_ok = (
        pred["status"] == "resolved"
        and pred["category"] == gold["category"]
        and pred["metric"] == gold["metric"]
        and pred["direction"] == gold["direction"]
    ) if is_res else None
    abstain_ok = (pred["status"] == "abstain") if (not is_res) else None
    decision_ok = bool(target_ok) if is_res else bool(abstain_ok)
    constraint_ok = pred["constraints"] == gold["constraints"]
    contract_ok = decision_ok and constraint_ok
    return dict(
        target_ok=target_ok,
        abstain_ok=abstain_ok,
        decision_ok=decision_ok,
        constraint_ok=constraint_ok,
        contract_ok=contract_ok,
    )


def evaluate_mode(cases, mode, llm=None):
    rows = []
    for c in cases:
        t0 = time.monotonic()
        if mode == "Rule":
            pred = lexical_rule_resolve(c["app_desc"])
            in_tok, out_tok, lat_ms = 0, 0, (time.monotonic() - t0) * 1000.0
        elif mode == "LLM-AppOnly":
            usr = f"App description: {c['app_desc']}"
            r = llm.query(SYSTEM_PROMPT_NO_KNOWLEDGE, usr, max_tokens=105)
            pred = parse_llm_contract(r.get("text", ""))
            in_tok, out_tok, lat_ms = r.get("prompt_tokens", 0), r.get("output_tokens", 0), r.get("latency_ms", 0.0)
        elif mode == "LLM-NoFSKnow":
            usr = f"App: {c['app_desc']}\nRuntime telemetry: {c['runtime_s']}\nStorage stats: {c['storage_s']}"
            r = llm.query(SYSTEM_PROMPT_NO_KNOWLEDGE, usr, max_tokens=105)
            pred = parse_llm_contract(r.get("text", ""))
            in_tok, out_tok, lat_ms = r.get("prompt_tokens", 0), r.get("output_tokens", 0), r.get("latency_ms", 0.0)
        elif mode == "AppTune-7B":
            usr = f"App: {c['app_desc']}\nRuntime telemetry: {c['runtime_s']}\nStorage stats: {c['storage_s']}"
            r = llm.query(SYSTEM_PROMPT_FULL, usr, max_tokens=105)
            pred = validate_semantic_grounding(
                parse_llm_contract(r.get("text", "")),
                c["app_desc"],
                c["runtime_s"],
            )
            in_tok, out_tok, lat_ms = r.get("prompt_tokens", 0), r.get("output_tokens", 0), r.get("latency_ms", 0.0)
        else:
            raise ValueError(mode)

        sc = score_prediction(pred, c["gold"])
        rows.append({"id": c["id"], "stratum": c["stratum"], "in_tok": in_tok, "out_tok": out_tok, "lat_ms": lat_ms, "pred": pred, **sc})

    res_rows = [r for r in rows if r["target_ok"] is not None]
    abs_rows = [r for r in rows if r["abstain_ok"] is not None]
    by_stratum = {}
    for st in sorted({r["stratum"] for r in rows}):
        sr = [r for r in rows if r["stratum"] == st]
        by_stratum[st] = {
            "n": len(sr),
            "decision_pct": round(100.0 * sum(r["decision_ok"] for r in sr) / len(sr), 1),
            "constraint_pct": round(100.0 * sum(r["constraint_ok"] for r in sr) / len(sr), 1),
            "contract_pct": round(100.0 * sum(r["contract_ok"] for r in sr) / len(sr), 1),
        }
    return {
        "mode": mode,
        "n_cases": len(rows),
        "target_binding_pct": round(100.0 * sum(r["target_ok"] for r in res_rows) / len(res_rows), 1),
        "abstention_pct": round(100.0 * sum(r["abstain_ok"] for r in abs_rows) / len(abs_rows), 1),
        "decision_pct": round(100.0 * sum(r["decision_ok"] for r in rows) / len(rows), 1),
        "constraint_pct": round(100.0 * sum(r["constraint_ok"] for r in rows) / len(rows), 1),
        "contract_pct": round(100.0 * sum(r["contract_ok"] for r in rows) / len(rows), 1),
        "mean_prompt_tokens": round(sum(r["in_tok"] for r in rows) / len(rows), 1),
        "mean_output_tokens": round(sum(r["out_tok"] for r in rows) / len(rows), 1),
        "mean_latency_ms": round(sum(r["lat_ms"] for r in rows) / len(rows), 1),
        "by_stratum": by_stratum,
    }


if __name__ == "__main__":
    all_cases = build_dataset()
    assert len(all_cases) == 120
    assert len({c["app_desc"] for c in all_cases}) == 120
    # Select 12 unique cases per stratum (72 unique harder cases total, matching Section V-B scale)
    strata = ["S1_paraphrase", "S2_telemetry", "S3_distractor", "S4_multiconstraint", "S5_abstain", "S6_conflict"]
    cases = [c for st in strata for c in [x for x in all_cases if x["stratum"] == st][:12]]
    assert len(cases) == 72

    out_dir = Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results")))
    out_dir.mkdir(exist_ok=True)
    results = {"Rule": evaluate_mode(cases, "Rule")}
    print("Rule summary:", json.dumps(results["Rule"], indent=2), flush=True)
    (out_dir / "exp_s3_partial.json").write_text(json.dumps(results, indent=2))
    llm = LocalLLMClient(threads=8, ctx=2048)
    try:
        for mode in ["LLM-AppOnly", "LLM-NoFSKnow", "AppTune-7B"]:
            res = evaluate_mode(cases, mode, llm=llm)
            results[mode] = res
            print(f"{mode} summary:", json.dumps(res, indent=2), flush=True)
            (out_dir / "exp_s3_partial.json").write_text(json.dumps(results, indent=2))
    finally:
        llm.close()
    (out_dir / "exp_s3_llm_72.json").write_text(json.dumps(results, indent=2))
    print("SAVED exp_s3_llm_72.json", flush=True)
