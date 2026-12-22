# AppTune

Official open-source repository for **AppTune: Beyond Workload-Centric File-System Tuning through Application Intent** (*IEEE Transactions on Computers*), together with the frozen **Intent Contract Benchmark (`intentbench`)**.

AppTune aligns Linux file-system and block-layer tuning with application-level semantics rather than generic storage proxies. Instead of optimizing low-level proxy metrics alone, AppTune resolves deployment intent into structured optimization contracts, isolates and reuses historical search states by intent and workload context, enforces search-time safety and policy constraints before kernel application, and optimizes knob configurations under tight evaluation budgets via a Trust-Region Gaussian Process surrogate (`HybridSurrogateTuner`) alongside Differential Evolution (`DifferentialEvolutionTuner`).

## Repository Structure

```text
AppTune/
├── apptune/                    # Core AppTune framework
│   ├── __init__.py
│   ├── knob_driver.py          # Multi-backend sysfs / mount / sysctl / blk-mq knob driver (ext4, XFS, F2FS)
│   ├── resolver.py             # LLM objective resolver (Sense-Organize-Resolve), grounding & lexical baseline
│   ├── search.py               # Intent-scoped HistoryStore, HybridSurrogateTuner (TR-GP+EI), DifferentialEvolutionTuner
│   ├── validator.py            # Pre-evaluation SafetyValidator & dynamic LLM constraint enforcement
│   └── baselines.py            # Rule-based heuristic, RLStorageTuner, and BOAppTuner baselines
├── experiments/                # Reproducible Linux hardware evaluation scripts
│   ├── exp_s1_workload_shift.py        # Sequentially shifting workloads & selective history reuse/rejection
│   ├── exp_s2_cross_fs.py              # Cross-filesystem generality (ext4, XFS, F2FS, NVMe vs HDD)
│   ├── exp_s3_llm_ablation.py          # 72-case stressed intent-resolution ablation
│   ├── exp_s4_crash_consistency.py     # dm-flakey explicit write-error recovery & WAL checks
│   ├── exp_s4_sensitivity_sla.py       # Distance threshold tau, budget B, and live LLM SLA enforcement
│   └── exp_attribution_m5.py           # Kernel mount verification & optimizer/intent attribution matrix
├── scripts/                    # Paper figure generation (PDF outputs under outputs/figures/)
│   ├── generate_all_figures.py
│   ├── plot_motivation.py
│   ├── plot_workload_shift.py
│   ├── plot_cross_fs.py
│   ├── plot_intent_ablation.py
│   └── plot_sensitivity_fscrash.py
├── results/                    # Measured experimental JSON summaries & benchmark baseline outputs
│   ├── exp_s1_workload_shift.json
│   ├── exp_s2_cross_fs.json
│   ├── exp_s3_llm_72.json
│   ├── exp_s4_sens_crash.json
│   ├── exp_attribution_m5.json
│   └── rule_summary.json
├── intentbench/                # Frozen 72-case Intent Contract Benchmark harness (zero third-party deps)
├── data/                       # Benchmark cases, hashed inputs, and SHA-256 manifest
├── examples/                   # Example adapter scripts for intentbench
├── prompts/                    # Contract extraction system prompt
├── tests/                      # Unit tests for both AppTune and intentbench
│   ├── test_apptune.py
│   └── test_benchmark.py
├── DATASET.md                  # Full specification of the frozen 72-case Intent Contract Benchmark
├── LICENSE                     # MIT License
└── requirements.txt
```

## Quick Start

### 1. Environment & Unit Tests

`intentbench` uses only the Python standard library (`Python >= 3.9`). `apptune` search/surrogate modules and plotting scripts use `numpy`, `scipy`, and `matplotlib`:

```bash
git clone https://github.com/Paper-Open/AppTune.git
cd AppTune
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

### 2. Regenerate Paper Figures

All figure scripts read verified experimental summaries and write PDFs to `outputs/figures/`:

```bash
python3 scripts/generate_all_figures.py
```

Or specify a custom output directory:

```bash
python3 scripts/plot_cross_fs.py --out-dir outputs/figures
```

## Core AppTune Architecture

- **Application-Objective Resolver (`apptune/resolver.py`)**: Maps unstructured application descriptions, runtime telemetry, and block-level I/O observations to structured JSON contracts `{status, category, metric, direction, constraints}`, with explicit abstention (`status="abstain"`) for unsupported, underspecified, or conflicting goals, backed by `validate_semantic_grounding` and `propose_knob_prior`. Supports local GGUF inference via `LocalLLMClient` configured through environment variables:
  - `APPTUNE_LLM_BIN`: Path to `apptune_llm_server` binary
  - `APPTUNE_LLM_MODEL`: Path to GGUF model weights (e.g., `Qwen2.5-7B-Instruct`)
  - `APPTUNE_LLM_CPUS`: Optional comma-separated CPU core list for `taskset`
- **Safety & Policy Validator (`apptune/validator.py`)**: `SafetyValidator.default_ext4(...)` enforces kernel dirty-page ordering (`dirty_background_ratio < dirty_ratio`, writeback interval bounds), durability guards (`data=ordered`, write barriers enabled when durability-sensitive), and parsed runtime constraints (`commit_max`, `dirty_ratio_max`, `read_ahead_max`, `sync_durability`, `write_barriers`) prior to evaluating any configuration.
- **Intent-Scoped History Store & Tuners (`apptune/search.py`)**: `HistoryStore` partitions prior populations by `(intent, family)` and gates cross-task warm starting using cosine similarity over normalized workload/storage feature vectors `phi` with rejection threshold `tau` (`distance_threshold=0.2` by default). `HybridSurrogateTuner` combines Trust-Region Gaussian Process surrogate search (RBF kernel + Expected Improvement) with rule-repaired candidates, LLM priors, and historical elites; `DifferentialEvolutionTuner` provides population-based search over mixed discrete/continuous knobs.
- **Kernel Knob Driver (`apptune/knob_driver.py`)**: Applies and reads tunable file-system, virtual-memory, and block-layer knobs (`EXT4_KNOB_SPECS`, `XFS_KNOB_SPECS`, `F2FS_KNOB_SPECS`) via `sysfs`, `mount -o remount`, `sysctl`, and full `umount`/`mount` verification.

## Measured Linux Evaluation Summary (`results/`)

All Linux kernel experiments under `experiments/` support environment parameterization via `APPTUNE_WORK_DIR`, `APPTUNE_HDD_DIR`, `APPTUNE_RESULTS_DIR`, and `APPTUNE_BLOCK_DEV` (requiring root privileges, `fio`, `db_bench`, loop devices / `dmsetup`, and cgroups v2 on Linux).

Key verified results stored under `results/`:

- **Sequentially Shifting Workloads (`exp_s1_workload_shift.json`)**: Under unified `ops:max`, AppTune achieves `+36.10%` (`P1: SeqScan-4K`), `+9.96%` (`P2: Leaf32K-32W`, correctly rejecting misaligned sequential history with similarity `0.785`), `+46.13%` (`P3: SeqScan-8K`, matching stored sequential history), and `+6.93%` (`P4: Leaf32K-24W`, matching stored random-leaf history), whereas naive `Intent-Warm` drops to `-1.95%` on `P2` and `-2.88%` on `P4` due to negative transfer.
- **Cross-Filesystem & Device Generality (`exp_s2_cross_fs.json`)**: Evaluated across 9 `(backend, filesystem, workload)` pairs (`NVMe ext4`, `NVMe XFS`, `NVMe F2FS`, `HDD ext4`; sequential scans, 32-worker random B-tree leaf lookups, RocksDB `readseq`, P99 tail latency), reaching `99.90%` P99 reduction on `HDD_ext4` and `97.68%` P99 reduction on `NVMe_f2fs` (`s90 = 1.0–7.67` steps).
- **72-Case Intent-Resolution Stress Suite (`exp_s3_llm_72.json`)**: Across 6 strata (`S1`–`S6`, 12 cases each), `AppTune-7B` achieves `95.8%` exact contract accuracy (`95.0%` target binding, `100.0%` abstention accuracy, `100.0%` constraint exactness), outperforming `Rule` (`61.1%`), `LLM-AppOnly` (`56.9%`), and `LLM-NoFSKnow` (`65.3%`).
- **Crash Consistency, Sensitivity & Live LLM Constraints (`exp_s4_sens_crash.json`)**: Across 20 `dm-flakey` explicit write-error crash trials, `Default` and `AppTune` pass `20/20` mount replay, WAL integrity, checkpoint integrity, and acknowledged-write checks (`Unsafe-FS`: `0/20` checkpoint integrity; `Async-Control`: `0/20` acknowledged writes preserved). On live LLM SLA enforcement, `AppTune` satisfies all evaluated constraints (`2253/2253` validator checks) and halts tuning immediately on ambiguous abstain prompts.
- **Kernel Remount & Attribution Verification (`exp_attribution_m5.json`)**: Confirms Linux `ext4` rejects online `-o remount,data=writeback` (`rc=32`) while cold `umount` + `mount` succeeds (`rc=0`), and isolates optimizer vs. warm-start vs. intent-resolution contributions across `Cold-DE`, `Cold-BO`, `Cold-TRGP`, `Warm-DE`, `Warm-TRGP`, `AppTune-ManualZ`, and `AppTune-7B-E2E`.

## Frozen Intent Contract Benchmark (`intentbench`)

The original frozen 72-case Intent Contract Benchmark (`data/cases.json`, `data/inputs.json`, `data/manifest.json`) is preserved unmodified alongside `DATASET.md`.

Validate dataset hashes and reproduce the offline lexical baseline summary:

```bash
python3 -m intentbench validate-data
python3 -m intentbench run-rule --output outputs/rule_predictions.jsonl
python3 -m intentbench evaluate \
  --predictions outputs/rule_predictions.jsonl \
  --output outputs/rule_summary.json
```

Headline scores of the frozen rule baseline (`results/rule_summary.json`):

| Metric | Score | Exact Ratio |
| :--- | ---: | ---: |
| `target_binding` | `25.9%` | `14 / 54` |
| `abstain_status` | `94.4%` | `17 / 18` |
| `exact_contract` | `5.6%` | `4 / 72` |
| `exact_constraints` | `13.9%` | `10 / 72` |
| `objective_decision` | `43.1%` | `31 / 72` |
| `structural_pass` | `30.6%` | `22 / 72` |
| `valid_correct_abstention` | `44.4%` | `8 / 18` |

See [DATASET.md](DATASET.md) for the complete schema, six strata (`direct_single_goal`, `telemetry_grounded_goal`, `multi_constraint_composition`, `no_target_abstain`, `unsupported_metric_abstain`, `conflicting_goals_abstain`), and adapter evaluation instructions.

## License

Released under the [MIT License](LICENSE).
