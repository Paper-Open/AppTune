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
├── results/                    # Frozen intentbench baseline summary output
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

### Environment & Unit Tests

`intentbench` uses only the Python standard library (`Python >= 3.9`). `apptune` search/surrogate modules and experiment scripts use `numpy` and `scipy`:

```bash
git clone https://github.com/Paper-Open/AppTune.git
cd AppTune
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

## Core AppTune Architecture

- **Application-Objective Resolver (`apptune/resolver.py`)**: Maps unstructured application descriptions, runtime telemetry, and block-level I/O observations to structured JSON contracts `{status, category, metric, direction, constraints}`, with explicit abstention (`status="abstain"`) for unsupported, underspecified, or conflicting goals, backed by `validate_semantic_grounding` and `propose_knob_prior`. Supports local GGUF inference via `LocalLLMClient` configured through environment variables:
  - `APPTUNE_LLM_BIN`: Path to `apptune_llm_server` binary
  - `APPTUNE_LLM_MODEL`: Path to GGUF model weights (e.g., `Qwen2.5-7B-Instruct`)
  - `APPTUNE_LLM_CPUS`: Optional comma-separated CPU core list for `taskset`
- **Safety & Policy Validator (`apptune/validator.py`)**: `SafetyValidator.default_ext4(...)` enforces kernel dirty-page ordering (`dirty_background_ratio < dirty_ratio`, writeback interval bounds), durability guards (`data=ordered`, write barriers enabled when durability-sensitive), and parsed runtime constraints (`commit_max`, `dirty_ratio_max`, `read_ahead_max`, `sync_durability`, `write_barriers`) prior to evaluating any configuration.
- **Intent-Scoped History Store & Tuners (`apptune/search.py`)**: `HistoryStore` partitions prior populations by `(intent, family)` and gates cross-task warm starting using cosine similarity over normalized workload/storage feature vectors `phi` with rejection threshold `tau` (`distance_threshold=0.2` by default). `HybridSurrogateTuner` combines Trust-Region Gaussian Process surrogate search (RBF kernel + Expected Improvement) with rule-repaired candidates, LLM priors, and historical elites; `DifferentialEvolutionTuner` provides population-based search over mixed discrete/continuous knobs.
- **Kernel Knob Driver (`apptune/knob_driver.py`)**: Applies and reads tunable file-system, virtual-memory, and block-layer knobs (`EXT4_KNOB_SPECS`, `XFS_KNOB_SPECS`, `F2FS_KNOB_SPECS`) via `sysfs`, `mount -o remount`, `sysctl`, and full `umount`/`mount` verification.

## Reproducible Linux Evaluation Scripts (`experiments/`)

All Linux kernel evaluation scripts under `experiments/` support environment parameterization via `APPTUNE_WORK_DIR`, `APPTUNE_HDD_DIR`, `APPTUNE_RESULTS_DIR`, and `APPTUNE_BLOCK_DEV` (requiring root privileges, `fio`, `db_bench`, loop devices / `dmsetup`, and cgroups v2 on Linux). Outputs are written as JSON files to `APPTUNE_RESULTS_DIR` (`results/` by default):

- `experiments/exp_s1_workload_shift.py`: Sequentially shifting workloads (`SeqScan-4K -> Leaf32K-32W -> SeqScan-8K -> Leaf32K-24W`) evaluating history reuse and negative-transfer rejection.
- `experiments/exp_s2_cross_fs.py`: Cross-filesystem and device evaluation across NVMe (`ext4`, `XFS`, `F2FS`) and HDD (`ext4`).
- `experiments/exp_s3_llm_ablation.py`: 72-case, 6-stratum intent-resolution stress ablation (`Rule`, `LLM-AppOnly`, `LLM-NoFSKnow`, `AppTune-7B`).
- `experiments/exp_s4_crash_consistency.py`: `dm-flakey` explicit write-error injection and WAL/checkpoint recovery verification.
- `experiments/exp_s4_sensitivity_sla.py`: Threshold `tau` sensitivity, evaluation budget `B` sweep, and live 7B LLM constraint/abstention enforcement.
- `experiments/exp_attribution_m5.py`: Linux `ext4` remount vs. cold-remount kernel verification and optimizer/warm-start/LLM attribution matrix.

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
