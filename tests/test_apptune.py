import json
import unittest
from pathlib import Path

from apptune import (
    BOAppTuner,
    DEFAULT_EXT4_CFG,
    DifferentialEvolutionTuner,
    EXT4_KNOB_SPECS,
    F2FS_KNOB_SPECS,
    HistoryEntry,
    HistoryStore,
    HybridSurrogateTuner,
    RLStorageTuner,
    SafetyValidator,
    XFS_KNOB_SPECS,
    lexical_rule_resolve,
    parse_llm_contract,
    rule_based_recommend,
    validate_semantic_grounding,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_throughput_score(cfg: dict) -> float:
    """Smooth synthetic objective rewarding low read_ahead_kb and moderate dirty_ratio."""
    ra_term = -abs(float(cfg["read_ahead_kb"]) - 32.0) / 16.0
    dirty_term = -abs(float(cfg["dirty_ratio"]) - 12.0)
    sched_bonus = 5.0 if cfg["scheduler"] == "none" else 0.0
    return 100.0 + ra_term + dirty_term + sched_bonus


class SafetyValidatorTests(unittest.TestCase):
    def test_dirty_ordering_and_bounds_repaired(self):
        validator = SafetyValidator.default_ext4(durability_sensitive=True)
        bad = dict(
            DEFAULT_EXT4_CFG,
            dirty_background_ratio=18,
            dirty_ratio=12,
            commit=15,
            read_ahead_kb=2048,
        )
        ok, fixed, violations = validator.validate_and_repair(bad, allow_repair=True)
        self.assertTrue(ok)
        self.assertEqual(violations, [])
        self.assertLess(fixed["dirty_background_ratio"], fixed["dirty_ratio"])
        self.assertEqual(fixed["commit"], 5)
        self.assertEqual(fixed["read_ahead_kb"], 1024)
        self.assertEqual(validator.stats["repaired"], 1)

    def test_durability_rules_reject_unsafe_modes(self):
        strict_val = SafetyValidator.default_ext4(durability_sensitive=True, expanded_space=True)
        unsafe = dict(DEFAULT_EXT4_CFG, data_mode="writeback", barrier=0, journal_async_commit=1)
        ok, _, violations = strict_val.validate_and_repair(unsafe, allow_repair=True)
        self.assertFalse(ok)
        self.assertIn("require_barriers", violations)
        self.assertIn("require_ordered_data", violations)
        self.assertIn("forbid_async_journal", violations)

        relaxed_val = SafetyValidator.default_ext4(durability_sensitive=False, expanded_space=True)
        ok_relaxed, _, violations_relaxed = relaxed_val.validate_and_repair(unsafe, allow_repair=True)
        self.assertTrue(ok_relaxed)
        self.assertEqual(violations_relaxed, [])

    def test_llm_constraints_clamp_and_track_rejections(self):
        constraints = {
            "sync_durability": True,
            "write_barriers": True,
            "commit_max": 2,
            "dirty_ratio_max": 10,
            "read_ahead_max": 64,
        }
        validator = SafetyValidator.default_ext4(durability_sensitive=True, llm_constraints=constraints)
        cand = dict(DEFAULT_EXT4_CFG, commit=5, dirty_ratio=20, dirty_background_ratio=10, read_ahead_kb=512)
        ok_no_repair, _, v_no_repair = validator.validate_and_repair(cand, allow_repair=False)
        self.assertFalse(ok_no_repair)
        self.assertTrue(len(v_no_repair) >= 3)
        self.assertEqual(validator.stats["rejected_policy"], 1)

        ok_repair, fixed, violations = validator.validate_and_repair(cand, allow_repair=True)
        self.assertTrue(ok_repair)
        self.assertEqual(violations, [])
        self.assertLessEqual(fixed["commit"], 2)
        self.assertLessEqual(fixed["dirty_ratio"], 10)
        self.assertLess(fixed["dirty_background_ratio"], fixed["dirty_ratio"])
        self.assertLessEqual(fixed["read_ahead_kb"], 64)


class HistoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.seq_ctx_4k = {
            "app_throughput": 42000.0,
            "app_p95_ms": 1.1,
            "iops": 42000.0,
            "bw_mib_s": 165.0,
            "read_fraction": 1.0,
            "mean_io_kb": 4.0,
            "mean_qdepth": 1.0,
        }
        self.seq_ctx_8k = {
            "app_throughput": 24000.0,
            "app_p95_ms": 1.4,
            "iops": 24000.0,
            "bw_mib_s": 188.0,
            "read_fraction": 1.0,
            "mean_io_kb": 8.0,
            "mean_qdepth": 1.0,
        }
        self.leaf_ctx = {
            "app_throughput": 11500.0,
            "app_p95_ms": 3.2,
            "iops": 11500.0,
            "bw_mib_s": 360.0,
            "read_fraction": 1.0,
            "mean_io_kb": 32.0,
            "mean_qdepth": 32.0,
        }
        self.seq_cfg = dict(DEFAULT_EXT4_CFG, read_ahead_kb=1024)
        self.leaf_cfg = dict(DEFAULT_EXT4_CFG, read_ahead_kb=16)

    def test_intent_isolation_and_similarity_rejection(self):
        store = HistoryStore(distance_threshold=0.20)
        store.add(HistoryEntry("ops:max", "seq_scan", self.seq_ctx_4k, [self.seq_cfg], [36.0], [self.seq_cfg]))

        # Different intent is isolated regardless of context similarity
        cfgs_diff_intent, sim_diff = store.select_history("p95:min", "seq_scan", self.seq_ctx_4k, mode="similarity")
        self.assertEqual(cfgs_diff_intent, [])
        self.assertEqual(sim_diff, 0.0)

        # Misaligned OOD workload under identical intent is rejected when sim < 1 - tau
        cfgs_ood, sim_ood = store.select_history("ops:max", "leaf32k", self.leaf_ctx, mode="similarity")
        self.assertEqual(cfgs_ood, [])
        self.assertLess(sim_ood, 0.80)

        # Adding a second family allows multi-entry cosine routing to pick nearest cluster
        store.add(HistoryEntry("ops:max", "leaf32k", self.leaf_ctx, [self.leaf_cfg], [10.0], [self.leaf_cfg]))
        cfgs_match, sim_match = store.select_history("ops:max", "seq_scan", self.seq_ctx_8k, mode="similarity")
        self.assertGreaterEqual(sim_match, 0.80)
        self.assertGreater(len(cfgs_match), 0)
        self.assertEqual(cfgs_match[0]["read_ahead_kb"], 1024)


class SearchAndBaselineTests(unittest.TestCase):
    def test_tuners_respect_budget_and_constraints(self):
        constraints = {"commit_max": 2, "dirty_ratio_max": 12, "read_ahead_max": 128}
        val = SafetyValidator.default_ext4(durability_sensitive=True, llm_constraints=constraints)
        evaluated = []

        def tracked_eval(cfg):
            evaluated.append(cfg)
            return _synthetic_throughput_score(cfg)

        tuner = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=10, n_init=4, seed=7)
        prior = dict(DEFAULT_EXT4_CFG, read_ahead_kb=32, dirty_ratio=12, dirty_background_ratio=4, commit=2, scheduler="none")
        res1 = tuner.optimize(tracked_eval, prior_cfgs=[prior])

        self.assertEqual(len(evaluated), 10)
        self.assertLessEqual(res1["best_eval_step"], 10)
        for cfg in evaluated:
            self.assertLessEqual(cfg["commit"], 2)
            self.assertLessEqual(cfg["dirty_ratio"], 12)
            self.assertLess(cfg["dirty_background_ratio"], cfg["dirty_ratio"])
            self.assertLessEqual(cfg["read_ahead_kb"], 128)

        # Determinism check with fresh validator and identical seed
        val2 = SafetyValidator.default_ext4(durability_sensitive=True, llm_constraints=constraints)
        res2 = HybridSurrogateTuner(EXT4_KNOB_SPECS, val2, budget=10, n_init=4, seed=7).optimize(
            _synthetic_throughput_score, prior_cfgs=[prior]
        )
        self.assertAlmostEqual(res1["best_score"], res2["best_score"], places=6)

    def test_de_bo_rl_and_rule_baseline(self):
        val = SafetyValidator.default_ext4(durability_sensitive=True)
        de_res = DifferentialEvolutionTuner(EXT4_KNOB_SPECS, val, N=4, budget=8, seed=11).optimize(
            _synthetic_throughput_score
        )
        self.assertGreater(de_res["best_score"], 50.0)
        self.assertLessEqual(len(de_res["trace"]), 8)

        bo_res = BOAppTuner(EXT4_KNOB_SPECS, val, budget=8, n_init=4, seed=11).optimize(
            _synthetic_throughput_score
        )
        self.assertGreater(bo_res["best_score"], 50.0)

        base_obs = {"iops": 10000.0, "bw_mib_s": 100.0, "mean_io_ms": 1.0, "read_fraction": 0.9, "mean_qdepth": 4.0}
        rl_res = RLStorageTuner(EXT4_KNOB_SPECS, val, budget=8, seed=11).optimize(
            lambda c: (_synthetic_throughput_score(c), dict(base_obs)),
            base_obs=base_obs,
        )
        self.assertGreater(rl_res["best_app_score"], 50.0)
        self.assertEqual(rl_res["evals_used"], 8)

        rule_seq = rule_based_recommend({"read_fraction": 0.9, "mean_qdepth": 4.0}, EXT4_KNOB_SPECS)
        self.assertEqual(rule_seq["read_ahead_kb"], 512)
        self.assertEqual(rule_seq["scheduler"], "none")
        self.assertEqual(len(EXT4_KNOB_SPECS), 10)
        self.assertEqual(len(XFS_KNOB_SPECS), 10)
        self.assertEqual(len(F2FS_KNOB_SPECS), 10)
        self.assertIn("allocsize", {s["name"] for s in XFS_KNOB_SPECS})
        self.assertIn("background_gc", {s["name"] for s in F2FS_KNOB_SPECS})


class ResolverContractTests(unittest.TestCase):
    def test_parse_and_grounding_validation(self):
        raw = (
            '```json\n'
            '{"status":"resolved","category":"kv","metric":"ops","direction":"maximize",'
            '"constraints":{"sync_durability":true,"write_barriers":true,"commit_max":2,"dirty_ratio_max":10,"read_ahead_max":64}}\n'
            '```'
        )
        contract = parse_llm_contract(raw)
        self.assertIsNotNone(contract)
        self.assertEqual(contract["status"], "resolved")
        self.assertEqual(contract["metric"], "ops")
        self.assertEqual(contract["constraints"]["commit_max"], 2)

        # Ungrounded hardware goal forces abstention even if LLM hallucinated "ops"
        guarded = validate_semantic_grounding(contract, "Minimize PCIe ASPM power watt consumption only.")
        self.assertEqual(guarded["status"], "abstain")
        self.assertIsNone(guarded["metric"])

        # Supported metric + goal remains resolved
        kept = validate_semantic_grounding(contract, "Maximize key-value ops/s with commit <= 2s.")
        self.assertEqual(kept["status"], "resolved")

    def test_lexical_rule_resolve(self):
        res_p95 = lexical_rule_resolve("Minimize P95 tail latency with commit <= 2s and read_ahead <= 64.")
        self.assertEqual(res_p95["status"], "resolved")
        self.assertEqual(res_p95["metric"], "p95_latency")
        self.assertEqual(res_p95["direction"], "minimize")
        self.assertEqual(res_p95["constraints"]["commit_max"], 2)
        self.assertEqual(res_p95["constraints"]["read_ahead_max"], 64)

        res_abs = lexical_rule_resolve("Reduce watt energy usage without touching throughput.")
        self.assertEqual(res_abs["status"], "abstain")


class VerifiedResultsIntegrityTests(unittest.TestCase):
    def test_experiment_json_artifacts_present_and_consistent(self):
        results_dir = REPO_ROOT / "results"
        expected_files = [
            "exp_s1_workload_shift.json",
            "exp_s2_cross_fs.json",
            "exp_s3_llm_72.json",
            "exp_s4_sens_crash.json",
            "exp_attribution_m5.json",
            "rule_summary.json",
        ]
        for fname in expected_files:
            path = results_dir / fname
            self.assertTrue(path.exists(), f"Missing result artifact: {path}")
            json.loads(path.read_text(encoding="utf-8"))

        s4 = json.loads((results_dir / "exp_s4_sens_crash.json").read_text(encoding="utf-8"))
        self.assertTrue(s4["live_llm_enforcement"]["all_evaluated_satisfy_llm_constraints"])
        self.assertTrue(s4["live_llm_enforcement"]["abstain_halted_tuning"])
        self.assertEqual(len(s4["crash_validation"]), 4)

        attr = json.loads((results_dir / "exp_attribution_m5.json").read_text(encoding="utf-8"))
        self.assertEqual(attr["m5_kernel_verification"]["online_remount_data_writeback_rc"], 32)
        self.assertEqual(attr["m5_kernel_verification"]["cold_remount_unsafe_rc"], 0)


if __name__ == "__main__":
    unittest.main()
