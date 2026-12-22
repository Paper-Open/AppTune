"""Pre-evaluation Safety-Constrained Candidate Validation & Rule Compiler for AppTune."""
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class SafetyRule:
    name: str
    category: str  # 'fs_semantic', 'app_correctness', 'admin_policy', 'llm_extracted'
    check: Callable[[Dict[str, Any]], bool]
    repair: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    description: str = ""


class SafetyValidator:
    """Enforces V(c; R) = prod_{r in R} r(c) with deterministic repair and rejection tracking."""

    def __init__(self, rules: Optional[List[SafetyRule]] = None):
        self.rules: List[SafetyRule] = list(rules or [])
        self.stats = {
            "checked": 0,
            "repaired": 0,
            "rejected_safety": 0,
            "rejected_policy": 0,
        }

    @classmethod
    def default_ext4(cls, durability_sensitive: bool = True, expanded_space: bool = False,
                     llm_constraints: Optional[Dict[str, Any]] = None) -> "SafetyValidator":
        rules: List[SafetyRule] = []

        # 1. File-system semantic rules
        def check_dirty_order(c):
            return int(c["dirty_background_ratio"]) < int(c["dirty_ratio"])

        def repair_dirty_order(c):
            c2 = dict(c)
            if int(c2["dirty_background_ratio"]) >= int(c2["dirty_ratio"]):
                c2["dirty_background_ratio"] = max(1, int(c2["dirty_ratio"]) - 1)
            return c2

        rules.append(SafetyRule(
            name="dirty_ratio_ordering",
            category="fs_semantic",
            check=check_dirty_order,
            repair=repair_dirty_order,
            description="vm.dirty_background_ratio < vm.dirty_ratio",
        ))

        def check_writeback_expire(c):
            return int(c["dirty_writeback_centisecs"]) <= int(c["dirty_expire_centisecs"])

        def repair_writeback_expire(c):
            c2 = dict(c)
            if int(c2["dirty_writeback_centisecs"]) > int(c2["dirty_expire_centisecs"]):
                c2["dirty_writeback_centisecs"] = max(100, int(c2["dirty_expire_centisecs"]))
            return c2

        rules.append(SafetyRule(
            name="writeback_before_expire",
            category="fs_semantic",
            check=check_writeback_expire,
            repair=repair_writeback_expire,
            description="vm.dirty_writeback_centisecs <= vm.dirty_expire_centisecs",
        ))

        # 2. Application-level durability/correctness rules
        if durability_sensitive:
            rules.append(SafetyRule(
                name="require_barriers",
                category="app_correctness",
                check=lambda c: c.get("barrier", 1) == 1,
                repair=None,
                description="Write barriers must stay enabled for durable WAL/ACID workloads",
            ))
            rules.append(SafetyRule(
                name="require_ordered_data",
                category="app_correctness",
                check=lambda c: c.get("data_mode", "ordered") in ("ordered", "journal"),
                repair=None,
                description="Forbid data=writeback for durability-sensitive deployments",
            ))
            rules.append(SafetyRule(
                name="forbid_async_journal",
                category="app_correctness",
                check=lambda c: c.get("journal_async_commit", 0) == 0,
                repair=None,
                description="Forbid journal_async_commit without explicit admin waiver",
            ))

        # 3. Administrator policy bounds
        max_commit = 5
        max_dirty_ratio = 20
        max_dirty_bg = 10
        max_expire = 3000
        min_ra = 8
        max_ra = 1024

        # 4. Dynamic LLM-extracted constraints (closes Design.tex Section IV-C -> IV-E loop)
        if llm_constraints:
            if llm_constraints.get("sync_durability") is True or llm_constraints.get("write_barriers") is True:
                # Ensure durability rules are active even if caller didn't flag durability_sensitive
                if not durability_sensitive:
                    rules.append(SafetyRule("llm_require_barriers", "llm_extracted",
                                            lambda c: c.get("barrier", 1) == 1))
                    rules.append(SafetyRule("llm_require_ordered", "llm_extracted",
                                            lambda c: c.get("data_mode", "ordered") != "writeback"))
            if "commit_max" in llm_constraints and llm_constraints["commit_max"] is not None:
                cmax = int(llm_constraints["commit_max"])
                rules.append(SafetyRule(
                    name=f"llm_commit_max_{cmax}",
                    category="llm_extracted",
                    check=lambda c, m=cmax: int(c["commit"]) <= m,
                    repair=lambda c, m=cmax: {**c, "commit": min(int(c["commit"]), m)},
                    description=f"LLM-extracted commit <= {cmax}s",
                ))
            if "dirty_ratio_max" in llm_constraints and llm_constraints["dirty_ratio_max"] is not None:
                dmax = int(llm_constraints["dirty_ratio_max"])
                rules.append(SafetyRule(
                    name=f"llm_dirty_ratio_max_{dmax}",
                    category="llm_extracted",
                    check=lambda c, m=dmax: int(c["dirty_ratio"]) <= m,
                    repair=lambda c, m=dmax: {**c, "dirty_ratio": min(int(c["dirty_ratio"]), m),
                                              "dirty_background_ratio": min(int(c["dirty_background_ratio"]), max(1, m - 1))},
                    description=f"LLM-extracted dirty_ratio <= {dmax}%",
                ))
            if "read_ahead_max" in llm_constraints and llm_constraints["read_ahead_max"] is not None:
                rmax = int(llm_constraints["read_ahead_max"])
                rules.append(SafetyRule(
                    name=f"llm_ra_max_{rmax}",
                    category="llm_extracted",
                    check=lambda c, m=rmax: int(c["read_ahead_kb"]) <= m,
                    repair=lambda c, m=rmax: {**c, "read_ahead_kb": min(int(c["read_ahead_kb"]), m)},
                    description=f"LLM-extracted read_ahead_kb <= {rmax} KiB",
                ))

        bounds = {
            "commit": (1, max_commit),
            "dirty_background_ratio": (1, max_dirty_bg),
            "dirty_ratio": (5, max_dirty_ratio),
            "dirty_expire_centisecs": (100, max_expire),
            "dirty_writeback_centisecs": (100, 500),
            "read_ahead_kb": (min_ra, max_ra),
            "nr_requests": (32, 256),
        }

        for k, (lo, hi) in bounds.items():
            rules.append(SafetyRule(
                name=f"bound_{k}",
                category="admin_policy",
                check=lambda c, key=k, a=lo, b=hi: a <= int(c[key]) <= b if key in c else True,
                repair=lambda c, key=k, a=lo, b=hi: {**c, key: max(a, min(b, int(c[key])))} if key in c else c,
                description=f"{lo} <= {k} <= {hi}",
            ))

        return cls(rules)

    def validate_and_repair(self, cfg: Dict[str, Any], allow_repair: bool = True) -> Tuple[bool, Dict[str, Any], List[str]]:
        self.stats["checked"] += 1
        cur = dict(cfg)
        repaired_any = False

        # Pass 1: try repairs where defined
        for r in self.rules:
            if not r.check(cur):
                if allow_repair and r.repair is not None:
                    cur = r.repair(cur)
                    repaired_any = True

        # Pass 2: verify all rules hold after repair
        violations = [r for r in self.rules if not r.check(cur)]
        if violations:
            cats = {v.category for v in violations}
            if "admin_policy" in cats or "llm_extracted" in cats:
                self.stats["rejected_policy"] += 1
            else:
                self.stats["rejected_safety"] += 1
            return False, cur, [v.name for v in violations]

        if repaired_any:
            self.stats["repaired"] += 1
        return True, cur, []
