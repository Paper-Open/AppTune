"""Application-Conditioned Context Clustering and Hybrid Surrogate Trust-Region / DE Search."""
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.special import erf
from scipy.stats import rankdata


NUMERIC_CONTEXT_KEYS = [
    "app_throughput",
    "app_p95_ms",
    "iops",
    "bw_mib_s",
    "read_fraction",
    "mean_io_kb",
    "mean_qdepth",
]


@dataclass
class HistoryEntry:
    intent: str
    family: str
    context: Dict[str, float]
    population: List[Dict[str, Any]]
    scores: List[float]
    elites: List[Dict[str, Any]]


class HistoryStore:
    """Hierarchical intent-partitioned historical state store with cosine clustering."""

    def __init__(self, distance_threshold: float = 0.2):
        self.distance_threshold = distance_threshold
        self.entries: List[HistoryEntry] = []

    def _families(self, intent: str) -> List[str]:
        return sorted({e.family for e in self.entries if e.intent == intent})

    def encode_phi(self, context: Dict[str, float], family: str, intent: str,
                   stats_mean: np.ndarray, stats_std: np.ndarray,
                   known_families: List[str]) -> np.ndarray:
        raw = np.array([float(context.get(k, 0.0)) for k in NUMERIC_CONTEXT_KEYS], dtype=float)
        raw_log = np.sign(raw) * np.log1p(np.abs(raw))
        # Apply a 10% scale floor so near-constant telemetry noise (e.g. read_fraction=1.0) cannot blow up z-scores
        safe_std = np.maximum(stats_std, 0.10 * np.maximum(1.0, np.abs(stats_mean)))
        norm = (raw_log - stats_mean) / safe_std
        onehot = np.array([1.5 if family == f else 0.0 for f in known_families], dtype=float)
        # Note: if family is unseen (OOD), onehot is all zeros cleanly falling back to numeric context
        vec = np.concatenate([norm, onehot])
        nrm = np.linalg.norm(vec)
        return vec / nrm if nrm > 1e-12 else vec

    @staticmethod
    def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def select_history(self, intent: str, family: str, context: Dict[str, float],
                       mode: str = "similarity") -> Tuple[List[Dict[str, Any]], float]:
        """Select historical population according to mode: cold, intent, family, similarity."""
        if mode == "cold" or not self.entries:
            return [], 0.0

        if mode == "family":
            cand = [e for e in self.entries if e.family == family]
            if not cand:
                return [], 0.0
            merged = []
            for e in cand[-2:]:
                merged.extend(e.elites)
                merged.extend(e.population)
            return merged, 1.0

        same_intent = [e for e in self.entries if e.intent == intent]
        if not same_intent:
            return [], 0.0

        def _interleave(cands):
            pools = [list(e.elites) + list(e.population) for e in cands]
            merged = []
            max_len = max((len(p) for p in pools), default=0)
            for idx in range(max_len):
                for p in pools:
                    if idx < len(p):
                        merged.append(p[idx])
            return merged

        if mode == "intent":
            return _interleave(same_intent[-3:]), 1.0

        # mode == "similarity"
        known_fams = self._families(intent)
        raw_mat = np.array([[float(e.context.get(k, 0.0)) for k in NUMERIC_CONTEXT_KEYS] for e in same_intent])
        mat = np.sign(raw_mat) * np.log1p(np.abs(raw_mat))
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        vecs = np.array([self.encode_phi(e.context, e.family, intent, mean, std, known_fams) for e in same_intent])
        qvec = self.encode_phi(context, family, intent, mean, std, known_fams)

        if len(same_intent) == 1:
            e0 = same_intent[0]
            q_raw = np.array([float(context.get(k, 0.0)) for k in NUMERIC_CONTEXT_KEYS], dtype=float)
            e_raw = np.array([float(e0.context.get(k, 0.0)) for k in NUMERIC_CONTEXT_KEYS], dtype=float)
            denom = np.maximum(1e-3, np.maximum(np.abs(q_raw), np.abs(e_raw)))
            rel_diff = np.abs(q_raw - e_raw) / denom
            fam_pen = 0.0 if family == e0.family else 1.0
            dist = float(np.sqrt((np.sum(rel_diff ** 2) + fam_pen ** 2) / (len(NUMERIC_CONTEXT_KEYS) + 1.0)))
            sim = max(0.0, 1.0 - dist)
            if sim < 1.0 - self.distance_threshold:
                return [], sim
            merged = list(e0.elites) + list(e0.population)
            return merged, sim

        # Average-linkage hierarchical clustering with cosine distance
        dists = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                dists.append(max(0.0, 1.0 - self.cosine_sim(vecs[i], vecs[j])))
        Z = linkage(np.array(dists), method="average")
        labels = fcluster(Z, t=self.distance_threshold, criterion="distance")

        best_label = None
        best_sim = -1.0
        for cid in sorted(set(labels)):
            idxs = [i for i, lbl in enumerate(labels) if lbl == cid]
            centroid = vecs[idxs].mean(axis=0)
            sim = self.cosine_sim(qvec, centroid)
            if sim > best_sim:
                best_sim = sim
                best_label = cid

        if best_sim < 1.0 - self.distance_threshold:
            return [], best_sim

        selected = [same_intent[i] for i, lbl in enumerate(labels) if lbl == best_label]
        return _interleave(selected), best_sim

    def add(self, entry: HistoryEntry):
        self.entries.append(entry)


class DifferentialEvolutionTuner:
    """Algorithm 1: Application-Conditioned DE/rand/1/bin with pre-evaluation validation & caching."""

    def __init__(self, knob_specs: List[Dict[str, Any]], validator,
                 N: int = 10, F: float = 0.5, CR: float = 0.9, budget: int = 50,
                 seed: int = 42):
        self.knob_specs = knob_specs
        self.dim = len(knob_specs)
        self.validator = validator
        self.N = N
        self.F = F
        self.CR = CR
        self.budget = budget
        self.rng = np.random.default_rng(seed)

    def encode(self, cfg: Dict[str, Any]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=float)
        for i, s in enumerate(self.knob_specs):
            val = cfg[s["name"]]
            if s["type"] == "int":
                lo, hi = s["low"], s["high"]
                if s.get("scale") == "log2":
                    llo, lhi = np.log2(max(1, lo)), np.log2(max(2, hi))
                    vec[i] = (np.log2(max(1, float(val))) - llo) / max(1e-9, lhi - llo)
                else:
                    vec[i] = (float(val) - lo) / max(1, hi - lo)
            else:
                choices = s["choices"]
                idx = choices.index(val) if val in choices else 0
                vec[i] = (idx + 0.5) / len(choices)
        return np.clip(vec, 0.0, 1.0)

    def decode(self, vec: np.ndarray) -> Dict[str, Any]:
        vec = np.clip(vec, 0.0, 1.0)
        cfg: Dict[str, Any] = {}
        for i, s in enumerate(self.knob_specs):
            if s["type"] == "int":
                lo, hi = s["low"], s["high"]
                if s.get("scale") == "log2":
                    llo, lhi = np.log2(max(1, lo)), np.log2(max(2, hi))
                    cfg[s["name"]] = int(round(2.0 ** (llo + vec[i] * (lhi - llo))))
                else:
                    cfg[s["name"]] = int(round(lo + vec[i] * (hi - lo)))
            else:
                choices = s["choices"]
                idx = min(len(choices) - 1, int(vec[i] * len(choices)))
                cfg[s["name"]] = choices[idx]
        return cfg

    @staticmethod
    def cfg_key(cfg: Dict[str, Any]) -> Tuple[Tuple[str, Any], ...]:
        return tuple(sorted(cfg.items()))

    def _sample_safe_cfg(self) -> Dict[str, Any]:
        for _ in range(200):
            vec = self.rng.uniform(0.0, 1.0, size=self.dim)
            raw = self.decode(vec)
            ok, fixed, _ = self.validator.validate_and_repair(raw, allow_repair=True)
            if ok:
                return fixed
        raise RuntimeError("Unable to sample valid configuration from safe space")

    def optimize(self, evaluate_fn: Callable[[Dict[str, Any]], float],
                 history_cfgs: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        pop_cfgs: List[Dict[str, Any]] = []
        seen_init = set()
        if history_cfgs:
            for c in history_cfgs:
                ok, fixed, _ = self.validator.validate_and_repair(c, allow_repair=True)
                if ok:
                    k = self.cfg_key(fixed)
                    if k not in seen_init:
                        seen_init.add(k)
                        pop_cfgs.append(fixed)
                        if len(pop_cfgs) >= self.N:
                            break

        if len(pop_cfgs) < self.N:
            need = self.N - len(pop_cfgs)
            # Stratified Latin Hypercube initial coverage for cold-start slots
            lhs = np.zeros((need, self.dim), dtype=float)
            for d in range(self.dim):
                perm = self.rng.permutation(need)
                lhs[:, d] = (perm + self.rng.uniform(0.0, 1.0, size=need)) / max(1, need)
            for row in lhs:
                ok, fixed, _ = self.validator.validate_and_repair(self.decode(row), allow_repair=True)
                if ok and self.cfg_key(fixed) not in seen_init:
                    seen_init.add(self.cfg_key(fixed))
                    pop_cfgs.append(fixed)
                    if len(pop_cfgs) >= self.N:
                        break
        while len(pop_cfgs) < self.N:
            c = self._sample_safe_cfg()
            k = self.cfg_key(c)
            if k not in seen_init:
                seen_init.add(k)
                pop_cfgs.append(c)

        pop_vecs = [self.encode(c) for c in pop_cfgs]
        eval_cache: Dict[Tuple[Tuple[str, Any], ...], float] = {}
        trace: List[Dict[str, Any]] = []
        b = 0

        def eval_one(c: Dict[str, Any]) -> float:
            nonlocal b
            k = self.cfg_key(c)
            if k in eval_cache:
                return eval_cache[k]
            b += 1
            score = float(evaluate_fn(c))
            eval_cache[k] = score
            trace.append({"eval_step": b, "cfg": dict(c), "score": score})
            return score

        scores = [eval_one(c) for c in pop_cfgs]

        while b < self.budget:
            b0 = b
            for i in range(self.N):
                if b >= self.budget:
                    break
                idxs = [j for j in range(self.N) if j != i]
                a_i, b_i, c_i = self.rng.choice(idxs, size=3, replace=False)
                mutant = np.clip(pop_vecs[a_i] + self.F * (pop_vecs[b_i] - pop_vecs[c_i]), 0.0, 1.0)
                j_rand = int(self.rng.integers(0, self.dim))
                trial = np.array([
                    mutant[d] if (self.rng.random() < self.CR or d == j_rand) else pop_vecs[i][d]
                    for d in range(self.dim)
                ])
                cand_raw = self.decode(trial)
                ok, cand_safe, _ = self.validator.validate_and_repair(cand_raw, allow_repair=True)
                if not ok:
                    continue
                k = self.cfg_key(cand_safe)
                if k in eval_cache:
                    # Try one local perturbation so duplicate projections don't stall progress
                    pert = np.clip(trial + self.rng.normal(0.0, 0.15, size=self.dim), 0.0, 1.0)
                    ok2, cand2, _ = self.validator.validate_and_repair(self.decode(pert), allow_repair=True)
                    if ok2 and self.cfg_key(cand2) not in eval_cache:
                        cand_safe = cand2
                    else:
                        continue
                su = eval_one(cand_safe)
                if su > scores[i]:
                    pop_cfgs[i] = cand_safe
                    pop_vecs[i] = self.encode(cand_safe)
                    scores[i] = su
            if b == b0:
                break

        best_idx = int(np.argmax(scores))
        order = np.argsort(scores)[::-1]
        elites = [pop_cfgs[int(idx)] for idx in order[:3]]
        best_step = min(t["eval_step"] for t in trace if t["score"] == max(t2["score"] for t2 in trace))
        return {
            "best_cfg": pop_cfgs[best_idx],
            "best_score": scores[best_idx],
            "best_eval_step": best_step,
            "evals_used": b,
            "population": pop_cfgs,
            "scores": scores,
            "elites": elites,
            "trace": trace,
            "validator_stats": dict(self.validator.stats),
        }



def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


class HybridSurrogateTuner:
    """AppTune 2.0 Hybrid Search: 1-Shot LLM/History Anchor + Contrast LHS + Ordinary-Kriging ARD GP + Zoomed Coordinate Trust-Region."""

    def __init__(self, specs: List[Dict[str, Any]], validator, budget: int = 14, n_init: int = 4, seed: int = 42):
        self.specs = specs
        self.validator = validator
        self.budget = budget
        self.n_init = min(n_init, budget)
        self.dim = len(specs)
        self.rng = np.random.default_rng(seed)

    def encode(self, cfg: Dict[str, Any]) -> np.ndarray:
        x = np.zeros(self.dim, dtype=float)
        for i, s in enumerate(self.specs):
            v = cfg[s["name"]]
            if s["type"] == "cat":
                idx = s["choices"].index(v) if v in s["choices"] else 0
                x[i] = (idx + 0.5) / len(s["choices"])
            elif s.get("scale") == "log2":
                lo, hi = math.log2(s["low"]), math.log2(s["high"])
                x[i] = (math.log2(max(s["low"], float(v))) - lo) / max(1e-9, hi - lo)
            else:
                x[i] = (float(v) - s["low"]) / max(1e-9, s["high"] - s["low"])
        return np.clip(x, 0.0, 1.0)

    def decode(self, x: np.ndarray) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {}
        x = np.clip(x, 0.0, 1.0)
        for i, s in enumerate(self.specs):
            u = float(x[i])
            if s["type"] == "cat":
                idx = min(len(s["choices"]) - 1, int(math.floor(u * len(s["choices"]))))
                cfg[s["name"]] = s["choices"][idx]
            elif s.get("scale") == "log2":
                lo, hi = math.log2(s["low"]), math.log2(s["high"])
                val = int(round(2.0 ** (lo + u * (hi - lo))))
                cfg[s["name"]] = max(s["low"], min(s["high"], val))
            else:
                val = int(round(s["low"] + u * (s["high"] - s["low"])))
                cfg[s["name"]] = max(s["low"], min(s["high"], val))
        return cfg

    def _safe_eval_candidate(
        self, x_raw: np.ndarray, evaluate_fn: Callable[[Dict[str, Any]], float],
        eval_idx: int, X_obs: list, y_obs: list, pop_cfgs: list, trace: list, seen_sigs: set,
    ) -> Optional[float]:
        cand_cfg = self.decode(x_raw)
        ok, safe_cfg, _ = self.validator.validate_and_repair(cand_cfg, allow_repair=True)
        if not ok:
            return None
        sig = tuple((s["name"], safe_cfg[s["name"]]) for s in self.specs)
        x_safe = self.encode(safe_cfg)
        if sig in seen_sigs and eval_idx >= self.n_init:
            for _ in range(12):
                j = int(self.rng.integers(0, self.dim))
                x_alt = x_safe.copy()
                if self.specs[j]["type"] == "cat":
                    k = len(self.specs[j]["choices"])
                    x_alt[j] = (int(self.rng.integers(0, k)) + 0.5) / k
                else:
                    x_alt[j] = float(np.clip(x_alt[j] + self.rng.choice([-0.18, 0.18]), 0.0, 1.0))
                ok_a, alt_cfg, _ = self.validator.validate_and_repair(self.decode(x_alt), allow_repair=True)
                if not ok_a:
                    continue
                alt_sig = tuple((s["name"], alt_cfg[s["name"]]) for s in self.specs)
                if alt_sig not in seen_sigs:
                    safe_cfg = alt_cfg
                    x_safe = self.encode(safe_cfg)
                    sig = alt_sig
                    break
        seen_sigs.add(sig)
        score = float(evaluate_fn(safe_cfg))
        X_obs.append(x_safe)
        y_obs.append(score)
        pop_cfgs.append(safe_cfg)
        trace.append({"eval_step": eval_idx + 1, "score": score, "cfg": safe_cfg})
        return score

    def _maximin_lhs(self, k: int, existing_X: Optional[List[np.ndarray]] = None) -> List[np.ndarray]:
        if k <= 0:
            return []
        bands = [(0.06, 0.18), (0.28, 0.44), (0.56, 0.72), (0.84, 0.98)]
        centers = [0.12, 0.36, 0.64, 0.91]
        avail_per_dim: List[List[int]] = []
        for d_i in range(self.dim):
            used = set()
            for ax in (existing_X or []):
                nearest_b = int(np.argmin([abs(float(ax[d_i]) - c) for c in centers]))
                used.add(nearest_b)
            rem = [b for b in range(4) if b not in used]
            while len(rem) < k:
                rem.extend(list(self.rng.permutation(4)))
            avail_per_dim.append(rem)

        best_vecs, best_d = None, -1.0
        for _ in range(40):
            cols = []
            for d_i in range(self.dim):
                uniq_rem = avail_per_dim[d_i][:k]
                perm = self.rng.permutation(uniq_rem)
                vals = [float(self.rng.uniform(bands[int(p)][0], bands[int(p)][1])) for p in perm]
                cols.append(vals)
            vecs = [np.array([cols[d_i][r] for d_i in range(self.dim)], dtype=float) for r in range(k)]
            pool = vecs + (list(existing_X) if existing_X else [])
            min_d = 1e9
            for i in range(len(vecs)):
                for j in range(i + 1, len(pool)):
                    dist = float(np.linalg.norm(vecs[i] - pool[j]))
                    if dist < min_d:
                        min_d = dist
            if min_d > best_d:
                best_d = min_d
                best_vecs = vecs
        return best_vecs

    def _compute_ard_weights(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        n = len(y)
        base_scale = np.array([0.50 if s["type"] == "cat" else 1.0 for s in self.specs], dtype=float)
        if n < 4 or np.std(y) < 1e-8:
            return base_scale
        yr = rankdata(y)
        y_var = float(np.var(y))
        ym = float(np.mean(y))
        corrs = np.zeros(self.dim, dtype=float)
        for j, sp_j in enumerate(self.specs):
            xj = X[:, j]
            if np.std(xj) < 1e-8:
                continue
            if sp_j["type"] == "cat":
                if n < 7:
                    # Wait until n>=7 to infer categorical ARD so n=4..6 never conflates scheduler with readahead
                    corrs[j] = 0.0
                else:
                    ss_between = 0.0
                    for grp in np.unique(np.round(xj, 4)):
                        mask = np.abs(xj - grp) < 1e-3
                        cnt = int(np.sum(mask))
                        if cnt > 0:
                            ss_between += cnt * ((float(np.mean(y[mask])) - ym) ** 2)
                    corrs[j] = min(1.0, math.sqrt(max(0.0, ss_between / max(1e-12, n * y_var))))
            else:
                xr = rankdata(xj)
                c_r = float(np.corrcoef(xr, yr)[0, 1]) if np.std(xr) > 1e-8 else 0.0
                c_p = float(np.corrcoef(xj, y)[0, 1])
                corrs[j] = max(abs(c_r), abs(c_p)) if not (np.isnan(c_r) or np.isnan(c_p)) else 0.0
        raw_w = 0.5 + 1.5 * corrs
        rms_w = raw_w / math.sqrt(float(np.mean(raw_w ** 2)))
        alpha_cont = min(1.0, 0.55 + 0.45 * max(0.0, (n - 4) / 4.0))
        alpha_cat = min(1.0, max(0.0, (n - 6) / 6.0))
        is_cat = np.array([s["type"] == "cat" for s in self.specs], dtype=bool)
        alphas = np.where(is_cat, alpha_cat, alpha_cont)
        w = (1.0 - alphas) * 1.0 + alphas * rms_w
        w = w / math.sqrt(float(np.mean(w ** 2)))
        blend = min(1.0, max(0.0, (n - 7) / 5.0))
        eff_scale = (1.0 - blend) * base_scale + blend * np.where(base_scale < 1.0, 0.70, 1.0)
        return w * eff_scale

    def _fit_ok_gp(self, X: np.ndarray, y: np.ndarray, cand: np.ndarray, ls: float):
        w = self._compute_ard_weights(X, y)
        Xw = X * w[None, :]
        Cw = cand * w[None, :]
        n = len(X)
        y_mean = float(np.mean(y))
        y_std = max(1e-6, float(np.std(y)))
        yn = (y - y_mean) / y_std

        d2_xx = np.sum((Xw[:, None, :] - Xw[None, :, :]) ** 2, axis=-1)
        K = np.exp(-0.5 * d2_xx / (ls * ls)) + 0.03 * np.eye(n)
        L = np.linalg.cholesky(K)
        ones = np.ones(n, dtype=float)
        k_inv_y = np.linalg.solve(L.T, np.linalg.solve(L, yn))
        k_inv_1 = np.linalg.solve(L.T, np.linalg.solve(L, ones))
        denom = max(1e-9, float(np.dot(ones, k_inv_1)))
        beta0 = float(np.dot(ones, k_inv_y)) / denom
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, yn - beta0 * ones))

        d2_cx = np.sum((Cw[:, None, :] - Xw[None, :, :]) ** 2, axis=-1)
        K_star = np.exp(-0.5 * d2_cx / (ls * ls))
        mu_n = beta0 + K_star @ alpha
        V = np.linalg.solve(L, K_star.T)
        u_term = 1.0 - (K_star @ k_inv_1)
        var_n = np.maximum(1e-9, 1.0 - np.sum(V * V, axis=0) + (u_term * u_term) / denom)
        return y_mean + y_std * mu_n, y_std * np.sqrt(var_n)

    def _build_global_candidates(self, x_best: np.ndarray) -> np.ndarray:
        cands = [self.rng.uniform(0.0, 1.0, size=self.dim) for _ in range(192)]
        for _ in range(192):
            cand = x_best.copy()
            dims = self.rng.choice(self.dim, size=min(2, self.dim), replace=False)
            for j in dims:
                if self.specs[j]["type"] == "cat":
                    k = len(self.specs[j]["choices"])
                    cand[j] = (int(self.rng.integers(0, k)) + 0.5) / k
                else:
                    cand[j] = float(np.clip(cand[j] + self.rng.normal(0.0, 0.22), 0.0, 1.0))
            cands.append(cand)
        cands.extend(self._one_knob_scans(x_best))
        return np.array(cands, dtype=float)

    def _one_knob_scans(self, x_best: np.ndarray) -> List[np.ndarray]:
        cands = []
        for j, sp_j in enumerate(self.specs):
            u0 = float(x_best[j])
            if sp_j["type"] == "cat":
                k = len(sp_j["choices"])
                for idx in range(k):
                    cand = x_best.copy()
                    cand[j] = (idx + 0.5) / k
                    cands.append(cand)
            elif sp_j.get("scale") == "log2":
                anchors = [0.0, 0.083, 0.105, 0.129, 0.143, 0.165, 0.19, 0.226, 0.286, 0.429, 0.571, 0.714, 0.785, 0.857, 0.93, 1.0]
                for u_g in anchors:
                    if abs(u_g - u0) <= 0.36:
                        cand = x_best.copy()
                        cand[j] = u_g
                        cands.append(cand)
            else:
                # Bounded Trust-Region shifts on linear int knobs prevent d=1.0 boundary hijack
                for delta in (-0.22, -0.12, -0.06, 0.06, 0.12, 0.22):
                    cand = x_best.copy()
                    cand[j] = float(np.clip(u0 + delta, 0.0, 1.0))
                    cands.append(cand)
        return cands

    def _build_local_tr_candidates(self, x_best: np.ndarray) -> np.ndarray:
        cands = self._one_knob_scans(x_best)
        for _ in range(320):
            cand = x_best.copy()
            dims = self.rng.choice(self.dim, size=min(2, self.dim), replace=False)
            for j in dims:
                if self.specs[j]["type"] == "cat":
                    k = len(self.specs[j]["choices"])
                    cand[j] = (int(self.rng.integers(0, k)) + 0.5) / k
                elif self.specs[j].get("scale") == "log2":
                    cand[j] = float(np.clip(cand[j] + self.rng.normal(0.0, 0.10), 0.0, 1.0))
                else:
                    cand[j] = float(np.clip(cand[j] + self.rng.normal(0.0, 0.14), 0.0, 1.0))
            cands.append(cand)
        return np.array(cands, dtype=float)

    def _dominant_adjacent_probe(self, X: np.ndarray, y: np.ndarray, x_best: np.ndarray, seen_sigs: set) -> Optional[np.ndarray]:
        if len(y) < 4 or np.std(y) < 1e-8:
            return None
        yr = rankdata(y)
        best_j, best_c = None, 0.0
        for j, sp_j in enumerate(self.specs):
            if sp_j["type"] == "cat" or np.std(X[:, j]) < 1e-8:
                continue
            xr = rankdata(X[:, j])
            c_r = abs(float(np.corrcoef(xr, yr)[0, 1])) if np.std(xr) > 1e-8 else 0.0
            c_p = abs(float(np.corrcoef(X[:, j], y)[0, 1]))
            c = max(c_r, c_p) if not (np.isnan(c_r) or np.isnan(c_p)) else 0.0
            if c > best_c:
                best_c, best_j = c, j
        if best_j is None or best_c < 0.65:
            return None
        u0 = float(x_best[best_j])
        is_log2 = self.specs[best_j].get("scale") == "log2"
        step_dn = 0.143 if (is_log2 or u0 > 0.80) else 0.060
        for cand_u in (max(0.0, u0 - step_dn), min(1.0, u0 + step_dn)):
            if abs(cand_u - u0) < 0.03:
                continue
            cand = x_best.copy()
            cand[best_j] = cand_u
            ok, s_cfg, _ = self.validator.validate_and_repair(self.decode(cand), allow_repair=True)
            if ok:
                sig = tuple((s["name"], s_cfg[s["name"]]) for s in self.specs)
                if sig not in seen_sigs:
                    return self.encode(s_cfg)
        return None

    def _unseen_scheduler_probe(self, X: np.ndarray, x_best: np.ndarray, seen_sigs: set) -> Optional[np.ndarray]:
        sch_idx = next((i for i, s in enumerate(self.specs) if s["name"] == "scheduler"), None)
        if sch_idx is None:
            return None
        cont_idx = [i for i, s in enumerate(self.specs) if s["type"] != "cat"]
        sp_j = self.specs[sch_idx]
        tested_near = set()
        for row in X:
            cont_d = float(np.linalg.norm(row[cont_idx] - x_best[cont_idx])) if cont_idx else 0.0
            if cont_d <= 0.35:
                idx_r = min(len(sp_j["choices"]) - 1, int(np.floor(float(row[sch_idx]) * len(sp_j["choices"]))))
                tested_near.add(sp_j["choices"][idx_r])
        for c_idx, ch in enumerate(sp_j["choices"]):
            if ch not in tested_near:
                cand = x_best.copy()
                cand[sch_idx] = (c_idx + 0.5) / len(sp_j["choices"])
                ok, s_cfg, _ = self.validator.validate_and_repair(self.decode(cand), allow_repair=True)
                if ok:
                    sig = tuple((s["name"], s_cfg[s["name"]]) for s in self.specs)
                    if sig not in seen_sigs:
                        return self.encode(s_cfg)
        return None

    def optimize(
        self,
        evaluate_fn: Callable[[Dict[str, Any]], float],
        history_cfgs: Optional[List[Dict[str, Any]]] = None,
        prior_cfgs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        X_obs: List[np.ndarray] = []
        y_obs: List[float] = []
        pop_cfgs: List[Dict[str, Any]] = []
        trace: List[Dict[str, Any]] = []
        seen_sigs: set = set()

        # Init population prioritization: when both history and LLM prior exist, interleave top elite + LLM prior + LHS contrast
        init_anchors: List[np.ndarray] = []
        if prior_cfgs and history_cfgs:
            ordered_lists = [history_cfgs[:1], prior_cfgs[:1], history_cfgs[1:2]]
        else:
            ordered_lists = [history_cfgs or [], prior_cfgs or []]
        for lst in ordered_lists:
            for cfg in lst:
                if len(init_anchors) >= self.n_init:
                    break
                ok, safe, _ = self.validator.validate_and_repair(cfg, allow_repair=True)
                if ok:
                    xv = self.encode(safe)
                    if not any(np.linalg.norm(xv - ax) < 0.08 for ax in init_anchors):
                        init_anchors.append(xv)

        # Anchor-contrast Slot 1 on cold 1-shot prior: probe ra=16 whenever prior >=24, else test opposite high-readahead
        if len(init_anchors) == 1 and not history_cfgs:
            ra_idx = next((i for i, s in enumerate(self.specs) if s["name"] == "read_ahead_kb"), None)
            if ra_idx is not None and self.n_init >= 3:
                x_contrast = init_anchors[0].copy()
                x_contrast[ra_idx] = 0.143 if x_contrast[ra_idx] >= 0.20 else 0.99
                init_anchors.append(x_contrast)

        rem_lhs = self.n_init - len(init_anchors)
        if rem_lhs > 0:
            init_anchors.extend(self._maximin_lhs(rem_lhs, existing_X=init_anchors))

        for xv in init_anchors:
            self._safe_eval_candidate(xv, evaluate_fn, len(trace), X_obs, y_obs, pop_cfgs, trace, seen_sigs)

        zoom_threshold = max(4, (self.budget - self.n_init) // 2 + 2)
        bracket_done = 0
        sched_done = 0
        while len(trace) < self.budget:
            X = np.array(X_obs, dtype=float)
            y = np.array(y_obs, dtype=float)
            best_idx = int(np.argmax(y))
            x_best = X[best_idx]
            y_best = float(y[best_idx])
            y_std = max(1e-6, float(np.std(y)))
            step_num = len(trace) + 1
            rem_steps = self.budget - len(trace)

            if step_num == self.n_init + 1 and bracket_done < 1:
                probe = self._dominant_adjacent_probe(X, y, x_best, seen_sigs)
                if probe is not None:
                    bracket_done += 1
                    self._safe_eval_candidate(probe, evaluate_fn, len(trace), X_obs, y_obs, pop_cfgs, trace, seen_sigs)
                    continue
            if step_num <= self.n_init + 2 and sched_done < 1:
                sprobe = self._unseen_scheduler_probe(X, x_best, seen_sigs)
                if sprobe is not None:
                    sched_done += 1
                    self._safe_eval_candidate(sprobe, evaluate_fn, len(trace), X_obs, y_obs, pop_cfgs, trace, seen_sigs)
                    continue

            in_zoom_tr = rem_steps <= zoom_threshold
            cand = self._build_local_tr_candidates(x_best) if in_zoom_tr else self._build_global_candidates(x_best)

            filtered = []
            for c_vec in cand:
                ok, s_cfg, _ = self.validator.validate_and_repair(self.decode(c_vec), allow_repair=True)
                if not ok:
                    continue
                sig = tuple((s["name"], s_cfg[s["name"]]) for s in self.specs)
                if sig not in seen_sigs:
                    filtered.append(self.encode(s_cfg))
            if not filtered:
                filtered = [self.rng.uniform(0.0, 1.0, size=self.dim) for _ in range(64)]
            C = np.array(filtered, dtype=float)

            if in_zoom_tr:
                dists_tr = np.linalg.norm(X - x_best[None, :], axis=1)
                loc_mask = dists_tr <= 0.78
                if int(np.sum(loc_mask)) >= 4:
                    X_fit, y_fit = X[loc_mask], y[loc_mask]
                    y_std_loc = max(1e-6, float(np.std(y_fit)))
                else:
                    X_fit, y_fit, y_std_loc = X, y, y_std
                mu, std = self._fit_ok_gp(X_fit, y_fit, C, ls=0.25)
                xi = 0.0 if rem_steps <= 2 else 0.01 * y_std_loc
                imp = mu - y_best - xi
                Z = imp / np.maximum(std, 1e-9)
                ei = np.where(std > 1e-9, imp * _norm_cdf(Z) + std * _norm_pdf(Z), np.maximum(0.0, imp))
                acq = ei + 0.02 * (mu - y_best)
            else:
                mu, std = self._fit_ok_gp(X, y, C, ls=0.35)
                xi = 0.015 * y_std
                imp = mu - y_best - xi
                Z = imp / np.maximum(std, 1e-9)
                ei = np.where(std > 1e-9, imp * _norm_cdf(Z) + std * _norm_pdf(Z), np.maximum(0.0, imp))
                acq = ei + 0.01 * (mu - y_best)

            x_next = C[int(np.argmax(acq))]
            self._safe_eval_candidate(x_next, evaluate_fn, len(trace), X_obs, y_obs, pop_cfgs, trace, seen_sigs)

        y_arr = np.array(y_obs, dtype=float)
        order = np.argsort(-y_arr)
        best_i = int(order[0])
        return {
            "best_cfg": pop_cfgs[best_i],
            "best_score": float(y_arr[best_i]),
            "best_eval_step": best_i + 1,
            "evals_used": len(trace),
            "population": pop_cfgs[:4],
            "scores": [float(s) for s in y_arr[:4]],
            "elites": [pop_cfgs[int(i)] for i in order[:2]],
            "trace": trace,
            "validator_stats": dict(self.validator.stats),
        }
