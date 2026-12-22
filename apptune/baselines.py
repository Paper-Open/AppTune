"""Tuning Baselines: Rule-based, RL-based (TD3-style storage reward), BO-App (GP-EI), and LLM-Direct."""
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def encode_cfg(cfg: Dict[str, Any], specs: List[Dict[str, Any]]) -> np.ndarray:
    v = np.zeros(len(specs), dtype=float)
    for i, s in enumerate(specs):
        val = cfg[s["name"]]
        if s["type"] == "int":
            lo, hi = s["low"], s["high"]
            if s.get("scale") == "log2":
                llo, lhi = np.log2(max(1, lo)), np.log2(max(2, hi))
                v[i] = (np.log2(max(1, float(val))) - llo) / max(1e-9, lhi - llo)
            else:
                v[i] = (float(val) - lo) / max(1, hi - lo)
        else:
            choices = s["choices"]
            idx = choices.index(val) if val in choices else 0
            v[i] = (idx + 0.5) / len(choices)
    return np.clip(v, 0.0, 1.0)


def decode_vec(vec: np.ndarray, specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    vec = np.clip(vec, 0.0, 1.0)
    cfg: Dict[str, Any] = {}
    for i, s in enumerate(specs):
        if s["type"] == "int":
            lo, hi = s["low"], s["high"]
            if s.get("scale") == "log2":
                llo, lhi = np.log2(max(1, lo)), np.log2(max(2, hi))
                cfg[s["name"]] = int(round(2.0 ** (llo + vec[i] * (lhi - llo))))
            else:
                cfg[s["name"]] = int(round(lo + vec[i] * (hi - lo)))
        else:
            choices = s["choices"]
            cfg[s["name"]] = choices[min(len(choices) - 1, int(vec[i] * len(choices)))]
    return cfg


def rule_based_recommend(storage_obs: Dict[str, float], specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Storage-metric expert heuristic blind to application intent (maximizes IOPS/BW)."""
    rf = storage_obs.get("read_fraction", 0.5)
    qd = storage_obs.get("mean_qdepth", 1.0)
    cfg: Dict[str, Any] = {}
    for s in specs:
        n = s["name"]
        if n == "commit":
            cfg[n] = 5  # maximize write coalescing
        elif n == "atime_mode":
            cfg[n] = "noatime"
        elif n == "dirty_background_ratio":
            cfg[n] = 8 if rf < 0.7 else 5
        elif n == "dirty_ratio":
            cfg[n] = 20 if rf < 0.7 else 15
        elif n == "dirty_expire_centisecs":
            cfg[n] = 3000
        elif n == "dirty_writeback_centisecs":
            cfg[n] = 500
        elif n == "read_ahead_kb":
            cfg[n] = 512 if rf >= 0.4 else 128
        elif n == "scheduler":
            cfg[n] = "none" if qd >= 2.0 else "mq-deadline"
        elif n == "nr_requests":
            cfg[n] = 256
        elif n == "rq_affinity":
            cfg[n] = 2
        elif s["type"] == "cat":
            cfg[n] = s["choices"][0]
        else:
            cfg[n] = (s["low"] + s["high"]) // 2
    return cfg


class RLStorageTuner:
    """TD3-inspired actor-critic storage tuner optimizing storage-level reward (IOPS + BW - IO lat)."""

    def __init__(self, specs: List[Dict[str, Any]], validator, budget: int = 50, seed: int = 42):
        self.specs = specs
        self.dim = len(specs)
        self.validator = validator
        self.budget = budget
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def storage_reward(obs: Dict[str, float], base_obs: Dict[str, float]) -> float:
        diops = (obs["iops"] / max(1e-6, base_obs["iops"])) - 1.0
        dbw = (obs["bw_mib_s"] / max(1e-6, base_obs["bw_mib_s"])) - 1.0
        dlat = 1.0 - (obs["mean_io_ms"] / max(1e-6, base_obs["mean_io_ms"]))
        return 0.45 * diops + 0.35 * dbw + 0.20 * dlat

    def optimize(self, eval_with_obs: Callable[[Dict[str, Any]], Tuple[float, Dict[str, float]]],
                 base_obs: Dict[str, float]) -> Dict[str, Any]:
        # Actor mean vector + twin Q-ridge critic over quadratic/linear features
        mu = np.full(self.dim, 0.5)
        sigma = 0.35
        X_hist: List[np.ndarray] = []
        r_hist: List[float] = []
        app_hist: List[float] = []
        cfg_hist: List[Dict[str, Any]] = []
        seen = set()
        b = 0

        while b < self.budget:
            # Exploration -> critic-guided exploitation
            if b < 12 or len(X_hist) < 8:
                cand_v = np.clip(mu + self.rng.normal(0.0, sigma, size=self.dim), 0.0, 1.0)
            else:
                # Sample actor proposals and pick argmax Q1/Q2 min (TD3 twin-critic minimum)
                X = np.array(X_hist)
                y = np.array(r_hist)
                # Two bootstrap ridge critics
                preds_list = []
                for _ in range(2):
                    idx = self.rng.choice(len(X), size=len(X), replace=True)
                    Xb = np.hstack([X[idx], X[idx] ** 2, np.ones((len(idx), 1))])
                    yb = y[idx]
                    w = np.linalg.solve(Xb.T @ Xb + 1e-2 * np.eye(Xb.shape[1]), Xb.T @ yb)
                    props = np.clip(mu + self.rng.normal(0.0, max(0.12, sigma), size=(64, self.dim)), 0.0, 1.0)
                    Xp = np.hstack([props, props ** 2, np.ones((len(props), 1))])
                    preds_list.append((props, Xp @ w))
                props = preds_list[0][0]
                q_min = np.minimum(preds_list[0][1], preds_list[1][1])
                best_p = int(np.argmax(q_min))
                cand_v = np.clip(props[best_p] + self.rng.normal(0.0, 0.06, size=self.dim), 0.0, 1.0)

            raw = decode_vec(cand_v, self.specs)
            ok, safe_cfg, _ = self.validator.validate_and_repair(raw, allow_repair=True)
            if not ok:
                continue
            k = tuple(sorted(safe_cfg.items()))
            if k in seen:
                # Perturb slightly to explore new config
                cand_v = np.clip(cand_v + self.rng.normal(0.0, 0.2, size=self.dim), 0.0, 1.0)
                ok, safe_cfg, _ = self.validator.validate_and_repair(decode_vec(cand_v, self.specs), allow_repair=True)
                if not ok or tuple(sorted(safe_cfg.items())) in seen:
                    continue
                k = tuple(sorted(safe_cfg.items()))
            seen.add(k)
            b += 1
            app_score, obs = eval_with_obs(safe_cfg)
            rew = self.storage_reward(obs, base_obs)
            v_enc = encode_cfg(safe_cfg, self.specs)
            X_hist.append(v_enc)
            r_hist.append(rew)
            app_hist.append(app_score)
            cfg_hist.append(safe_cfg)

            # Policy update toward top storage-reward configs
            top_k = np.argsort(r_hist)[-min(4, len(r_hist)):]
            mu = 0.6 * mu + 0.4 * np.mean([X_hist[i] for i in top_k], axis=0)
            sigma = max(0.10, sigma * 0.96)

        best_storage_idx = int(np.argmax(r_hist))
        return {
            "best_cfg": cfg_hist[best_storage_idx],  # RL picks best storage-reward config
            "best_app_score": app_hist[best_storage_idx],
            "best_storage_reward": r_hist[best_storage_idx],
            "evals_used": b,
        }


class BOAppTuner:
    """Cold-start Gaussian-Process Expected Improvement directly on the application objective."""

    def __init__(self, specs: List[Dict[str, Any]], validator, budget: int = 50,
                 n_init: int = 10, seed: int = 42):
        self.specs = specs
        self.dim = len(specs)
        self.validator = validator
        self.budget = budget
        self.n_init = n_init
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _rbf(A: np.ndarray, B: np.ndarray, lengthscale: float = 0.35, variance: float = 1.0) -> np.ndarray:
        sq = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return variance * np.exp(-0.5 * sq / (lengthscale ** 2))

    def _gp_predict(self, X: np.ndarray, y: np.ndarray, X_cand: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        y_mean = np.mean(y)
        y_std = max(1e-6, float(np.std(y)))
        yn = (y - y_mean) / y_std
        K = self._rbf(X, X) + 1e-4 * np.eye(len(X))
        K_s = self._rbf(X_cand, X)
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, yn))
        mu = K_s @ alpha
        v = np.linalg.solve(L, K_s.T)
        var = np.maximum(1e-8, 1.0 - np.sum(v ** 2, axis=0))
        return mu * y_std + y_mean, np.sqrt(var) * y_std

    def optimize(self, evaluate_fn: Callable[[Dict[str, Any]], float]) -> Dict[str, Any]:
        X_obs: List[np.ndarray] = []
        y_obs: List[float] = []
        cfgs: List[Dict[str, Any]] = []
        seen = set()
        trace: List[Dict[str, Any]] = []
        b = 0

        while b < self.budget:
            if b < self.n_init:
                cand_v = self.rng.uniform(0.0, 1.0, size=self.dim)
            else:
                X = np.array(X_obs)
                y = np.array(y_obs)
                pool = self.rng.uniform(0.0, 1.0, size=(512, self.dim))
                mu, sd = self._gp_predict(X, y, pool)
                best_y = float(np.max(y))
                imp = mu - best_y - 0.01 * max(1e-6, float(np.std(y)))
                z = imp / np.maximum(sd, 1e-9)
                ei = imp * norm.cdf(z) + sd * norm.pdf(z)
                order = np.argsort(ei)[::-1]
                cand_v = pool[order[0]]
                for idx in order[:25]:
                    raw_try = decode_vec(pool[idx], self.specs)
                    ok_try, fixed_try, _ = self.validator.validate_and_repair(raw_try, allow_repair=True)
                    if ok_try and tuple(sorted(fixed_try.items())) not in seen:
                        cand_v = pool[idx]
                        break

            raw = decode_vec(cand_v, self.specs)
            ok, safe_cfg, _ = self.validator.validate_and_repair(raw, allow_repair=True)
            if not ok:
                continue
            k = tuple(sorted(safe_cfg.items()))
            if k in seen:
                continue
            seen.add(k)
            b += 1
            score = float(evaluate_fn(safe_cfg))
            X_obs.append(encode_cfg(safe_cfg, self.specs))
            y_obs.append(score)
            cfgs.append(safe_cfg)
            trace.append({"eval_step": b, "cfg": dict(safe_cfg), "score": score})

        best_idx = int(np.argmax(y_obs))
        best_step = min(t["eval_step"] for t in trace if t["score"] == max(y_obs))
        return {
            "best_cfg": cfgs[best_idx],
            "best_score": y_obs[best_idx],
            "best_eval_step": best_step,
            "evals_used": b,
            "trace": trace,
        }
