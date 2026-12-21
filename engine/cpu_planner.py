"""
CPU Expert Planner (Query-Time 3-Tier Orchestrator with Predictive Branch Tree):
Runs on the CPU whenever a user question arrives to decide:
1. HOW MANY experts belong in Active Mem (Hot VRAM), Warm Mem (Host RAM), and Cold SSD:
   - Aggressively fills GPU VRAM first (targeting ~7.6 GB / ~95% total GPU utilization on an 8 GB GPU,
     leaving just ~0.40 GB safety margin for KV-cache growth & Windows WDDM stability),
   - Then fills all safe Host System RAM (leaving >= 1.0 GB free for Windows OS),
   - Leaving Cold NVMe SSD strictly as the last fallback.
2. WHICH specific (layer_idx, expert_idx) experts belong in each tier using a
   Predictive Question Branch Tree inferred from the user's prompt + learned activations (`expert_profiles.json`).
"""

import ctypes
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch


ExpertKey = Tuple[int, int]  # (layer_idx, expert_idx)


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_system_memory_gb() -> Tuple[float, float]:
    """Returns (free_ram_gb, total_ram_gb) on Windows via kernel32."""
    try:
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return ms.ullAvailPhys / (1024 ** 3), ms.ullTotalPhys / (1024 ** 3)
    except Exception:
        return 4.0, 16.0


def get_gpu_vram_gb() -> Tuple[float, float]:
    """Returns (free_vram_gb, total_vram_gb) including reclaimable PyTorch cached blocks."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        reclaimable_b = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        return (free_b + reclaimable_b) / (1024 ** 3), total_b / (1024 ** 3)
    except Exception:
        return 2.0, 8.0


@dataclass
class TierPlacementPlan:
    category: str
    complexity: str
    free_vram_gb: float
    free_ram_gb: float
    hot_budget: int
    warm_budget: int
    cold_budget: int
    hot_experts: List[ExpertKey]      # To load/keep in Active VRAM immediately
    warm_experts: List[ExpertKey]     # To stage in Warm RAM as backup
    evict_hot_keys: List[ExpertKey]   # Lowest-score Hot experts to demote before prompt runs
    used_learned_profile: bool
    branch_weights: Dict[str, float] = field(default_factory=dict)
    sub_branch: str = ""
    total_vram_gb: float = 0.0
    target_vram_used_gb: float = 0.0


class CPUExpertPlanner:
    """
    Query-Time CPU Planner:
    1. Maximizes GPU VRAM (~7.6 GB out of 8 GB) first, then Host RAM, leaving SSD last.
    2. Infers a Predictive Branch Tree from the user's question (e.g., coding -> problem_solving -> general)
       and stages the highest-probability expert mixture for that branch tree across VRAM & RAM.
    """
    _GREETING_RE = re.compile(r"^\s*(?:hi|hello|hey|namaste|yo|ok|okay|thanks|thank you|bye|goodbye)[!.\s]*$", re.IGNORECASE)

    # Hierarchical follow-up transition priors from primary detected domain -> likely next question branches
    _BRANCH_TRANSITIONS: Dict[str, Dict[str, float]] = {
        "code": {"code": 0.62, "problem_solving": 0.26, "general": 0.12},
        "problem_solving": {"problem_solving": 0.58, "code": 0.27, "general": 0.15},
        "creative": {"creative": 0.62, "general": 0.28, "hindi": 0.10},
        "hindi": {"hindi": 0.55, "code": 0.25, "problem_solving": 0.20},
        "general": {"general": 0.45, "code": 0.25, "problem_solving": 0.20, "creative": 0.10},
    }

    # Sibling priors when a domain branch does not yet have its own dedicated profile on disk
    _PROFILE_PRIORS: Dict[str, Dict[str, float]] = {
        "problem_solving": {"math": 0.45, "code": 0.35, "general": 0.20},
        "math": {"problem_solving": 0.65, "code": 0.20, "general": 0.15},
        "creative": {"general": 0.70, "hindi": 0.15, "code": 0.15},
        "hindi": {"general": 0.70, "code": 0.30},
        "code": {"general": 0.65, "math": 0.35},
        "general": {"code": 0.55, "math": 0.25, "creative": 0.20},
    }

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        expert_mb: float,
        profile_path: Path = Path("expert_profiles.json"),
        max_hot_cap: Optional[int] = None,
        max_warm_cap: Optional[int] = None,
        vram_safety_headroom_gb: float = 0.65,
        ram_safety_headroom_gb: float = 1.00,
    ):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.total_experts = num_layers * num_experts
        self.expert_mb = expert_mb
        self.profile_path = Path(profile_path)
        self.max_hot_cap = max_hot_cap
        self.max_warm_cap = max_warm_cap
        self.vram_safety_headroom_gb = vram_safety_headroom_gb
        self.ram_safety_headroom_gb = ram_safety_headroom_gb

        # Session topic stickiness so short follow-ups ("tell me !?", "why?") keep active domain branch
        self.last_category: Optional[str] = None
        self.last_complexity: str = "low"
        self.last_branch_weights: Dict[str, float] = {}

        # category -> {"samples": int, "counts": {"L:E": float_score}}
        self.profiles: Dict[str, dict] = {}
        self._load_profiles()

        self.keyword_rules = {
            "code": [
                r"\b(code|python|c\+\+|rust|js|javascript|typescript|html|css|sql|asm|assembly|function|def|class|loop|script|api|fibonacci|sort|cuda|kernel|compile|vram|tensor|pytorch)\b",
                r"(\{|\}|=>|==|!=|def |import |```)",
            ],
            "problem_solving": [
                r"\b(solve|problem|bug|error|debug|fix|why|how|optimize|analyze|analysis|diagnose|compare|architecture|tradeoff|bottleneck|speed|latency|math|calculate|equation|integral|derivative|formula|prime|matrix|algebra|probability|sum|eigenvalue|geometry|strategy|plan|issue)\b",
                r"(\b\d+\s*[\+\-\*\/\^=]\s*\d+\b)",
            ],
            "hindi": [
                r"\b(hindi|hinglish|kya|hai|kaise|batao|samjhao|namaste|karo|likho|kahani|dost|bhai|acha|accha|theek|kyu|itni|bhai)\b",
            ],
            "creative": [
                r"\b(story|poem|write|novel|imagine|character|fantasy|fiction|rhyme|creative|dialogue|essay|joke)\b",
            ],
        }

        self._sub_branch_rules = {
            "code": {
                "code.systems": r"\b(c\+\+|rust|asm|assembly|cuda|kernel|vram|memory|pointer|syscall|gpu|simd)\b",
                "code.scripting": r"\b(python|js|javascript|typescript|html|css|sql|api|script|def|class)\b",
            },
            "problem_solving": {
                "problem_solving.math": r"\b(math|calculate|equation|solve|integral|derivative|formula|prime|matrix|algebra|probability|geometry)\b|\b\d+\s*[\+\-\*\/\^=]\s*\d+\b",
                "problem_solving.debugging": r"\b(bug|error|debug|fix|bottleneck|slow|latency|issue|why|diagnose|optimize|architecture|tradeoff)\b",
            },
        }

    def _is_valid_expert_key_str(self, key_str: str) -> bool:
        try:
            l_s, e_s = key_str.split(":")
            lid, eid = int(l_s), int(e_s)
            return 0 <= lid < self.num_layers and 0 <= eid < self.num_experts
        except (ValueError, AttributeError):
            return False

    def _load_profiles(self):
        if not self.profile_path.exists():
            return
        try:
            raw = json.loads(self.profile_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                self.profiles = {}
                return
            cleaned: Dict[str, dict] = {}
            for cat, entry in raw.items():
                if not isinstance(entry, dict):
                    continue
                counts = entry.get("counts", {})
                if not isinstance(counts, dict):
                    counts = {}
                valid_counts = {
                    k: v
                    for k, v in counts.items()
                    if self._is_valid_expert_key_str(k) and isinstance(v, (int, float))
                }
                if valid_counts or entry.get("samples", 0) == 0:
                    cleaned[cat] = {
                        "samples": int(entry.get("samples", 0)),
                        "counts": valid_counts,
                    }
            self.profiles = cleaned
        except Exception:
            self.profiles = {}

    def _save_profiles(self):
        tmp_path = self.profile_path.with_name(self.profile_path.name + ".tmp")
        tmp_path.write_text(json.dumps(self.profiles, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.profile_path)

    def _infer_sub_branch(self, category: str, low_prompt: str) -> str:
        rules = self._sub_branch_rules.get(category)
        if not rules:
            return category
        best_sub = category
        best_hits = 0
        for sub_name, pat in rules.items():
            hits = len(re.findall(pat, low_prompt))
            if hits > best_hits:
                best_hits = hits
                best_sub = sub_name
        return best_sub

    def infer_branch_tree(self, prompt: str) -> Tuple[str, str, str, Dict[str, float]]:
        """
        Analyzes the prompt to construct a probability branch tree across likely domains
        for this prompt AND its most probable follow-up questions.
        """
        low = prompt.lower().strip()
        raw_hits: Dict[str, int] = {}
        for cat, patterns in self.keyword_rules.items():
            s = sum(len(re.findall(p, low)) for p in patterns)
            if s > 0:
                raw_hits[cat] = s

        word_count = len(prompt.split())
        if raw_hits:
            category = max(raw_hits, key=raw_hits.get)
            complexity = "high" if (category in ("code", "problem_solving") or word_count >= 25) else ("medium" if word_count >= 10 else "low")
            sub_branch = self._infer_sub_branch(category, low)

            # Blend transition tree of primary domain with live secondary keyword detections
            priors = dict(self._BRANCH_TRANSITIONS.get(category, {category: 0.7, "general": 0.3}))
            tot_hits = float(sum(raw_hits.values()))
            blended: Dict[str, float] = defaultdict(float)
            for b, w in priors.items():
                blended[b] += 0.65 * w
            for b, cnt in raw_hits.items():
                blended[b] += 0.35 * (cnt / tot_hits)
            norm = sum(blended.values()) or 1.0
            branch_weights = {
                k: round(v / norm, 4)
                for k, v in sorted(blended.items(), key=lambda kv: kv[1], reverse=True)
            }
            self.last_category = category
            self.last_complexity = complexity
            self.last_branch_weights = branch_weights
            return category, complexity, sub_branch, branch_weights

        # Sticky follow-up branch continuity for brief follow-ups ("tell me !?", "explain why")
        if (
            self.last_category
            and self.last_category != "general"
            and not self._GREETING_RE.match(low)
            and word_count <= 14
        ):
            complexity = "high" if self.last_complexity == "high" else "medium"
            return (
                self.last_category,
                complexity,
                self.last_category,
                dict(self.last_branch_weights or self._BRANCH_TRANSITIONS.get(self.last_category, {"general": 1.0})),
            )

        category = "general"
        complexity = "high" if word_count >= 25 else ("medium" if word_count >= 10 else "low")
        branch_weights = dict(self._BRANCH_TRANSITIONS["general"])
        self.last_category = category
        self.last_complexity = complexity
        self.last_branch_weights = branch_weights
        return category, complexity, category, branch_weights

    def classify_prompt(self, prompt: str) -> Tuple[str, str]:
        """Backward-compatible wrapper returning (primary_category, complexity)."""
        category, complexity, _, _ = self.infer_branch_tree(prompt)
        return category, complexity

    def compute_tier_budgets(
        self,
        complexity: str,
        current_hot_count: int,
        current_warm_count: int,
        kv_reserve_gb: float = 0.35,
    ) -> Tuple[int, int, float, float, float, float]:
        """
        Aggressively fills GPU VRAM first (~7.6 GB used out of an 8.0 GB GPU, keeping ~0.40 GB
        free headroom for KV/activations), then fills all safe Host RAM, leaving Cold SSD last.
        Returns (hot_budget, warm_budget, free_vram_gb, free_ram_gb, total_vram_gb, est_vram_used_gb).
        """
        _ = complexity  # Memory hierarchy always maximizes VRAM -> RAM -> Cold SSD regardless of prompt length
        free_vram_gb, total_vram_gb = get_gpu_vram_gb()
        free_ram_gb, _ = get_system_memory_gb()

        # Target safe GPU utilization (keep >= vram_safety_headroom_gb + kv_reserve_gb free)
        # Note: free_vram_gb already reflects live Windows WDDM + pinned Shared Trunk usage.
        vram_headroom = self.vram_safety_headroom_gb + max(0.0, kv_reserve_gb)
        effective_vram_mb = max(256.0, (free_vram_gb - vram_headroom) * 1024.0 + current_hot_count * self.expert_mb)
        hw_max_hot = int(effective_vram_mb // self.expert_mb)

        # Aggressively fill remaining safe Host RAM after keeping >= ram_safety_headroom_gb for Windows OS
        effective_ram_mb = max(256.0, (free_ram_gb - self.ram_safety_headroom_gb) * 1024.0 + current_warm_count * self.expert_mb)
        hw_max_warm = int(effective_ram_mb // self.expert_mb)

        target_hot = hw_max_hot
        target_warm = hw_max_warm

        if self.max_hot_cap is not None:
            target_hot = min(target_hot, self.max_hot_cap)
        if self.max_warm_cap is not None:
            target_warm = min(target_warm, self.max_warm_cap)

        target_hot = max(1, min(target_hot, self.total_experts))
        target_warm = max(0, min(target_warm, self.total_experts - target_hot))

        est_used_gb = max(0.0, total_vram_gb - vram_headroom) if total_vram_gb > 0 else 0.0
        return target_hot, target_warm, free_vram_gb, free_ram_gb, total_vram_gb, est_used_gb

    @staticmethod
    def _lfu_lru_score(
        key: ExpertKey,
        access_freq: Dict[ExpertKey, int],
        last_step: Dict[ExpertKey, int],
        step_counter: int,
    ) -> float:
        age = max(1, step_counter - last_step.get(key, 0))
        return (access_freq.get(key, 0) + 1.0) / (age ** 0.7)

    def _resolve_profile_weights(self, branch_weights: Dict[str, float]) -> Dict[str, float]:
        """Maps branch tree probabilities onto existing learned profile keys via sibling priors."""
        resolved: Dict[str, float] = defaultdict(float)
        for branch, weight in branch_weights.items():
            prof = self.profiles.get(branch)
            if prof and prof.get("counts"):
                resolved[branch] += weight
                continue
            # Fall back to sibling/parent priors only if those profiles actually exist on disk
            priors = self._PROFILE_PRIORS.get(branch, {})
            usable = {k: v for k, v in priors.items() if self.profiles.get(k, {}).get("counts")}
            if usable:
                u_sum = sum(usable.values())
                for sib, sw in usable.items():
                    resolved[sib] += weight * (sw / u_sum)
            else:
                # Try any non-empty profile as last-resort branch transfer prior
                non_empty = [k for k, v in self.profiles.items() if v.get("counts")]
                if non_empty:
                    share = weight / len(non_empty)
                    for k in non_empty:
                        resolved[k] += share
        return dict(resolved)

    def plan_for_query(
        self,
        prompt: str,
        resident_hot: Set[ExpertKey],
        resident_warm: Set[ExpertKey],
        access_freq: Dict[ExpertKey, int],
        last_step: Dict[ExpertKey, int],
        step_counter: int,
    ) -> TierPlacementPlan:
        """
        Maximizes GPU VRAM -> Host RAM -> Cold SSD using the Predictive Question Branch Tree.
        """
        category, complexity, sub_branch, branch_weights = self.infer_branch_tree(prompt)
        hot_budget, warm_budget, free_vram_gb, free_ram_gb, total_vram_gb, est_used_gb = self.compute_tier_budgets(
            complexity, len(resident_hot), len(resident_warm)
        )

        # Only treat profiles as learned when self.profiles actually has recorded empirical counts
        has_any_profiles = any(bool(v.get("counts")) for v in self.profiles.values())
        profile_mix = self._resolve_profile_weights(branch_weights) if has_any_profiles else {}
        used_profile = bool(profile_mix)

        if used_profile:
            # Blend normalized expert activation distributions across every active branch in the tree!
            agg_scores: Dict[ExpertKey, float] = defaultdict(float)
            for p_name, p_weight in profile_mix.items():
                raw_counts: Dict[str, float] = self.profiles[p_name]["counts"]
                max_prof = max(raw_counts.values()) if raw_counts else 1.0
                for key_str, val in raw_counts.items():
                    if not self._is_valid_expert_key_str(key_str):
                        continue
                    l_s, e_s = key_str.split(":")
                    agg_scores[(int(l_s), int(e_s))] += p_weight * (val / max_prof)

            scored: List[Tuple[float, ExpertKey]] = []
            for key, branch_score in agg_scores.items():
                age = max(1, step_counter - last_step.get(key, 0))
                live_bonus = (access_freq.get(key, 0) * 0.05) / (age ** 0.5) if key in resident_hot else 0.0
                scored.append((branch_score + live_bonus, key))

            scored.sort(key=lambda x: x[0], reverse=True)

            # Pack Hot VRAM aggressively (~92% upfront + ~8% headroom for live router exploration)
            proactive_ratio = 0.92 if hot_budget > 16 else 0.85
            proactive_hot_limit = max(1, int(hot_budget * proactive_ratio)) if hot_budget > 1 else hot_budget
            hot_experts = [k for _, k in scored[:proactive_hot_limit]]
            hot_set = set(hot_experts)
            warm_experts = [
                k for _, k in scored[proactive_hot_limit : proactive_hot_limit + warm_budget]
                if k not in hot_set
            ]

            evict_candidates = sorted(
                (k for k in resident_hot if k not in hot_set),
                key=lambda k: self._lfu_lru_score(k, access_freq, last_step, step_counter),
            )
            incoming_hot = sum(1 for k in hot_experts if k not in resident_hot)
            needed_slots = max(0, len(resident_hot) + incoming_hot - hot_budget)
            evict_hot = evict_candidates[:needed_slots]
        else:
            hot_experts = []
            warm_experts = []
            evict_hot = []
            if len(resident_hot) > hot_budget:
                excess = len(resident_hot) - hot_budget
                ranked_res = sorted(
                    resident_hot,
                    key=lambda k: self._lfu_lru_score(k, access_freq, last_step, step_counter),
                )
                evict_hot = ranked_res[:excess]

        cold_budget = max(0, self.total_experts - hot_budget - warm_budget)
        return TierPlacementPlan(
            category=category,
            complexity=complexity,
            free_vram_gb=free_vram_gb,
            free_ram_gb=free_ram_gb,
            hot_budget=hot_budget,
            warm_budget=warm_budget,
            cold_budget=cold_budget,
            hot_experts=hot_experts,
            warm_experts=warm_experts,
            evict_hot_keys=evict_hot,
            used_learned_profile=used_profile,
            branch_weights=branch_weights,
            sub_branch=sub_branch,
            total_vram_gb=total_vram_gb,
            target_vram_used_gb=est_used_gb,
        )

    def record_turn_activations(self, category: str, turn_counts: Dict[ExpertKey, int]):
        """
        Learns from real observed router activations so future queries of this domain branch
        can proactively stage the right experts across VRAM -> RAM before generation begins.
        """
        if not turn_counts:
            return
        entry = self.profiles.setdefault(category, {"samples": 0, "counts": {}})
        entry["samples"] = entry.get("samples", 0) + 1
        counts: Dict[str, float] = entry["counts"]

        for k_str in list(counts.keys()):
            counts[k_str] *= 0.92
            if counts[k_str] < 0.05:
                del counts[k_str]

        for (lid, eid), cnt in turn_counts.items():
            k_str = f"{lid}:{eid}"
            counts[k_str] = counts.get(k_str, 0.0) + float(cnt)

        # Keep up to all 6,144 experts ranked so both full Hot VRAM and full Warm RAM get rich domain weights
        if len(counts) > self.total_experts:
            top_items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[: self.total_experts]
            entry["counts"] = dict(top_items)

        self._save_profiles()
