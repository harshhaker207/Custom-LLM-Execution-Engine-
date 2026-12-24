"""
Persistent Long-Term User Memory Store:
Stores user facts, preferences, and recent session summaries in a local JSON file
(`user_memory.json`) so both 11B and 30B engines remember the user across restarts.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_MEMORY_PATH = Path("user_memory.json")
_CONTROL_TOKEN_RE = re.compile(
    r"<\|(?:im_start|im_end|eot_id|start_header_id|end_header_id)\|>"
)


class LongTermMemory:
    """
    Manages persistent long-term facts about the user on disk.
    Zero-latency recall: formats relevant memories for System Prompt injection.
    """
    _SINGLETON_CATS = {"name", "age", "location", "role"}

    def __init__(self, path: Optional[Path] = DEFAULT_MEMORY_PATH):
        self.path: Optional[Path] = Path(path) if path is not None else None
        self.facts: List[Dict[str, str]] = []
        self.recent_summaries: List[str] = []
        if self.path is not None:
            self._load()

    def bind_path(self, path: Path, save: bool = True):
        """Attach this memory instance to a persistent per-chat JSON path."""
        self.path = Path(path)
        if save and (self.facts or self.recent_summaries):
            self._save()

    def _load(self):
        if self.path is None or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.facts = data.get("facts", [])
            self.recent_summaries = data.get("recent_summaries", [])
        except Exception:
            self.facts = []
            self.recent_summaries = []

    @staticmethod
    def _strip_control_tokens(text: str) -> str:
        return _CONTROL_TOKEN_RE.sub("", text)

    def _save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "facts": self.facts,
            "recent_summaries": self.recent_summaries[-10:],
        }
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, self.path)

    def add_fact(self, category: str, text: str) -> bool:
        """Adds or updates a user fact. Returns True if newly added or updated."""
        cleaned = self._strip_control_tokens(text).strip().rstrip(".")
        if not cleaned:
            return False

        if category in self._SINGLETON_CATS:
            for item in self.facts:
                if item.get("category") == category:
                    if item["text"].lower() == cleaned.lower():
                        return False
                    item["text"] = cleaned
                    item["updated_at"] = time.strftime("%Y-%m-%d %H:%M")
                    self._save()
                    return True

        for item in self.facts:
            if item["text"].lower() == cleaned.lower():
                return False

        self.facts.append({
            "category": category,
            "text": cleaned,
            "updated_at": time.strftime("%Y-%m-%d %H:%M"),
        })
        self._save()
        return True

    @staticmethod
    def _normalize_first_person(phrase: str) -> str:
        norm = re.sub(r"^(?:remember that|please remember)\s+", "", phrase.strip(), flags=re.IGNORECASE)
        replacements = [
            (r"\b(?:i'm|im|i am)\b", "User is"),
            (r"\bi (?:do )?make\b", "User makes"),
            (r"\bi build\b", "User builds"),
            (r"\bi work on\b", "User works on"),
            (r"\bi like\b", "User likes"),
            (r"\bi love\b", "User loves"),
            (r"\bi enjoy\b", "User enjoys"),
            (r"\bmy\b", "User's"),
            (r"(?:^|\bi\b(?=\s+[a-z]))", "User"),
        ]
        for pat, rep in replacements:
            if pat.startswith("(?:^"):
                norm = re.sub(r"^\bi\b", "User", norm, flags=re.IGNORECASE)
                norm = re.sub(r"\bi(?=\s+[a-z])", "User", norm)
            else:
                norm = re.sub(pat, rep, norm, flags=re.IGNORECASE)
        return norm.strip()

    def extract_and_store(self, user_message: str) -> List[str]:
        """
        Extracts personal facts & preferences from natural user messages in < 0.1 ms.
        Returns list of newly stored fact strings.
        """
        msg = user_message.strip()
        added: List[str] = []

        # Name patterns: explicit phrasing OR capitalized proper name after "I am / I'm"
        m_name = re.search(
            r"\b(?:my name is|i am called|call me|mera naam)\s+([A-Za-z][A-Za-z0-9_\-]{1,24})\b",
            msg,
            re.IGNORECASE,
        )
        if not m_name:
            m_name = re.search(
                r"\b(?:[Ii] am|[Ii]'m|[Ii]m)\s+([A-Z][a-z]{1,20})\b(?!\s+(?:years?|yrs?|making|doing|building|from|working|happy|sad|good|fine|going|trying|coding|asking))",
                msg,
            )
        if m_name:
            name = m_name.group(1).strip()
            stop_words = {
                "a", "an", "the", "not", "just", "here", "back", "testing", "vibecoding",
                "making", "good", "fine", "okay", "ok", "happy", "sad", "tired", "ready",
                "done", "bored", "busy", "new", "lost", "confused", "sure", "sorry",
                "hungry", "sleepy", "coding", "asking", "wondering", "trying", "working",
                "going", "late", "early", "stuck", "blocking", "looking",
            }
            if name.lower() not in stop_words:
                name_clean = name[0].upper() + name[1:]
                fact_str = f"User's name is {name_clean}"
                if self.add_fact("name", fact_str):
                    added.append(fact_str)

        # Age patterns
        m_age = re.search(
            r"\b(?:i am|i'm|im|age is)\s+(\d{1,3})\s*(?:years?\s*old|yrs?\s*old|yo)\b",
            msg,
            re.IGNORECASE,
        )
        if m_age:
            age = m_age.group(1)
            fact_str = f"User is {age} years old"
            if self.add_fact("age", fact_str):
                added.append(fact_str)

        # Location patterns
        m_loc = re.search(
            r"\b(?:i live in|i am from|i'm from|based in)\s+([A-Za-z][A-Za-z\s,]{1,35}?)(?:[.,!?]|$)",
            msg,
            re.IGNORECASE,
        )
        if m_loc:
            loc = m_loc.group(1).strip()
            fact_str = f"User is from {loc}"
            if self.add_fact("location", fact_str):
                added.append(fact_str)

        # Hobbies / Projects / Work
        project_patterns = [
            (r"\b(?:i (?:do )?make|i build|i am building|i'm building|i work on|i am working on)\s+([^.!?\n]{3,70})", "project"),
            (r"\b(?:i like|i love|i enjoy|my favorite [a-z]+ is)\s+([^.!?\n]{3,60})", "preference"),
            (r"\b(?:remember that|please remember)\s+([^.!?\n]{3,100})", "note"),
        ]
        for pat, cat in project_patterns:
            for match in re.finditer(pat, msg, re.IGNORECASE):
                norm = self._normalize_first_person(match.group(0))
                if self.add_fact(cat, norm):
                    added.append(norm)

        return added

    def remove_fact(self, text: str) -> bool:
        """Removes facts whose text matches exactly (case-insensitive, stripped). Returns True if any removed."""
        target = (text or "").strip().rstrip(".").lower()
        if not target:
            return False
        before = len(self.facts)
        self.facts = [
            f for f in self.facts
            if (f.get("text") or "").strip().rstrip(".").lower() != target
        ]
        removed = len(self.facts) < before
        if removed:
            self._save()
        return removed

    def forget(self, target: str) -> int:
        """Removes memories matching keyword, or clears all if target == 'all'."""
        if target.strip().lower() == "all":
            count = len(self.facts) + len(self.recent_summaries)
            self.facts = []
            self.recent_summaries = []
            self._save()
            return count

        kw = target.strip().lower()
        before = len(self.facts)
        self.facts = [f for f in self.facts if kw not in f["text"].lower() and kw not in f["category"].lower()]
        removed = before - len(self.facts)
        if removed > 0:
            self._save()
        return removed

    def build_system_prompt(self, base_prompt: str = "You are a helpful AI assistant.", max_facts: int = 25) -> str:
        """Builds a system prompt enriched with persistent long-term user memories (bounded size)."""
        if not self.facts and not self.recent_summaries:
            return base_prompt

        singletons = [f for f in self.facts if f.get("category") in self._SINGLETON_CATS]
        others = [f for f in self.facts if f.get("category") not in self._SINGLETON_CATS]
        rem_slots = max(0, max_facts - len(singletons))
        selected_facts = singletons + (others[-rem_slots:] if rem_slots > 0 else [])

        lines = [base_prompt, "", "Long-term memory about the user (use naturally when relevant):"]
        for f in selected_facts:
            lines.append(f"- {self._strip_control_tokens(f['text'])}")
        if self.recent_summaries:
            lines.append("")
            lines.append("Recent past session topics:")
            for s in self.recent_summaries[-3:]:
                lines.append(f"- {self._strip_control_tokens(s)}")
        return "\n".join(lines)

    def add_session_summary(self, summary: str):
        s = self._strip_control_tokens(summary).strip()
        if not s:
            return
        if not self.recent_summaries or self.recent_summaries[-1] != s:
            self.recent_summaries.append(s)
            self._save()

    def record_turns_summary(self, turns: List[Tuple[str, str]]):
        """Creates a compact extractive summary from session user turns before KV reset/exit."""
        if not turns:
            return
        topics = []
        for user_q, _ in turns[-4:]:
            snippet = " ".join(user_q.strip().split())[:72]
            if snippet:
                topics.append(snippet)
        if topics:
            self.add_session_summary("Discussed: " + " | ".join(topics))

    def list_facts(self) -> List[Dict[str, str]]:
        return list(self.facts)
