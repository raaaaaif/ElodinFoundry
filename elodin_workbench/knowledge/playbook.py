"""ACE Living Delta Playbook (arXiv:2510.04618) for Elodin v0.21.1.

Maintains atomic, empirically verified tactical rules with helpful/harmful counters,
fast lexical+tag top-k retrieval, and non-collapsing Reflector/Curator trace delta updates.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

DEFAULT_PLAYBOOK_PATH = Path(__file__).resolve().parent / "playbook.json"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEP_SPLIT_RE = re.compile(r"[_.\-/]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "not",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "use",
        "using",
        "vs",
        "with",
    }
)


def _tokenize(text: str) -> list[str]:
    """Tokenize prose and Elodin identifiers (camelCase, snake_case, dotted APIs)."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text or ""):
        cleaned = raw.strip(".-_")
        if not cleaned:
            continue
        low = cleaned.lower()
        if low not in _STOPWORDS and len(low) > 1:
            tokens.append(low)
        parts: list[str] = []
        for piece in _SEP_SPLIT_RE.split(cleaned):
            if not piece:
                continue
            parts.extend(_CAMEL_SPLIT_RE.split(piece))
        for part in parts:
            p_low = part.lower()
            if p_low and p_low != low and p_low not in _STOPWORDS and len(p_low) > 1:
                tokens.append(p_low)
    return tokens


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return slug[:36] or "delta"


def _trim(text: str, max_len: int) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 3].rsplit(" ", 1)[0]
    return (cut or cleaned[: max_len - 3]) + "..."


@dataclass
class PlaybookBullet:
    """Single atomic ACE tactical playbook rule with feedback counters."""

    id: str
    domain: str
    tags: list[str] = field(default_factory=list)
    rule: str = ""
    anti_pattern: str = ""
    fix_example: str = ""
    helpful: int = 1
    harmful: int = 0
    provenance: str = "seed_v0.21.1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_compact_dict(self, score: Optional[float] = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "domain": self.domain,
            "tags": list(self.tags),
            "rule": self.rule,
            "anti_pattern": self.anti_pattern,
            "fix_example": self.fix_example,
            "helpful": int(self.helpful),
            "harmful": int(self.harmful),
        }
        if score is not None:
            out["score"] = round(float(score), 4)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlaybookBullet:
        raw_tags = data.get("tags") or []
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
        return cls(
            id=str(data["id"]).strip(),
            domain=str(data.get("domain") or "elodin_sdk").strip(),
            tags=tags,
            rule=str(data.get("rule") or "").strip(),
            anti_pattern=str(data.get("anti_pattern") or "").strip(),
            fix_example=str(data.get("fix_example") or "").strip(),
            helpful=int(data.get("helpful", 1)),
            harmful=int(data.get("harmful", 0)),
            provenance=str(data.get("provenance") or "seed_v0.21.1").strip(),
        )


class PlaybookStore:
    """Persistent store for ACE Living Delta Playbook rules with fast lexical+tag retrieval."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path).resolve() if path is not None else DEFAULT_PLAYBOOK_PATH
        self._bullets: list[PlaybookBullet] = []
        self._by_id: dict[str, PlaybookBullet] = {}
        self._load()

    def _load(self) -> None:
        self._bullets.clear()
        self._by_id.clear()
        if not self.path.exists():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        entries = raw.get("bullets", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        for item in entries:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            bullet = PlaybookBullet.from_dict(item)
            if bullet.id not in self._by_id:
                self._bullets.append(bullet)
                self._by_id[bullet.id] = bullet

    def save(self) -> None:
        """Persist playbook atomically without collapsing prior bullets."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "elodin_version": "0.21.1",
            "bullets": [b.to_dict() for b in self._bullets],
        }
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.path)

    def list_bullets(self) -> list[dict[str, Any]]:
        """Return all playbook bullets as dictionaries."""
        return [b.to_dict() for b in self._bullets]

    def get_bullet(self, bullet_id: str) -> Optional[PlaybookBullet]:
        """Look up a single playbook bullet by ID."""
        return self._by_id.get(bullet_id)

    def _score_bullet(
        self,
        bullet: PlaybookBullet,
        query_raw: str,
        query_tokens: list[str],
        df: dict[str, int],
        n_bullets: int,
    ) -> float:
        unique_q = list(dict.fromkeys(query_tokens))
        if not unique_q:
            return 0.0

        raw_tags = {t.lower() for t in bullet.tags}
        tag_toks = set(_tokenize(" ".join(bullet.tags)))
        domain_toks = set(_tokenize(bullet.domain))
        rule_toks = set(_tokenize(bullet.rule))
        anti_toks = set(_tokenize(bullet.anti_pattern))
        fix_toks = set(_tokenize(bullet.fix_example))
        all_toks = tag_toks | domain_toks | rule_toks | anti_toks | fix_toks

        lexical_score = 0.0
        matched = 0
        for tok in unique_q:
            if tok not in all_toks:
                continue
            matched += 1
            tok_df = df.get(tok, 1)
            idf = math.log(1.0 + (n_bullets - tok_df + 0.5) / (tok_df + 0.5))
            if tok in raw_tags:
                lexical_score += 3.5 * idf
            elif tok in tag_toks:
                lexical_score += 2.2 * idf
            if tok in rule_toks:
                lexical_score += 1.6 * idf
            if tok in anti_toks:
                lexical_score += 1.3 * idf
            if tok in fix_toks:
                lexical_score += 1.1 * idf
            if tok in domain_toks:
                lexical_score += 0.8 * idf

        q_lower = query_raw.lower()
        for raw_tag in raw_tags:
            if len(raw_tag) < 2:
                continue
            variants = {raw_tag, raw_tag.replace("_", " "), raw_tag.replace("-", " ")}
            if any(re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", q_lower) for v in variants):
                lexical_score += 2.4

        if bullet.id.lower() in q_lower:
            lexical_score += 2.5

        if lexical_score <= 0.0:
            return 0.0

        if matched >= 2 and len(unique_q) >= 2:
            lexical_score *= 1.0 + 0.15 * (matched / len(unique_q))

        # ACE feedback weighting: 1 + 0.15 * max(0, helpful - harmful)
        feedback_weight = 1.0 + 0.15 * max(0, int(bullet.helpful) - int(bullet.harmful))
        return lexical_score * feedback_weight

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top-k compact tactical playbook bullets weighted by ACE helpful/harmful score."""
        if not query or not query.strip() or top_k <= 0 or not self._bullets:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        n_bullets = len(self._bullets)
        df: dict[str, int] = {}
        for b in self._bullets:
            b_toks = set(
                _tokenize(
                    " ".join([b.domain, " ".join(b.tags), b.rule, b.anti_pattern, b.fix_example])
                )
            )
            for tok in b_toks:
                df[tok] = df.get(tok, 0) + 1

        scored: list[tuple[float, int, int, PlaybookBullet]] = []
        for idx, bullet in enumerate(self._bullets):
            sc = self._score_bullet(bullet, query, query_tokens, df, n_bullets)
            if sc > 0.0:
                net_feedback = int(bullet.helpful) - int(bullet.harmful)
                scored.append((sc, net_feedback, -idx, bullet))

        if not scored:
            return []

        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [b.to_compact_dict(score=sc) for sc, _nf, _neg_idx, b in scored[:top_k]]

    def record_feedback(self, bullet_id: str, *, helpful: bool, persist: bool = False) -> bool:
        """Increment helpful or harmful counter for a bullet, optionally persisting to disk."""
        bullet = self._by_id.get(bullet_id)
        if bullet is None:
            return False
        if helpful:
            bullet.helpful += 1
        else:
            bullet.harmful += 1
        if persist:
            self.save()
        return True

    def curate_from_trace(
        self,
        error_class: str,
        diagnosis: str,
        suggested_fix: str,
        *,
        domain: str = "elodin_sdk",
        tags: Optional[list[str]] = None,
        provenance: str = "trace_reflection",
        persist: bool = False,
    ) -> dict[str, Any]:
        """ACE Reflector/Curator: deduplicate against existing bullets or append an atomic delta rule.

        Never rewrites, summarizes away, or deletes prior bullets (prevents context collapse).
        """
        err_clean = (error_class or "runtime_error").strip()
        diag_clean = _trim(diagnosis, 160)
        fix_clean = _trim(suggested_fix, 180)
        if not diag_clean and not fix_clean:
            raise ValueError("At least one of diagnosis or suggested_fix must be non-empty.")

        err_slug = _slugify(err_clean)
        cand_tags: list[str] = []
        for t in [err_clean.lower(), err_slug, *(tags or [])]:
            ts = str(t).strip().lower()
            if ts and ts not in cand_tags:
                cand_tags.append(ts)
        # Supplement with high-signal identifier tokens from fix/diagnosis
        for tok in _tokenize(f"{err_clean} {fix_clean}"):
            if len(cand_tags) >= 8:
                break
            if tok not in cand_tags and len(tok) >= 3:
                cand_tags.append(tok)

        cand_tokens = set(_tokenize(f"{err_clean} {diag_clean} {fix_clean}"))

        # Deduplication scan across existing bullets
        best_dup: Optional[PlaybookBullet] = None
        best_sim = 0.0
        for existing in self._bullets:
            existing_tags_low = {t.lower() for t in existing.tags}
            if err_clean.lower() in existing_tags_low or err_slug in existing_tags_low:
                best_dup = existing
                best_sim = 1.0
                break
            ex_tokens = set(
                _tokenize(
                    f"{' '.join(existing.tags)} {existing.rule} {existing.anti_pattern} {existing.fix_example}"
                )
            )
            if not cand_tokens or not ex_tokens:
                continue
            inter = len(cand_tokens & ex_tokens)
            union = len(cand_tokens | ex_tokens)
            jaccard = inter / float(union) if union else 0.0
            containment = inter / float(min(len(cand_tokens), len(ex_tokens)))
            sim = max(jaccard, 0.85 * containment if containment >= 0.75 else 0.0)
            if sim >= 0.55 and sim > best_sim:
                best_sim = sim
                best_dup = existing

        if best_dup is not None:
            best_dup.helpful += 1
            for t in cand_tags:
                if t not in [et.lower() for et in best_dup.tags] and len(best_dup.tags) < 12:
                    best_dup.tags.append(t)
            if persist:
                self.save()
            return {
                "action": "reinforced",
                "deduplicated": True,
                "similarity": round(best_sim, 4),
                "bullet_id": best_dup.id,
                "bullet": best_dup.to_dict(),
                "total_bullets": len(self._bullets),
            }

        # Novel atomic delta bullet — append without modifying any prior bullets
        base_id = f"pb_trace_{err_slug}"
        new_id = base_id
        suffix = 2
        while new_id in self._by_id:
            new_id = f"{base_id}_{suffix}"
            suffix += 1

        rule_text = fix_clean or diag_clean
        anti_text = diag_clean or f"Triggers {err_clean}"
        new_bullet = PlaybookBullet(
            id=new_id,
            domain=domain.strip() or "elodin_sdk",
            tags=cand_tags,
            rule=rule_text,
            anti_pattern=anti_text,
            fix_example=fix_clean,
            helpful=1,
            harmful=0,
            provenance=provenance,
        )
        self._bullets.append(new_bullet)
        self._by_id[new_bullet.id] = new_bullet
        if persist:
            self.save()

        return {
            "action": "added",
            "deduplicated": False,
            "similarity": 0.0,
            "bullet_id": new_bullet.id,
            "bullet": new_bullet.to_dict(),
            "total_bullets": len(self._bullets),
        }
