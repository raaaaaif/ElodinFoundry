"""Versioned Elodin v0.21.1 Runtime Knowledge Base with progressive disclosure & BM25 retrieval."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from elodin_workbench.knowledge.playbook import PlaybookStore

DEFAULT_DOCS_DIR = Path(__file__).resolve().parent / "docs"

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
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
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

_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEP_SPLIT_RE = re.compile(r"[_.\-/]+")

# General physics/aerospace abbreviation synonyms (scored at reduced weight so exact terms always dominate).
_DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "ekf": ("kalman", "filter", "estimation"),
    "mekf": ("kalman", "filter", "estimation"),
    "ukf": ("kalman", "filter", "estimation"),
    "kf": ("kalman", "filter", "estimation"),
    "moon": ("lunar",),
    "lander": ("descent", "variable-mass"),
    "lyapunov": ("chaos", "sensitivity"),
    "cep": ("dispersion", "monte-carlo"),
    "stochastic": ("dispersion", "monte-carlo"),
    "oblate": ("j2", "oblateness"),
    "precession": ("j2", "oblateness"),
    "tumble": ("dzhanibekov", "inertia"),
    "sysid": ("system-id", "inverse"),
    "dag": ("ontology", "causal-dag"),
    "hypercube": ("lhs", "optimization"),
}


def _tokenize(text: str) -> list[str]:
    """Tokenize technical prose and identifiers (camelCase, snake_case, kebab-case, dotted APIs)."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        cleaned = raw.strip(".-_")
        if not cleaned:
            continue
        low = cleaned.lower()
        if low not in _STOPWORDS and len(low) > 1:
            tokens.append(low)
        # Emit sub-tokens for compound identifiers (SpatialTransform, elodin-db, params_spec, ui.viewport)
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


def _parse_scalar_or_list(raw_val: str) -> Any:
    """Parse a YAML-like frontmatter value using stdlib only (no PyYAML required)."""
    val = raw_val.strip()
    if not val:
        return ""
    if val.startswith("[") and val.endswith("]"):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            inner = val[1:-1].strip()
            if not inner:
                return []
            return [
                item.strip().strip('"').strip("'")
                for item in inner.split(",")
                if item.strip().strip('"').strip("'")
            ]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    return val


def _parse_frontmatter(raw_text: str, file_path: Path) -> tuple[dict[str, Any], str]:
    """Parse YAML-like header delimited by `---` lines and return (metadata, markdown_body)."""
    lines = raw_text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        raise ValueError(f"Knowledge doc missing frontmatter header: {file_path}")
    end_idx: Optional[int] = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"Knowledge doc has unterminated frontmatter header: {file_path}")

    meta: dict[str, Any] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        meta[key.strip()] = _parse_scalar_or_list(val)

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _extract_bounded_excerpt(content: str, query_tokens: set[str], budget: int) -> tuple[str, bool]:
    """Return full content if within budget, else highest-relevance sections bounded to `budget` chars."""
    if len(content) <= budget:
        return content, False
    if budget <= 40:
        return content[: max(0, budget)], True

    suffix = "\n... [truncated]"
    effective_budget = max(20, budget - len(suffix))

    # Split into H2 sections while preserving the document intro
    sections = re.split(r"(?m)(?=^##\s+)", content)
    sections = [s.strip() for s in sections if s.strip()]
    if len(sections) <= 1:
        cut = content[:effective_budget]
        if "\n" in cut:
            cut = cut.rsplit("\n", 1)[0]
        return cut + suffix, True

    intro = sections[0]
    rest = sections[1:]

    scored_sections: list[tuple[float, int, str]] = []
    for idx, sec in enumerate(rest):
        sec_tokens = set(_tokenize(sec))
        hits = len(query_tokens & sec_tokens)
        # Boost sections whose heading itself matches query terms
        heading = sec.splitlines()[0] if sec else ""
        heading_hits = len(query_tokens & set(_tokenize(heading)))
        scored_sections.append((hits + 2.0 * heading_hits, idx, sec))

    # Prioritize matching sections, breaking ties by original document order
    scored_sections.sort(key=lambda item: (-item[0], item[1]))

    selected_indices: list[int] = []
    used = len(intro) if len(intro) <= effective_budget // 2 else 0
    include_intro = used > 0

    for _score, idx, sec in scored_sections:
        sep_len = 2 if (include_intro or selected_indices) else 0
        if used + sep_len + len(sec) <= effective_budget:
            selected_indices.append(idx)
            used += sep_len + len(sec)

    if not selected_indices:
        # Take the best matching section (or intro) and trim cleanly to line boundary
        best = scored_sections[0][2] if scored_sections and scored_sections[0][0] > 0 else content
        cut = best[:effective_budget]
        if "\n" in cut:
            cut = cut.rsplit("\n", 1)[0]
        return cut + suffix, True

    selected_indices.sort()
    parts: list[str] = []
    if include_intro:
        parts.append(intro)
    parts.extend(rest[i] for i in selected_indices)
    joined = "\n\n".join(parts)
    if len(joined) > effective_budget:
        joined = joined[:effective_budget].rsplit("\n", 1)[0]
    return joined + suffix, True


class KnowledgeDoc(BaseModel):
    """A single versioned runtime knowledge module."""

    id: str
    title: str
    elodin_version: str
    tags: list[str] = Field(default_factory=list)
    summary: str
    path: str
    content: str


class KnowledgeBase:
    """Versioned runtime knowledge store supporting progressive disclosure, BM25+tag retrieval, and ACE Playbook."""

    def __init__(
        self,
        docs_dir: Optional[Path] = None,
        playbook_path: Optional[Path] = None,
    ):
        self.docs_dir = Path(docs_dir).resolve() if docs_dir is not None else DEFAULT_DOCS_DIR
        self.playbook = PlaybookStore(path=playbook_path)
        self._docs: list[KnowledgeDoc] = []
        self._by_id: dict[str, KnowledgeDoc] = {}

        # Precomputed lexical index structures
        self._body_tf: list[Counter[str]] = []
        self._body_len: list[int] = []
        self._title_tokens: list[set[str]] = []
        self._summary_tokens: list[set[str]] = []
        self._tag_tokens: list[set[str]] = []
        self._raw_tags: list[set[str]] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 1.0

        self._load_docs()
        self._build_index()

    def _load_docs(self) -> None:
        if not self.docs_dir.exists():
            return
        for md_path in sorted(self.docs_dir.glob("*.md")):
            raw = md_path.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw, md_path)
            doc_id = str(meta.get("id") or md_path.stem).strip()
            tags_raw = meta.get("tags", [])
            if isinstance(tags_raw, str):
                tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
            else:
                tags = [str(t).strip() for t in tags_raw if str(t).strip()]
            doc = KnowledgeDoc(
                id=doc_id,
                title=str(meta.get("title") or doc_id).strip(),
                elodin_version=str(meta.get("elodin_version") or "0.21.1").strip(),
                tags=tags,
                summary=str(meta.get("summary") or "").strip(),
                path=str(md_path),
                content=body,
            )
            self._docs.append(doc)
            self._by_id[doc.id] = doc

    def _build_index(self) -> None:
        self._body_tf.clear()
        self._body_len.clear()
        self._title_tokens.clear()
        self._summary_tokens.clear()
        self._tag_tokens.clear()
        self._raw_tags.clear()
        self._df.clear()

        for doc in self._docs:
            title_toks = _tokenize(doc.title)
            summary_toks = _tokenize(doc.summary)
            tag_toks = _tokenize(" ".join(doc.tags))
            content_toks = _tokenize(doc.content)

            all_toks = title_toks + summary_toks + tag_toks + content_toks
            tf = Counter(all_toks)
            self._body_tf.append(tf)
            self._body_len.append(max(len(all_toks), 1))
            self._title_tokens.append(set(title_toks))
            self._summary_tokens.append(set(summary_toks))
            self._tag_tokens.append(set(tag_toks))
            self._raw_tags.append({t.lower() for t in doc.tags})

            for tok in tf:
                self._df[tok] += 1

        if self._body_len:
            self._avg_len = sum(self._body_len) / len(self._body_len)
        else:
            self._avg_len = 1.0

    def list_index(self) -> list[dict[str, Any]]:
        """Return lightweight progressive-disclosure catalog (metadata only, never full bodies)."""
        return [
            {
                "id": doc.id,
                "title": doc.title,
                "elodin_version": doc.elodin_version,
                "tags": list(doc.tags),
                "summary": doc.summary,
            }
            for doc in self._docs
        ]

    def get_doc(self, doc_id: str) -> Optional[KnowledgeDoc]:
        """Fetch a single knowledge doc by its exact ID (or filename stem)."""
        if doc_id in self._by_id:
            return self._by_id[doc_id]
        stripped = doc_id[:-3] if doc_id.endswith(".md") else doc_id
        return self._by_id.get(stripped)

    def _score_doc(self, idx: int, query_raw: str, query_tokens: list[str]) -> float:
        """Compute Okapi BM25 + tag/title/phrase boost score for a single document."""
        n_docs = len(self._docs)
        if n_docs == 0 or not query_tokens:
            return 0.0

        k1 = 1.5
        b = 0.75
        tf = self._body_tf[idx]
        doc_len = self._body_len[idx]
        doc = self._docs[idx]

        score = 0.0
        unique_q = list(dict.fromkeys(query_tokens))
        matched_terms = 0

        for tok in unique_q:
            df = self._df.get(tok, 0)
            if df == 0:
                continue
            # Smooth positive IDF suited for focused domain corpora
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            freq = tf.get(tok, 0)
            if freq > 0:
                matched_terms += 1
                denom = freq + k1 * (1.0 - b + b * (doc_len / self._avg_len))
                score += idf * ((freq * (k1 + 1.0)) / denom)

            # Structured metadata boosts
            if tok in self._raw_tags[idx]:
                score += 3.2 * idf
            elif tok in self._tag_tokens[idx]:
                score += 2.0 * idf

            if tok in self._title_tokens[idx]:
                score += 1.6 * idf
            if tok in self._summary_tokens[idx]:
                score += 0.8 * idf

        # Gentle synonym expansion for canonical aerospace/physics abbreviations (0.45x weight)
        synonym_toks: list[str] = []
        seen_q = set(unique_q)
        for tok in unique_q:
            for syn in _DOMAIN_SYNONYMS.get(tok, ()):
                if syn not in seen_q:
                    seen_q.add(syn)
                    synonym_toks.append(syn)
        for syn in synonym_toks:
            df = self._df.get(syn, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            if syn in self._raw_tags[idx]:
                score += 1.4 * idf
            elif syn in self._tag_tokens[idx]:
                score += 0.9 * idf
            elif tf.get(syn, 0) > 0:
                score += 0.45 * idf

        # Multi-word phrase / exact raw tag word-boundary boost (e.g. "monte carlo", "elodin-db", "j2")
        q_lower = query_raw.lower()
        for raw_tag in self._raw_tags[idx]:
            if len(raw_tag) < 2:
                continue
            variants = {raw_tag, raw_tag.replace("-", " "), raw_tag.replace("_", " ")}
            if any(re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", q_lower) for v in variants):
                score += 2.5

        if re.search(rf"(?<![a-z0-9]){re.escape(doc.id.lower())}(?![a-z0-9])", q_lower):
            score += 2.5

        # Coverage bonus when multiple distinct query concepts co-occur in the same doc
        if matched_terms >= 2 and len(unique_q) >= 2:
            score *= 1.0 + 0.15 * (matched_terms / len(unique_q))

        return score

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        max_chars: int = 4500,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k docs via BM25 + tag boost with provenance and bounded total chars."""
        if not query or not query.strip() or top_k <= 0 or max_chars <= 0:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scored: list[tuple[float, int]] = []
        for idx in range(len(self._docs)):
            s = self._score_doc(idx, query, query_tokens)
            if s > 0.0:
                scored.append((s, idx))

        if not scored:
            return []

        scored.sort(key=lambda item: (-item[0], item[1]))
        top_matches = scored[:top_k]
        query_set = set(query_tokens)

        total_raw_chars = sum(len(self._docs[idx].content) for _, idx in top_matches)
        budgets: list[int]
        if total_raw_chars <= max_chars:
            budgets = [len(self._docs[idx].content) for _, idx in top_matches]
        else:
            # Allocate larger share to higher-ranked matches while bounding sum <= max_chars
            weights = [1.0 / (rank + 1) for rank in range(len(top_matches))]
            w_sum = sum(weights)
            budgets = [max(1, int(max_chars * (w / w_sum))) for w in weights]
            # Adjust rounding so sum(budgets) <= max_chars
            diff = max_chars - sum(budgets)
            if diff > 0:
                budgets[0] += diff
            elif diff < 0:
                budgets[-1] = max(1, budgets[-1] + diff)

        results: list[dict[str, Any]] = []
        remaining = max_chars
        for rank, (score, idx) in enumerate(top_matches):
            if remaining <= 0:
                break
            doc = self._docs[idx]
            alloc = min(budgets[rank], remaining)
            excerpt, truncated = _extract_bounded_excerpt(doc.content, query_set, alloc)
            # Reclaim unused budget for subsequent results
            remaining -= len(excerpt)
            results.append(
                {
                    "id": doc.id,
                    "doc_id": doc.id,
                    "title": doc.title,
                    "elodin_version": doc.elodin_version,
                    "tags": list(doc.tags),
                    "summary": doc.summary,
                    "score": round(score, 4),
                    "provenance": {
                        "doc_id": doc.id,
                        "elodin_version": doc.elodin_version,
                        "path": doc.path,
                    },
                    "content": excerpt,
                    "truncated": truncated,
                }
            )

        return results

    def retrieve_with_playbook(
        self,
        query: str,
        top_k: int = 2,
        playbook_top_k: int = 3,
        max_chars: int = 4500,
    ) -> dict[str, Any]:
        """Retrieve top-k KB excerpts alongside top-k ACE Living Delta Playbook tactical rules."""
        return {
            "query": query,
            "elodin_version": "0.21.1",
            "results": self.retrieve(query, top_k=top_k, max_chars=max_chars),
            "playbook_bullets": self.playbook.retrieve(query, top_k=playbook_top_k),
        }
