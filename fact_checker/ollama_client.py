from __future__ import annotations

import json
import logging
import math

import requests

from fact_checker.models import SourceArticle, VerifiedFact
from fact_checker.text import classify_semantic_relation, is_relevant_match


logger = logging.getLogger(__name__)

# Minimum cosine similarity (claim vs. article) for an article to count as
# semantically about the same news. Keyword overlap alone is not enough: an
# article only needs to *mean* the same thing, not share the same words.
EMBED_RELEVANCE_THRESHOLD = 0.55


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "gemma:latest",
        embed_model: str = "nomic-embed-text",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embed_model = embed_model
        # Set to False after the first failed embedding call so we stop
        # retrying a model that is not installed and fall back to keywords.
        self._embeddings_available = True

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        """Return one embedding vector per input text, or None if the embedding
        model is unavailable (so callers can fall back to keyword matching)."""
        if not texts or not self._embeddings_available:
            return None
        try:
            response = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.embed_model, "input": texts},
                timeout=60,
            )
            response.raise_for_status()
            vectors = response.json().get("embeddings")
        except (requests.RequestException, ValueError) as exc:
            logger.warning(
                "Embedding model %r unavailable (%s). Falling back to keyword "
                "relevance. Run `ollama pull %s` to enable semantic matching.",
                self.embed_model,
                exc,
                self.embed_model,
            )
            self._embeddings_available = False
            return None

        if not isinstance(vectors, list) or len(vectors) != len(texts):
            logger.warning("Embedding endpoint returned an unexpected shape.")
            return None
        return vectors

    def _embedding_relevance_filter(
        self,
        claim: str,
        articles: list[SourceArticle],
    ) -> list[SourceArticle]:
        """Drop articles that only share keywords with the claim but are not
        semantically about the same news. Uses embedding cosine similarity so
        relevance is judged by meaning, not by coincidental word overlap. If the
        embedding model is unavailable, every article is kept unchanged."""
        texts = [
            _compact_for_prompt(
                " ".join(
                    part
                    for part in [article.title, article.snippet or "", article.text or ""]
                    if part
                ),
                2000,
            )
            for article in articles
        ]
        vectors = self.embed([claim, *texts])
        if vectors is None:
            return articles

        claim_vec = vectors[0]
        kept: list[SourceArticle] = []
        for article, vector in zip(articles, vectors[1:]):
            similarity = _cosine(claim_vec, vector)
            # supports/refutes come from strong deterministic signals (e.g. a
            # death claim refuted by the person appearing publicly); keep those
            # even if surface wording diverges. Weaker "context" hits must clear
            # the semantic bar.
            if (
                similarity < EMBED_RELEVANCE_THRESHOLD
                and article.semantic_relation not in {"supports", "refutes"}
            ):
                logger.info(
                    "Embedding filter dropped coincidental match [sim=%.2f] %s: %s",
                    similarity,
                    article.source_name,
                    article.title,
                )
                continue
            article.relevance_score = max(article.relevance_score, similarity)
            kept.append(article)

        kept.sort(key=lambda item: item.relevance_score, reverse=True)
        logger.info(
            "Embedding relevance filter kept %s/%s article(s) (threshold=%.2f)",
            len(kept),
            len(articles),
            EMBED_RELEVANCE_THRESHOLD,
        )
        return kept

    def verify(self, claim: str, articles: list[SourceArticle]) -> VerifiedFact:
        logger.info(
            "Calling Ollama model=%s url=%s with %s article(s)",
            self.model,
            self.base_url,
            len(articles),
        )
        payload = {
            "model": self.model,
            "prompt": self._build_prompt(claim, articles),
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_predict": 700},
        }
        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=90,
        )
        response.raise_for_status()
        data = response.json()
        logger.debug("Raw Ollama response: %s", data.get("response", "")[:1000])
        result = json.loads(data["response"])
        return VerifiedFact(
            original_claim=claim,
            verdict=str(result.get("verdict", "unknown")),
            verified_story=str(result.get("verified_story", "")),
            confidence=float(result.get("confidence", 0.0)),
            agreed_points=_as_list(result.get("agreed_points", [])),
            disputed_points=_as_list(result.get("disputed_points", [])),
            missing_context=_as_list(result.get("missing_context", [])),
        )

    def filter_relevant_articles(
        self,
        claim: str,
        articles: list[SourceArticle],
        limit: int = 12,
    ) -> list[SourceArticle]:
        if not articles:
            return []

        deterministic_articles = _deterministic_filter_articles(claim, articles, limit)
        if not deterministic_articles:
            logger.info("Deterministic semantic filter kept 0/%s article(s)", len(articles))
            return []

        deterministic_articles = self._embedding_relevance_filter(
            claim, deterministic_articles
        )
        if not deterministic_articles:
            logger.info("Embedding relevance filter kept 0 article(s)")
            return []

        logger.info(
            "Deterministic semantic filter kept %s/%s article(s)",
            len(deterministic_articles),
            len(articles),
        )
        for article in deterministic_articles:
            logger.info(
                "Deterministic keep [%s %.2f] %s: %s",
                article.semantic_relation,
                article.relevance_score,
                article.source_name,
                article.title,
            )

        payload = {
            "model": self.model,
            "prompt": self._build_filter_prompt(claim, deterministic_articles),
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_predict": 600},
        }
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=45,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.warning(
                "Ollama semantic filter unavailable/slow (%s). Using deterministic filter.",
                exc,
            )
            return deterministic_articles

        data = response.json()
        logger.debug("Raw relevance response: %s", data.get("response", "")[:2000])
        try:
            result = json.loads(data["response"])
        except (KeyError, json.JSONDecodeError) as exc:
            logger.warning(
                "Invalid semantic filter response (%s). Using deterministic filter.",
                exc,
            )
            return deterministic_articles

        decisions = result.get("articles", [])
        if not isinstance(decisions, list):
            logger.warning("Semantic filter returned invalid articles field")
            return deterministic_articles

        by_id = {index: article for index, article in enumerate(deterministic_articles, start=1)}
        selected: list[SourceArticle] = []
        for decision in decisions:
            if not isinstance(decision, dict):
                continue
            try:
                article_id = int(decision.get("id"))
            except (TypeError, ValueError):
                continue

            article = by_id.get(article_id)
            if article is None:
                continue

            relation = str(decision.get("relation", "unrelated")).strip().lower()
            if relation not in {"supports", "refutes", "context"}:
                continue

            score = _safe_float(decision.get("score"), 0.0)
            if score < 0.35:
                continue

            guard_text = " ".join(
                part
                for part in [
                    article.title,
                    article.snippet or "",
                    article.text or "",
                    str(decision.get("reason", "")),
                ]
                if part
            )
            if not is_relevant_match(claim, guard_text):
                logger.info(
                    "Rejected by deterministic guard [%s %.2f] %s: %s",
                    relation,
                    score,
                    article.source_name,
                    article.title,
                )
                continue

            if article.semantic_relation in {"supports", "refutes"}:
                relation = article.semantic_relation
            article.semantic_relation = relation
            article.semantic_reason = str(decision.get("reason", "")).strip() or article.semantic_reason
            article.relevance_score = max(article.relevance_score, score)
            selected.append(article)

        selected.sort(key=lambda item: item.relevance_score, reverse=True)
        logger.info(
            "Semantic filter kept %s/%s article(s)",
            len(selected[:limit]),
            len(deterministic_articles),
        )
        for article in selected[:limit]:
            logger.info(
                "Kept [%s %.2f] %s: %s",
                article.semantic_relation,
                article.relevance_score,
                article.source_name,
                article.title,
            )
        return selected[:limit] or deterministic_articles

    def _build_prompt(self, claim: str, articles: list[SourceArticle]) -> str:
        source_blocks = []
        for index, article in enumerate(articles, start=1):
            source_blocks.append(
                "\n".join(
                    [
                        f"Source {index}: {article.source_name}",
                        f"Title: {article.title}",
                        f"URL: {article.url}",
                        f"Date: {article.published_at or 'unknown'}",
                        f"Relation to claim: {article.semantic_relation}",
                        f"Relation reason: {article.semantic_reason or 'not provided'}",
                        f"Text: {article.text or article.snippet or ''}",
                    ]
                )
            )

        return f"""
You are verifying a news claim using independent news sources.

Claim to verify:
{claim}

Source material:
{chr(10).join(source_blocks)}

Rules:
- Use only the provided source material.
- The answer must address the exact claim, not a loosely related topic.
- Treat each source's "Relation to claim" as the reason it was included.
- Do not change the topic to a secondary entity mentioned in a source.
- CHECK DIRECTION, but do not invent a reversal. First identify the single main
  action in the claim and WHO performs it (the actor) and WHO receives it (the
  target). Then look in the sources ONLY at who performs that same action:
    * If the sources show the SAME actor performing that action, the claim is
      TRUE/supported -- do NOT mark it false. (e.g. claim "Ukraine attacked the
      city", sources "Ukraine attacked the city" => true.)
    * Mark it FALSE only if the sources clearly show a DIFFERENT actor performed
      that action, i.e. the actor and target are swapped. (e.g. claim "Russia
      attacked the city", sources "Ukraine attacked the city" => false.)
  Ignore other countries or people mentioned for unrelated reasons (hosting an
  event, commenting, etc.) -- they are NOT the actor of the claim's action and
  must not be treated as a reversal. Never produce a self-contradictory story.
- If the sources do not directly discuss the exact claim, return verdict "not_enough_evidence".
- For a claim that a public figure is dead, recent reports of that same person
  speaking, meeting officials, appearing publicly, or making decisions are
  evidence against the death claim.
- Do not invent details.
- Lower confidence when sources are weak, indirect, or disagree.
- Write ALL user-facing text (verified_story, agreed_points, disputed_points,
  missing_context) in English only, even if the claim or the sources are in
  another language. Never output Russian or any non-English text.

Return only a JSON object:
{{
  "verdict": "true|mostly_true|mixed|mostly_false|false|not_enough_evidence",
  "verified_story": "short verified version of the story",
  "confidence": 0.0,
  "agreed_points": ["points supported by multiple sources"],
  "disputed_points": ["points that conflict or are not confirmed"],
  "missing_context": ["what is still needed for full verification"]
}}
""".strip()

    def _build_filter_prompt(self, claim: str, articles: list[SourceArticle]) -> str:
        blocks = []
        for index, article in enumerate(articles, start=1):
            blocks.append(
                "\n".join(
                    [
                        f"ID: {index}",
                        f"Source: {article.source_name}",
                        f"Title: {article.title}",
                        f"Snippet/Text: {_compact_for_prompt(article.text or article.snippet or '')}",
                    ]
                )
            )

        return f"""
You are a strict semantic relevance filter for fact checking.

Claim:
{claim}

Candidate articles:
{chr(10).join(blocks)}

Task:
Classify each candidate article by whether it is useful for checking the exact claim.

Relations:
- "supports": directly supports the claim.
- "refutes": directly contradicts the claim or gives evidence against it.
- "context": directly discusses the same exact claim but is not enough alone.
- "unrelated": only shares keywords, discusses a different person/event, or would make the fact check drift.

Important:
- Match the exact subject and predicate of the claim.
- CHECK DIRECTION / ROLES, but do not invent a reversal. Identify the claim's
  main action and who performs it. Look at who performs that SAME action in the
  article:
    * SAME actor performing the action => "supports".
    * A DIFFERENT actor performing it (actor and target swapped) => "refutes".
  Example: claim "Russia attacked the city", article "Ukraine attacked the city"
  => "refutes". But claim "Ukraine attacked the city", article "Ukraine attacked
  the city" => "supports". Other countries/people mentioned for unrelated reasons
  (hosting an event, reacting, etc.) are NOT the actor and are NOT a reversal.
- For "X is dead", articles about X speaking, meeting, appearing, or making decisions are "refutes".
- For "X is dead", articles about X's critic, ally, aide, opponent, or victim dying are "unrelated".
- If the article is about a different topic, mark it "unrelated" even if it contains the same keywords.
- Write every "reason" in English only, regardless of the article's language.

Return only JSON:
{{
  "articles": [
    {{
      "id": 1,
      "relation": "supports|refutes|context|unrelated",
      "score": 0.0,
      "reason": "short reason"
    }}
  ]
}}
""".strip()


def _as_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    return [str(value)]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _safe_float(value: object, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _compact_for_prompt(text: str, max_chars: int = 1200) -> str:
    return " ".join(text.split())[:max_chars]


def _deterministic_filter_articles(
    claim: str,
    articles: list[SourceArticle],
    limit: int,
) -> list[SourceArticle]:
    selected: list[SourceArticle] = []
    for article in articles:
        relation = classify_semantic_relation(
            claim,
            " ".join(
                part
                for part in [article.title, article.snippet or "", article.text or ""]
                if part
            ),
        )
        if relation == "unrelated":
            continue

        article.semantic_relation = relation
        article.semantic_reason = _default_relation_reason(relation)
        article.relevance_score = max(article.relevance_score, _relation_score(relation))
        selected.append(article)

    selected.sort(key=lambda item: item.relevance_score, reverse=True)
    return selected[:limit]


def _relation_score(relation: str) -> float:
    if relation == "supports":
        return 0.95
    if relation == "refutes":
        return 0.9
    return 0.65


def _default_relation_reason(relation: str) -> str:
    if relation == "supports":
        return "The article appears to directly support the checked claim."
    if relation == "refutes":
        return "The article appears to give evidence against the checked claim."
    return "The article appears to discuss the exact claim but needs interpretation."
