from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from fact_checker.db import FactDatabase
from fact_checker.models import SourceArticle, VerifiedFact
from fact_checker.ollama_client import OllamaClient
from fact_checker.sources import get_sources
from fact_checker.text import is_death_claim_text, keyword_score


logger = logging.getLogger(__name__)


class FactCheckPipeline:
    def __init__(
        self,
        db: FactDatabase,
        ollama: OllamaClient,
        per_source_limit: int = 2,
        max_workers: int = 8,
    ) -> None:
        self.db = db
        self.ollama = ollama
        self.per_source_limit = per_source_limit
        self.max_workers = max_workers

    def run(self, claim: str) -> tuple[int, VerifiedFact, list[SourceArticle]]:
        logger.info("Starting fact check: %s", claim)
        articles = self.collect_articles(claim)
        if articles:
            articles = self.ollama.filter_relevant_articles(claim, articles)

        if len(articles) < 2:
            logger.warning(
                "Only %s semantically relevant article(s) found. Returning not_enough_evidence.",
                len(articles),
            )
            fact = VerifiedFact(
                original_claim=claim,
                verdict="not_enough_evidence",
                verified_story=(
                    "Not enough relevant independent sources were found to verify "
                    "this exact claim."
                ),
                confidence=0.0,
                agreed_points=[],
                disputed_points=[],
                missing_context=[
                    "Need at least two relevant independent source reports about the exact claim."
                ],
            )
            fact_id = self.db.save(fact, articles)
            logger.info("Saved checked fact to database with id=%s", fact_id)
            return fact_id, fact, articles

        if self._should_use_deterministic_verdict(claim, articles):
            logger.info(
                "Using deterministic verdict because articles only refute a death claim."
            )
            fact = self._fallback_fact(claim, articles)
            fact_id = self.db.save(fact, articles)
            logger.info("Saved checked fact to database with id=%s", fact_id)
            return fact_id, fact, articles

        logger.info("Collected %s source articles. Sending to Ollama.", len(articles))
        try:
            fact = self.ollama.verify(claim, articles)
        except Exception as exc:
            logger.warning(
                "Ollama final verification failed/slow (%s). Using deterministic fallback.",
                exc,
            )
            fact = self._fallback_fact(claim, articles)

        logger.info(
            "Ollama returned verdict=%s confidence=%.2f",
            fact.verdict,
            fact.confidence,
        )
        fact_id = self.db.save(fact, articles)
        logger.info("Saved checked fact to database with id=%s", fact_id)
        return fact_id, fact, articles

    def collect_articles(self, claim: str) -> list[SourceArticle]:
        sources = get_sources()
        articles: list[SourceArticle] = []
        logger.info("Collecting articles from %s sources", len(sources))

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(source.search, claim, self.per_source_limit): source.name
                for source in sources
            }

            for future in as_completed(futures):
                source_name = futures[future]
                try:
                    source_articles = future.result()
                    articles.extend(source_articles)
                    logger.info(
                        "%s returned %s relevant article(s)",
                        source_name,
                        len(source_articles),
                    )
                except Exception as exc:
                    logger.warning("%s failed: %s", source_name, exc)

        articles.extend(self._load_cached_articles(claim))
        articles = self._dedupe_by_url(articles)

        return sorted(
            articles,
            key=lambda article: article.relevance_score,
            reverse=True,
        )

    def _load_cached_articles(self, claim: str) -> list[SourceArticle]:
        """Підвантажує раніше збережені статті з бази даних як додаткові
        джерела. Це робить накопичену базу корисною: новини, зібрані під час
        попередніх перевірок, повторно використовуються й проходять ті самі
        семантичні фільтри, що й свіжозібрані статті."""
        try:
            cached = self.db.load_articles()
        except Exception as exc:
            logger.warning("Could not load cached articles from database: %s", exc)
            return []

        for article in cached:
            haystack = " ".join(
                part for part in [article.title, article.snippet or ""] if part
            )
            article.relevance_score = keyword_score(claim, haystack)
            article.source_name = f"{article.source_name} (архів)"

        logger.info("Loaded %s cached article(s) from database", len(cached))
        return cached

    def _dedupe_by_url(self, articles: list[SourceArticle]) -> list[SourceArticle]:
        """Прибирає повтори за URL. Свіжозібрані статті йдуть першими, тому за
        наявності дубліката зберігається саме свіжа версія, а не архівна."""
        seen: set[str] = set()
        deduped: list[SourceArticle] = []
        for article in articles:
            key = article.url or f"{article.source_name}:{article.title}"
            if key in seen:
                continue
            seen.add(key)
            deduped.append(article)
        return deduped

    def _should_use_deterministic_verdict(
        self,
        claim: str,
        articles: list[SourceArticle],
    ) -> bool:
        if not is_death_claim_text(claim):
            return False
        relations = {article.semantic_relation for article in articles}
        return bool(articles) and relations <= {"refutes"}

    def _fallback_fact(self, claim: str, articles: list[SourceArticle]) -> VerifiedFact:
        supports = [article for article in articles if article.semantic_relation == "supports"]
        refutes = [article for article in articles if article.semantic_relation == "refutes"]

        if len(refutes) >= 2 and not supports:
            verdict = "false"
            confidence = 0.8
            story = (
                f"The claim '{claim}' is not supported by the collected sources. "
                "The relevant reports instead describe the subject as appearing, "
                "meeting, speaking, or otherwise being active, which is evidence "
                "against the death claim."
            )
        elif len(supports) >= 2 and not refutes:
            verdict = "mostly_true"
            confidence = 0.7
            story = "Multiple collected sources appear to support the checked claim."
        elif supports and refutes:
            verdict = "mixed"
            confidence = 0.45
            story = "The collected sources contain both supporting and contradicting signals."
        else:
            verdict = "not_enough_evidence"
            confidence = 0.0
            story = "Not enough semantically relevant source material was found to verify this exact claim."

        return VerifiedFact(
            original_claim=claim,
            verdict=verdict,
            verified_story=story,
            confidence=confidence,
            agreed_points=[
                f"{article.source_name}: {article.title}"
                for article in [*refutes, *supports][:5]
            ],
            disputed_points=[],
            missing_context=[
                "Ollama did not return a final synthesis in time, so this is a deterministic fallback."
            ],
        )
