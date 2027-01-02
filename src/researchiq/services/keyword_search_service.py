"""Keyword retrieval with PostgreSQL full-text search."""

import logging
import re
import uuid

from sqlalchemy import Integer, Row, cast, func, literal_column
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.core.observability import observe
from researchiq.models import DocumentChunk
from researchiq.services.exceptions import RetrievalError
from researchiq.services.retrieval_service import read_scope, select_current_chunks

logger = logging.getLogger(__name__)

# Must match the configuration of the generated column.
TEXT_SEARCH_CONFIG = literal_column("'english'::regconfig")
MAX_TERMS = 32
# Quoted phrases, -exclusions and OR are instructions we should obey exactly.
EXPLICIT_SYNTAX = re.compile(r'"|(^|\s)-\w|\sOR\s')


def _tsquery(query: str):
    # websearch_to_tsquery accepts any input without raising syntax errors.
    return func.websearch_to_tsquery(TEXT_SEARCH_CONFIG, query)


async def keyword_search(
    db: AsyncSession,
    owner_id: uuid.UUID,
    query: str,
    top_k: int,
    document_id: uuid.UUID | None = None,
) -> list[Row]:
    """Return the owner's best keyword matches, best first.

    A plain question matches chunks containing any of its words, because requiring
    all of them usually matches nothing. Chunks that satisfy the whole query come
    first, then those with more distinct words, then by cover density.
    """
    query = query.replace("\x00", " ").strip()  # PostgreSQL text cannot hold NUL
    if not query:
        return []

    strict = _tsquery(query)
    order = []
    if EXPLICIT_SYNTAX.search(query):
        match = strict
    else:
        words = dict.fromkeys(
            w for w in query.split() if w.lower() not in {"or", "and"}
        )
        terms = list(words)[:MAX_TERMS]
        if not terms:
            return []
        match = _tsquery(" OR ".join(terms))
        matched_terms = sum(
            cast(DocumentChunk.content_tsv.bool_op("@@")(_tsquery(t)), Integer)
            for t in terms
        )
        order = [
            DocumentChunk.content_tsv.bool_op("@@")(strict).desc(),
            matched_terms.desc(),
        ]

    rank = func.ts_rank_cd(DocumentChunk.content_tsv, match)
    statement = (
        select_current_chunks(owner_id, document_id)
        .where(
            DocumentChunk.content_tsv.bool_op("@@")(match),
            # An exclusion-only query matches everything else with rank 0.
            rank > 0,
        )
        .order_by(*order, rank.desc(), DocumentChunk.id)
        .limit(top_k)
    )
    try:
        async with read_scope(db):
            with observe("retrieval.keyword", as_type="retriever") as span:
                rows = list((await db.execute(statement)).all())
                span.update(retrieved_chunks=len(rows), candidate_k=top_k)
            return rows
    except SQLAlchemyError as error:
        logger.error("Keyword search failed: %s", type(error).__name__)
        raise RetrievalError("Search is temporarily unavailable.") from error
