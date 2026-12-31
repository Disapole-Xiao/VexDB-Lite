"""Call VexDB-Lite's hybrid SQL table function."""

DEFAULT_TOKENIZER = "bigram"


def _fts_query(connection, text, tokenizer=DEFAULT_TOKENIZER):
    return connection.execute("SELECT vexdb_fts_query(?, ?)", (tokenizer, text)).fetchone()[0]


def search(connection, text, query_vector, limit=10, candidates=100, *,
           collection="documents", tokenizer=DEFAULT_TOKENIZER, keyword_weight=1, vector_weight=1, rank_constant=60):
    """Return ranked (rowid, RRF score) pairs from the SQLite extension."""
    if limit < 1 or candidates < limit:
        raise ValueError("require 1 <= limit <= candidates")
    if not query_vector:
        raise ValueError("query_vector is required")
    expression = _fts_query(connection, text, tokenizer)
    return connection.execute(
        "SELECT docid, rrf_score FROM vexdb_hybrid_search(?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ORDER BY rrf_score DESC, docid ASC",
        (collection + "_fts", collection + "_vec", expression,
         query_vector, limit, candidates, keyword_weight, vector_weight, rank_constant),
    ).fetchall()
