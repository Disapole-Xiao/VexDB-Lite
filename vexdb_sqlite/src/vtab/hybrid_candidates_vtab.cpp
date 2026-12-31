#include "vexdb_sqlite_internal.h"
#include "vtab/hybrid_candidates_vtab.h"

#include <cctype>
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace {

struct Table : sqlite3_vtab {
    sqlite3 *db = nullptr;
    bool fused = false;
};

struct Candidate {
    sqlite3_int64 docid;
    int rank;
    bool keyword;
};

struct FusedRow {
    sqlite3_int64 docid;
    double score = 0;
    int keyword_rank = 0;
    int vector_rank = 0;
};

struct Cursor : sqlite3_vtab_cursor {
    std::vector<Candidate> rows;
    std::vector<FusedRow> fused_rows;
    size_t position = 0;
};

constexpr int kRankConstant = 60;

int SetError(Table *table, const char *message) {
    sqlite3_free(table->zErrMsg);
    table->zErrMsg = sqlite3_mprintf("hybrid candidates: %s", message);
    return SQLITE_ERROR;
}

bool Identifier(const char *name) {
    if (!name || !*name) return false;
    const unsigned char first = static_cast<unsigned char>(*name);
    if (!(std::isalpha(first) || first == '_')) return false;
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(name + 1); *p; ++p) {
        if (!(std::isalnum(*p) || *p == '_')) return false;
    }
    return true;
}

int Connect(sqlite3 *db, bool fused, sqlite3_vtab **out) {
    const char *schema = fused
        ? "CREATE TABLE x(docid INTEGER, rrf_score REAL, keyword_rank INTEGER, "
          "vector_rank INTEGER, fts_table HIDDEN, vector_table HIDDEN, "
          "fts_query HIDDEN, query_vector HIDDEN, top_k HIDDEN, candidate_k HIDDEN, "
          "keyword_weight HIDDEN, vector_weight HIDDEN, rank_constant HIDDEN)"
        : "CREATE TABLE x(docid INTEGER, source TEXT, source_rank INTEGER, "
          "fts_table HIDDEN, vector_table HIDDEN, fts_query HIDDEN, "
          "query_vector HIDDEN, candidate_k HIDDEN)";
    const int rc = sqlite3_declare_vtab(db, schema);
    if (rc != SQLITE_OK) return rc;
    auto *table = new Table();
    table->db = db;
    table->fused = fused;
    *out = table;
    return SQLITE_OK;
}

int ConnectCandidates(sqlite3 *db, void *, int, const char *const *,
                      sqlite3_vtab **out, char **) {
    return Connect(db, false, out);
}

int ConnectSearch(sqlite3 *db, void *, int, const char *const *,
                  sqlite3_vtab **out, char **) {
    return Connect(db, true, out);
}

int BestIndex(sqlite3_vtab *base, sqlite3_index_info *info) {
    const bool fused = static_cast<Table *>(base)->fused;
    const int arguments = fused ? 9 : 5;
    const int first_argument_column = fused ? 4 : 3;
    int found[9] = {};
    for (int i = 0; i < info->nConstraint; ++i) {
        const auto &constraint = info->aConstraint[i];
        const int argument = constraint.iColumn - first_argument_column;
        if (argument < 0 || argument >= arguments ||
            constraint.op != SQLITE_INDEX_CONSTRAINT_EQ || !constraint.usable) continue;
        found[argument] = i + 1;
    }
    int next = 1;
    for (int argument = 0; argument < arguments; ++argument) {
        if (!found[argument]) continue;
        auto &usage = info->aConstraintUsage[found[argument] - 1];
        usage.argvIndex = next++;
        usage.omit = 1;
    }
    info->idxNum = 0;
    for (int argument = 0; argument < arguments; ++argument) {
        if (found[argument]) info->idxNum |= 1 << argument;
    }
    const int required = fused ? 6 : 5;
    info->estimatedCost = (info->idxNum & ((1 << required) - 1)) == (1 << required) - 1
                              ? 100.0 : 1e12;
    return SQLITE_OK;
}

int Disconnect(sqlite3_vtab *base) {
    delete static_cast<Table *>(base);
    return SQLITE_OK;
}

int Open(sqlite3_vtab *base, sqlite3_vtab_cursor **out) {
    auto *cursor = new Cursor();
    cursor->pVtab = base;
    *out = cursor;
    return SQLITE_OK;
}

int Close(sqlite3_vtab_cursor *base) {
    delete static_cast<Cursor *>(base);
    return SQLITE_OK;
}

int ReadCandidates(Table *table, Cursor *cursor, const std::string &sql,
                   sqlite3_value *query, int limit, bool keyword) {
    sqlite3_stmt *statement = nullptr;
    int rc = sqlite3_prepare_v2(table->db, sql.c_str(), -1, &statement, nullptr);
    if (rc != SQLITE_OK) return SetError(table, sqlite3_errmsg(table->db));
    sqlite3_bind_value(statement, 1, query);
    sqlite3_bind_int(statement, 2, limit);
    int rank = 0;
    while ((rc = sqlite3_step(statement)) == SQLITE_ROW) {
        cursor->rows.push_back({sqlite3_column_int64(statement, 0), ++rank, keyword});
    }
    if (rc != SQLITE_DONE) {
        const std::string message = sqlite3_errmsg(table->db);
        sqlite3_finalize(statement);
        return SetError(table, message.c_str());
    }
    sqlite3_finalize(statement);
    return SQLITE_OK;
}

int Filter(sqlite3_vtab_cursor *base, int idx_num, const char *, int argc,
           sqlite3_value **argv) {
    auto *cursor = static_cast<Cursor *>(base);
    auto *table = static_cast<Table *>(base->pVtab);
    cursor->rows.clear();
    cursor->fused_rows.clear();
    cursor->position = 0;
    const bool weighted = table->fused && argc == 9;
    const int arguments = weighted ? 9 : (table->fused ? 6 : 5);
    if (idx_num != (1 << arguments) - 1 || argc != arguments) {
        return SetError(table, table->fused ? "expected six arguments or nine with RRF options"
                                           : "five arguments are required");
    }
    double weights[2] = {1, 1};
    double constant = kRankConstant;
    if (weighted) {
        for (int i = 0; i < 2; ++i) {
            const int type = sqlite3_value_type(argv[6 + i]);
            weights[i] = sqlite3_value_double(argv[6 + i]);
            if ((type != SQLITE_INTEGER && type != SQLITE_FLOAT) ||
                !std::isfinite(weights[i]) || weights[i] < 0) {
                return SetError(table, "weights must be finite nonnegative numbers");
            }
        }
        if (!weights[0] && !weights[1]) return SetError(table, "both weights are zero");
        constant = sqlite3_value_double(argv[8]);
        if (sqlite3_value_type(argv[8]) != SQLITE_INTEGER || constant < 1)
            return SetError(table, "rank_constant must be a positive integer");
    }
    if (sqlite3_value_type(argv[0]) != SQLITE_TEXT ||
        sqlite3_value_type(argv[1]) != SQLITE_TEXT ||
        !Identifier(reinterpret_cast<const char *>(sqlite3_value_text(argv[0]))) ||
        !Identifier(reinterpret_cast<const char *>(sqlite3_value_text(argv[1])))) {
        return SetError(table, "table names must be simple SQL identifiers");
    }
    const int candidate_arg = table->fused ? 5 : 4;
    if (sqlite3_value_type(argv[candidate_arg]) != SQLITE_INTEGER ||
        sqlite3_value_int64(argv[candidate_arg]) < 1 ||
        sqlite3_value_int64(argv[candidate_arg]) > 10000) {
        return SetError(table, "candidate_k must be an integer from 1 to 10000");
    }
    if (table->fused && (sqlite3_value_type(argv[4]) != SQLITE_INTEGER ||
        sqlite3_value_int64(argv[4]) < 1 ||
        sqlite3_value_int64(argv[4]) > sqlite3_value_int64(argv[5]))) {
        return SetError(table, "top_k must be an integer from 1 to candidate_k");
    }
    if (sqlite3_value_type(argv[2]) != SQLITE_TEXT ||
        sqlite3_value_type(argv[3]) == SQLITE_NULL) {
        return SetError(table, "fts_query must be text and query_vector is required");
    }
    const std::string fts(reinterpret_cast<const char *>(sqlite3_value_text(argv[0])));
    const std::string vector(reinterpret_cast<const char *>(sqlite3_value_text(argv[1])));
    const int limit = sqlite3_value_int(argv[candidate_arg]);
    const char *query = reinterpret_cast<const char *>(sqlite3_value_text(argv[2]));
    if (query && *query) {
        const std::string sql = "SELECT rowid FROM \"" + fts + "\" WHERE \"" + fts +
            "\" MATCH ? ORDER BY rank, rowid LIMIT ?";
        int rc = ReadCandidates(table, cursor, sql, argv[2], limit, true);
        if (rc != SQLITE_OK) return rc;
    } else {
        // An empty keyword skips FTS matching, but an invalid table is still an error.
        sqlite3_stmt *check = nullptr;
        const std::string sql = "SELECT rowid FROM \"" + fts + "\" LIMIT 0";
        const int rc = sqlite3_prepare_v2(table->db, sql.c_str(), -1, &check, nullptr);
        if (rc != SQLITE_OK) return SetError(table, sqlite3_errmsg(table->db));
        sqlite3_finalize(check);
    }
    const std::string sql = "SELECT rowid FROM \"" + vector +
        "\" WHERE embedding MATCH ? AND k = ? ORDER BY distance, rowid";
    const int rc = ReadCandidates(table, cursor, sql, argv[3], limit, false);
    if (rc != SQLITE_OK || !table->fused) return rc;

    std::map<sqlite3_int64, FusedRow> by_id;
    for (const Candidate &candidate : cursor->rows) {
        const double weight = weights[candidate.keyword ? 0 : 1];
        if (weight == 0) continue;
        FusedRow &row = by_id[candidate.docid];
        row.docid = candidate.docid;
        if (candidate.keyword) {
            if (row.keyword_rank) continue;
            row.keyword_rank = candidate.rank;
        } else {
            if (row.vector_rank) continue;
            row.vector_rank = candidate.rank;
        }
        row.score += weight / (constant + candidate.rank);
    }
    for (const auto &entry : by_id) cursor->fused_rows.push_back(entry.second);
    std::sort(cursor->fused_rows.begin(), cursor->fused_rows.end(),
              [](const FusedRow &a, const FusedRow &b) {
                  if (a.score != b.score) return a.score > b.score;
                  return a.docid < b.docid;
              });
    const size_t top_k = static_cast<size_t>(sqlite3_value_int(argv[4]));
    if (cursor->fused_rows.size() > top_k) cursor->fused_rows.resize(top_k);
    cursor->rows.clear();
    return SQLITE_OK;
}

int Next(sqlite3_vtab_cursor *base) {
    ++static_cast<Cursor *>(base)->position;
    return SQLITE_OK;
}

int Eof(sqlite3_vtab_cursor *base) {
    auto *cursor = static_cast<Cursor *>(base);
    const bool fused = static_cast<Table *>(base->pVtab)->fused;
    return cursor->position >= (fused ? cursor->fused_rows.size() : cursor->rows.size());
}

int Column(sqlite3_vtab_cursor *base, sqlite3_context *context, int column) {
    auto *cursor = static_cast<Cursor *>(base);
    if (static_cast<Table *>(base->pVtab)->fused) {
        const FusedRow &row = cursor->fused_rows[cursor->position];
        if (column == 0) sqlite3_result_int64(context, row.docid);
        if (column == 1) sqlite3_result_double(context, row.score);
        if (column == 2 && row.keyword_rank) sqlite3_result_int(context, row.keyword_rank);
        if (column == 3 && row.vector_rank) sqlite3_result_int(context, row.vector_rank);
        return SQLITE_OK;
    }
    const Candidate &row = cursor->rows[cursor->position];
    if (column == 0) sqlite3_result_int64(context, row.docid);
    if (column == 1) sqlite3_result_text(context, row.keyword ? "keyword" : "vector", -1, SQLITE_STATIC);
    if (column == 2) sqlite3_result_int(context, row.rank);
    return SQLITE_OK;
}

int Rowid(sqlite3_vtab_cursor *base, sqlite3_int64 *rowid) {
    *rowid = static_cast<sqlite3_int64>(static_cast<Cursor *>(base)->position + 1);
    return SQLITE_OK;
}

}  // namespace

const sqlite3_module vexdb_hybrid_candidates_module = {
    1, nullptr, ConnectCandidates, BestIndex, Disconnect, nullptr,
    Open, Close, Filter, Next, Eof, Column, Rowid,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, nullptr,
};

const sqlite3_module vexdb_hybrid_search_module = {
    1, nullptr, ConnectSearch, BestIndex, Disconnect, nullptr,
    Open, Close, Filter, Next, Eof, Column, Rowid,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, nullptr,
};
