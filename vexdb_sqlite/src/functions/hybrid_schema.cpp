#include "vexdb_sqlite_internal.h"
#include "functions/hybrid_schema.h"

#include <string>
#include <string_view>
#include <new>

namespace {

constexpr char kSchema[] = R"sql(
CREATE TABLE main."@" (id INTEGER PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL, embedding BLOB NOT NULL);
CREATE VIRTUAL TABLE main."@_fts" USING fts5(title, body, content='@', content_rowid='id', tokenize='vexdb_han %');
CREATE VIRTUAL TABLE main."@_vec" USING GRAPH_INDEX(embedding FLOAT[#], metric=$);
CREATE TRIGGER main."@_ai" AFTER INSERT ON "@" BEGIN
    INSERT INTO "@_fts"(rowid,title,body) VALUES(new.id,new.title,new.body);
    INSERT INTO "@_vec"(rowid,embedding) VALUES(new.id,new.embedding);
END;
CREATE TRIGGER main."@_ad" AFTER DELETE ON "@" BEGIN
    INSERT INTO "@_fts"("@_fts",rowid,title,body) VALUES('delete',old.id,old.title,old.body);
    DELETE FROM "@_vec" WHERE rowid=old.id;
END;
CREATE TRIGGER main."@_id_immutable" BEFORE UPDATE ON "@" WHEN new.id != old.id BEGIN
    SELECT RAISE(ABORT, 'document id is immutable');
END;
CREATE TRIGGER main."@_au" AFTER UPDATE OF title,body,embedding ON "@" BEGIN
    INSERT INTO "@_fts"("@_fts",rowid,title,body) VALUES('delete',old.id,old.title,old.body);
    INSERT INTO "@_fts"(rowid,title,body) VALUES(new.id,new.title,new.body);
    UPDATE "@_vec" SET embedding=new.embedding WHERE rowid=old.id;
END;
RELEASE vexdb_hybrid_init;
)sql";

void CreateHybrid(sqlite3_context *ctx, int argc, sqlite3_value **args) try {
    std::string_view mode = kVexdbDefaultTokenizer;
    if (argc == 4) {
        const auto *tokenizer = reinterpret_cast<const char *>(sqlite3_value_text(args[3]));
        if (tokenizer) mode = std::string_view(tokenizer, sqlite3_value_bytes(args[3]));
        if (!tokenizer || (mode != "unigram" && mode != "bigram" && mode != "jieba"))
            return sqlite3_result_error(ctx, "tokenizer must be unigram, bigram or jieba", -1);
    }
    const auto *raw = reinterpret_cast<const char *>(sqlite3_value_text(args[0]));
    const std::string name(raw ? raw : "", raw ? sqlite3_value_bytes(args[0]) : 0);
    if (name.empty() || name.size() > 100 || (name[0] >= '0' && name[0] <= '9') ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
            != std::string::npos) {
        return sqlite3_result_error(ctx, "expected a simple collection name (1-100 characters)", -1);
    }
    ++args;
    const auto dim = sqlite3_value_int64(args[0]);
    if (sqlite3_value_type(args[0]) != SQLITE_INTEGER || dim < 1 || dim > 65535) {
        return sqlite3_result_error(ctx, "dimensions must be an integer in [1,65535]", -1);
    }
    const auto *text = reinterpret_cast<const char *>(sqlite3_value_text(args[1]));
    const std::string_view metric(text ? text : "", text ? sqlite3_value_bytes(args[1]) : 0);
    if (metric != "l2" && metric != "cosine" && metric != "ip") {
        return sqlite3_result_error(ctx, "metric must be l2, cosine or ip", -1);
    }

    sqlite3 *db = sqlite3_context_db_handle(ctx);
    // Only validated identifiers and enum values enter this DDL template.
    std::string sql;
    for (char ch : std::string_view(kSchema)) {
        if (ch == '@') sql += name;
        else if (ch == '#') sql += std::to_string(dim);
        else if (ch == '$') sql += metric;
        else if (ch == '%') sql += mode;
        else sql += ch;
    }
    // A failed DDL statement must not undo the caller's earlier writes.
    char *error = nullptr;
    int rc = sqlite3_exec(db, "SAVEPOINT vexdb_hybrid_init", nullptr, nullptr, &error);
    if (rc == SQLITE_OK) {
        rc = sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &error);
        if (rc != SQLITE_OK) {
            sqlite3_exec(db, "ROLLBACK TO vexdb_hybrid_init; RELEASE vexdb_hybrid_init",
                         nullptr, nullptr, nullptr);
        }
    }
    if (rc == SQLITE_OK) sqlite3_result_int(ctx, 1);
    else sqlite3_result_error(ctx, error ? error : sqlite3_errstr(rc), -1);
    sqlite3_free(error);
} catch (const std::bad_alloc &) {
    sqlite3_result_error_nomem(ctx);
}

}  // namespace

int vexdb_register_hybrid_schema(sqlite3 *db) {
    int rc = vexdb_register_hybrid_tokenizer(db);
    if (rc != SQLITE_OK) return rc;
    for (int count : {3, 4}) {
        rc = sqlite3_create_function(db, "vexdb_create_hybrid", count, SQLITE_UTF8 | SQLITE_DIRECTONLY,
                                     nullptr, CreateHybrid, nullptr, nullptr);
        if (rc != SQLITE_OK) return rc;
    }
    return SQLITE_OK;
}
