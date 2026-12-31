#include "vexdb_sqlite_internal.h"

#include "functions/hybrid_schema.h"

#include <cppjieba/MixSegment.hpp>

#include <cstdlib>
#include <fstream>
#include <memory>
#include <new>
#include <string_view>
#include <unordered_set>

namespace {

// Preserve unicode61 case folding and word boundaries outside Han text.
enum class Mode { Unigram, Bigram, Jieba };

// MixSegment reads two files at construction and Cut() is const. Share one
// immutable dictionary across FTS tables and query calls in the same library.
std::unique_ptr<cppjieba::MixSegment> LoadDictionary() {
    const char *override_dir = std::getenv("VEXDB_JIEBA_DICT_DIR");
    const std::string dir = override_dir ? override_dir : VEXDB_JIEBA_DICT_DIR;
    const std::string dict = dir + "/jieba.dict.utf8";
    const std::string model = dir + "/hmm_model.utf8";
    // CppJieba aborts on missing files. Reject missing or truncated assets first.
    const auto check = [](const std::string &path, std::streamoff size) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        return file && file.tellg() == size;
    };
    if (!check(dict, 5071207) || !check(model, 519739)) return nullptr;
    return std::make_unique<cppjieba::MixSegment>(dict, model);
}

struct Tokenizer {
    Mode mode;
    const cppjieba::MixSegment *jieba = nullptr;
    fts5_tokenizer unicode{};
    Fts5Tokenizer *inner = nullptr;
};

using Emit = int (*)(void *, int, const char *, int, int, int);

struct Span {
    void *ctx;
    Emit emit;
    int offset;
};

int EmitSpan(void *context, int flags, const char *text, int size, int start, int end) {
    auto *span = static_cast<Span *>(context);
    return span->emit(span->ctx, flags, text, size, start + span->offset, end + span->offset);
}

int Create(void *context, const char **args, int count, Fts5Tokenizer **out) try {
    auto *api = static_cast<fts5_api *>(context);
    auto self = std::make_unique<Tokenizer>();
    if (count > 1) return SQLITE_ERROR;
    const std::string_view mode = count ? args[0] : kVexdbDefaultTokenizer;
    if (mode == "jieba") {
        self->mode = Mode::Jieba;
        static const auto segment = LoadDictionary();
        self->jieba = segment.get();
        if (!self->jieba) return SQLITE_CANTOPEN;
    } else if (mode == "bigram") {
        self->mode = Mode::Bigram;
    } else if (mode == "unigram") {
        self->mode = Mode::Unigram;
    } else {
        return SQLITE_ERROR;
    }
    void *data = nullptr;
    int rc = api->xFindTokenizer(api, "unicode61", &data, &self->unicode);
    if (rc == SQLITE_OK) rc = self->unicode.xCreate(data, nullptr, 0, &self->inner);
    if (rc != SQLITE_OK) return rc;
    *out = reinterpret_cast<Fts5Tokenizer *>(self.release());
    return SQLITE_OK;
} catch (const std::bad_alloc &) {
    return SQLITE_NOMEM;
} catch (...) {
    return SQLITE_ERROR;
}

void Destroy(Fts5Tokenizer *tokenizer) {
    auto *self = reinterpret_cast<Tokenizer *>(tokenizer);
    self->unicode.xDelete(self->inner);
    delete self;
}

// U+3400..U+4DBF and U+4E00..U+9FFF are three bytes in UTF-8.
bool Han(const unsigned char *p) {
    if (p[0] < 0xe3 || p[0] > 0xe9 || (p[1] & 0xc0) != 0x80 || (p[2] & 0xc0) != 0x80)
        return false;
    int code = ((p[0] & 15) << 12) | ((p[1] & 63) << 6) | (p[2] & 63);
    return (code >= 0x3400 && code <= 0x4dbf) || (code >= 0x4e00 && code <= 0x9fff);
}

int Tokenize(Fts5Tokenizer *tokenizer, void *ctx, int flags, const char *text, int len, Emit emit) try {
    auto *self = reinterpret_cast<Tokenizer *>(tokenizer);
    Span span{ctx, emit, 0};
    auto flush = [&](int end) -> int {
        if (end == span.offset) return SQLITE_OK;
        return self->unicode.xTokenize(self->inner, &span, flags, text + span.offset,
                                       end - span.offset, EmitSpan);
    };
    for (int i = 0; i <= len - 3;) {
        if (!Han(reinterpret_cast<const unsigned char *>(text + i))) {
            ++i;
            continue;
        }
        int rc = flush(i);
        if (rc != SQLITE_OK) return rc;
        const int start = i;
        do {
            i += 3;
        } while (i <= len - 3 && Han(reinterpret_cast<const unsigned char *>(text + i)));

        if (self->mode == Mode::Jieba) {
            std::vector<cppjieba::Word> words;
            self->jieba->Cut(std::string(text + start, i - start), words);
            for (const auto &word : words) {
                const int pos = start + word.offset;
                const int size = static_cast<int>(word.word.size());
                rc = emit(ctx, 0, text + pos, size, pos, pos + size);
                if (rc != SQLITE_OK) return rc;
            }
        } else {
            const int width = self->mode == Mode::Bigram && i - start >= 6 ? 6 : 3;
            for (int pos = start; pos <= i - width; pos += 3) {
                rc = emit(ctx, 0, text + pos, width, pos, pos + width);
                if (rc != SQLITE_OK) return rc;
            }
        }
        span.offset = i;
    }
    return flush(len);
} catch (const std::bad_alloc &) {
    return SQLITE_NOMEM;
} catch (...) {
    return SQLITE_ERROR;
}

struct Expression {
    std::string sql;
    std::unordered_set<std::string> terms;
};

int AppendTerm(void *ctx, int, const char *token, int size, int, int) try {
    auto &expr = *static_cast<Expression *>(ctx);
    if (!expr.terms.emplace(token, size).second) return SQLITE_OK;
    if (!expr.sql.empty()) expr.sql += " OR ";
    expr.sql += '"';
    for (int i = 0; i < size; ++i) {
        if (token[i] == '"') expr.sql += '"';
        expr.sql += token[i];
    }
    expr.sql += '"';
    return SQLITE_OK;
} catch (...) {
    return SQLITE_NOMEM;
}

void Query(sqlite3_context *ctx, int, sqlite3_value **args) {
    const auto *mode = reinterpret_cast<const char *>(sqlite3_value_text(args[0]));
    const auto *text = reinterpret_cast<const char *>(sqlite3_value_text(args[1]));
    if (!mode || !text || std::char_traits<char>::length(mode) !=
                         static_cast<size_t>(sqlite3_value_bytes(args[0])))
        return sqlite3_result_error(ctx, "expected tokenizer name and query text", -1);
    Fts5Tokenizer *tokenizer = nullptr;
    int rc = Create(sqlite3_user_data(ctx), &mode, 1, &tokenizer);
    if (rc != SQLITE_OK)
        return sqlite3_result_error(ctx, "invalid tokenizer or missing Jieba dictionary", -1);
    Expression expr;
    rc = Tokenize(tokenizer, &expr, FTS5_TOKENIZE_QUERY, text,
                  sqlite3_value_bytes(args[1]), AppendTerm);
    Destroy(tokenizer);
    if (rc != SQLITE_OK) return sqlite3_result_error_code(ctx, rc);
    sqlite3_result_text(ctx, expr.sql.c_str(), -1, SQLITE_TRANSIENT);
}

}  // namespace

int vexdb_register_hybrid_tokenizer(sqlite3 *db) {
    sqlite3_stmt *stmt = nullptr;
    fts5_api *api = nullptr;
    int rc = sqlite3_prepare_v2(db, "SELECT fts5(?1)", -1, &stmt, nullptr);
    // Vector-only hosts can load the extension without FTS5.
    if (rc == SQLITE_ERROR) return SQLITE_OK;
    if (rc != SQLITE_OK) return rc;
    rc = sqlite3_bind_pointer(stmt, 1, &api, "fts5_api_ptr", nullptr);
    if (rc == SQLITE_OK) rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != SQLITE_ROW) return rc;
    if (!api) return SQLITE_ERROR;
    fts5_tokenizer tokenizer{Create, Destroy, Tokenize};
    rc = api->xCreateTokenizer(api, "vexdb_han", api, &tokenizer, nullptr);
    if (rc != SQLITE_OK) return rc;
    return sqlite3_create_function(db, "vexdb_fts_query", 2, SQLITE_UTF8 | SQLITE_DIRECTONLY,
                                   api, Query, nullptr, nullptr);
}
