#pragma once

inline constexpr char kVexdbDefaultTokenizer[] = "bigram";

struct sqlite3;
int vexdb_register_hybrid_schema(sqlite3 *db);
int vexdb_register_hybrid_tokenizer(sqlite3 *db);
