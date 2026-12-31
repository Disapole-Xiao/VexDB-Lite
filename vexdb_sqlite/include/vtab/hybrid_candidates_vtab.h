#ifndef VEXDB_SQLITE_HYBRID_CANDIDATES_VTAB_H
#define VEXDB_SQLITE_HYBRID_CANDIDATES_VTAB_H

#ifdef VEXDB_SQLITE_CORE
#include "sqlite3.h"
#else
#include "sqlite3ext.h"
#endif

extern const sqlite3_module vexdb_hybrid_candidates_module;
extern const sqlite3_module vexdb_hybrid_search_module;

#endif
