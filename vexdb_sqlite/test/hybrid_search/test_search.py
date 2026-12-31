import sqlite3

from vexdb_sqlite.examples.hybrid_search.search import search
from vexdb_sqlite.test.hybrid_search.support import ExtensionTest


class SearchTests(ExtensionTest):
    def setUp(self):
        self.db = self.connect()
        self.db.execute("SELECT vexdb_create_hybrid('documents',2,'l2')")
        self.db.executemany("INSERT INTO documents VALUES(?,?,?,?)", [
            (1, "M3", "battery", "[2,0]"),
            (2, "Camera", "lens", "[0,0]"),
            (3, "M3", "chip", "[1,0]"),
        ])

    def test_candidate_limits_and_source_ranks(self):
        for word, k, expected in [
            ("battery", 1, [(1, "keyword", 1), (2, "vector", 1)]),
            ("", 2, [(2, "vector", 1), (3, "vector", 2)]),
        ]:
            with self.subTest(word=word):
                rows = self.db.execute("SELECT * FROM vexdb_hybrid_candidates("
                                       "'documents_fts','documents_vec',?,'[0,0]',?)", (word,k))
                self.assertEqual(rows.fetchall(), expected)

    def test_fusion_matches_independent_rank_sum(self):
        # BM25 ties use id order. Vector order follows known L2 distances.
        for text, lexical in [('M3: "battery"', [1, 3]), ("M3", [1, 3]), ("", []), ("absent", [])]:
            for limit, count in [(1, 1), (2, 2), (3, 3)]:
                with self.subTest(text=text, limit=limit):
                    routes = [lexical[:count], [2, 3, 1][:count]]
                    ids = set().union(*routes)
                    expected = [(i, sum(1 / (61 + r.index(i)) for r in routes if i in r))
                                for i in ids]
                    expected.sort(key=lambda row: (-row[1], row[0]))
                    self.assertEqual(search(self.db, text, "[0,0]", limit, count), expected[:limit])

    def test_native_join_and_nullable_route(self):
        rows = self.db.execute(
            "SELECT d.title,h.keyword_rank,h.vector_rank FROM vexdb_hybrid_search("
            "'documents_fts','documents_vec','battery','[0,0]',2,2) h "
            "JOIN documents d ON d.id=h.docid ORDER BY h.rrf_score DESC,h.docid")
        self.assertEqual(rows.fetchall(), [("M3", 1, None), ("Camera", None, 1)])

    def test_weights_and_tie_breaking(self):
        for a,b,winner in [(1,1,1), (2,1,1), (1,2,2), (0,1,2), (1,0,1)]:
            with self.subTest(weights=(a,b)):
                result = search(self.db, "battery", "[0,0]", 1, 1,
                                keyword_weight=a, vector_weight=b, rank_constant=10)
                self.assertEqual(result, [(winner, max(a,b)/11)])

    def test_sql_rejects_bad_inputs(self):
        base = ["documents_fts", "documents_vec", "battery", "[0,0]", 1, 2]
        for index, value in [(0, "a;drop"), (1, "missing"), (2, '"unfinished'), (3, "[1]"),
                             (4, 0), (4, 1.5), (4, 3), (5, 10001), (5, 0)]:
            args = base.copy()
            args[index] = value
            with self.subTest(args=args), self.assertRaises(sqlite3.DatabaseError):
                self.db.execute("SELECT * FROM vexdb_hybrid_search(?,?,?,?,?,?)", args).fetchall()
        for opts in [(0,0,60), (-1,1,60), (1,float("inf"),60), (1,1,0), (1,1,1.5)]:
            with self.subTest(opts=opts), self.assertRaises(sqlite3.DatabaseError):
                self.db.execute("SELECT * FROM vexdb_hybrid_search(?,?,?,?,?,?,?,?,?)", base+list(opts))
        with self.assertRaises(sqlite3.DatabaseError):
            self.db.execute("SELECT * FROM vexdb_hybrid_candidates('missing','documents_vec','','[0,0]',1)")
