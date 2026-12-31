import sqlite3

from vexdb_sqlite.test.hybrid_search.support import ExtensionTest


class StorageTests(ExtensionTest):
    def setUp(self):
        self.db = self.connect()

    def create(self, name="docs", dim=2, metric="l2", mode="bigram"):
        self.db.execute("SELECT vexdb_create_hybrid(?,?,?,?)", (name, dim, metric, mode)).fetchone()

    def test_invalid_schema_leaves_no_objects(self):
        for args in [("",), ("a.b",), ("1a",), ("a;drop",), ("abc\0x",), (None,),
                     ("a", 0), ("a", 65536), ("a", 1.5), ("a", 2, "bad"),
                     ("a", 2, "ip", "jieba\0x"), ("a", 2, "l2", None)]:
            with self.subTest(args=args), self.assertRaises(sqlite3.DatabaseError):
                self.create(*args)
        self.assertEqual(self.db.execute("SELECT name FROM sqlite_master").fetchall(), [])

    def test_schema_savepoint_preserves_outer_transaction(self):
        db = self.db
        db.execute("CREATE TABLE docs_vec(x)")
        db.execute("INSERT INTO docs_vec VALUES(1)")
        with self.assertRaises(sqlite3.DatabaseError):
            self.create()
        self.assertTrue(db.in_transaction)
        self.assertEqual(db.execute("SELECT x FROM docs_vec").fetchall(), [(1,)])
        self.assertEqual(db.execute("SELECT name FROM sqlite_master").fetchall(), [("docs_vec",)])
        self.create("other")
        db.rollback()
        self.assertEqual(db.execute("SELECT name FROM sqlite_master").fetchall(), [("docs_vec",)])

    def test_id_and_failed_update_are_atomic(self):
        self.create()
        db = self.db
        db.execute("INSERT INTO docs VALUES(1,'','before','[1,0]')")
        db.commit()
        for change in ["rowid=2", "id=2", "body='after',embedding='[1]'"]:
            with self.subTest(change=change), self.assertRaises(sqlite3.DatabaseError):
                db.execute("UPDATE docs SET " + change)
            self.assertEqual(db.execute("SELECT id,body FROM docs").fetchall(), [(1, "before")])
            self.assertFalse(db.execute("SELECT rowid FROM docs_fts WHERE docs_fts MATCH 'after'").fetchall())
            self.assertEqual(self.hits("docs", "before", "[1,0]"), [(1, 1, 1)])

    def hits(self, name, text, vector):
        return self.db.execute(
            "SELECT docid,keyword_rank,vector_rank FROM vexdb_hybrid_search(?,?,?,?,2,2)",
            (name+"_fts", name+"_vec", text, vector)).fetchall()

    def test_collection_isolation_and_rollback(self):
        self.create()
        self.create("archive")
        self.db.execute("INSERT INTO archive VALUES(1,'','word','[1,0]')")
        self.db.commit()
        self.db.execute("INSERT INTO docs VALUES(1,'','word','[1,0]')")
        self.assertEqual(self.hits("docs", "word", "[1,0]"), [(1, 1, 1)])
        self.db.rollback()
        self.assertEqual(self.hits("docs", "word", "[1,0]"), [])
        self.assertEqual(self.db.execute("SELECT id FROM docs").fetchall(), [])
        self.assertEqual(self.hits("archive", "word", "[1,0]"), [(1, 1, 1)])

    def test_update_moves_vector_and_delete_removes_both_entries(self):
        self.create()
        self.db.executemany("INSERT INTO docs VALUES(?,?,?,?)",
                            [(1, "", "old", "[0,0]"), (2, "", "other", "[2,0]")])
        self.db.commit()
        self.assertEqual(self.hits("docs", "old", "[3,0]")[0], (1, 1, 2))
        self.db.execute("UPDATE docs SET body='new',embedding='[3,0]' WHERE id=1")
        self.db.commit()
        self.assertEqual(self.hits("docs", "new", "[3,0]")[0], (1, 1, 1))
        self.assertFalse(self.db.execute("SELECT rowid FROM docs_fts WHERE docs_fts MATCH 'old'").fetchall())
        self.db.execute("DELETE FROM docs WHERE id=1")
        self.db.commit()
        self.assertEqual(self.hits("docs", "new", "[3,0]"), [(2, None, 1)])
