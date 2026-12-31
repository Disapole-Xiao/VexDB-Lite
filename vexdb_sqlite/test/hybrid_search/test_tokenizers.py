import tempfile
from pathlib import Path

from vexdb_sqlite.examples.hybrid_search.search import search
from vexdb_sqlite.test.hybrid_search.support import ExtensionTest


class TokenizerTests(ExtensionTest):
    def test_query_tokens(self):
        db = self.connect()
        def query(mode, text):
            return db.execute("SELECT vexdb_fts_query(?,?)", (mode, text)).fetchone()[0]
        self.assertEqual(query("unigram", "手机，手机M3"), '"手" OR "机" OR "m3"')
        self.assertEqual(query("bigram", "手机充电 A1中"), '"手机" OR "机充" OR "充电" OR "a1" OR "中"')
        self.assertEqual(query("jieba", "南京市长江大桥"), '"南京市" OR "长江大桥"')
        self.assertEqual(query("jieba", "？！"), "")

        # Both default entry points should index overlapping pairs, not single characters.
        db.execute("SELECT vexdb_create_hybrid('documents',2,'l2')")
        db.execute("INSERT INTO documents VALUES(1,'手机充电','','[0,1]')")
        db.execute("CREATE VIRTUAL TABLE raw USING fts5(body, tokenize='vexdb_han')")
        db.execute("INSERT INTO raw VALUES('手机充电')")
        for table in ("documents_fts", "raw"):
            with self.subTest(table=table):
                sql = f"SELECT rowid FROM {table} WHERE {table} MATCH ?"
                self.assertEqual(db.execute(sql, ("机充",)).fetchall(), [(1,)])
                self.assertEqual(db.execute(sql, ("机",)).fetchall(), [])
        self.assertEqual(search(db, "手机维修", "[0,1]", vector_weight=0), [(1, 1/61)])

    def test_persisted_modes_and_offsets(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "index.db"
        db = self.connect(path)
        cases = {"unigram": ("京", "M3南[京]市长江大桥"),
                 "bigram": ("京市", "M3南[京市]长江大桥"),
                 "jieba": ("长江大桥", "M3南京市[长江大桥]")}
        for mode in cases:
            db.execute("SELECT vexdb_create_hybrid(?,2,'l2',?)", (mode, mode)).fetchone()
            db.execute(f"INSERT INTO {mode} VALUES(7,'M3南京市长江大桥','测试','[0,1]')")
        db.commit()
        db.close()
        db = self.connect(path)
        for mode, (term, expected) in cases.items():
            with self.subTest(mode=mode):
                result = db.execute(f"SELECT highlight({mode}_fts,0,'[',']') FROM {mode}_fts "
                                    f"WHERE {mode}_fts MATCH ?", (term,)).fetchone()
                self.assertEqual(result, (expected,))
                self.assertEqual(search(db, "南京市长江大桥在哪里", "[0,1]", collection=mode,
                                        tokenizer=mode, vector_weight=0), [(7, 1/61)])
                db.execute(f"UPDATE {mode} SET title='测试' WHERE id=7")
                self.assertEqual(db.execute(f"SELECT rowid FROM {mode}_fts WHERE {mode}_fts MATCH ?",
                                            (term,)).fetchall(), [])
                db.rollback()
