"""Common connection lifecycle only. Each test suite owns its data."""
import os
import sqlite3
import unittest


class ExtensionTest(unittest.TestCase):
    def connect(self, path=":memory:"):
        db = sqlite3.connect(path)
        self.addCleanup(db.close)
        db.enable_load_extension(True)
        db.load_extension(os.environ["VEXDB_EXTENSION"])
        db.enable_load_extension(False)
        return db
