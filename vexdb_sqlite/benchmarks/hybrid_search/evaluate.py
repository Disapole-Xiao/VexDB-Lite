"""Run either public retrieval split using one graph shared by all methods."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from statistics import mean, median
from time import perf_counter_ns


def metrics(ids, relevant, k):
    hits = [rank for rank, doc in enumerate(ids[:k], 1) if doc in relevant]
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return {f'recall@{k}': len(hits) / len(relevant),
            f'ndcg@{k}': sum(1 / math.log2(rank + 1) for rank in hits) / ideal,
            f'mrr@{k}': 1 / hits[0] if hits else 0}


def methods(modes):
    yield 'vector', 'SELECT rowid FROM shared_vec WHERE embedding MATCH ? AND k=10 ORDER BY distance,rowid'
    for mode in modes:
        expression = f"vexdb_fts_query('{mode}',?)"
        yield mode + '/bm25', (f'SELECT rowid FROM {mode}_fts WHERE {mode}_fts MATCH '
                               f'{expression} ORDER BY rank,rowid LIMIT 10')
        sql = (f"SELECT docid FROM vexdb_hybrid_search('{mode}_fts','shared_vec',"
               f"{expression},?,10,{{}}) ORDER BY rrf_score DESC,docid")
        yield mode + '/hybrid', sql.format('20')
        if len(modes) == 1:
            for n in (10, 50, 100):
                yield f'candidates={n}', sql.format(str(n))
            for c in (10, 30, 100):
                yield f'constant={c}', sql.format(f'20,1,1,{c}')
            for a, b in ((2, 1), (1, 2), (4, 1), (1, 4)):
                yield f'weights={a}:{b}', sql.format(f'20,{a},{b},60')


def run(db, cache, chinese, repeats):
    corpus, vectors, dim = (('miracl.json', 'miracl.bin', 512) if chinese
                            else ('corpus.json', 'vectors.bin', 384))
    docs, queries = json.loads((cache / corpus).read_text(encoding='utf8'))
    data = (cache / vectors).read_bytes()
    stride = dim * 4
    if len(data) != stride * (len(docs) + len(queries)):
        raise ValueError('incomplete vector file')
    # Externally supplied IDs may be strings. SQLite indexes share integer rowids.
    keys = {i: doc[0] for i, doc in enumerate(docs, 1)}
    db.execute(f"CREATE VIRTUAL TABLE shared_vec USING GRAPH_INDEX(embedding FLOAT[{dim}], metric=cosine)")
    db.executemany("INSERT INTO shared_vec(rowid,embedding) VALUES (?,?)",
                   ((i+1, data[i*stride:(i+1)*stride]) for i in range(len(docs))))
    modes = ('unigram', 'bigram', 'jieba') if chinese else ('unigram',)
    for mode in modes:
        db.execute(f"CREATE VIRTUAL TABLE {mode}_fts USING fts5(title,body,tokenize='vexdb_han {mode}')")
        db.executemany(f"INSERT INTO {mode}_fts(rowid,title,body) VALUES (?,?,?)",
                       ((i, '' if chinese else doc[1], doc[-1]) for i, doc in enumerate(docs, 1)))
    db.commit()
    report = dict(dataset='NanoMIRACL zh' if chinese else 'BEIR SciFact test',
                  model='BAAI/bge-small-zh-v1.5' if chinese else 'sentence-transformers/all-MiniLM-L6-v2',
                  dimensions=dim, max_tokens=128, documents=len(docs), queries=len(queries), repeats=repeats,
                  library_sha256=hashlib.sha256(Path(os.environ['VEXDB_EXTENSION']).read_bytes()).hexdigest(),
                  sqlite=sqlite3.sqlite_version, results={})
    times, scores = {}, {}
    plans = list(methods(modes))
    for i, (qid, query, relevant) in enumerate(queries):
        offset = (len(docs) + i) * stride
        vector = data[offset:offset+stride]
        row = dict(relevant=relevant, rankings={}, latency_us={})
        start = i % len(plans)
        for name, sql in plans[start:] + plans[:start]:
            args = (vector,) if name == 'vector' else ((query,) if name.endswith('bm25') else (query, vector))
            if i == 0:
                db.execute(sql, args).fetchall()
            samples = times.setdefault(name, [])
            for _ in range(repeats):
                before = perf_counter_ns()
                rows = db.execute(sql, args).fetchall()
                samples.append((perf_counter_ns() - before) / 1000)
            row["latency_us"][name] = samples[-repeats:]
            ids = [keys[r[0]] for r in rows]
            row['rankings'][name] = ids
            scores.setdefault(name, []).append(metrics(ids, relevant, 5) | metrics(ids, relevant, 10))
        report['results'][qid] = row
    report['aggregate'] = {}
    for name, values in scores.items():
        stats = {key: round(mean(row[key] for row in values), 5) for key in values[0]}
        samples = sorted(times[name])
        stats['median_us'] = round(median(samples), 1)
        stats['p95_us'] = round(samples[math.ceil(len(samples)*0.95)-1], 1)
        report['aggregate'][name] = stats
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['scifact', 'miracl'])
    parser.add_argument('cache', type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    db = sqlite3.connect(':memory:')
    db.enable_load_extension(True)
    db.load_extension(os.environ['VEXDB_EXTENSION'])
    db.enable_load_extension(False)
    report = run(db, args.cache, args.dataset == 'miracl', args.repeats)
    path = Path(__file__).with_name('results') / (args.dataset + '.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, separators=(',', ':')) + '\n', encoding='utf8')
    for name, values in report['aggregate'].items():
        print(name, values)
