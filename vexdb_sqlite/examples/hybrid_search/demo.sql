-- Run once in a trusted empty database (trusted_schema=ON) after loading vexdb_lite.
-- Small synthetic vectors make the ranking reproducible without a model.
SELECT vexdb_create_hybrid('documents', 3, 'l2');
INSERT INTO documents(id, title, body, embedding) VALUES
    (1, 'Notebook', 'Battery lasts all day', '[0,0,0]'),
    (2, 'Phone', 'Battery charging advice', '[2,0,0]'),
    (3, 'Travel', 'Long runtime unplugged', '[1,0,0]');

SELECT h.docid, d.title, h.keyword_rank, h.vector_rank, round(h.rrf_score, 6) AS score
FROM vexdb_hybrid_search(
    'documents_fts', 'documents_vec', 'battery', '[0,0,0]', 3, 3
) AS h JOIN documents AS d ON d.id = h.docid
ORDER BY h.rrf_score DESC, h.docid;

-- An independent collection using the same document IDs.
SELECT vexdb_create_hybrid('notes', 2, 'l2');
INSERT INTO notes VALUES
    (1, '电池保养', '手机电池寿命', '[2,0]'),
    (2, '续航', '省电设置', '[0,0]');
-- Change the two weights to reverse the preference between the two routes.
SELECT * FROM vexdb_hybrid_search('notes_fts','notes_vec','电池','[0,0]',1,1,2,1,10);
SELECT * FROM vexdb_hybrid_search('notes_fts','notes_vec','电池','[0,0]',1,1,1,2,10);

BEGIN;
DELETE FROM notes WHERE id=1;
SELECT count(*) AS hits_after_delete FROM notes_fts WHERE notes_fts MATCH '电池';
ROLLBACK;
SELECT h.docid, d.title, h.keyword_rank, h.vector_rank
FROM vexdb_hybrid_search('notes_fts','notes_vec','电池','[2,0]',1,2) AS h
JOIN notes AS d ON h.docid=d.id;
