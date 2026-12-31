-- Run in a trusted empty database after loading vexdb_lite.
SELECT vexdb_fts_query('unigram','南京市长江大桥');
SELECT vexdb_fts_query('bigram','南京市长江大桥');
SELECT vexdb_fts_query('jieba','南京市长江大桥');

SELECT vexdb_create_hybrid('phones', 2, 'l2', 'jieba');
INSERT INTO phones VALUES
    (1, '手机电池保养', '降低屏幕亮度可以延长电池寿命', '[1,0]'),
    (2, '充电提醒', '不要在高温环境下给手机充电', '[0,1]');
SELECT vexdb_fts_query('jieba','如何延长手机的电池寿命？');
SELECT h.docid, p.title, h.keyword_rank, h.vector_rank
FROM vexdb_hybrid_search('phones_fts','phones_vec',
    vexdb_fts_query('jieba','如何延长手机的电池寿命？'), '[1,0]', 2, 2) AS h
JOIN phones AS p ON p.id=h.docid
ORDER BY h.rrf_score DESC, h.docid;
