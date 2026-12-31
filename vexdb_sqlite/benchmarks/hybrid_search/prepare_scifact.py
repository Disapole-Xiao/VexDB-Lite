"""Prepare a local BEIR SciFact cache. Run separately from timed database queries."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import torch
from transformers import BertModel, BertTokenizerFast

MODEL = 'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/'
DATA = 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip'
FILES = {
    'scifact.zip': '536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165',
    'config.json': '953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
    'model.safetensors': '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db',
}


@torch.inference_mode()
def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        path = root / name
        if not path.exists():
            urlretrieve(DATA if name == 'scifact.zip' else MODEL + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Unexpected file content: {path}')
    with ZipFile(root / 'scifact.zip') as z:
        labels = {}
        lines = io.StringIO(z.read('scifact/qrels/test.tsv').decode())
        for q, d, score in list(csv.reader(lines, delimiter='\t'))[1:]:
            if int(score) > 0:
                labels.setdefault(q, []).append(int(d))
        docs = [(int(d['_id']), d['title'], d['text'])
                for d in map(json.loads, z.read('scifact/corpus.jsonl').splitlines())]
        queries = [(q['_id'], q['text'], labels[q['_id']])
                   for q in map(json.loads, z.read('scifact/queries.jsonl').splitlines())
                   if q['_id'] in labels]
    texts = [title + '. ' + body for _, title, body in docs] + [q[1] for q in queries]
    torch.set_num_threads(8)
    tokenizer = BertTokenizerFast(vocab_file=str(root / 'vocab.txt'))
    model = BertModel.from_pretrained(root, local_files_only=True).eval()
    with (root / 'vectors.bin').open('wb') as out:
        for i in range(0, len(texts), 32):
            batch = tokenizer(texts[i:i+32], padding=True, truncation=True, max_length=128,
                              return_tensors='pt')
            hidden = model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            out.write(torch.nn.functional.normalize(pooled).numpy().astype('<f4').tobytes())
            if i % 512 == 0:
                print(i, '/', len(texts), flush=True)
    (root / 'corpus.json').write_text(json.dumps([docs, queries]), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    prepare(parser.parse_args().cache)
