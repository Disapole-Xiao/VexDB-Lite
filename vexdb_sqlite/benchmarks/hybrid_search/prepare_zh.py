"""Prepare the complete published Chinese NanoMIRACL split."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq
import torch
from transformers import BertModel, BertTokenizerFast

MODEL = 'https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/7999e1d3359715c523056ef9478215996d62a620/'
DATA = 'https://huggingface.co/datasets/hakari-bench/NanoMIRACL/resolve/ea97b8cca4e0e0e19910c43e7f3ee9a60fef3a74/'
FILES = {
    'corpus.parquet': '6d1d427fac509dac1c0c44941666fb5e20bfec81477f1b719b480dfa803992c5',
    'queries.parquet': 'd9671308c813094ea00022b4a3311aba13b887c881203821ceacffe320d40e06',
    'qrels.parquet': '0f8d8fdd63c6b5759ee28749af0c26205b8b094a3dee080bdb64b901a7ea0ee5',
    'config.json': '3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a',
    'vocab.txt': '45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c',
    'model.safetensors': '354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026',
}


@torch.inference_mode()
def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        path = root / name
        if not path.exists():
            url = (DATA + path.stem + '/zh-00000-of-00001.parquet'
                   if path.suffix == '.parquet' else MODEL + name)
            urlretrieve(url, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Unexpected file content: {path}')
    docs = [(d['_id'], d['text']) for d in pq.read_table(root / 'corpus.parquet').to_pylist()]
    labels = {}
    for pair in pq.read_table(root / 'qrels.parquet').to_pylist():
        labels.setdefault(pair['query-id'], []).append(pair['corpus-id'])
    queries = [(q['_id'], q['text'], labels[q['_id']])
               for q in pq.read_table(root / 'queries.parquet').to_pylist()]
    texts = [text for _, text in docs] + [q[1] for q in queries]
    torch.set_num_threads(8)
    tokenizer = BertTokenizerFast(vocab_file=str(root / 'vocab.txt'))
    model = BertModel.from_pretrained(root, local_files_only=True).eval()
    with (root / 'miracl.bin').open('wb') as out:
        for i in range(0, len(texts), 64):
            inputs = tokenizer(texts[i:i+64], padding=True, truncation=True,
                               max_length=128, return_tensors='pt')
            cls = model(**inputs).last_hidden_state[:, 0]
            out.write(torch.nn.functional.normalize(cls).numpy().astype('<f4').tobytes())
    (root / 'miracl.json').write_text(json.dumps([docs, queries]), encoding='utf8')
    print(len(docs), 'documents', len(queries), 'queries')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    prepare(parser.parse_args().cache)
