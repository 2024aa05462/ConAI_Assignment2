#!/usr/bin/env python3
import sys
from pathlib import Path

faiss_dir = Path(sys.argv[1]) if len(sys.argv)>1 else Path('data/indexes/faiss')
bm25_dir  = Path(sys.argv[2]) if len(sys.argv)>2 else Path('data/indexes/bm25')

missing = []
if not (faiss_dir/'index.faiss').exists():
    missing.append(str(faiss_dir/'index.faiss'))
if not (faiss_dir/'meta.json').exists():
    missing.append(str(faiss_dir/'meta.json'))
for fn in ['index.json','docmeta.json','stats.json']:
    if not (bm25_dir/fn).exists():
        missing.append(str(bm25_dir/fn))

if missing:
    print('[MISSING] The following required files are not present:')
    for m in missing:
        print('  -', m)
    sys.exit(1)
else:
    print('[OK] All required index files present.')
