"""Write a `<name>\\t<wav_path>` list for the plugin `tech_frames` DSP exporter."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import Cache, resolve_metadata_path, split_indices  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='E:/project/GTSinger/data/frame_cache')
    ap.add_argument('--split', default='test')
    ap.add_argument('--metadata', default='')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    cache = Cache(args.cache_dir)
    meta_path = resolve_metadata_path(cache, args.metadata)
    with open(meta_path, encoding='utf-8') as f:
        meta = {x['item_name']: x for x in json.load(f)}
    split_map = dict(zip(('train', 'val', 'test'), split_indices(cache)))
    raw_root = cache.index.get('raw_root') or os.path.join(
        os.path.dirname(os.path.dirname(meta_path)), '..', 'processed', 'gtsinger')
    n = 0
    with open(args.out, 'w', encoding='utf-8') as fo:
        for ii in split_map[args.split]:
            name = cache.items[ii]['name']
            it = meta.get(name)
            if not it:
                continue
            wav_path = os.path.join(raw_root, *it['wav_fn'].split('/'))
            fo.write(f'{name}\t{wav_path}\n')
            n += 1
    print(f'wrote {n} items to {args.out}')


if __name__ == '__main__':
    main()
