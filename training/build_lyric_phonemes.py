"""Derive compact Chinese-char / English-word -> phoneme dictionaries from GTSinger.

Outputs a JSON lookup (used by prepare_phon_feat.py) and an optional tab-separated
data file embedded by the plugin (`lyrics_phonemes.rs`).

Usage (from Tech-Recognition/):
  /d/tmp/gtsrun/venv/Scripts/python.exe research/singtech/frame/build_lyric_phonemes.py \
    --json-out E:/project/GTSinger/data/frame_cache/lyric_phonemes.json \
    --rust-out D:/project/vst-abc-plug/crates/core/src/lyric_phonemes_data.txt
"""
import argparse
import collections
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metadata', default='E:/project/GTSinger/raw/meta/metadata_all.json')
    ap.add_argument('--json-out', default='')
    ap.add_argument('--rust-out', default='')
    ap.add_argument('--max-per-lang', type=int, default=0)
    args = ap.parse_args()
    with open(args.metadata, encoding='utf-8') as f:
        meta = json.load(f)

    counters = {'zh': {}, 'en': {}}
    n_items = {'zh': 0, 'en': 0}
    for it in meta:
        lang = it.get('language')
        if lang == 'Chinese':
            key_lang = 'zh'
        elif lang == 'English':
            key_lang = 'en'
        else:
            continue
        ph = it.get('ph') or []
        p2w = it.get('ph2words') or []
        txt = it.get('txt') or []
        if not ph or len(p2w) != len(ph):
            continue
        n_items[key_lang] += 1
        by_word = collections.defaultdict(list)
        for p, w in zip(ph, p2w):
            by_word[w].append(p)
        for wi, tok in enumerate(txt):
            tok = tok.strip()
            if not tok or tok.startswith('<'):
                continue
            if key_lang == 'zh':
                # Chinese metadata tokens are characters; guard against multi-char tokens
                if len(tok) != 1:
                    continue
                key = tok
            else:
                key = tok.lower()
            seq = tuple(by_word.get(wi, []))
            if not seq or any(x.startswith('<') for x in seq):
                continue
            c = counters[key_lang].setdefault(key, collections.Counter())
            c[seq] += 1

    result = {'zh': {}, 'en': {}}
    for lang in ('zh', 'en'):
        for tok, c in counters[lang].items():
            # most frequent pronunciation; tie-break by shortest, then lexicographic
            best = sorted(c.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]
            result[lang][tok] = list(best)
    print('items', n_items, 'zh tokens', len(result['zh']), 'en tokens', len(result['en']))
    for lang in ('zh', 'en'):
        lens = collections.Counter(len(v) for v in result[lang].values())
        print(lang, 'phoneme-count dist', dict(sorted(lens.items())))
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)
        print('wrote', args.json_out, os.path.getsize(args.json_out))
    if args.rust_out:
        lines = []
        for lang in ('zh', 'en'):
            for tok in sorted(result[lang]):
                phones = ' '.join(result[lang][tok])
                if '\t' in tok or '\n' in tok or '\t' in phones:
                    raise ValueError(f'unsafe token {tok!r}')
                lines.append(f'{lang}\t{tok}\t{phones}')
        os.makedirs(os.path.dirname(os.path.abspath(args.rust_out)), exist_ok=True)
        with open(args.rust_out, 'w', encoding='utf-8', newline='\n') as f:
            f.write('\n'.join(lines) + '\n')
        print('wrote', args.rust_out, len(lines), 'lines', os.path.getsize(args.rust_out), 'bytes')


if __name__ == '__main__':
    main()
