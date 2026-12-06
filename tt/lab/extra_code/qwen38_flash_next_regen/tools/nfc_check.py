#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checks a model's tokenization, NFC normalization included, against HF tokenizers over every codepoint.

Usage: nfc_check.py cases TOKENIZER_JSON DIR [TEXT_FILE...]
       nfc_check.py compare DIR -- TT_LAB_COMMAND... -m MODEL.gguf

`cases` (needs the HF tokenizers package) writes DIR/NNNN.txt chunks of newline-separated cases and DIR/expected.txt,
one HF `tt-lab tokenize` result line per chunk. The cases cover each codepoint but the surrogates: alone, after a
letter it may compose with, before and after combining marks of classes 220 and 230 on a base that composes with
neither, and in Python's NFD. Then come seeded random prompts in the style of vLLM bench (decoded uniform random
token ids) and each TEXT_FILE whole. `compare` (standard library only) runs `TT_LAB_COMMAND tokenize -f` on each chunk
and lists the chunks whose ids differ. The base tt-lab has no tokenize -f, so TT_LAB_COMMAND is a model
repository's build. tools/unicode_tables.py says which HF tokenizers version the tables match.
"""

import random
import subprocess
import sys
import unicodedata
from pathlib import Path

CHUNK_LINES = 4096
RANDOM_PROMPTS = 64
RANDOM_TOKENS = 1024


def codepoint_cases():
    for cp in range(0x110000):
        if 0xD800 <= cp < 0xE000:
            continue
        c = chr(cp)
        yield from [c, 'a' + c, 'ཀ' + c + '̖', 'ཀ' + c + '́', 'ཀ́' + c,
                    c + '̖́', unicodedata.normalize('NFD', c)]


def random_prompts(tokenizer):
    random.seed(0)
    vocab = tokenizer.get_vocab_size()
    for _ in range(RANDOM_PROMPTS):
        ids = [random.randrange(vocab) for _ in range(RANDOM_TOKENS)]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        yield text.replace('<|', '< |')


def cases(tokenizer_json, directory, text_files):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(tokenizer_json)
    directory.mkdir(parents=True, exist_ok=True)
    lines = list(codepoint_cases())
    chunks = ['\n'.join(lines[i:i + CHUNK_LINES]) for i in range(0, len(lines), CHUNK_LINES)]
    chunks += list(random_prompts(tokenizer))
    chunks += [Path(path).read_text(encoding='utf-8') for path in text_files]
    expected = []
    for index, text in enumerate(chunks):
        (directory / f'{index:04d}.txt').write_text(text, encoding='utf-8', newline='')
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        expected.append(f'tokens ({len(ids)}): [{", ".join(map(str, ids))}]')
    (directory / 'expected.txt').write_text('\n'.join(expected) + '\n', encoding='utf-8')
    print(f'{len(chunks)} chunks in {directory}')


def compare(directory, command):
    expected = (directory / 'expected.txt').read_text(encoding='utf-8').splitlines()
    failed = []
    for index, line in enumerate(expected):
        result = subprocess.run(command[:1] + command[1:] + ['-f', str(directory / f'{index:04d}.txt')],
                                capture_output=True, text=True)
        actual = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else result.stderr.strip()
        if actual != line:
            failed.append(index)
            print(f'chunk {index:04d} differs: {actual[:160]}', flush=True)
    print(f'{len(expected)} chunks, {len(failed)} differ')
    return 1 if failed else 0


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == 'cases':
        cases(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
        return 0
    if len(sys.argv) >= 5 and sys.argv[1] == 'compare' and sys.argv[3] == '--':
        return compare(Path(sys.argv[2]), sys.argv[4:])
    raise SystemExit(__doc__)


if __name__ == '__main__':
    sys.exit(main())
