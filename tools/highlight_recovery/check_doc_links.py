"""ハイライト復元の文書（status/・docs/highlight-recovery/）のリンク切れを調べる。

- repo 内を指す相対リンク: ファイルが無ければ「切れ」。
- 絶対パス（~/Prototype・ShadeWave の tests/results など repo 外）: 無ければ「外部欠落」として別に数える。
  repo 外のデータはマシンごとに違うので、終了コードには数えない（``--strict-external`` で数える）。
- http(s)・mailto・ページ内アンカー（#…）は調べない。

使い方: ``python tools/highlight_recovery/check_doc_links.py [--strict-external] [--verbose]``
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGETS = [REPO_ROOT / 'status', REPO_ROOT / 'docs' / 'highlight-recovery']
LINK = re.compile(r'\]\(([^)\s]+)\)')


def iter_links(md: Path):
    in_code = False
    for lineno, line in enumerate(md.read_text(encoding='utf-8').splitlines(), 1):
        if line.lstrip().startswith('```'):
            in_code = not in_code
            continue
        if in_code:
            continue
        for match in LINK.finditer(line):
            yield lineno, match.group(1)


def check(strict_external: bool = False, verbose: bool = False) -> int:
    broken, external_missing, checked = [], [], 0
    for base in TARGETS:
        for md in sorted(base.rglob('*.md')):
            for lineno, target in iter_links(md):
                if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target) or target.startswith('#'):
                    continue
                path = unicodedata.normalize('NFC', unquote(target.split('#', 1)[0]))
                if not path:
                    continue
                checked += 1
                resolved = Path(path).expanduser() if path.startswith(('/', '~')) else (md.parent / path)
                if resolved.exists():
                    continue
                where = f'{md.relative_to(REPO_ROOT)}:{lineno}: {target}'
                inside = path.startswith(('/', '~')) is False or str(resolved).startswith(str(REPO_ROOT))
                (broken if inside else external_missing).append(where)
    print(f'調べたリンク {checked} 件 / repo 内の切れ {len(broken)} 件 / repo 外の欠落 {len(external_missing)} 件')
    for item in broken:
        print('切れ:', item)
    if verbose:
        for item in external_missing:
            print('外部欠落:', item)
    return 1 if broken or (strict_external and external_missing) else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--strict-external', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    sys.exit(check(args.strict_external, args.verbose))
