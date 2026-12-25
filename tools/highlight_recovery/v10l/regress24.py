"""24 枚の回帰：mode 3 の最終出力と V10L デバッグ配列の sha256 を取り、基準と照合する。

RAW は ``_paths.raw()``、基準は ``DATA_ROOT/baselines/sha24/sha24_gpu{0,1}.json`` から読む。
リポジトリの直下で（ビルド済みの libraw_enhanced に対して）実行する::

    python -m tools.highlight_recovery.v10l.regress24 --gpu 1 --compare [写真名 ...]

写真名を省くと索引の regress24 全部。``--out`` の json には写真ごとに追記するので、数枚ずつに分けて流せる。
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from .._paths import DATA_ROOT, REPO_ROOT, raw, raw_index


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def decode(lre, path, gpu, log):
    """V10L を通した現像。引数は基準を取った時の値（ShadeWave の PV1 を方式 3・出力 Raw にしたもの）で固定。
    C++ 側の出力は ``log`` に書く。戻り：写真のキー → sha256 か repr。"""
    core = lre._core
    core.v10l_clear_debug()
    sys.stdout.flush()
    old = os.dup(1)
    with open(log, 'a') as f:
        print('=====', path.name, file=f, flush=True)
        os.dup2(f.fileno(), 1)
        try:
            with lre.imread(str(path)) as d:
                out = d.postprocess(
                    demosaic_algorithm=lre.DemosaicAlgorithm.AMaZE, output_bps=32, use_camera_wb=True, gamma=(1.0, 1.0),
                    half_size=False, defringe=True, defringe_green=True, lateral_ca_correction=True, axial_ca_correction=True,
                    use_gpu_acceleration=gpu, preprocess=False, highlight_mode=3, output_color=lre.ColorSpace.Raw,
                    return_highlight_mask=True)
        finally:
            sys.stdout.flush()
            os.dup2(old, 1)
            os.close(old)
    result = {'out': _sha(np.asarray(out, np.float32))}
    result.update({k: _sha(v) if isinstance(v, np.ndarray) else repr(v) for k, v in core.v10l_last_debug().items()})
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('photos', nargs='*')
    p.add_argument('--gpu', type=int, choices=(0, 1), required=True)
    p.add_argument('--compare', action='store_true')
    p.add_argument('--out', type=Path, help='結果の json（省略時は一時ファイル）')
    args = p.parse_args(argv)
    names = args.photos or [n for n, e in raw_index().items() if e['role'] == 'regress24']
    if not names:
        p.error('raw-index.json に regress24 の写真が無い')
    missing = [n for n in names if not raw(n).exists()]
    if missing:
        p.error(f'RAW が無い: {missing}')
    out = (args.out or Path(tempfile.mkdtemp()) / f'sha24_gpu{args.gpu}.json').resolve()
    baseline = None
    if args.compare:
        baseline = json.loads((DATA_ROOT / 'baselines' / 'sha24' / f'sha24_gpu{args.gpu}.json').read_text())

    os.chdir(REPO_ROOT)  # Metal のシェーダーはカレントから探す
    import libraw_enhanced as lre
    if not Path(lre.__file__).resolve().is_relative_to(REPO_ROOT):
        p.error(f'このリポジトリ以外の libraw_enhanced が読まれた: {lre.__file__}')
    for k in ('LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST', 'LIBRAW_ENHANCED_V10L_PSYNC_FAST'):
        os.environ.pop(k, None)
    os.environ['LIBRAW_ENHANCED_V10L'] = os.environ['LIBRAW_ENHANCED_V10L_DEBUG'] = '1'

    bad, keys = [], 0
    for name in names:
        result = decode(lre, raw(name), bool(args.gpu), out.with_suffix('.decode.log'))
        saved = json.loads(out.read_text()) if out.exists() else {}
        saved[name] = result
        out.write_text(json.dumps(saved, indent=1))
        print(name, len(result), result['out'][:12], flush=True)
        keys += len(result)
        if baseline is not None:
            ref = baseline.get(name, {})
            bad += [(name, k) for k in sorted(set(ref) | set(result)) if ref.get(k) != result.get(k)]
        gc.collect()
    print(f'gpu{args.gpu} photos {len(names)} keys {keys} json {out}')
    if baseline is not None:
        print(f'diffs {len(bad)}', bad[:40])
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
