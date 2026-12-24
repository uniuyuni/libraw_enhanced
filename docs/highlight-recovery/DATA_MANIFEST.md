# DATA_MANIFEST（ハイライト復元研究のデータ）

repo 外のデータルート：環境変数 `LRE_HIGHLIGHT_DATA`（既定 `~/ResearchData/libraw_enhanced/highlight-recovery/`）。以下のパスはデータルートからの相対。2026-12-02 の移管時に元からコピーし、コピー後の SHA-256 が元と一致することを確認した。元ファイルは変更・移動していない。

## コピーしたファイル

| パス | サイズ (bytes) | SHA-256 | 元の場所 | 用途 |
|---|---:|---|---|---|
| `reference/local-highlight-fill-v2/linear.npz` | 3,372,166 | `f0eb010bd462001f9b6d669ed4c94aa74782b66a89c452f26d211b40df98387a` | `/Users/uniuyuni/PythonProjects/ShadeWave/tests/results/local-highlight-fill-v2/linear.npz` | **太陽目標の正本**（承認済み③、`colour-y`）。ShadeWave `tests/results/local-highlight-fill-v2/linear.npz` |
| `codex-2026-11-14/raw/inputs/raw-testset.json` | 10,263 | `82f4e9203b1a133a7587fc258a1276d1aa0ef5399ab9938ec6e324f6800a61ee` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json` | 入力 RAW/JPEG の一覧（ローカル path） |
| `codex-2026-11-14/raw/inputs/transfer-manifest.json` | 27,927 | `b12e37172b4ed79913ae52329ce2f124ed8bddd17e9a7a6c391f410dfd243e7e` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/transfer-manifest.json` | 入力コピーの SHA-256 照合記録 |
| `codex-2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz` | 8,382,442 | `d9776622c4e468eece7b4dd416ffc8c68894bc5bed076b1cf3600949997c8177` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz` | DSF3426 固定入力（太陽中心を通る native box、flip5） |
| `codex-2026-11-14/raw/outputs/raw-luminance-affine/real-center/_DSF3426/linear.npz` | 37,342,068 | `d13ece04c4ed1fd5dcf7b61e8f5a9807c37d1cd8c2caf3d788580b3f0b5847b8` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-center/_DSF3426/linear.npz` | Y 推定と支持 |
| `codex-2026-11-14/raw/outputs/raw-luminance-detail/comparison/overview-gain/_DSF3426/linear.npz` | 15,367,054 | `25a6a7ee08877cb611c1d932cbe0442ead81ddc9386eab97fcf9f3d9933f397e` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-detail/comparison/overview-gain/_DSF3426/linear.npz` | 細部を残す適用 |
| `codex-2026-11-14/raw/outputs/sun-halo-trials/comparison/results.json` | 4,357 | `9ac4e7ee6e4f342aeca42bd39f8d3c8af27dac9b94a136132cf61063503653a8` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-halo-trials/comparison/results.json` | 太陽接続案の結果 |
| `codex-2026-11-14/raw/outputs/sun-halo-trials/comparison/validation.json` | 322 | `1e492965f2d1bb0f1cfbde31f3b2937038190d258b440493a880a031d68e4283` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-halo-trials/comparison/validation.json` | 太陽接続案の検証 |
| `codex-2026-11-14/raw/outputs/sun-colour-gain-comparison/comparison-linear.npz` | 32,511,160 | `e34a04caddee33b45ad750e5e812c1c8e0f2e14e35ffc658446bd1f5669f93f2` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-colour-gain-comparison/comparison-linear.npz` | 色基準を揃えた太陽比較（固定帯の色・各Y・支持・core） |
| `codex-2026-11-14/raw/outputs/sun-colour-gain-comparison/results.json` | 8,329 | `9c2223273ed1d1ea17fb3ddfcc7a4eba2a215590d4f19b2ee128f611d49f49c3` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-colour-gain-comparison/results.json` | 同 結果 |
| `codex-2026-11-14/raw/outputs/sun-colour-gain-comparison/validation.json` | 248,503 | `f39dd4346f2a8845ac0f4a83530ee46f1aae995a8183dc4e217a88d6013c19d1` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-colour-gain-comparison/validation.json` | 同 検証 |
| `codex-2026-11-14/raw/outputs/sun-colour-gain-comparison/root-review.json` | 863 | `b2436725c32856bc141d662bfb9a0160b4c4157b2e1fcfc0213c688fa4665d16` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-colour-gain-comparison/root-review.json` | 同 root レビュー |
| `codex-2026-11-14/raw/outputs/sun-colour-gain-comparison/native-bridge-provenance.json` | 345 | `68714c11ad319de639d7db5c17cc23306f464840e3426c35428c7c978b39a83c` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-colour-gain-comparison/native-bridge-provenance.json` | 同 native bridge の由来 |
| `codex-2026-11-14/raw/outputs/raw-luminance-detail/probes/probes-manifest.json` | 20,881 | `29bbfa782bda15615272b69db040e76363229dc09746cc3da75c2eecf3a1109d` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-detail/probes/probes-manifest.json` | 追加7地点の manifest |
| `codex-2026-11-14/raw/outputs/raw-luminance-detail/comparison/results-with-gain.json` | 148,513 | `18d02317fc706988fe51a240272b260464a1b19c69e7793cdc4a77e823feb6a7` | `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-detail/comparison/results-with-gain.json` | 追加7地点の結果 |

太陽③正本の SHA-256 は ShadeWave のステータスで指定された `f0eb010bd462001f9b6d669ed4c94aa74782b66a89c452f26d211b40df98387a` と一致。

## コピーしなかったもの（元の場所を正本として参照）

| 場所 | 大きさ | 内容 |
|---|---:|---|
| `/Users/uniuyuni/PythonProjects/ShadeWave/tests/results/` | 約15GB | 研究の出力全体（ビューア・PNG・線形配列・結果 JSON）。複製しない。使うツールは `SHADEWAVE_ROOT` 経由で読む |
| `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/` | — | 作業データ共通ルート（入力 RAW のコピー `inputs/`、各出力 `outputs/`）。上の小さな基準だけコピー |
| `/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe/` | 約14GB | 従来③（各画像の `green-linear.npy`・`source.json`・`weight.npy`） |
| `/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-colour-gain-comparison/colour-linear.npy` | 481,678,400 bytes | ③相当の全画面色基準（大きいため複製しない） |
| `/Users/uniuyuni/Prototype/`（raw-council-*・highlight-* など） | 約1.4GB | 試作の出力（画像・npy/npz）。コードと小さな仕様だけ `tools/highlight_recovery/prototypes/` にコピー |

## archive/

`archive/` には移管前の ShadeWave 側原本を、スタブに置き換える前にコピーして保存した。

| パス | サイズ (bytes) | SHA-256 | 元の場所 |
|---|---:|---|---|
| `archive/ShadeWave-status-2026-12-02/RAWハイライト復元.md` | 157645 | `1d79e87568386a2caa589f128c60ba760e359bbe2a9a8f51e506bdf5548b7bf0` | `/Users/uniuyuni/PythonProjects/ShadeWave/status/RAWハイライト復元.md`（スタブ化前） |
