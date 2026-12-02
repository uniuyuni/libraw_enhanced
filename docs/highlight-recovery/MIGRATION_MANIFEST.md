# MIGRATION_MANIFEST（ShadeWave → libraw_enhanced 移管の対応表）

移管日：2026-12-02。元ファイルはすべてコピーで移し、ShadeWave 側の元は削除・移動していない（例外：ShadeWave の `status/RAWハイライト復元.md` は原本を `~/ResearchData/libraw_enhanced/highlight-recovery/archive/` に保存した後、移管先を示すスタブに置き換えた）。データは [DATA_MANIFEST](DATA_MANIFEST.md)。

## 移管の方針

- 文書は日本語名のままコピーし、Markdown のリンクを新しい配置で解決するよう書き換えた。移管しないファイルへのリンクは ShadeWave 側の絶対パスにした。外部の絶対パス（`~/Prototype` など）はそのまま（試作のコードを指すものは `tools/highlight_recovery/prototypes/` 内へ書き換え）。リンク切れは `python tools/highlight_recovery/check_doc_links.py` で確認する。
- ステータスは `status/RAWハイライト復元.md`（更新日・引き継ぎ・目的と合意・研究方針・次にやること・正本・注意・保留・再開確認・フレア追補）と [経過記録_2026-11](経過記録_2026-11.md)（「現在の到達点」節）に分けた。文言は削っていない（再開確認の作業場所と検証コマンドは libraw_enhanced 用に書き換え、移管前の文言を括弧書きで残した）。
- コードはアルゴリズムを変えず、import と場所の解決だけを最小限に直した：
  - スクリプトの `Path(__file__).resolve().parents[1]`（= ShadeWave のルート）→ `_paths.SHADEWAVE`（`SHADEWAVE_ROOT` を使われた時点で要求する遅延パス）。
  - `sys.path` に ShadeWave のルートと `scripts/` を足す行 → `sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]`（`SHADEWAVE_ROOT` がある時だけ ShadeWave のルートと `tests/` を足す）。
  - `from scripts.X import` → `from X import`、作業ディレクトリ相対の `Path('tests/results/…')` → `_paths.SHADEWAVE / 'tests/results/…'`。
  - テストの `parents[1] / 'scripts'` → `parents[2] / 'tools' / 'highlight_recovery'`。`cores` が要る 2 本はモジュール先頭で skip、ShadeWave のデータが要るテストは `ShadeWaveRequired` を conftest で skip に変える。
  - ハードコードされた `~/Documents/Codex/…`・`~/Pictures/…`・`ShadeWave_proto` などの絶対パスは変えていない（実行には元のデータが要る）。
- 試作（`~/Prototype`）は、コード（.py .sh .cpp .c .h .md .toml .txt、512KB 以下）と 64KB 以下の JSON（仕様・manifest・score）だけを `tools/highlight_recovery/prototypes/<元フォルダ名>/` にそのままコピーした（import は未修正。元の配置を前提にした記録として残す）。画像・npy/npz・HTML・大きな出力はコピーしていない。

## ステータス

| 新しい場所 | 元の場所 |
|---|---|
| `status/RAWハイライト復元.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/status/RAWハイライト復元.md`（「現在の到達点」以外） |
| `docs/highlight-recovery/経過記録_2026-11.md` | 同上の「現在の到達点」節 |

## 文書（118 件）

| 新しい場所 | 元の場所 |
|---|---|
| `docs/highlight-recovery/RAWハイライト復元_Bayer通常CPU入力の照合2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_Bayer通常CPU入力の照合2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_CFA残差制約付きRGB補完2026-11-28.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_CFA残差制約付きRGB補完2026-11-28.md` |
| `docs/highlight-recovery/RAWハイライト復元_Diaからの提案.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_Diaからの提案.md` |
| `docs/highlight-recovery/RAWハイライト復元_Dia提案の検証2026-11-23.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_Dia提案の検証2026-11-23.md` |
| `docs/highlight-recovery/RAWハイライト復元_IMGP1299赤飽和の追加2026-11-28.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_IMGP1299赤飽和の追加2026-11-28.md` |
| `docs/highlight-recovery/RAWハイライト復元_LibRaw比較と策定計画2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_LibRaw比較と策定計画2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_RAW差分加算の反証2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_RAW差分加算の反証2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_カーテンの制約境界2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_カーテンの制約境界2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_カーテンの実測G制約2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_カーテンの実測G制約2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_カーテンの明暗細部2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_カーテンの明暗細部2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_カーテン最大飽和部の旧方式照合2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_カーテン最大飽和部の旧方式照合2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_ケース別最善案と相互影響.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_ケース別最善案と相互影響.md` |
| `docs/highlight-recovery/RAWハイライト復元_マゼンタの飽和境界支点2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_マゼンタの飽和境界支点2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_マゼンタ補完境界の切り分け2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_マゼンタ補完境界の切り分け2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_同色倍率の実写現像回帰2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_同色倍率の実写現像回帰2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_境界接続と到達限界2026-11-28.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_境界接続と到達限界2026-11-28.md` |
| `docs/highlight-recovery/RAWハイライト復元_外部調査2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_外部調査2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_外部調査追補2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_外部調査追補2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_太陽の外周RAWと同時撮影JPEG2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_太陽の外周RAWと同時撮影JPEG2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_実測留保と段階比較2026-11-28.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_実測留保と段階比較2026-11-28.md` |
| `docs/highlight-recovery/RAWハイライト復元_屋根のRAW差分と最終境界2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_屋根のRAW差分と最終境界2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_後段フィルター回帰2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_後段フィルター回帰2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_旧方式を外した再検証2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_旧方式を外した再検証2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_最終差分の適用範囲2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_最終差分の適用範囲2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_残存Bとマゼンタの細部2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_残存Bとマゼンタの細部2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_残存Bの実写現像回帰2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_残存Bの実写現像回帰2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_紫陽花の既存自動補正再現2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_紫陽花の既存自動補正再現2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_紫陽花の色と明暗再照合2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_紫陽花の色と明暗再照合2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_緑補償と実色2026-11-28.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_緑補償と実色2026-11-28.md` |
| `docs/highlight-recovery/RAWハイライト復元_緑補償の全画面照合2026-11-28.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_緑補償の全画面照合2026-11-28.md` |
| `docs/highlight-recovery/RAWハイライト復元_花びらの色斑境界2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_花びらの色斑境界2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_赤推定と輪郭の段階照合2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_赤推定と輪郭の段階照合2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_赤補完の全画面CFA注入2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_赤補完の全画面CFA注入2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_赤飽和のRGB再処理2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_赤飽和のRGB再処理2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_赤飽和の全画面現像回帰2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_赤飽和の全画面現像回帰2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_赤飽和の独立対照2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_赤飽和の独立対照2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_青の細部転写の区画留保2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_青の細部転写の区画留保2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元_飽和下限の照合2026-11-29.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元_飽和下限の照合2026-11-29.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-15.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-17.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-17.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-21.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-21.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-21_検証計画.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-21_検証計画.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-23_反証重視.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-23_反証重視.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-23_完成へ向けた再検討.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-23_完成へ向けた再検討.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-23_小検証.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-23_小検証.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-23_描写目標再設定.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-23_描写目標再設定.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-24_実写の飽和差分とCPU照合.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-24_実写の飽和差分とCPU照合.md` |
| `docs/highlight-recovery/RAWハイライト復元評議会記録2026-11-28_補完境界の反証.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/RAWハイライト復元評議会記録2026-11-28_補完境界の反証.md` |
| `docs/highlight-recovery/highlight-bruteforce-delegation-review-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-bruteforce-delegation-review-2026-11-15.md` |
| `docs/highlight-recovery/highlight-completion-council-2026-11-17.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-completion-council-2026-11-17.md` |
| `docs/highlight-recovery/highlight-council-loca-support-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-council-loca-support-2026-11-15.md` |
| `docs/highlight-recovery/highlight-fill-combination-astra-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-fill-combination-astra-2026-11-15.md` |
| `docs/highlight-recovery/highlight-fixed-grid-results-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-fixed-grid-results-2026-11-15.md` |
| `docs/highlight-recovery/highlight-flare-2d-coverage-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-flare-2d-coverage-2026-11-15.md` |
| `docs/highlight-recovery/highlight-flare-luminance-feasibility-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-flare-luminance-feasibility-2026-11-15.md` |
| `docs/highlight-recovery/highlight-joint-assumption-audit-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-joint-assumption-audit-2026-11-14.md` |
| `docs/highlight-recovery/highlight-joint-boundary-evaluation-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-joint-boundary-evaluation-2026-11-14.md` |
| `docs/highlight-recovery/highlight-joint-boundary-prototype-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-joint-boundary-prototype-2026-11-14.md` |
| `docs/highlight-recovery/highlight-joint-boundary-v2.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-joint-boundary-v2.md` |
| `docs/highlight-recovery/highlight-joint-corrected-evaluation-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-joint-corrected-evaluation-2026-11-15.md` |
| `docs/highlight-recovery/highlight-loca-factorial-real-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-loca-factorial-real-2026-11-15.md` |
| `docs/highlight-recovery/highlight-loca-forward-2026-11-17.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-loca-forward-2026-11-17.md` |
| `docs/highlight-recovery/highlight-loca-identifiability-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-loca-identifiability-2026-11-15.md` |
| `docs/highlight-recovery/highlight-loca-statistics-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-loca-statistics-2026-11-15.md` |
| `docs/highlight-recovery/highlight-local-fill-controls-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-local-fill-controls-2026-11-15.md` |
| `docs/highlight-recovery/highlight-local-fill-gallery-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-local-fill-gallery-2026-11-15.md` |
| `docs/highlight-recovery/highlight-local-fill-trial-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-local-fill-trial-2026-11-15.md` |
| `docs/highlight-recovery/highlight-matched-fill-analysis-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-matched-fill-analysis-2026-11-15.md` |
| `docs/highlight-recovery/highlight-rb-blend-support-audit-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-rb-blend-support-audit-2026-11-15.md` |
| `docs/highlight-recovery/highlight-rb-boundary-causes-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-rb-boundary-causes-2026-11-15.md` |
| `docs/highlight-recovery/highlight-rb-factorial-2026-11-15.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-rb-factorial-2026-11-15.md` |
| `docs/highlight-recovery/highlight-recovery-a-problem-analysis-2026-11-12.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-a-problem-analysis-2026-11-12.md` |
| `docs/highlight-recovery/highlight-recovery-added-samples-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-added-samples-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-affine-luminance-trial-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-affine-luminance-trial-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-astra-combination-review-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-astra-combination-review-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-astra-gate-review-2026-11-12.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-astra-gate-review-2026-11-12.md` |
| `docs/highlight-recovery/highlight-recovery-astra-literature-audit-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-astra-literature-audit-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-astra-prototypes-2026-11-12.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-astra-prototypes-2026-11-12.md` |
| `docs/highlight-recovery/highlight-recovery-astra-review-2026-11-12.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-astra-review-2026-11-12.md` |
| `docs/highlight-recovery/highlight-recovery-boundary-research-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-boundary-research-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-cfa-restore-diagnostic-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-cfa-restore-diagnostic-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-cfa-y-feasibility-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-cfa-y-feasibility-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-cfa-y-oracle-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-cfa-y-oracle-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-combination-trials-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-combination-trials-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-confidence-foundation-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-confidence-foundation-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-continuous-field.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-continuous-field.md` |
| `docs/highlight-recovery/highlight-recovery-detail-application-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-detail-application-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-green-fullframe-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-green-fullframe-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-green-regression-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-green-regression-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-hydrangea-analysis.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-hydrangea-analysis.md` |
| `docs/highlight-recovery/highlight-recovery-integrated-boundary-design-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-integrated-boundary-design-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-next-trials-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-next-trials-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-raw-band-check-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-raw-band-check-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-raw-luminance-pilot-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-raw-luminance-pilot-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-raw-luminance-review-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-raw-luminance-review-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-research-2026-11-11.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-research-2026-11-11.md` |
| `docs/highlight-recovery/highlight-recovery-shared-cfa-extrapolation-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-shared-cfa-extrapolation-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-shared-cfa-gate-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-shared-cfa-gate-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-shared-cfa-plane-pilot-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-shared-cfa-plane-pilot-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-simple-design.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-simple-design.md` |
| `docs/highlight-recovery/highlight-recovery-simple-trial-01.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-simple-trial-01.md` |
| `docs/highlight-recovery/highlight-recovery-sky-highlight-display-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sky-highlight-display-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-sky-measurement-fidelity-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sky-measurement-fidelity-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-sky-stage-analysis-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sky-stage-analysis-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-sky-tone-rendering-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sky-tone-rendering-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-software-source-notes-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-software-source-notes-2026-11-13.md` |
| `docs/highlight-recovery/highlight-recovery-sun-boundary-design-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sun-boundary-design-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-sun-colour-gain-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sun-colour-gain-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-sun-core-connection-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sun-core-connection-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-sun-halo-analysis-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sun-halo-analysis-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-sun-neutralisation-ablation-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sun-neutralisation-ablation-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-sun-no-rb-comparison-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-sun-no-rb-comparison-2026-11-14.md` |
| `docs/highlight-recovery/highlight-recovery-three-gate-trials-2026-11-12.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-three-gate-trials-2026-11-12.md` |
| `docs/highlight-recovery/highlight-recovery-v2-design.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-v2-design.md` |
| `docs/highlight-recovery/highlight-recovery-validity-and-naturalness-audit-2026-11-13.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/highlight-recovery-validity-and-naturalness-audit-2026-11-13.md` |
| `docs/highlight-recovery/raw-sensor-evidence-acquisition-2026-11-14.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/raw-sensor-evidence-acquisition-2026-11-14.md` |
| `docs/highlight-recovery/raw-sensor-evidence-acquisition-design.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/raw-sensor-evidence-acquisition-design.md` |
| `docs/highlight-recovery/sensor-map-consumer-bridge.md` | `/Users/uniuyuni/PythonProjects/ShadeWave/docs/sensor-map-consumer-bridge.md` |

## 研究コード（scripts → tools/highlight_recovery）（134 件）

| 新しい場所 | 元の場所 | 依存（import・参照の分類） | import 修正 |
|---|---|---|---|
| `tools/highlight_recovery/add_highlight_gallery_references.py` | `scripts/add_highlight_gallery_references.py` | ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/add_luminance_overview_cases.py` | `scripts/add_luminance_overview_cases.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/analyze_highlight_a_problem.py` | `scripts/analyze_highlight_a_problem.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/analyze_highlight_gradients.py` | `scripts/analyze_highlight_gradients.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/analyze_highlight_hydrangea.py` | `scripts/analyze_highlight_hydrangea.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/analyze_matched_local_fill.py` | `scripts/analyze_matched_local_fill.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/analyze_raw_gray_sky_band.py` | `scripts/analyze_raw_gray_sky_band.py` | 研究コード（同階層）・libraw_enhanced・外部の絶対パス | — |
| `tools/highlight_recovery/analyze_rb_blend_support.py` | `scripts/analyze_rb_blend_support.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/analyze_sky_display_stages.py` | `scripts/analyze_sky_display_stages.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/analyze_sky_measurement_fidelity.py` | `scripts/analyze_sky_measurement_fidelity.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/analyze_sun_recovery_halo.py` | `scripts/analyze_sun_recovery_halo.py` | 外部の絶対パス | — |
| `tools/highlight_recovery/audit_evidence_consumer.py` | `scripts/audit_evidence_consumer.py` | 研究コード（同階層）・ShadeWave 本体・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/audit_flare_2d_coverage.py` | `scripts/audit_flare_2d_coverage.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/audit_four_slot_evidence.py` | `scripts/audit_four_slot_evidence.py` | 研究コード（同階層）・ShadeWave 本体・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/audit_highlight_validity.py` | `scripts/audit_highlight_validity.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/audit_joint_assumptions.py` | `scripts/audit_joint_assumptions.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/audit_joint_valley_depth.py` | `scripts/audit_joint_valley_depth.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/audit_rb_blend_support.py` | `scripts/audit_rb_blend_support.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/audit_sensor_evidence.py` | `scripts/audit_sensor_evidence.py` | libraw_enhanced・ShadeWave 本体・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/audit_sensor_map_pipeline.py` | `scripts/audit_sensor_map_pipeline.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave 本体・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/audit_shared_cfa_extrapolation.py` | `scripts/audit_shared_cfa_extrapolation.py` | ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/audit_shared_cfa_gate.py` | `scripts/audit_shared_cfa_gate.py` | ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/build_affine_luminance_viewer.py` | `scripts/build_affine_luminance_viewer.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/build_green_lightroom_viewer.py` | `scripts/build_green_lightroom_viewer.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/build_highlight_a_viewer.py` | `scripts/build_highlight_a_viewer.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/build_highlight_combination_viewer.py` | `scripts/build_highlight_combination_viewer.py` | 外部の絶対パス | — |
| `tools/highlight_recovery/build_imgp1858_saturation_viewer.py` | `scripts/build_imgp1858_saturation_viewer.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/build_sky_highlight_viewer.py` | `scripts/build_sky_highlight_viewer.py` | 外部の絶対パス | — |
| `tools/highlight_recovery/build_sky_tone_viewer.py` | `scripts/build_sky_tone_viewer.py` | 外部の絶対パス | — |
| `tools/highlight_recovery/build_validity_ablation_viewer.py` | `scripts/build_validity_ablation_viewer.py` | 外部の絶対パス | — |
| `tools/highlight_recovery/calibrate_joint_boundary_synthetic.py` | `scripts/calibrate_joint_boundary_synthetic.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/cfa_y_constraints.py` | `scripts/cfa_y_constraints.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/compare_original_sun.py` | `scripts/compare_original_sun.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave 本体・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/diagnose_highlight_loca_order.py` | `scripts/diagnose_highlight_loca_order.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/diagnose_no_rb_cfa_restore.py` | `scripts/diagnose_no_rb_cfa_restore.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_affine_luminance_real.py` | `scripts/evaluate_affine_luminance_real.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_affine_luminance_synthetic.py` | `scripts/evaluate_affine_luminance_synthetic.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_cfa_y_feasibility.py` | `scripts/evaluate_cfa_y_feasibility.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_cfa_y_oracle.py` | `scripts/evaluate_cfa_y_oracle.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_guided_highlight_review.py` | `scripts/evaluate_guided_highlight_review.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/evaluate_highlight_chroma_field.py` | `scripts/evaluate_highlight_chroma_field.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_highlight_combinations.py` | `scripts/evaluate_highlight_combinations.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_highlight_core_review.py` | `scripts/evaluate_highlight_core_review.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_highlight_core_variants.py` | `scripts/evaluate_highlight_core_variants.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_highlight_gate_trials.py` | `scripts/evaluate_highlight_gate_trials.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_highlight_green_regression.py` | `scripts/evaluate_highlight_green_regression.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_highlight_masked_rgb.py` | `scripts/evaluate_highlight_masked_rgb.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/evaluate_highlight_recovery.py` | `scripts/evaluate_highlight_recovery.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave 本体・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_highlight_remosaic.py` | `scripts/evaluate_highlight_remosaic.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/evaluate_highlight_simple.py` | `scripts/evaluate_highlight_simple.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/evaluate_hydrangea_methods.py` | `scripts/evaluate_hydrangea_methods.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_joint_boundary.py` | `scripts/evaluate_joint_boundary.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_joint_boundary_orthobasis.py` | `scripts/evaluate_joint_boundary_orthobasis.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_joint_boundary_v2.py` | `scripts/evaluate_joint_boundary_v2.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_joint_boundary_warmstart.py` | `scripts/evaluate_joint_boundary_warmstart.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_loca_ratio_control.py` | `scripts/evaluate_loca_ratio_control.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_local_fill_controls.py` | `scripts/evaluate_local_fill_controls.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_local_fill_gallery.py` | `scripts/evaluate_local_fill_gallery.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_local_highlight_fill.py` | `scripts/evaluate_local_highlight_fill.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_local_highlight_fill_boundary.py` | `scripts/evaluate_local_highlight_fill_boundary.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_luminance_detail.py` | `scripts/evaluate_luminance_detail.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_luminance_gain_detail.py` | `scripts/evaluate_luminance_gain_detail.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/evaluate_matched_local_fill.py` | `scripts/evaluate_matched_local_fill.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_no_rb_real_control.py` | `scripts/evaluate_no_rb_real_control.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_no_rb_synthetic.py` | `scripts/evaluate_no_rb_synthetic.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/evaluate_raw_luminance_pilot.py` | `scripts/evaluate_raw_luminance_pilot.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_rb_boundary_causes.py` | `scripts/evaluate_rb_boundary_causes.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_rb_factorial.py` | `scripts/evaluate_rb_factorial.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_rb_fallback_routing.py` | `scripts/evaluate_rb_fallback_routing.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_rb_stage_delta.py` | `scripts/evaluate_rb_stage_delta.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_rb_synthetic_stages.py` | `scripts/evaluate_rb_synthetic_stages.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_shared_cfa_extrapolation.py` | `scripts/evaluate_shared_cfa_extrapolation.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_shared_cfa_gate.py` | `scripts/evaluate_shared_cfa_gate.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_shared_cfa_plane.py` | `scripts/evaluate_shared_cfa_plane.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_sky_highlight_display.py` | `scripts/evaluate_sky_highlight_display.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_sky_tone_rendering.py` | `scripts/evaluate_sky_tone_rendering.py` | 外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_sun_colour_gain.py` | `scripts/evaluate_sun_colour_gain.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave 本体 | — |
| `tools/highlight_recovery/evaluate_sun_core_connection.py` | `scripts/evaluate_sun_core_connection.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/evaluate_sun_neutralisation_ablation.py` | `scripts/evaluate_sun_neutralisation_ablation.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_sun_no_rb.py` | `scripts/evaluate_sun_no_rb.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/evaluate_synthetic_no_loca_controls.py` | `scripts/evaluate_synthetic_no_loca_controls.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/evaluate_valid_component_roles.py` | `scripts/evaluate_valid_component_roles.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/evaluate_validity_ablation.py` | `scripts/evaluate_validity_ablation.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/export_highlight_a_fullframe.py` | `scripts/export_highlight_a_fullframe.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/export_highlight_combo_packs.py` | `scripts/export_highlight_combo_packs.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/export_highlight_evidence.py` | `scripts/export_highlight_evidence.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/export_highlight_green_fullframe.py` | `scripts/export_highlight_green_fullframe.py` | 研究コード（同階層）・外部の絶対パス | — |
| `tools/highlight_recovery/export_highlight_precision_details.py` | `scripts/export_highlight_precision_details.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/export_highlight_recovery_gallery.py` | `scripts/export_highlight_recovery_gallery.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave 本体・外部の絶対パス | — |
| `tools/highlight_recovery/export_imgp1858_saturation_maps.py` | `scripts/export_imgp1858_saturation_maps.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/export_sensor_confidence_maps.py` | `scripts/export_sensor_confidence_maps.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/finalize_cfa_y_oracle_viewer.py` | `scripts/finalize_cfa_y_oracle_viewer.py` | ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/finalize_local_fill_controls.py` | `scripts/finalize_local_fill_controls.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/finalize_shared_cfa_extrapolation_viewer.py` | `scripts/finalize_shared_cfa_extrapolation_viewer.py` | ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/finalize_shared_cfa_extrapolation_viewer_v2.py` | `scripts/finalize_shared_cfa_extrapolation_viewer_v2.py` | ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/highlight_a_viewer.html` | `scripts/highlight_a_viewer.html` | ビューア HTML | — |
| `tools/highlight_recovery/highlight_affine_luminance.py` | `scripts/highlight_affine_luminance.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/highlight_chroma_field.py` | `scripts/highlight_chroma_field.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/highlight_chroma_frame.py` | `scripts/highlight_chroma_frame.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/highlight_combo_native.py` | `scripts/highlight_combo_native.py` | ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/highlight_evidence.py` | `scripts/highlight_evidence.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/highlight_evidence_consumer.py` | `scripts/highlight_evidence_consumer.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/highlight_gate_trials.py` | `scripts/highlight_gate_trials.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/highlight_joint_boundary.py` | `scripts/highlight_joint_boundary.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/highlight_joint_boundary_v2.py` | `scripts/highlight_joint_boundary_v2.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/highlight_joint_calibration_units.py` | `scripts/highlight_joint_calibration_units.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/highlight_luminance_colour.py` | `scripts/highlight_luminance_colour.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/highlight_raw_luminance.py` | `scripts/highlight_raw_luminance.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/highlight_recovery_reference.py` | `scripts/highlight_recovery_reference.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/highlight_recovery_simple.py` | `scripts/highlight_recovery_simple.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/highlight_scalar_field.py` | `scripts/highlight_scalar_field.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/highlight_sensor_metadata.cpp` | `scripts/highlight_sensor_metadata.cpp` | C++ 断片（ShadeWave 版 ROOT 経由で参照されるものあり） | — |
| `tools/highlight_recovery/highlight_trial_native.py` | `scripts/highlight_trial_native.py` | ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/inventory_highlight_samples.py` | `scripts/inventory_highlight_samples.py` | libraw_enhanced・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/local_fill_controls_viewer.html` | `scripts/local_fill_controls_viewer.html` | ビューア HTML | — |
| `tools/highlight_recovery/local_highlight_fill.py` | `scripts/local_highlight_fill.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/luminance_detail_metrics.py` | `scripts/luminance_detail_metrics.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/luminance_gain_application.py` | `scripts/luminance_gain_application.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/prepare_added_highlight_probes.py` | `scripts/prepare_added_highlight_probes.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave 本体・外部の絶対パス | — |
| `tools/highlight_recovery/prepare_luminance_detail_probes.py` | `scripts/prepare_luminance_detail_probes.py` | 研究コード（同階層）・libraw_enhanced・ShadeWave 本体・外部の絶対パス | — |
| `tools/highlight_recovery/rb_boundary_causes_viewer.html` | `scripts/rb_boundary_causes_viewer.html` | ビューア HTML | — |
| `tools/highlight_recovery/rb_factorial_viewer.html` | `scripts/rb_factorial_viewer.html` | ビューア HTML | — |
| `tools/highlight_recovery/run_highlight_grid.py` | `scripts/run_highlight_grid.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/run_local_fill_grid.py` | `scripts/run_local_fill_grid.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/saturated_core_gain.py` | `scripts/saturated_core_gain.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/shared_cfa_gate.py` | `scripts/shared_cfa_gate.py` | 研究コード（同階層） | — |
| `tools/highlight_recovery/shared_cfa_plane.py` | `scripts/shared_cfa_plane.py` | 外部ライブラリのみ | — |
| `tools/highlight_recovery/sky_tone_viewer.html` | `scripts/sky_tone_viewer.html` | ビューア HTML | — |
| `tools/highlight_recovery/summarize_highlight_combinations.py` | `scripts/summarize_highlight_combinations.py` | 外部の絶対パス | — |
| `tools/highlight_recovery/summarize_highlight_validity.py` | `scripts/summarize_highlight_validity.py` | 外部の絶対パス | — |
| `tools/highlight_recovery/summarize_rb_boundary_profiles.py` | `scripts/summarize_rb_boundary_profiles.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tools/highlight_recovery/summarize_sky_tone_rendering.py` | `scripts/summarize_sky_tone_rendering.py` | 外部の絶対パス | — |
| `tools/highlight_recovery/trace_local_fill_colour.py` | `scripts/trace_local_fill_colour.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT）・外部の絶対パス | — |
| `tools/highlight_recovery/validate_rb_factorial.py` | `scripts/validate_rb_factorial.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |

## テスト（tests → tests/highlight_recovery）（36 件）

| 新しい場所 | 元の場所 | 依存（import・参照の分類） | import 修正 |
|---|---|---|---|
| `tests/highlight_recovery/test_cfa_y_constraints.py` | `tests/test_cfa_y_constraints.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_green_lightroom_viewer.py` | `tests/test_green_lightroom_viewer.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_affine_luminance.py` | `tests/test_highlight_affine_luminance.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_chroma_field.py` | `tests/test_highlight_chroma_field.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_chroma_frame.py` | `tests/test_highlight_chroma_frame.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_combo_native.py` | `tests/test_highlight_combo_native.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_evidence.py` | `tests/test_highlight_evidence.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_evidence_consumer.py` | `tests/test_highlight_evidence_consumer.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_gate_trials.py` | `tests/test_highlight_gate_trials.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_joint_boundary.py` | `tests/test_highlight_joint_boundary.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_joint_boundary_v2.py` | `tests/test_highlight_joint_boundary_v2.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tests/highlight_recovery/test_highlight_joint_calibration_units.py` | `tests/test_highlight_joint_calibration_units.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_luminance_colour.py` | `tests/test_highlight_luminance_colour.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_masked_rgb.py` | `tests/test_highlight_masked_rgb.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_raw_luminance.py` | `tests/test_highlight_raw_luminance.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_recovery_reference.py` | `tests/test_highlight_recovery_reference.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tests/highlight_recovery/test_highlight_recovery_simple.py` | `tests/test_highlight_recovery_simple.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_highlight_scalar_field.py` | `tests/test_highlight_scalar_field.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_hydrangea_methods.py` | `tests/test_hydrangea_methods.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_local_highlight_fill.py` | `tests/test_local_highlight_fill.py` | 研究コード（同階層）・ShadeWave データ（SHADEWAVE_ROOT） | — |
| `tests/highlight_recovery/test_luminance_detail_metrics.py` | `tests/test_luminance_detail_metrics.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_luminance_gain_application.py` | `tests/test_luminance_gain_application.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_no_rb_cfa_restore.py` | `tests/test_no_rb_cfa_restore.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_saturated_core_gain.py` | `tests/test_saturated_core_gain.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_saturation_maps.py` | `tests/test_saturation_maps.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_sensor_evidence.py` | `tests/test_sensor_evidence.py` | libraw_enhanced・ShadeWave 本体 | — |
| `tests/highlight_recovery/test_sensor_map_consumer_bridge.py` | `tests/test_sensor_map_consumer_bridge.py` | 研究コード（同階層）・ShadeWave 本体 | — |
| `tests/highlight_recovery/test_shared_cfa_extrapolation.py` | `tests/test_shared_cfa_extrapolation.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_shared_cfa_gate.py` | `tests/test_shared_cfa_gate.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_shared_cfa_plane.py` | `tests/test_shared_cfa_plane.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_sky_highlight_display.py` | `tests/test_sky_highlight_display.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_sky_tone_rendering.py` | `tests/test_sky_tone_rendering.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_sun_colour_gain_comparison.py` | `tests/test_sun_colour_gain_comparison.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_sun_neutralisation_ablation.py` | `tests/test_sun_neutralisation_ablation.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_sun_no_rb.py` | `tests/test_sun_no_rb.py` | 研究コード（同階層） | — |
| `tests/highlight_recovery/test_validity_ablation.py` | `tests/test_validity_ablation.py` | 研究コード（同階層） | — |

## 移管で新しく作ったもの

- `tools/highlight_recovery/_paths.py`：`SHADEWAVE_ROOT`・`LRE_HIGHLIGHT_DATA` の解決。
- `tools/highlight_recovery/check_doc_links.py`：文書のリンク確認。
- `tests/highlight_recovery/conftest.py`：import 先の設定、marker `highlight_research`、ShadeWave が無い時の skip。
- `pixi.toml` の `highlight` 環境（scipy・opencv・matplotlib・tifffile。default 環境には入れない）。

## 試作（~/Prototype → tools/highlight_recovery/prototypes/）

| フォルダ | コード・文書 | 小さな JSON |
|---|---:|---:|
| `highlight-council-loca-support-20261115` | 2 | 2 |
| `highlight-council-nonlocal-20261117` | 15 | 6 |
| `highlight-loca-factorial-real-20261115` | 7 | 3 |
| `highlight-loca-forward-20261117` | 3 | 1 |
| `highlight-loca-identifiability-20261115` | 2 | 2 |
| `highlight-loca-statistics-20261115` | 2 | 2 |
| `raw-council-20261121` | 21 | 19 |
| `raw-council-20261123` | 3 | 3 |
| `raw-council-completion-20261123` | 159 | 184 |
| `raw-ratio-propagation-20261117` | 41 | 31 |
| `rb-order-20261117` | 4 | 2 |
| `y-preserving-rb-20261117` | 4 | 2 |

コピーしなかった試作のファイル（画像・npy/npz・HTML・大きな JSON など）：516 件。元の場所に残っている。

## 保留・移管しなかったもの

| 元の場所 | 扱い |
|---|---|
| `tests/test_strength_scale.py` | 無関係（strength 系）として除外 |
| `cores/sensor_evidence.py` | **ShadeWave に残す**（ShadeWave の `imageset.py` が使う製品側コード。研究ツールとテストは `SHADEWAVE_ROOT` 経由で import する）。未コミットの変更のまま |
| `cores/strength_migration.py` | 無関係（strength 系）として除外 |
| `tests/_decode_baseline_helper.py` | ShadeWave の追跡済みテスト補助。ShadeWave に残し、`SHADEWAVE_ROOT` 経由で import する |
| `scripts/highlight_sensor_metadata.cpp` | コピーしたが、`evaluate_highlight_recovery.py` などは由来のハッシュ用に ShadeWave 側の原本を `SHADEWAVE_ROOT` 経由で読む（変えていない） |
| painted-look・draw_qs・paper_print・watercolor・lensfun・strength・defringe・lca2・decode 比較などの scripts/tests | 無関係として対象外 |
| ShadeWave の `tests/results/`（約15GB） | 複製しない。[DATA_MANIFEST](DATA_MANIFEST.md) に場所を記録 |
