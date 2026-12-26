#!/usr/bin/env python3
"""Reproducible evaluation of the experimental recovery; no app changes.

Run with ShadeWave's pixi environment. --prepare reads the existing RAW trial
assets and stores small crops, preserving the original native output and CFA
clipping map. Later runs use those crops, so no repeated 40MP decodes are needed.
The old ShadeWave_proto helpers are needed only for preparing existing assets
and for the explicitly labelled old Python-reference synthetic comparison.
"""
from __future__ import annotations

import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import json
import os
import pathlib
import sys
import time
import zlib
import subprocess
import shutil

import cv2
import numpy as np

ROOT = _paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
import highlight_recovery_reference as R

OUT = ROOT / "tests/results/highlight_recovery_v3"
PROTO = pathlib.Path.home() / "Prototype/highlight-daily-20261202/inputs/ShadeWave_proto/highlight"
# Native output coordinates; deliberately include context around the old crops.
CASES = {
    "_DSF4124": [("flower_leaf", 3900, 1300, 1400, 1800),
                 ("flower_petals", 2600, 5700, 1800, 1900)],
    "IMGP1858": [("sky", 1200, 2900, 2400, 2900)],
    "X-T5 Room": [("room", 450, 5200, 1700, 2400)],
    "_DSF4164": [("magenta", 1000, 2000, 1800, 2000)],
    "_DSF5719": [("fireworks", 1400, 2500, 1800, 2000)],
}


def old_helpers():
    sys.path[:0] = [str(PROTO), str(PROTO / "raw")]
    import cfa_proto as CP
    import plateau_map as PM
    import eval_estimate as E
    import port_current as PC
    return CP, PM, E, PC


def sensor_metadata(path):
    source = ROOT / "scripts/highlight_sensor_metadata.cpp"
    binary = OUT / "cache/sensor_metadata"
    prefix = ROOT / ".pixi/libraw-install"
    if not binary.is_file() or binary.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(["/usr/bin/clang++", "-O2", "-std=c++17", f"-I{prefix}/include", str(source),
                        f"-L{prefix}/lib", "-lraw", f"-Wl,-rpath,{prefix}/lib", "-o", str(binary)], check=True)
    return json.loads(subprocess.check_output([str(binary),str(path)],text=True))


def load_native(stem):
    _,_,E,_ = old_helpers()
    import _decode_baseline_helper as H
    import libraw_enhanced as lre
    from cores import decode_profile as D
    p = pathlib.Path(stem)
    if not p.is_file():
        p = pathlib.Path(E.find_path(stem))
    path = p if p.is_absolute() else H.photo_root()/p
    kw = D.postprocess_kwargs(D.get_profile(D.PV1),lre)
    kw.update(output_color=lre.ColorSpace.Raw,defringe=False,defringe_green=False,
              axial_ca_correction=False,lateral_ca_correction=False)
    with H.suppress_native_output(),lre.imread(str(path)) as raw:
        s=raw.sizes
        mosaic = np.asarray(raw.raw_image).reshape(s.raw_height,s.raw_width).copy()
        v0=raw.postprocess(**{**kw,"highlight_mode":0})
        info=raw.signal_metadata
        matrix=raw.color_matrix_prophoto
    if info is None or info["black_levels"] is None or info["spatial_black_levels"]:
        raise RuntimeError("Trial requires exact scalar/per-channel decode metadata; spatial black tables are unsupported")
    os.environ["LIBRAW_ENHANCED_V10L"] = "0"  # v3 is the old recover_highlights
    with H.suppress_native_output(),lre.imread(str(path)) as raw:
        v3=raw.postprocess(**{**kw,"highlight_mode":3})
    black=np.asarray(info["black_levels"][:3],np.float32)
    return dict(path=path,raw=mosaic,v0=v0,v3=v3,mat=matrix,black=float(black.min()),black_levels=black,
                wb=info["white_balance"],maximum=info["normalization_maximum"],thr=info["saturation_threshold"])


def prepare(names):
    CP, PM, E, _ = old_helpers()
    cache = OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for stem in names:
        marker = cache / f"{stem.replace(' ', '_')}.json"
        if (marker.is_file() and json.loads(marker.read_text()).get("schema_version") == 3
                and all((cache / f"{name}.npz").is_file() for name, *_ in CASES[stem])):
            continue
        t0 = time.perf_counter()
        d = load_native(stem)
        metadata = sensor_metadata(d["path"])
        oy, ox = metadata["top_margin"], metadata["left_margin"]
        pat = np.asarray(metadata["raw_pattern"],np.uint8)
        if d["v0"].shape[:2] != (metadata["height"],metadata["width"]):
            raise RuntimeError(f"Unexpected native output geometry for {stem}")
        raw = d["raw"].astype(np.int64)
        p = pat.shape[0]
        cfa = np.tile(pat.astype(np.uint8), ((raw.shape[0]+p-1)//p, (raw.shape[1]+p-1)//p))[:raw.shape[0], :raw.shape[1]]
        # Demosaicing changes the correlation of brightness, so validate the
        # proposed alignment against *measured CFA samples*, not an arbitrary
        # correlation threshold (the Room case is correct at correlation .974).
        h, w = d["v0"].shape[:2]
        yy, xx = np.mgrid[0:h:11, 0:w:11]
        colors = cfa[yy+oy, xx+ox]
        predicted = ((raw[yy+oy,xx+ox]-d["black_levels"][colors]) / d["maximum"]
                     * np.asarray(d["wb"][:3])[colors])
        measured = d["v0"][yy,xx,colors]
        usable = (predicted > .05) & (predicted < .8)
        sample_error = np.abs(predicted[usable]-measured[usable]) / predicted[usable]
        if usable.sum() < 100 or np.quantile(sample_error, .95) > .01:
            raise RuntimeError(f"CFA sample alignment failed for {stem}: offset {(oy,ox)}, "
                               f"p95 {np.quantile(sample_error,.95):.6g}, samples {usable.sum()}, "
                               f"black {d['black']}, maximum {d['maximum']}, wb {d['wb']}")
        clipped, _, peaks = PM.clip_map(raw, cfa, d["black"], metadata["white"])
        for name, y, x, hh, ww in CASES[stem]:
            hh, ww = min(hh, h-y), min(ww, w-x)
            if min(hh, ww) < 1:
                raise ValueError(f"Crop {name} outside {stem}")
            # Include a halo when counting CFA influence at the crop border.
            ys, xs = slice(oy+y-4, oy+y+hh+4), slice(ox+x-4, ox+x+ww+4)
            influence = R.cfa_influence(clipped[ys, xs], cfa[ys, xs])[4:-4, 4:-4]
            sl = np.s_[y:y+hh, x:x+ww]
            rs = np.s_[oy+y:oy+y+hh, ox+x:ox+x+ww]
            np.savez_compressed(cache / f"{name}.npz", rgb=d["v0"][sl], current=d["v3"][sl],
                                influence=influence, mosaic=raw[rs].astype(np.uint16), cfa=cfa[rs],
                                clipped=clipped[rs], wb=np.asarray(d["wb"][:3], np.float32),
                                matrix=d["mat"], black=d["black"], maximum=d["maximum"],
                                black_levels=d["black_levels"],
                                sensor_white=metadata["white"], source=stem, origin=np.array((y,x)),
                                alignment=np.array((oy,ox)))
            print(f"prepared {name}: {hh}x{ww}", flush=True)
        (cache / f"{stem.replace(' ', '_')}.json").write_text(json.dumps({
            "schema_version": 3, "sensor_metadata": metadata,
            "sample_error_p95": float(np.quantile(sample_error,.95)),
            "peaks": {str(k): [int(v) for v in vs] for k, vs in peaks.items()},
            "source": str(d["path"]), "wb": [float(v) for v in d["wb"]]}, indent=2))
        print(f"{stem}: {time.perf_counter()-t0:.1f}s", flush=True)


def camera_to_srgb(matrix):
    """Diagnostic transform with explicit source-white adaptation.

    Undo the decoder's ProPhoto XYZ basis, then Bradford-adapt its measured
    camera-neutral white to D65. This avoids the old per-ProPhoto-channel
    division and never clips a channel before the colour transform.
    It is a consistent comparison view, not a new production camera profile.
    """
    xyz_to_pp = np.array([[1.3459663, -.2556075, -.0511118],
                          [-.5445989, 1.5081673, .0205351], [0, 0, 1.2118128]])
    xyz_to_srgb = np.array([[3.2404542, -1.5371385, -.4985314],
                            [-.969266, 1.8760108, .041556], [.0556434, -.2040259, 1.0572252]])
    xyz = np.linalg.solve(xyz_to_pp, np.asarray(matrix)[:, :3])
    white = xyz @ np.ones(3)
    white /= white[1]
    bradford = np.array([[.8951, .2664, -.1614], [-.7502, 1.7135, .0367], [.0389, -.0685, 1.0296]])
    dst = np.array([.95047, 1., 1.08883])
    adapt = np.linalg.solve(bradford, np.diag((bradford @ dst) / (bradford @ white)) @ bradford)
    return (xyz_to_srgb @ adapt @ xyz).astype(np.float32)


def display_linear(rgb, transform, exposure):
    """Linear sRGB after the diagnostic display shoulder and gamut mapping."""
    lin = (rgb @ transform.T) * exposure
    lum = np.maximum(lin @ np.array([.2126, .7152, .0722], np.float32), 1e-8)
    delta = lin - lum[..., None]
    # Bring negative values into gamut along a constant-luminance line.
    minv = lin.min(-1)
    chroma_scale = np.minimum(1., lum / np.maximum(lum-minv, 1e-8))
    lin = lum[..., None] + delta * chroma_scale[..., None]
    # A shared display shoulder; never feed it back into reconstruction.
    lin /= 1.0 + lum[..., None]
    mx = lin.max(-1)
    # At the SDR limit preserve hue instead of independently truncating RGB.
    lum2 = lum / (1.0 + lum)
    scale = np.minimum(1., (1.-lum2) / np.maximum(mx-lum2, 1e-8))
    lin = lum2[..., None] + (lin-lum2[..., None]) * scale[..., None]
    return np.clip(lin, 0, 1)


def display(rgb, transform, exposure):
    """Common exposure, gamut compression and shoulder for every candidate."""
    lin = display_linear(rgb, transform, exposure)
    encoded = np.where(lin <= .0031308, 12.92*lin, 1.055 * lin ** (1/2.4) - .055)
    return np.round(encoded * 255).astype(np.uint8)


def contact_sheet(images, labels, transform, exposure, path):
    tiles = []
    for img, label in zip(images, labels):
        im = display(img, transform, exposure)
        h, w = im.shape[:2]
        im = cv2.resize(im, (600, round(h*600/w)), interpolation=cv2.INTER_AREA)
        header = np.full((36, im.shape[1], 3), 255, np.uint8)
        cv2.putText(header, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .62, (0,0,0), 1, cv2.LINE_AA)
        tiles.append(np.vstack((header, im)))
    sheet = np.hstack(tiles)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def logchroma(v):
    log = np.log(np.maximum(v, 1e-5))
    return log - log.mean(-1, keepdims=True)


def evaluate(names, synthetic, previews=True):
    rows = []
    CP, _, _, PC = old_helpers()
    for stem in names:
        for name, *_ in CASES[stem]:
            path = OUT / f"cache/{name}.npz"
            with np.load(path) as z:
                d = {k:z[k] for k in z.files}
            t0 = time.perf_counter()
            solver = {}
            cap = d["wb"]*(float(d["sensor_white"])-d["black_levels"])/d["maximum"]
            recovered = R.reconstruct(d["rgb"], d["influence"], ceiling=cap, diagnostics=solver)
            elapsed = time.perf_counter()-t0
            affected = d["influence"] > 0
            rows.append(dict(case=name, scene="real", method="joint", seconds=elapsed,
                             changed_unaffected=int(np.count_nonzero(recovered[~affected] != d["rgb"][~affected])),
                             lowered=int(np.count_nonzero(recovered < d["rgb"])), finite=bool(np.isfinite(recovered).all()),
                             solver=solver))
            matrix = camera_to_srgb(d["matrix"])
            exposure = .7 / max(float(np.percentile((d["rgb"] @ matrix.T)[...,1], 90)), 1e-6)
            for suffix, ev in (("", 1.), ("_m2", .25)):
                if previews:contact_sheet([d["rgb"], d["current"], recovered], ["No reconstruction", "Current native", "Joint reference"],
                              matrix, exposure*ev, OUT / f"{name}_real{suffix}.png")
            print(f"{name}: real {elapsed:.2f}s", flush=True)
            if not synthetic:
                continue
            # Test reconstruction on unclipped RAW values, using the same
            # demosaic for input and ground truth. Original clipping is excluded.
            bl=d["black_levels"][d["cfa"]]
            mosaic = (d["mosaic"].astype(np.float32)-bl)/(float(d["sensor_white"])-bl)
            valid = cv2.dilate(d["clipped"].astype(np.uint8), np.ones((13,13),np.uint8)) == 0
            scenarios = [("diffuse",2.,None), ("diffuse",4.,None),
                         ("specular",1.5,(1.,1.,1.)), ("lamp",1.5,(1.,.75,.45))]
            for scene, gain, light in scenarios:
                exposed = mosaic * gain
                spec = None
                if light is not None:
                    rng = np.random.default_rng(zlib.crc32(name.encode()))
                    yy,xx = np.indices(mosaic.shape,dtype=np.float32)
                    glow = np.zeros_like(mosaic)
                    for _ in range(24):
                        y,x = rng.uniform(0,mosaic.shape)
                        sigma = rng.uniform(8,30)
                        glow += rng.uniform(2,5)*np.exp(-((yy-y)**2+(xx-x)**2)/(2*sigma**2))
                    color = np.asarray(light,np.float32)
                    exposed += glow*(color/d["wb"])[d["cfa"]]
                    spec = CP.demosaic(glow*color[d["cfa"]],d["cfa"])
                clipped = exposed >= 1.
                truth = CP.demosaic(exposed * d["wb"][d["cfa"]], d["cfa"])
                inp = CP.demosaic(np.minimum(exposed, 1.) * d["wb"][d["cfa"]], d["cfa"])
                k = R.cfa_influence(clipped, d["cfa"])
                new = R.reconstruct(inp, k, ceiling=d["wb"])
                old, _ = PC.recover(inp, 1./max(float(inp.max()),1e-6), d["wb"], "postwb")
                nclip = (k >= .5).sum(-1)
                positive = truth.min(-1) > .002
                if spec is not None:
                    positive &= spec.sum(-1) >= .3*truth.sum(-1)
                for method, result in (("none", inp), ("old_python", old), ("joint", new)):
                    ce = np.linalg.norm(logchroma(result)-logchroma(truth),axis=-1)
                    le = np.log2(np.maximum(result.sum(-1),1e-6) / np.maximum(truth.sum(-1),1e-6))
                    for count in (1,2,3):
                        sel = valid & positive & (nclip == count)
                        if sel.sum() < 100:
                            continue
                        rows.append(dict(case=name, scene=scene, gain=gain, method=method, nclip=count,
                                         count=int(sel.sum()), chroma_med=float(np.median(ce[sel])),
                                         chroma_p90=float(np.percentile(ce[sel],90)), lum_med=float(np.median(le[sel]))))
                if previews:contact_sheet([truth, inp, old, new], ["Ground truth", "Clipped input", "Old Python reference", "Joint reference"],
                              matrix, exposure*.25, OUT / f"{name}_{scene}_g{gain:g}.png")
                print(f"{name}: {scene} gain={gain:g} complete",flush=True)
            (OUT / "metrics.json").write_text(json.dumps(rows, indent=2))
    (OUT / "metrics.json").write_text(json.dumps(rows, indent=2))


def export_review(destination):
    """Export a compact, reproducible review without rerunning RAW decodes."""
    destination = pathlib.Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    strips={"":[],"_m2":[]}
    for case,title,crop in (("flower_petals","Magenta flower",np.s_[400:1000,600:1200]),
                            ("sky","Sky gradient",np.s_[400:1000,1250:1850])):
        with np.load(OUT/f"cache/{case}.npz") as z:
            d={k:z[k] for k in z.files}
        cap=d["wb"]*(float(d["sensor_white"])-d["black_levels"])/d["maximum"]
        new=R.reconstruct(d["rgb"],d["influence"],ceiling=cap)
        transform=camera_to_srgb(d["matrix"])
        exposure=.7/max(float(np.percentile((d["rgb"]@transform.T)[...,1],90)),1e-6)
        for suffix,gain in (("",1.),("_m2",.25)):
            path=destination/f"{case}_detail{suffix}.png"
            contact_sheet([d["current"][crop],new[crop]],[f"{title}: current",f"{title}: new reference"],
                          transform,exposure*gain,path)
            strips[suffix].append(cv2.imread(str(path)))
    for suffix,images in strips.items():
        cv2.imwrite(str(destination/f"comparison{suffix}.png"),np.vstack(images))
    for name in ("flower_leaf_real.png","flower_petals_real.png","sky_real.png","room_real.png",
                 "magenta_real.png","fireworks_real.png","sky_metal_real.png","metrics.json","metal_sky_metrics.json"):
        source=OUT/name
        if source.is_file():shutil.copy2(source,destination/name)
    rows=json.loads((OUT/"metrics.json").read_text())
    key=lambda row:(row["case"],row["scene"],row.get("gain"),row.get("nclip"))
    old={key(row):row for row in rows if row["method"]=="old_python"}
    new={key(row):row for row in rows if row["method"]=="joint" and row["scene"]!="real"}
    old_mean=float(np.mean([old[k]["chroma_med"] for k in new]))
    new_mean=float(np.mean([new[k]["chroma_med"] for k in new]))
    wins=sum(row["chroma_med"]<old[k]["chroma_med"] for k,row in new.items())
    table=[]
    for scene,label in (("diffuse","物の色"),("specular","白い反射"),("lamp","暖色の光")):
        for n in (1,2,3):
            selected=[k for k in new if k[1]==scene and k[3]==n]
            a=np.mean([old[k]["chroma_med"] for k in selected]);b=np.mean([new[k]["chroma_med"] for k in selected])
            table.append(f"| {label} | {n} | {a:.4f} | {b:.4f} |")
    text=f"""# ハイライト復元 参照試作 v3 — 2026-11-10

新しい復元は試作です。ShadeWaveの通常の画像処理にはまだ組み込んでいません。
libraw_enhanced 0.14.2 に入れたのは、丸められたログを読まずに正確な係数を取得するメタデータだけです。

![現行と新試作の比較・2EV下げた診断表示](comparison_m2.png)

左が現行の復元、右が新試作。明部の色を確認するため両方を2EV下げ、露出・色変換・表示の肩を共通にしています。
これは診断用の表示で、アプリやLightroomのスクリーンショットではありません。
[通常の共通露出での比較](comparison.png)もあります。

## 測定結果

5枚6切り抜きのRAWから、正解が分かる人工飽和を作って比較しました。
{len(new)}条件中{wins}条件で色比誤差が減り、{len(new)-wins}条件で増えました。
条件ごとの色比誤差中央値を平均すると {old_mean:.4f} → {new_mean:.4f}、約{100*(1-new_mean/old_mean):.0f}%減です。
旧方式は既存のPython写しで比較しています。Lightroomとの優劣を測ったものではありません。

| 場面 | 飽和ch数 | 旧方式 | 新試作 |
|---|---:|---:|---:|
{chr(10).join(table)}

実写6切り抜きでは、マスク上の影響度0の成分の変更数0、暗くした成分0、非有限値0でした。
Metalでデモザイクした空の入力でも同じ保持条件を確認しました。
新方式の結果テスト13件、正確なメタデータと従来画像の一致テスト2件が成功しました。
既存のデコード設定テストは14件成功、重い実写3件は未実行です。

## 残る問題

- 青空に重ねた暖色光源の全3ch飽和では、周囲の青を持ち込んで旧方式より悪化しました。
- 全3chが消えた領域の本当の色と質感は保証できません。明るさも保守的で暗めになる場合があります。
- CFAの影響範囲は5x5の近似です。全デモザイク方式の境界は検証していません。
- CPU参照実装はこの実行で約3〜10秒/切り抜き。40MP全画面の性能は未評価です。
- 元からRAWで飽和していた領域は人工飽和テストの正解に含めていません。
- 本物の露出ブラケットや多くのカメラ、実写の肌での検証は今後の課題です。

## 全体比較

- [花びら](flower_petals_real.png)
- [葉の反射](flower_leaf_real.png)
- [空](sky_real.png)
- [室内](room_real.png)
- [別のマゼンタ](magenta_real.png)
- [花火](fireworks_real.png)
- [Metal入力の空](sky_metal_real.png)
- [数値データ](metrics.json)
"""
    (destination/"review.md").write_text(text)


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument('--output',type=pathlib.Path,default=ROOT/'tests/results/highlight_recovery_v4_eval')
    ap.add_argument('--no-preview',action='store_true')
    ap.add_argument("--export-review",type=pathlib.Path,help="Export the archived v3 review and close-up comparisons")
    ap.add_argument("--names", nargs="+", default=["_DSF4124", "IMGP1858", "X-T5 Room"])
    args = ap.parse_args()
    OUT=args.output
    OUT.mkdir(parents=True, exist_ok=True)
    if args.export_review is not None:
        OUT=ROOT/'tests/results/highlight_recovery_v3'
        export_review(args.export_review)
        return
    if args.prepare:
        prepare(args.names)
    evaluate(args.names, args.synthetic,previews=not args.no_preview)


if __name__ == "__main__":
    main()
