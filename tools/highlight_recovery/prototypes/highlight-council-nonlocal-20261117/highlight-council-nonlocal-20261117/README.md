# Nonlocal donor pilot

16 tiles (8 per ROI); donor produced predictions at all 348 missing CFA sites. Mean of tile MAEs: donor 0.324164, clipped 0.224430, plane 0.381094. Donor wins on 6/16 tiles versus clipped and 8/16 versus plane. Worst donor tile is petals [0,144], MAE 0.577472. Donor predicts below the known saturation bound at 157/348 sites. The first result does not justify production use. This constrained pilot does not establish that all nonlocal approaches are unpromising. No demosaiced or real-image quality assessment was made.

Per-tile MAE (positive delta means donor worsens relative to comparator):

| ROI | tile y,x | donor | clipped | plane | donor−clipped | donor−plane |
|---|---|---:|---:|---:|---:|---:|
| petals | [0, 48] | 0.333369 | 0.093939 | 0.200884 | +0.239430 | +0.132485 |
| petals | [0, 60] | 0.280385 | 0.213403 | 0.248611 | +0.066983 | +0.031774 |
| petals | [0, 72] | 0.219842 | 0.275768 | 0.508850 | -0.055926 | -0.289007 |
| petals | [0, 96] | 0.464140 | 0.296701 | 0.461117 | +0.167439 | +0.003023 |
| petals | [0, 108] | 0.428088 | 0.079747 | 0.377714 | +0.348340 | +0.050373 |
| petals | [0, 120] | 0.514183 | 0.237246 | 0.569973 | +0.276937 | -0.055790 |
| petals | [0, 144] | 0.577472 | 0.371259 | 0.566853 | +0.206213 | +0.010619 |
| petals | [12, 36] | 0.569053 | 0.188641 | 0.429328 | +0.380412 | +0.139725 |
| leaves | [0, 456] | 0.450471 | 0.373630 | 0.597638 | +0.076841 | -0.147167 |
| leaves | [0, 528] | 0.513227 | 0.297749 | 0.423371 | +0.215478 | +0.089856 |
| leaves | [12, 324] | 0.189649 | 0.363517 | 0.233959 | -0.173868 | -0.044311 |
| leaves | [12, 540] | 0.039647 | 0.045765 | 0.604497 | -0.006118 | -0.564850 |
| leaves | [24, 288] | 0.191267 | 0.000456 | 0.137029 | +0.190811 | +0.054238 |
| leaves | [24, 300] | 0.091988 | 0.203970 | 0.183381 | -0.111982 | -0.091393 |
| leaves | [24, 312] | 0.179529 | 0.208476 | 0.351445 | -0.028947 | -0.171916 |
| leaves | [24, 324] | 0.144320 | 0.340607 | 0.202850 | -0.196288 | -0.058530 |

ledger.json holds tile metrics, top-three coordinates, scale and fit scores, width and input hashes; results.npz holds observations, masks, scoring truth, all three predictions, width and plane predictions. The width is not calibrated confidence. Fixtures are run at the start of run.py. Specification was transcribed to spec.md after initial run; see it for exact inclusion and separation rules.
