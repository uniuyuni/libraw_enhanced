# Fixed lower-bound variant

Actual artifact directory: /Users/uniuyuni/Prototype/highlight-council-nonlocal-20261117/highlight-council-nonlocal-20261117

Mean tile MAE constrained 0.155002, unconstrained 0.324164, clipped 0.224430, plane 0.381094. Worst tile MAE respectively 0.341263, 0.577472, 0.373630, 0.604497. Constrained wins 13/16, 12/16 and 16/16 against those comparators. Three predictions are strictly below 1 only by floating rounding; zero below 1−1e−12. This fixed, artificial-clipping pilot supports further investigation, not production adoption or a general success claim.

| ROI | y,x | constrained | unconstrained | clipped | plane |
|---|---|---:|---:|---:|---:|
| petals | [0, 48] | 0.093939 | 0.333369 | 0.093939 | 0.200884 |
| petals | [0, 60] | 0.153024 | 0.280385 | 0.213403 | 0.248611 |
| petals | [0, 72] | 0.341263 | 0.219842 | 0.275768 | 0.508850 |
| petals | [0, 96] | 0.190822 | 0.464140 | 0.296701 | 0.461117 |
| petals | [0, 108] | 0.045874 | 0.428088 | 0.079747 | 0.377714 |
| petals | [0, 120] | 0.101195 | 0.514183 | 0.237246 | 0.569973 |
| petals | [0, 144] | 0.163285 | 0.577472 | 0.371259 | 0.566853 |
| petals | [12, 36] | 0.268352 | 0.569053 | 0.188641 | 0.429328 |
| leaves | [0, 456] | 0.251401 | 0.450471 | 0.373630 | 0.597638 |
| leaves | [0, 528] | 0.195560 | 0.513227 | 0.297749 | 0.423371 |
| leaves | [12, 324] | 0.142666 | 0.189649 | 0.363517 | 0.233959 |
| leaves | [12, 540] | 0.039647 | 0.039647 | 0.045765 | 0.604497 |
| leaves | [24, 288] | 0.113121 | 0.191267 | 0.000456 | 0.137029 |
| leaves | [24, 300] | 0.145249 | 0.091988 | 0.203970 | 0.183381 |
| leaves | [24, 312] | 0.110370 | 0.179529 | 0.208476 | 0.351445 |
| leaves | [24, 324] | 0.124259 | 0.144320 | 0.340607 | 0.202850 |

Masked input values were changed to -10000 and all search outputs remained exactly equal for both searches on all 16 tiles. Original artifacts remain unchanged. constrained-spec.md was written before this variant ran; original spec.md was transcribed after the initial run from the parent’s prior fixed instructions, not a pre-run manifest. Per-candidate fit degradation for the retained top three is in constrained-ledger.json.
