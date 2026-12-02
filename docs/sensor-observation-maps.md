# Pre-demosaic sensor observation maps (0.14.4)

`read_sensor_observation(path, region=(top, left, height, width))` unpacks a RAW and returns an owning 2D uint16 ROI, raw-origin coordinates, and an unpack-time metadata snapshot. It uses the metadata-only path and does not initialize an accelerator. Coordinates are raw, before orientation. Unsupported non-rectangular or non-uint16 CFA layouts, bad geometry and read errors raise exceptions; errors never return a fabricated zero image.

`build_sensor_maps(raw_dn, metadata, raw_origin, levels_domain_verified=False)` retains the native four-slot CFA, active and optically masked locations separately, reported black/white levels, and a reported saturation candidate. Black uses the unpack snapshot's base plus CFA-slot black plus the repeat tile indexed relative to the active origin. LibRaw's reported maximum is neither linear_max nor full-well.

Unless the caller independently verifies that the reported levels and RAW values share the same domain, saturation is unknown: `saturation_known` and `observation_valid` remain false, while `reported_saturation_candidate` is a separate, explicitly unverified diagnostic. With verified levels, saturation is evaluated only at finite active, non-optically-masked sites. Relative weights are unit proxies for eligible observations, not calibrated probabilities. `variance` is `None` and `noise_state` is `unknown`; this API does not claim a calibrated confidence map or recover missing signal.

```python
import libraw_enhanced as lre

roi = lre.read_sensor_observation("example.RAF", region=(100, 200, 128, 128))
maps = lre.build_sensor_maps(roi["raw_dn"], roi["metadata"], roi["raw_origin"])
assert maps["variance"] is None
assert not maps["saturation_known"].any()  # default: levels not independently verified
```

The same API can process a full rectangular Bayer/X-Trans uint16 sensor region, or non-overlapping RAW-coordinate tiles. Float, multichannel, and non-rectangular formats are explicitly unsupported. A caller may opt in to saturation classification only after independently verifying both that the unpacked RAW and reported black/white levels share a domain and that the reported white threshold applies to every CFA slot. `saturation_known` describes classification against that declared threshold and does not guarantee complete detection of physical saturation: channel plateaus can occur below the global maximum. For example, one X-T5 RAW contains 2,185 blue sites at DN 16,323 below the reported global maximum of 16,383, which an existing empirical clip mask excludes; the API never generates calibrated variance or a complete confidence estimate.

`combine_censor_candidates(candidates, shape)` combines explicitly attributed boolean candidate maps without changing sensor observations. Each source supplies a unique name, source, calibration state, a boolean `known` mask and either a boolean candidate mask or `None` when entirely unknown. `censor_known` means the candidate classification is determined: at least one known candidate is true, or all candidates are known. `disagreement` marks opposing known classifications; unknown is never treated as false. This union does not establish physical saturation or calibrate variance.
