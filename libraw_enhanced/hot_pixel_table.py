"""
Build per-camera-body tables of hot pixels ("always bright" positions) from RAW files.

The table is only a list of candidate positions: ``postprocess(hot_pixels=...)``
repairs a listed pixel only when it actually stands out in that photo.  Photos are
read only; nothing is written anywhere -- the functions return plain dicts that the
caller saves (and passes back to add more photos later).

Table layout (JSON serialisable)::

    {"version": 1, "model": str, "serial": str, "serial_source": str,
     "frame": {"raw_width", "raw_height", "pattern"},       # coordinate frame
     "rule": {...}, "frames_used": int, "built": "YYYY-MM-DD",
     "positions": [{"row", "col", "color", "frames", "days"}],  # full raw frame
     "photos": {"YYYY:MM:DD HH:MM:SS": [[row, col], ...]},  # candidates per photo
     "dark": [[row, col], ...]}                             # from dark frames

A photo is identified by its capture time (copies of one shot count once), so
adding the same photo again changes nothing.

Hot pixels get stronger with higher ISO, longer exposure and higher temperature.
A table from a single dark frame only lists the pixels visible at that frame's ISO
and exposure time; make it at settings at least as demanding as the photos.
"""

import datetime
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence

import numpy as np

RAW_SUFFIXES = {".raf", ".pef", ".dng", ".arw", ".nef", ".cr2", ".cr3", ".orf", ".rw2"}
# A position is listed when it shows up in at least this many photos from at least this many days.
MIN_FRAMES, MIN_DAYS = 5, 2
# Per photo: over RATIO x the brightest same-colour neighbour (+-2), by more than MIN_EXCESS
# of the black-to-white range, with the 8 adjacent pixels lifted by less than MAX_ADJACENT of that excess.
RATIO, MIN_EXCESS, MAX_ADJACENT = 2.0, 0.02, 0.2
MAX_POSITIONS = 200  # more than this is not a defect list
IDENTIFY_BATCH = 50  # files per `identify` call
# A dark frame (fractions of the black-to-white range, per colour).
DARK_MAX_MEDIAN, DARK_MAX_P99 = 0.005, 0.02


class Cancelled(Exception):
    """The ``cancel`` callable returned True; nothing was returned."""


class NotDarkFrame(ValueError):
    """The frame is too bright to be a lens-cap frame."""


class BuildResult(NamedTuple):
    tables: List[Dict[str, Any]]  # new and updated tables (existing ones that got no photo are not listed)
    skipped: List[tuple]  # (path or (model, serial), reason)


def find_raw_files(sources) -> List[Path]:
    """Files of a folder (recursive), or the given files; `sources` is a path or a list of paths."""
    if isinstance(sources, (str, Path)):
        sources = [sources]
    files = []
    for source in map(Path, sources):
        found = [source] if source.is_file() else sorted(source.rglob("*"))
        files.extend(f for f in found if f.suffix.lower() in RAW_SUFFIXES)
    return files


def frame_of(sensor_metadata) -> Dict[str, Any]:
    """What has to be equal for positions to mean the same pixels."""
    geometry = sensor_metadata["geometry"]
    return {
        "raw_width": int(geometry["raw_width"]),
        "raw_height": int(geometry["raw_height"]),
        "pattern": [[int(v) for v in row] for row in geometry["raw_origin_pattern"] or []],
    }


def identify_from_metadata(sensor_metadata) -> Dict[str, str]:
    """Model, body serial and capture time as LibRaw reads them."""
    capture = sensor_metadata["capture"]
    serial, source = "", "none"
    for key in ("body_serial", "internal_body_serial"):
        if capture[key].strip():
            serial, source = capture[key].strip(), key
            break
    time = capture["timestamp"]
    return {
        "model": sensor_metadata["geometry"]["camera_model"].strip(),
        "serial": serial,
        "serial_source": source,
        "time": datetime.datetime.fromtimestamp(time).strftime("%Y:%m:%d %H:%M:%S") if time else "",
    }


def _load_mosaic(raw, sensor_metadata):
    """Black-subtracted visible CFA, colour numbers (G2 is G), white - black, (top, left)."""
    g, sensor = sensor_metadata["geometry"], sensor_metadata["sensor"]
    if g["raw_origin_pattern"] is None:
        raise ValueError("not a plain Bayer / X-Trans mosaic")
    image = np.asarray(raw.raw_image).reshape(g["raw_height"], g["raw_width"])
    top, left, height, width = g["top_margin"], g["left_margin"], g["active_height"], g["active_width"]
    black = sensor["black_base"] + sensor["black_cblack_full"][6 if sensor["black_repeat_rows"] else 0]
    cfa = image[top:top + height, left:left + width].astype(np.float32) - np.float32(black)
    pattern = np.array(g["active_origin_pattern"], np.uint8)
    pattern[pattern == 3] = 1
    color = np.tile(pattern, (height // pattern.shape[0] + 1, width // pattern.shape[1] + 1))[:height, :width]
    return cfa, color, float(sensor["maximum"] - black), (top, left)


def _neighbor_max(cfa, color):
    """Brightest same-colour pixel within +-2 of each pixel."""
    result = np.full(cfa.shape, -np.inf, np.float32)
    h, w = cfa.shape
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy == 0 and dx == 0:
                continue
            a = (slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0)))
            b = (slice(max(-dy, 0), h + min(-dy, 0)), slice(max(-dx, 0), w + min(-dx, 0)))
            np.maximum(result[b], np.where(color[a] == color[b], cfa[a], -np.inf).astype(np.float32),
                       out=result[b])
    return result


def _adjacent_ratio(cfa, color, r, c, excess):
    """Largest lift of the 8 adjacent pixels (over their colour's surrounding median) / the excess."""
    r0, c0 = max(r - 6, 0), max(c - 6, 0)
    window, kind = cfa[r0:r + 7, c0:c + 7], color[r0:r + 7, c0:c + 7]
    ring = np.ones(window.shape, bool)
    ring[max(r - r0 - 2, 0):r - r0 + 3, max(c - c0 - 2, 0):c - c0 + 3] = False
    background = {i: float(np.median(window[ring & (kind == i)])) for i in (0, 1, 2) if (ring & (kind == i)).any()}
    lifted = [float(cfa[y, x]) - background.get(int(color[y, x]), 0.0)
              for y in range(max(r - 1, 0), min(r + 2, cfa.shape[0]))
              for x in range(max(c - 1, 0), min(c + 2, cfa.shape[1])) if (y, x) != (r, c)]
    return max(lifted) / excess


def _detect(cfa, color, value_range, origin):
    """Candidate positions of one photo, in the full raw frame."""
    top, left = origin
    nearby = _neighbor_max(cfa, color)
    rows, cols = np.nonzero((cfa > RATIO * np.maximum(nearby, 0)) & (cfa - nearby > MIN_EXCESS * value_range))
    return {(r + top, c + left) for r, c in zip(rows.tolist(), cols.tolist())
            if _adjacent_ratio(cfa, color, r, c, float(cfa[r, c] - nearby[r, c])) < MAX_ADJACENT}


def _read(path, check=None):
    """(sensor metadata, candidate positions) of one file."""
    from . import imread
    with imread(str(path)) as raw:
        metadata = raw.sensor_metadata
        mosaic = _load_mosaic(raw, metadata)
    if check:
        check(mosaic)
    return metadata, _detect(*mosaic)


def _make_table(model, serial, serial_source, frame, photos, dark):
    """A table from its observations; `positions` follows the rule."""
    seen: Dict[tuple, list] = {}
    for time, found in photos.items():
        for position in found:
            seen.setdefault(tuple(position), []).append(time)
    listed = {p: times for p, times in seen.items()
              if len(times) >= MIN_FRAMES and len({t[:10] for t in times}) >= MIN_DAYS}
    for position in map(tuple, dark):
        listed.setdefault(position, seen.get(position, []))
    pattern = frame["pattern"]
    positions = [
        {"row": r, "col": c, "color": "RGBG"[pattern[r % len(pattern)][c % len(pattern[0])]],
         "frames": len(times), "days": len({t[:10] for t in times})}
        for (r, c), times in sorted(listed.items())
    ]
    return {
        "version": 1, "model": model, "serial": serial, "serial_source": serial_source, "frame": frame,
        "rule": {"min_frames": MIN_FRAMES, "min_days": MIN_DAYS, "k": RATIO, "a": MIN_EXCESS, "t": MAX_ADJACENT},
        "frames_used": len(photos), "built": datetime.date.today().isoformat(), "positions": positions,
        "photos": {time: sorted(map(list, found)) for time, found in sorted(photos.items())},
        "dark": sorted(map(list, dark)),
    }


def _identified(files, identify, progress):
    """(path, identity) of each file; identified batch by batch so progress and cancel stay live."""
    for start in range(0, len(files), IDENTIFY_BATCH):
        batch = files[start:start + IDENTIFY_BATCH]
        if progress:
            progress(start, len(files), batch[0])
        yield from zip(batch, identify(batch) if identify else [None] * len(batch))


def build_tables(
    sources,
    *,
    existing: Iterable[Dict[str, Any]] = (),
    identify: Optional[Callable[[Sequence[Path]], Sequence[Optional[Dict[str, str]]]]] = None,
    progress: Optional[Callable[[int, int, Path], None]] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> BuildResult:
    """Build, or update `existing` tables with, the photos of `sources`.

    identify: optional `paths -> [{"model", "serial", "serial_source", "time"}]` replacing
    LibRaw's own reading, so the keys match the caller's metadata reader.
    progress(done, total, path) is called after each file, and before each batch is identified.
    cancel() is polled before each file.
    """
    files = find_raw_files(sources)
    old = {(t["model"], t["serial"]): t for t in existing}
    bodies: Dict[tuple, dict] = {}  # (model, serial) -> {"source", "photos": {(time, frame): (frame, set)}}
    skipped = []
    for done, (path, identity) in enumerate(_identified(files, identify, progress)):
        if cancel and cancel():
            raise Cancelled()
        try:
            metadata, found = _read(path)
            identity = identity or identify_from_metadata(metadata)
            if not identity["model"] or not identity["time"]:
                raise ValueError("no camera model or capture time")
        except (OSError, RuntimeError, ValueError) as error:
            skipped.append((path, str(error)))
        else:
            body = bodies.setdefault((identity["model"], identity["serial"]),
                                     {"source": identity["serial_source"], "photos": {}})
            frame = frame_of(metadata)
            # not by time alone: a converted copy (e.g. a DNG beside a RAF) has other coordinates
            shot = (identity["time"], json.dumps(frame))
            previous = body["photos"].get(shot)
            body["photos"][shot] = (frame, found | previous[1] if previous else found)
        if progress:
            progress(done + 1, len(files), path)

    tables = []
    for key, body in bodies.items():
        table = old.get(key, {})
        frames = [frame for frame, _ in body["photos"].values()]
        frame = table.get("frame") or max(frames, key=frames.count)
        photos = {time: set(map(tuple, found)) for time, found in table.get("photos", {}).items()}
        for (time, _), (photo_frame, found) in body["photos"].items():
            if photo_frame != frame:
                skipped.append((key, f"raw frame differs from the table: {time}"))
                continue
            photos[time] = photos.get(time, set()) | found
        built = _make_table(*key, body["source"], frame, photos, table.get("dark", []))
        if len(built["positions"]) > MAX_POSITIONS:
            skipped.append((key, f"{len(built['positions'])} positions (more than {MAX_POSITIONS})"))
            continue
        tables.append(built)
    return BuildResult(tables, skipped)


def _require_dark(mosaic):
    cfa, color, value_range, _ = mosaic
    for index, name in enumerate("RGB"):
        values = cfa[color == index]
        median, p99 = np.percentile(values, (50, 99)) / value_range
        if median > DARK_MAX_MEDIAN or p99 > DARK_MAX_P99:
            raise NotDarkFrame(
                f"not a dark frame: {name} median {median:.2%} (limit {DARK_MAX_MEDIAN:.1%}), "
                f"99th percentile {p99:.2%} (limit {DARK_MAX_P99:.0%}) of the white level. "
                "Shoot with the lens cap on and the viewfinder covered.")


def build_table_from_dark_frame(
    path,
    *,
    existing: Iterable[Dict[str, Any]] = (),
    identify: Optional[Callable[[Sequence[Path]], Sequence[Optional[Dict[str, str]]]]] = None,
) -> Dict[str, Any]:
    """Add the bright pixels of one lens-cap frame to the body's table (see the module note on ISO / exposure).

    Raises NotDarkFrame if the frame is not dark, ValueError if it cannot be used.
    """
    path = Path(path)
    identity = identify([path])[0] if identify else None
    metadata, found = _read(path, check=_require_dark)
    identity = identity or identify_from_metadata(metadata)
    if not identity["model"]:
        raise ValueError("no camera model")
    key = (identity["model"], identity["serial"])
    table = {(t["model"], t["serial"]): t for t in existing}.get(key, {})
    frame = frame_of(metadata)
    if table.get("frame", frame) != frame:
        raise ValueError("raw frame differs from the existing table")
    dark = found | set(map(tuple, table.get("dark", [])))
    built = _make_table(*key, identity["serial_source"], frame, table.get("photos", {}), dark)
    if len(built["positions"]) > MAX_POSITIONS:
        raise ValueError(f"{len(built['positions'])} positions (more than {MAX_POSITIONS})")
    return built
