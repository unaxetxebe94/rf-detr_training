"""Inference on overlapping windows of the original preprocessed ROI."""

from collections import defaultdict
from itertools import pairwise, product
from math import floor, isclose

from PIL import Image

from .iou import compute_iou
from .predictions import RAW_THRESHOLD, predict_image

TILE_OVERLAP = 0.20


def _starts(length, window):
    last = length - window
    stride = max(1, floor(window * (1 - TILE_OVERLAP)))
    return [*range(0, last, stride), last]


def _layout(tiles):
    """Recover the saved pixel grid; reject incompatible coordinate systems."""
    origin_x = min(tile["tile_origin"][0] for tile in tiles)
    origin_y = min(tile["tile_origin"][1] for tile in tiles)
    scale = tiles[0].get("tile_to_source_scale", 1.0)
    regions = {}
    for tile in tiles:
        x, y = tile["tile_origin"]
        x, y = x - origin_x, y - origin_y
        if (
            tile.get("tile_to_source_scale", 1.0) != scale
            or not isclose(x, round(x), abs_tol=1e-6)
            or not isclose(y, round(y), abs_tol=1e-6)
        ):
            return None
        region = round(x), round(y), tile["width"], tile["height"]
        regions.setdefault(region, tile)
    return origin_x, origin_y, scale, regions


def _windows(regions):
    sizes = {(w, h) for _, _, w, h in regions}
    if len(sizes) != 1:
        return regions
    w, h = sizes.pop()
    xs = sorted({x for x, _, _, _ in regions})
    ys = sorted({y for _, y, _, _ in regions})
    if (
        len(regions) != len(xs) * len(ys)
        or any(b - a > w for a, b in pairwise(xs))
        or any(b - a > h for a, b in pairwise(ys))
    ):
        return regions
    return [(x, y, w, h) for y, x in product(_starts(ys[-1] + h, h), _starts(xs[-1] + w, w))]


def _intersection(box, region):
    x, y, w, h = box
    u, v, rw, rh = region
    left, top = max(x, u), max(y, v)
    right, bottom = min(x + w, u + rw), min(y + h, v + rh)
    if right > left and bottom > top:
        return [left, top, right - left, bottom - top]
    return None


def _touches_edge(box, window):
    x, y, w, h = box
    u, v, rw, rh = window
    return min(x - u, y - v, u + rw - x - w, v + rh - y - h) <= 1


def _same_defect(box, window, other, other_window):
    if window == other_window or _intersection(window, other_window) is None:
        return False
    if compute_iou(box, other) >= 0.5:
        return True
    overlap = _intersection(box, other)
    return (
        overlap is not None
        and (_touches_edge(box, window) or _touches_edge(other, other_window))
        and overlap[2] * overlap[3] >= 0.5 * min(box[2] * box[3], other[2] * other[3])
    )


def _fuse(detections):
    """Fuse cross-window duplicates into an enclosing box with the best score."""
    clusters = defaultdict(list)
    fused = []
    for box, label, score, window in sorted(detections, key=lambda detection: -detection[2]):
        for members in clusters[label]:
            if (
                all(window != other_window for _, _, other_window in members)
                and any(_same_defect(box, window, other, other_window) for other, _, other_window in members)
            ):
                members.append((box, score, window))
                break
        else:
            members = [(box, score, window)]
            clusters[label].append(members)
            fused.append((label, members))
    result = []
    for label, members in fused:
        left = min(box[0] for box, _, _ in members)
        top = min(box[1] for box, _, _ in members)
        right = max(box[0] + box[2] for box, _, _ in members)
        bottom = max(box[1] + box[3] for box, _, _ in members)
        result.append(([left, top, right - left, bottom - top], label, members[0][1]))
    return result


def _predict_regions(model, directory, regions, labels, threshold):
    windows = _windows(regions)
    if windows is regions:
        print("AVISO: rejilla de tiles incompleta; se usan las ventanas guardadas.")
    detections = []
    for window in windows:
        x, y, w, h = window
        if window in regions:
            image = str(directory / regions[window]["file_name"])
            predictions = predict_image(model, image, labels, threshold)
        else:
            with Image.new("RGB", (w, h)) as crop:
                for region, tile in regions.items():
                    shared = _intersection(region, window)
                    if shared is None:
                        continue
                    u, v, _, _ = region
                    a, b, cw, ch = shared
                    with Image.open(directory / tile["file_name"]) as saved:
                        crop.paste(saved.crop((a - u, b - v, a - u + cw, b - v + ch)), (a - x, b - y))
                predictions = predict_image(model, crop, labels, threshold)
        for box, label, score in predictions:
            clipped = _intersection(box, (0, 0, w, h))
            if clipped is not None:
                a, b, bw, bh = clipped
                detections.append(([a + x, b + y, bw, bh], label, score, window))
    return _fuse(detections), len(windows)


def predict_overlapping_dataset(model, directory, coco, raw_threshold=RAW_THRESHOLD):
    """Return fused predictions in both saved-tile and door coordinates."""
    labels = {cat["id"] for cat in coco["categories"]}
    sources = defaultdict(list)
    tile_predictions = {}
    door_predictions = {source["id"]: [] for source in coco.get("source_images", [])}
    fallback = []
    for tile in coco["images"]:
        path = directory / tile["file_name"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if tile.get("source_image_id") is not None and tile.get("tile_origin") is not None:
            if not tile.get("width") or not tile.get("height"):
                with Image.open(path) as saved:
                    tile = {**tile, "width": saved.width, "height": saved.height}
            sources[tile["source_image_id"]].append(tile)
        else:
            fallback.append(tile)

    for source_id, tiles in sources.items():
        layout = _layout(tiles)
        if layout is None:
            fallback.extend(tiles)
            continue
        origin_x, origin_y, scale, regions = layout
        fused, count = _predict_regions(model, directory, regions, labels, raw_threshold)
        if source_id in door_predictions:
            door_predictions[source_id] = [
                ([(x + origin_x) * scale, (y + origin_y) * scale, w * scale, h * scale], label, score)
                for (x, y, w, h), label, score in fused
            ]
        for tile in tiles:
            x, y = tile["tile_origin"]
            x, y = round(x - origin_x), round(y - origin_y)
            preds = []
            for box, label, score in fused:
                clipped = _intersection(box, (x, y, tile["width"], tile["height"]))
                if clipped is not None:
                    u, v, w, h = clipped
                    preds.append(([u - x, v - y, w, h], label, score))
            tile_predictions[tile["id"]] = preds
        print(f"{tiles[0]['file_name']}: {count} ventanas, {len(fused)} detecciones fusionadas.")

    fallback_doors = defaultdict(list)
    for tile in fallback:
        predictions = predict_image(model, str(directory / tile["file_name"]), labels, raw_threshold)
        tile_predictions[tile["id"]] = predictions
        source_id = tile.get("source_image_id")
        if source_id in door_predictions and tile.get("tile_origin") is not None:
            x, y = tile["tile_origin"]
            scale = tile.get("tile_to_source_scale", 1.0)
            window = (x * scale, y * scale, tile["width"] * scale, tile["height"] * scale)
            fallback_doors[source_id].extend(
                ([(u + x) * scale, (v + y) * scale, w * scale, h * scale], label, score, window)
                for (u, v, w, h), label, score in predictions
            )
    for source_id, detections in fallback_doors.items():
        door_predictions[source_id] = _fuse(detections)
    if fallback:
        print(f"AVISO: {len(fallback)} tiles sin geometria compatible se evaluaron sin nuevo solapamiento.")
    return tile_predictions, door_predictions
