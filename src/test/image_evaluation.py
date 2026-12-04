from collections import defaultdict
from pathlib import Path

import cv2

from .drawing import render_image
from .iou import compute_iou
from .matching import match_predictions
from .metrics import binary_metrics, detection_metrics


def door_evaluation_unavailable(coco, test_dir, require_image_files=True):
    sources = coco.get("source_images", [])
    if not sources:
        return "The dataset has no original-image metadata (source_images)."
    required = ("id", "file_name", "original_file_name", "annotations", "has_defects", "width", "height")
    for source in sources:
        if any(key not in source for key in required):
            return f"Original-image metadata is incomplete for {source.get('id', 'unknown ID')}."
        if require_image_files and not (test_dir / source["file_name"]).is_file():
            return f"Original-image file not found: {source['file_name']}."
    source_ids = {source["id"] for source in sources}
    for tile in coco["images"]:
        if tile.get("source_image_id") not in source_ids or tile.get("tile_origin") is None:
            return f"Missing source image or tile origin for {tile['file_name']}."
    return None


def door_bucket(has_defects: bool, has_predictions: bool) -> str:
    if has_defects:
        return "TP" if has_predictions else "FN"
    return "FP" if has_predictions else "TN"


def suppress_overlapping_predictions(predictions, iou_threshold=0.5):
    kept = []
    for prediction in sorted(predictions, key=lambda pred: -pred[2]):
        box, label, _ = prediction
        if not any(
            label == other_label and compute_iou(box, other_box) > iou_threshold
            for other_box, other_label, _ in kept
        ):
            kept.append(prediction)
    return kept


def reconstruct_predictions(coco, predictions_by_tile):
    sources = {source["id"]: source for source in coco.get("source_images", [])}
    if not sources:
        raise ValueError(
            "The dataset has no original-image metadata. Run preprocessing again."
        )
    grouped = defaultdict(list)
    for tile in coco["images"]:
        source_id = tile.get("source_image_id")
        if source_id not in sources or "tile_origin" not in tile:
            raise ValueError(f"Missing source image or tile origin for {tile['file_name']}.")
        offset_x, offset_y = tile["tile_origin"]
        scale = tile.get("tile_to_source_scale", 1.0)
        for box, label, score in predictions_by_tile.get(tile["id"], []):
            x, y, width, height = box
            grouped[source_id].append((
                [(x + offset_x) * scale, (y + offset_y) * scale, width * scale, height * scale],
                label, score,
            ))
    return {
        source_id: suppress_overlapping_predictions(grouped[source_id])
        for source_id in sources
    }


def source_ground_truth(coco):
    """Original image id -> [(bbox, category_id)] in original-image coordinates."""
    return {
        source["id"]: [(ann["bbox"], ann["category_id"]) for ann in source["annotations"]]
        for source in coco["source_images"]
    }


def predictions_by_source(coco, predictions_by_tile):
    """Tile predictions grouped per original image, without moving the boxes (for door-level scores)."""
    grouped = {source["id"]: [] for source in coco["source_images"]}
    for tile in coco["images"]:
        if tile.get("source_image_id") in grouped:
            grouped[tile["source_image_id"]].extend(predictions_by_tile.get(tile["id"], []))
    return grouped


def evaluate_images(coco, predictions_by_tile, test_dir, output_dir, iou_threshold=0.3,
                    *, predictions_by_door=None):
    predictions = (
        reconstruct_predictions(coco, predictions_by_tile)
        if predictions_by_door is None else predictions_by_door
    )
    counts = dict.fromkeys(("TP", "FP", "FN", "TN"), 0)
    labels = {cat["id"]: cat["name"] for cat in coco["categories"]}
    all_predictions, ground_truth = [], {}
    output_dir = Path(output_dir)
    for bucket in counts:
        (output_dir / bucket).mkdir(parents=True, exist_ok=True)

    for source in coco["source_images"]:
        source_id = source["id"]
        preds = predictions[source_id]
        gts = [(ann["bbox"], ann["category_id"]) for ann in source["annotations"]]
        ground_truth[source_id] = gts
        all_predictions.extend((source_id, *pred) for pred in preds)
        bucket = door_bucket(source["has_defects"], bool(preds))
        counts[bucket] += 1
        image_path = Path(test_dir) / source["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Imagen completa no encontrada: {image_path}")
        pred_boxes, pred_labels, pred_scores = (
            [pred[idx] for pred in preds] for idx in range(3)
        )
        gt_boxes, gt_labels = [gt[0] for gt in gts], [gt[1] for gt in gts]
        tp, fp, fn, mis = match_predictions(
            pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels, iou_threshold,
        )
        rendered = render_image(
            image_path, gt_boxes, gt_labels, labels,
            pred_boxes, pred_labels, pred_scores, labels, tp, fp, fn, mis,
        )
        destination = output_dir / bucket / Path(source["original_file_name"]).name
        if not cv2.imwrite(str(destination), rendered):
            raise OSError(f"No se pudo guardar la imagen: {destination}")
        print(f"Puerta {source['original_file_name']}: {bucket}")
    return (
        binary_metrics(counts),
        detection_metrics(all_predictions, ground_truth, iou_threshold),
    )
