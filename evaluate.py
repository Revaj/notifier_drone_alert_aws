"""Scores the experiment runs against HERIDAL's annotations.

  python evaluate.py --heridal ~/Downloads/heridal_keras_retinanet_voc exp-rek-t1 exp-rek-t3 exp-onnx-t1 exp-onnx-t3

Each mission (one folder under raw/ = one run) is read from DynamoDB. Every predicted box is
matched to the annotated people of the same photo: highest confidence first, each person at most
once, IoU >= 0.5 (Pascal VOC rule). Prints, per run, recall / precision / F1 at a few confidence
thresholds, AP50, latency p50 / p95, mean Lambda time and how long the whole burst took.
Writes results_iou50.csv (one row per run and threshold) and pr_<mission>_iou50.csv (precision-recall
curve); the suffix follows --iou, so a run with --iou 0.3 writes *_iou30.csv and keeps the others.
"""
import argparse
import csv
import math
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import boto3
from boto3.dynamodb.conditions import Key


def load_split(root, split):
    return (root / "ImageSets" / "Main" / f"{split}.txt").read_text().split()


def load_truth(root, ids):
    truth = {}
    for photo_id in ids:
        boxes = []
        for obj in ET.parse(root / "Annotations" / f"{photo_id}.xml").getroot().iter("object"):
            if obj.findtext("name", "").strip().lower() != "person":
                continue
            b = obj.find("bndbox")
            boxes.append([float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
        truth[photo_id] = boxes
    return truth


def fetch_items(table, mission):
    items, kwargs = [], {"KeyConditionExpression": Key("mission").eq(mission)}
    while True:
        page = table.query(**kwargs)
        items += page["Items"]
        if "LastEvaluatedKey" not in page:
            return items
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(predictions, people, threshold):
    """[(confidence, is_true_positive)] for one photo, greedy by confidence."""
    taken, scored = set(), []
    for box in sorted(predictions, key=lambda p: p[4], reverse=True):
        best, best_iou = None, threshold
        for i, person in enumerate(people):
            if i not in taken and (value := iou(box, person)) >= best_iou:
                best, best_iou = i, value
        if best is not None:
            taken.add(best)
        scored.append((box[4], best is not None))
    return scored


def average_precision(scored, n_people):
    """Pascal VOC all-point AP from (confidence, is_tp) over the whole run."""
    curve, tp, fp = [], 0, 0
    for _, hit in sorted(scored, key=lambda s: s[0], reverse=True):
        tp, fp = tp + hit, fp + (not hit)
        curve.append((tp / n_people, tp / (tp + fp)))
    ap, previous_recall = 0.0, 0.0
    for i, (recall, _) in enumerate(curve):
        best_precision = max(p for _, p in curve[i:])
        ap += (recall - previous_recall) * best_precision
        previous_recall = recall
    return ap, curve


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)] if ordered else float("nan")


def when(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("missions", nargs="+")
    parser.add_argument("--heridal", required=True, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--table", default="drone-detections")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--thresholds", default="25,50,70")
    parser.add_argument("--out", help="default: results_iou<NN>.csv")
    args = parser.parse_args()

    tag = f"iou{round(args.iou * 100)}"
    out = args.out or f"results_{tag}.csv"
    root = args.heridal.expanduser()
    ids = load_split(root, args.split)
    truth = load_truth(root, ids)
    n_people = sum(len(v) for v in truth.values())
    thresholds = [float(t) for t in args.thresholds.split(",")]
    table = boto3.resource("dynamodb").Table(args.table)
    print(f"{args.split}: {len(ids)} photos, {n_people} people; match = IoU >= {args.iou}\n")

    rows = []
    for mission in args.missions:
        items = fetch_items(table, mission)
        by_photo = {Path(item["sk"].split("#")[0]).stem: item for item in items}
        missing = [i for i in ids if i not in by_photo]
        scored = []
        for photo_id in ids:
            if photo_id in by_photo:
                predictions = [[float(v) for v in box] for box in by_photo[photo_id].get("boxes", [])]
                scored += match(predictions, truth[photo_id], args.iou)
        ap, curve = average_precision(scored, n_people)
        done = [by_photo[i] for i in ids if i in by_photo]
        latency = [float(item["latency_ms"]) / 1000 for item in done]
        lambda_s = [float(item["processing_ms"]) / 1000 for item in done]
        burst = (max(when(i["processed_at"]) for i in done) - min(when(i["uploaded_at"]) for i in done)).total_seconds() if done else float("nan")
        detector = done[0]["detector"] if done else "?"
        tiles = done[0]["tiles"] if done else "?"

        with open(f"pr_{mission}_{tag}.csv", "w", newline="") as f:
            csv.writer(f).writerows([("recall", "precision"), *curve])
        print(f"{mission}  ({detector}, tiles={tiles}): {len(done)}/{len(ids)} photos"
              + (f", MISSING {len(missing)}: {', '.join(missing[:5])}" if missing else ""))
        print(f"  AP@{args.iou:g} {ap:.3f} | latency p50 {percentile(latency, 50):.1f} s, p95 {percentile(latency, 95):.1f} s"
              f" | Lambda mean {sum(lambda_s) / max(len(lambda_s), 1):.2f} s | burst {burst:.0f} s")
        for t in thresholds:
            tp = sum(1 for c, hit in scored if c >= t and hit)
            fp = sum(1 for c, hit in scored if c >= t and not hit)
            recall = tp / n_people if n_people else 0.0
            precision = tp / (tp + fp) if tp + fp else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            print(f"  conf >= {t:>3.0f}%: recall {recall:.3f}  precision {precision:.3f}  F1 {f1:.3f}"
                  f"  (TP {tp}, FP {fp}, FN {n_people - tp})")
            rows.append({"mission": mission, "detector": detector, "tiles": tiles, "photos": len(done),
                         "threshold": t, "tp": tp, "fp": fp, "fn": n_people - tp,
                         "recall": round(recall, 4), "precision": round(precision, 4), "f1": round(f1, 4),
                         "iou": args.iou, "ap": round(ap, 4), "latency_p50_s": round(percentile(latency, 50), 2),
                         "latency_p95_s": round(percentile(latency, 95), 2),
                         "lambda_mean_s": round(sum(lambda_s) / max(len(lambda_s), 1), 3),
                         "burst_s": round(burst, 1)})
        print()

    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {out}, pr_<mission>_{tag}.csv")


if __name__ == "__main__":
    main()
