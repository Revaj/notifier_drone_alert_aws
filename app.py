"""Drone search-and-rescue photo processor (AWS Lambda, container image).

Flow: S3 (raw/) -> SQS -> this function -> Rekognition or ONNX (YOLO) ->
      DynamoDB (detections) + S3 (annotated/) + SNS (email alert).

Environment variables (set by the CloudFormation stack):
  TABLE           DynamoDB table for the detections
  TOPIC_ARN       SNS topic for the alerts
  DETECTOR        'rekognition' or 'onnx'
  TILES           1, 2 or 3: split each photo into an N x N grid of overlapping tiles
  MIN_CONF        minimum confidence, 0-100
  ALERTS          'on' or 'off' (turn alerts off for batch experiments)
  MODEL_PATH      ONNX model inside the image (default: model/person.onnx)
  PERSON_CLASSES  model class ids that mean "person" (COCO: 0; VisDrone: 0,1)
"""
import io
import json
import os
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal

import boto3
from botocore.config import Config
from PIL import Image, ImageDraw, ImageOps

DETECTOR = os.environ.get("DETECTOR", "rekognition")
TILES = int(os.environ.get("TILES", "1"))
MIN_CONF = float(os.environ.get("MIN_CONF", "50"))
ALERTS = os.environ.get("ALERTS", "on") == "on"
TOPIC_ARN = os.environ.get("TOPIC_ARN", "")
MODEL_PATH = os.environ.get(
    "MODEL_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "person.onnx"))
PERSON_CLASSES = sorted(int(c) for c in os.environ.get("PERSON_CLASSES", "0").split(","))

TILE_OVERLAP = 0.15             # fraction of a tile shared with its neighbour
TILE_MERGE = 0.5                # merge boxes from different tiles above this intersection / smaller area (SAHI default)
YOLO_NMS_IOU = 0.45
REKOGNITION_THREADS = 4         # parallel Rekognition calls per photo when tiling
REKOGNITION_MAX_BYTES = 5 * 1024 * 1024 - 1024   # limit for Image.Bytes
S3OBJECT_MAX_BYTES = 15 * 1024 * 1024            # limit for Image.S3Object
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

s3 = boto3.client("s3", config=Config(signature_version="s3v4"))   # boto3 would sign links with legacy SigV2
rekognition = boto3.client("rekognition", config=Config(retries={"max_attempts": 8, "mode": "adaptive"}))
sns = boto3.client("sns")
table = boto3.resource("dynamodb").Table(os.environ["TABLE"]) if os.environ.get("TABLE") else None

_onnx_session = None


# ---------------------------------------------------------------- entry point

def handler(event, context):
    """SQS batch -> one S3 event per message. Failed messages are retried and end in the DLQ."""
    failures = []
    for record in event.get("Records", []):
        try:
            body = json.loads(record["body"])
            if body.get("Event") == "s3:TestEvent":      # sent by S3 when the notification is configured
                continue
            for s3_record in body.get("Records", []):
                bucket = s3_record["s3"]["bucket"]["name"]
                key = urllib.parse.unquote_plus(s3_record["s3"]["object"]["key"])
                if key.endswith("/") or not key.lower().endswith(IMAGE_EXTENSIONS):
                    continue                              # folder markers or non-image files
                process_photo(bucket, key, s3_record["eventTime"])
        except Exception as exc:                          # report only this message as failed
            print(json.dumps({"level": "ERROR", "messageId": record.get("messageId"), "error": repr(exc)}))
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}


def process_photo(bucket, key, uploaded_at):
    t_start = time.time()
    data = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    original = Image.open(io.BytesIO(data))
    gps = read_gps(original)
    image = ImageOps.exif_transpose(original).convert("RGB")
    width, height = image.size

    boxes = detect(image, bucket, key, len(data))
    t_detected = time.time()

    mission, photo = split_key(key)
    stem = os.path.splitext(photo)[0]
    annotated_key = f"annotated/{mission}/{stem}_{DETECTOR}_t{TILES}.jpg" if boxes else None
    if boxes:
        s3.put_object(Bucket=bucket, Key=annotated_key, Body=annotate(image, boxes), ContentType="image/jpeg")

    max_conf = max((b[4] for b in boxes), default=0.0)
    if boxes and ALERTS and TOPIC_ARN:
        send_alert(bucket, key, mission, annotated_key, len(boxes), max_conf, gps)

    t_done = time.time()
    uploaded = datetime.fromisoformat(uploaded_at.replace("Z", "+00:00"))
    latency_ms = int((t_done - uploaded.timestamp()) * 1000)     # upload -> alert sent / record ready
    processing_ms = int((t_done - t_start) * 1000)
    detection_ms = int((t_detected - t_start) * 1000)

    item = {
        "mission": mission,
        "sk": f"{photo}#{DETECTOR}#t{TILES}",
        "photo_key": key,
        "detector": DETECTOR,
        "model": os.path.basename(MODEL_PATH) if DETECTOR == "onnx" else "rekognition-detectlabels",
        "tiles": TILES,
        "min_conf": MIN_CONF,
        "persons": len(boxes),
        "max_conf": round(max_conf, 2),
        "boxes": [[int(b[0]), int(b[1]), int(b[2]), int(b[3]), round(b[4], 1)] for b in boxes],
        "gps": gps,
        "width": width,
        "height": height,
        "uploaded_at": uploaded_at,
        "processed_at": datetime.fromtimestamp(t_done, timezone.utc).isoformat(),
        "latency_ms": latency_ms,
        "processing_ms": processing_ms,
        "detection_ms": detection_ms,
        "annotated_key": annotated_key,
    }
    if table is not None:
        table.put_item(Item=json.loads(json.dumps(item), parse_float=Decimal))

    # CloudWatch Embedded Metric Format: this log line becomes metrics with p50/p95 per detector and tiles.
    print(json.dumps({
        "_aws": {"Timestamp": int(t_done * 1000), "CloudWatchMetrics": [{
            "Namespace": "DroneSAR",
            "Dimensions": [["Detector", "Tiles"]],
            "Metrics": [{"Name": "LatencyMs", "Unit": "Milliseconds"},
                        {"Name": "DetectionMs", "Unit": "Milliseconds"},
                        {"Name": "Persons", "Unit": "Count"}]}]},
        "Detector": DETECTOR, "Tiles": str(TILES),
        "LatencyMs": latency_ms, "DetectionMs": detection_ms, "Persons": len(boxes),
        "photo": key,
    }))
    return item


# ---------------------------------------------------------------- detection

def detect(image, bucket, key, size_bytes):
    """Returns [x0, y0, x1, y1, confidence 0-100] boxes in full-image pixels."""
    width, height = image.size
    tiles = tile_grid(width, height, TILES)

    if DETECTOR == "onnx":
        jobs = [lambda t=t: detect_onnx(image.crop(t) if TILES > 1 else image) for t in tiles]
        results = [job() for job in jobs]        # onnxruntime already uses every vCPU
    elif TILES == 1 and size_bytes <= S3OBJECT_MAX_BYTES:
        results = [detect_rekognition_s3(bucket, key, width, height)]
    else:
        with ThreadPoolExecutor(max_workers=REKOGNITION_THREADS) as pool:
            results = list(pool.map(lambda t: detect_rekognition_bytes(image.crop(t) if TILES > 1 else image), tiles))

    boxes = []
    for (x0, y0, _, _), found in zip(tiles, results):
        boxes.extend([bx0 + x0, by0 + y0, bx1 + x0, by1 + y0, conf] for bx0, by0, bx1, by1, conf in found)
    if TILES > 1:
        boxes = merge_boxes(boxes, TILE_MERGE, metric="ios")
    return boxes


def tile_grid(width, height, n):
    """N x N tiles that overlap by TILE_OVERLAP and cover the whole image."""
    if n <= 1:
        return [(0, 0, width, height)]
    tile_w = int(width / (n - (n - 1) * TILE_OVERLAP))
    tile_h = int(height / (n - (n - 1) * TILE_OVERLAP))
    xs = [round(i * (width - tile_w) / (n - 1)) for i in range(n)]
    ys = [round(j * (height - tile_h) / (n - 1)) for j in range(n)]
    return [(x, y, min(x + tile_w, width), min(y + tile_h, height)) for y in ys for x in xs]


def detect_rekognition_s3(bucket, key, width, height):
    response = rekognition.detect_labels(
        Image={"S3Object": {"Bucket": bucket, "Name": key}}, **rekognition_options())
    return rekognition_people(response, width, height)


def detect_rekognition_bytes(tile):
    response = rekognition.detect_labels(Image={"Bytes": jpeg_under_limit(tile)}, **rekognition_options())
    return rekognition_people(response, *tile.size)   # boxes are ratios, so resizing for upload is harmless


def rekognition_options():
    return {"MinConfidence": MIN_CONF, "Features": ["GENERAL_LABELS"],
            "Settings": {"GeneralLabels": {"LabelInclusionFilters": ["Person"]}}}


def rekognition_people(response, width, height):
    people = []
    for label in response.get("Labels", []):
        if label.get("Name") != "Person":
            continue
        for instance in label.get("Instances", []):
            if float(instance["Confidence"]) < MIN_CONF:  # same rule as the ONNX path
                continue
            bb = instance["BoundingBox"]
            x0, y0 = bb["Left"] * width, bb["Top"] * height
            people.append([x0, y0, x0 + bb["Width"] * width, y0 + bb["Height"] * height,
                           float(instance["Confidence"])])
    return people


def jpeg_under_limit(image, limit=REKOGNITION_MAX_BYTES):
    quality, current = 90, image
    while True:
        buf = io.BytesIO()
        current.save(buf, format="JPEG", quality=quality)
        if buf.tell() <= limit:
            return buf.getvalue()
        if quality > 70:
            quality -= 10
        else:
            current = current.resize((int(current.width * 0.8), int(current.height * 0.8)),
                                     Image.Resampling.BILINEAR)


def onnx_session():
    global _onnx_session
    if _onnx_session is None:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("ORT_THREADS", os.cpu_count() or 2))
        options.inter_op_num_threads = 1
        _onnx_session = ort.InferenceSession(MODEL_PATH, sess_options=options,
                                             providers=["CPUExecutionProvider"])
    return _onnx_session


def detect_onnx(tile):
    """YOLO (Ultralytics export) on one tile, letterboxed to the model input size."""
    import numpy as np
    session = onnx_session()
    model_input = session.get_inputs()[0]
    in_h, in_w = model_input.shape[2], model_input.shape[3]
    if not isinstance(in_h, int) or not isinstance(in_w, int):    # dynamic export
        in_h = in_w = 640

    w, h = tile.size
    scale = min(in_w / w, in_h / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    pad_x, pad_y = (in_w - new_w) // 2, (in_h - new_h) // 2
    canvas = Image.new("RGB", (in_w, in_h), (114, 114, 114))
    canvas.paste(tile.resize((new_w, new_h), Image.Resampling.BILINEAR), (pad_x, pad_y))
    tensor = np.ascontiguousarray(
        (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None], dtype=np.float32)

    output = session.run(None, {model_input.name: tensor})[0]
    people = []
    for x0, y0, x1, y1, score in decode_yolo(output):
        people.append([(x0 - pad_x) / scale, (y0 - pad_y) / scale,
                       (x1 - pad_x) / scale, (y1 - pad_y) / scale, score * 100.0])
    return people


def decode_yolo(output):
    """Person boxes [x0, y0, x1, y1, score 0-1] in model-input pixels.

    Supports the two Ultralytics ONNX layouts:
      (1, 4 + classes, anchors)  raw head (YOLOv8 / YOLO11), needs NMS
      (1, detections, 6)         end-to-end models with NMS inside: x0, y0, x1, y1, score, class
    """
    import numpy as np
    out = np.asarray(output)
    threshold = MIN_CONF / 100.0
    if out.ndim == 3 and out.shape[2] == 6:
        rows = out[0]
        keep = (rows[:, 4] >= threshold) & np.isin(rows[:, 5].astype(int), PERSON_CLASSES)
        return rows[keep, :5].tolist()

    pred = out[0]
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T                                   # -> (anchors, 4 + classes)
    scores = pred[:, 4:][:, PERSON_CLASSES].max(axis=1)
    keep = scores >= threshold
    if not keep.any():
        return []
    cx, cy, bw, bh = pred[keep, :4].T
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    scores = scores[keep]
    order = nms(xyxy, scores, YOLO_NMS_IOU)
    return np.column_stack([xyxy[order], scores[order]]).tolist()


def nms(xyxy, scores, iou_threshold):
    import numpy as np
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        ix = np.clip(np.minimum(xyxy[i, 2], xyxy[rest, 2]) - np.maximum(xyxy[i, 0], xyxy[rest, 0]), 0, None)
        iy = np.clip(np.minimum(xyxy[i, 3], xyxy[rest, 3]) - np.maximum(xyxy[i, 1], xyxy[rest, 1]), 0, None)
        inter = ix * iy
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou < iou_threshold]
    return keep


def merge_boxes(boxes, threshold, metric="iou"):
    """Greedy non-maximum merging, as in SAHI: boxes that overlap above the threshold become one box,
    their union, with the highest confidence. 'ios' = intersection / smaller area, so the two halves
    of a person cut by a tile edge are joined back into one full box."""
    kept = []
    for box in sorted(boxes, key=lambda b: b[4], reverse=True):
        for k in kept:
            if box_overlap(box, k, metric) >= threshold:
                k[0], k[1] = min(k[0], box[0]), min(k[1], box[1])
                k[2], k[3] = max(k[2], box[2]), max(k[3], box[3])
                break
        else:
            kept.append(list(box))
    return kept


def box_overlap(a, b, metric):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    if metric == "ios":
        return inter / min(area_a, area_b)
    return inter / (area_a + area_b - inter)


# ---------------------------------------------------------------- outputs

def annotate(image, boxes):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    line = max(3, annotated.width // 400)
    margin = line * 3                       # people are tiny from the air: draw the box a bit larger
    for x0, y0, x1, y1, _ in boxes:
        draw.rectangle([x0 - margin, y0 - margin, x1 + margin, y1 + margin], outline=(255, 0, 0), width=line)
    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def send_alert(bucket, key, mission, annotated_key, persons, max_conf, gps):
    link = s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": annotated_key},
                                     ExpiresIn=3600)
    lines = [f"Possible person detected: {persons} (max confidence {max_conf:.0f}%)",
             f"Mission: {mission}",
             f"Photo: {key}"]
    if gps:
        lines.append(f"Location: https://maps.google.com/?q={gps['lat']},{gps['lon']}")
    else:
        lines.append("Location: photo has no GPS data")
    lines.append(f"Annotated photo (link valid for about 1 hour): {link}")
    sns.publish(TopicArn=TOPIC_ARN, Subject=f"Person detected - mission {mission}"[:99],
                Message="\n".join(lines))


# ---------------------------------------------------------------- helpers

def split_key(key):
    """raw/<mission>/<photo> -> (mission, photo)."""
    rel = key[len("raw/"):] if key.startswith("raw/") else key
    if "/" in rel:
        mission, photo = rel.split("/", 1)
        return mission, photo
    return "default", rel


def read_gps(image):
    """Latitude/longitude (and altitude when present) from the EXIF GPS block, or None."""
    try:
        gps = image.getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None

        def ref(tag, default):
            value = gps.get(tag, default)
            if isinstance(value, bytes):
                value = value.decode(errors="ignore")
            return str(value).strip("\x00 ").upper() or default

        def degrees(values, hemisphere):
            d, m, s = (float(v) for v in values)
            value = d + m / 60 + s / 3600
            return -value if hemisphere in ("S", "W") else value

        result = {"lat": round(degrees(gps[2], ref(1, "N")), 7),
                  "lon": round(degrees(gps[4], ref(3, "E")), 7)}
        if result["lat"] == 0 and result["lon"] == 0:          # DJI writes 0,0 when it has no GPS fix
            return None
        if 6 in gps:
            altitude = float(gps[6])
            result["alt_m"] = round(-altitude if gps.get(5) in (1, b"\x01") else altitude, 1)
        return result
    except Exception:
        return None
