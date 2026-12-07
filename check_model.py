"""Run the Lambda's ONNX detector on local photos before deploying (same code as the Lambda).

  pip install boto3 onnxruntime pillow numpy
  python check_model.py model/person.onnx DJI_0001.JPG DJI_0002.JPG --tiles 3

For each photo it prints the GPS read from EXIF, the people found and the time, and writes
<photo>_check_t<tiles>.jpg with the boxes drawn.
"""
import argparse
import os
import time

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("photos", nargs="+")
parser.add_argument("--tiles", default="1", choices=["1", "2", "3"])
parser.add_argument("--min-conf", default="25", help="0-100")
parser.add_argument("--person-classes", default="0", help="COCO: 0; VisDrone: 0,1")
args = parser.parse_args()

os.environ.update({"DETECTOR": "onnx", "TILES": args.tiles, "MIN_CONF": args.min_conf,
                   "MODEL_PATH": args.model, "PERSON_CLASSES": args.person_classes,
                   "AWS_DEFAULT_REGION": os.environ.get("AWS_DEFAULT_REGION", "us-east-1")})
import app                                  # noqa: E402  (reads the variables above)
from PIL import Image, ImageOps             # noqa: E402

for path in args.photos:
    original = Image.open(path)
    gps = app.read_gps(original)
    image = ImageOps.exif_transpose(original).convert("RGB")
    t0 = time.time()
    boxes = app.detect(image, None, None, 0)
    ms = (time.time() - t0) * 1000
    print(f"{path}: {image.width}x{image.height}, GPS {gps}, {len(boxes)} person(s) in {ms:.0f} ms")
    for b in boxes:
        print(f"   box {[round(v) for v in b[:4]]}  conf {b[4]:.0f}%")
    out = f"{os.path.splitext(path)[0]}_check_t{args.tiles}.jpg"
    with open(out, "wb") as f:
        f.write(app.annotate(image, boxes))
    print(f"   -> {out}")
