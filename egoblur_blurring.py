"""Batch face + license-plate blurring with EgoBlur Gen2.

Reads every image in an input folder, blurs faces and license plates, and writes
the anonymized copies to an output folder. The models are loaded once and reused
for the whole folder, so this is far faster than shelling out to the
`egoblur-gen2` CLI once per image.

Run it with the same interpreter where EgoBlur is installed, e.g.:

    ~/venvs/egoblur/bin/python script.py


Why the "detectron2 missing / Boxes is not found" errors happen
---------------------------------------------------------------
This environment has TWO detectron2 copies:

  * the REAL `detectron2` (v0.6, with the compiled `_C` extension) installed as
    a top-level package -- this is the one that shows up in `pip list`, and
  * a vendored subset shipped inside the `egoblur` package at
    `gen2.script.detectron2`.

The `.jit` models were serialized expecting the TorchScript type
`__torch__.detectron2.structures.boxes.Boxes` (from the REAL detectron2). The
installed `egoblur` 2.0.0a1, however, scripts `Boxes` from its vendored copy,
registering it under `__torch__.gen2.script.detectron2.structures.boxes.Boxes`.
The names don't match, so TorchScript raises "Boxes is not found" -- which is
why even `egoblur-gen2` itself fails in this environment.

The fix below points EgoBlur's vendored `structures` at the REAL detectron2 and
uses the REAL detectron2's `patch_instances`, so the scripted types line up with
what the models expect. This must happen BEFORE importing `gen2.script.predictor`.
"""

import os
from dotenv import load_dotenv
import sys

import cv2
import numpy as np
import torch

# --- Make EgoBlur use the real installed detectron2's structures ------------
import detectron2.structures as _ds
import detectron2.structures.boxes as _dsb
import detectron2.structures.instances as _dsi
from detectron2.structures import Boxes
from detectron2.export.torchscript_patch import patch_instances

sys.modules["gen2.script.detectron2.structures"] = _ds
sys.modules["gen2.script.detectron2.structures.boxes"] = _dsb
sys.modules["gen2.script.detectron2.structures.instances"] = _dsi
# ---------------------------------------------------------------------------

from gen2.script.predictor import ClassID, EgoblurDetector
from gen2.script.utils import get_device, get_image_tensor, read_image, scale_box, write_image

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is optional
    def tqdm(iterable, **_kwargs):
        return iterable


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# Resize configuration used by the egoblur-gen2 CLI (short edge -> 1200, long
# edge capped at 1200).
RESIZE_MIN = 1200
RESIZE_MAX = 1200

# Field layout the EgoBlur Gen2 models were scripted with, built from the REAL
# detectron2 Boxes so the TorchScript type names match the serialized models.
PATCH_INSTANCES_FIELDS = {
    "proposal_boxes": Boxes,
    "objectness_logits": torch.Tensor,
    "pred_boxes": Boxes,
    "scores": torch.Tensor,
    "pred_classes": torch.Tensor,
    "pred_masks": torch.Tensor,
}


def visualize(image, detections, scale_factor_detections):
    """Blur every detected region with a feathered elliptical mask.

    `detections` is a list of [x1, y1, x2, y2] boxes; `scale_factor_detections`
    grows/shrinks each box before blurring.
    """
    image_fg = image.copy()
    mask = np.zeros((image.shape[0], image.shape[1], 1), dtype=np.uint8)

    for box in detections:
        if scale_factor_detections != 1.0:
            box = scale_box(box, image.shape[1], image.shape[0], scale_factor_detections)
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue

        ksize = (image.shape[0] // 2, image.shape[1] // 2)
        image_fg[y1:y2, x1:x2] = cv2.blur(image_fg[y1:y2, x1:x2], ksize)
        cv2.ellipse(mask, (((x1 + x2) // 2, (y1 + y2) // 2), (w, h), 0), 255, -1)

    inverse_mask = cv2.bitwise_not(mask)
    image_bg = cv2.bitwise_and(image, image, mask=inverse_mask)
    image_fg = cv2.bitwise_and(image_fg, image_fg, mask=mask)
    return cv2.add(image_bg, image_fg)


def build_detector(model_path, detection_class, score_threshold, nms_iou_threshold, device):
    """Create an EgoblurDetector with the same resize augmentation as the CLI."""
    return EgoblurDetector(
        model_path=model_path,
        device=device,
        detection_class=detection_class,
        score_threshold=score_threshold,
        nms_iou_threshold=nms_iou_threshold,
        resize_aug={
            "min_size_test": RESIZE_MIN,
            "max_size_test": RESIZE_MAX,
        },
    )


def process_folder(
    input_dir,
    output_dir,
    face_model_path,
    lp_model_path,
    face_score_threshold=0.5,
    lp_score_threshold=0.5,
    nms_iou_threshold=0.5,
    scale_factor_detections=1.75,
):
    """Blur faces and license plates for every image in ``input_dir``.

    Lower score thresholds catch more (and blur more aggressively), which is the
    safer default for anonymization; raise them if you see over-blurring.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = get_device()
    print(f"Using device: {device}")

    print("Loading face + license-plate models...")
    face_detector = build_detector(
        face_model_path, ClassID.FACE, face_score_threshold, nms_iou_threshold, device
    )
    lp_detector = build_detector(
        lp_model_path,
        ClassID.LICENSE_PLATE,
        lp_score_threshold,
        nms_iou_threshold,
        device,
    )

    filenames = sorted(
        f for f in os.listdir(input_dir) if f.lower().endswith(IMAGE_EXTENSIONS)
    )
    if not filenames:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(filenames)} image(s). Starting...\n")

    processed = 0
    failed = 0
    # patch_instances must wrap every detector .run() call.
    with patch_instances(PATCH_INSTANCES_FIELDS):
        for filename in tqdm(filenames, desc="Blurring", unit="img"):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)

            try:
                bgr_image = read_image(input_path)
            except Exception as exc:
                print(f"  skip {filename}: could not read ({exc})")
                failed += 1
                continue

            image = bgr_image.copy()
            image_tensor = get_image_tensor(bgr_image)

            detections = []
            face_results = face_detector.run(image_tensor)
            if face_results:
                detections.extend(face_results[0])
            lp_results = lp_detector.run(image_tensor)
            if lp_results:
                detections.extend(lp_results[0])

            image = visualize(image, detections, scale_factor_detections)
            write_image(image, output_path)
            processed += 1

    print(f"\nDone. {processed} processed, {failed} skipped. Output: {output_dir}")


if __name__ == "__main__":
    load_dotenv
    ROOT_PATH = os.environ.get("ROOT_PATH")

    FACE_PATH = os.getenv(ROOT_PATH, os.environ.get("FACE_RELATIVE_PATH"))
    LP_PATH = os.path.join(ROOT_PATH, os.getenv("LP_RELATIVE_PATH"))
    INPUT_DIR = os.path.join(ROOT_PATH, os.getenv("INPUT_DIR"))
    OUTPUT_DIR = os.path.join(ROOT_PATH, os.getenv("OUTPUT_DIR"))

    process_folder(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        face_model_path=FACE_PATH,
        lp_model_path=LP_PATH,
        scale_factor_detections=1.75,
    )
