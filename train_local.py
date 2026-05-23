"""
obs-rabbit local training script
Run this from the obs-rabbit directory on a machine with an NVIDIA GPU.

Prerequisites:
  1. Python 3.10 or 3.11 (EdgeYOLO has issues with 3.12+)
  2. pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
     (swap cu121 for cu118 if your CUDA is 11.8 — check with nvidia-smi)
  3. pip install -r requirements.txt

Then just: python train_local.py
"""

import os
import re
import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).parent.resolve()
EDGEYOLO_DIR = ROOT / "edgeyolo"
OID_TOOL_DIR = ROOT / "OIDv4_ToolKit"
DATASET_DIR  = ROOT / "dataset"
MODEL_OUT    = ROOT / "model"

PYTHON = f'"{sys.executable}"'


# ── helpers ──────────────────────────────────────────────────────────────────

def run(cmd, cwd=None, stdin_data=None):
    subprocess.run(
        cmd, shell=True, check=True, cwd=cwd or ROOT,
        input=stdin_data, encoding="utf-8" if stdin_data is not None else None,
    )


def clone_if_missing(url, dest):
    if not dest.exists():
        run(f'git clone --depth 1 {url} "{dest}"')
    else:
        print(f"  {dest.name} already cloned, skipping.")


# ── step 1: clone dependencies ────────────────────────────────────────────────

print("\n=== Step 1: Clone EdgeYOLO and OIDv4_ToolKit ===")
clone_if_missing("https://github.com/LSH9832/edgeyolo.git",      EDGEYOLO_DIR)
clone_if_missing("https://github.com/EscVM/OIDv4_ToolKit.git",   OID_TOOL_DIR)

run(f"{PYTHON} -m pip install -q -r requirements.txt", cwd=OID_TOOL_DIR)
run(f"{PYTHON} -m pip install -q -r requirements.txt", cwd=EDGEYOLO_DIR)


# ── step 2: download rabbit images from Open Images v7 ────────────────────────

print("\n=== Step 2: Download rabbit images from Open Images ===")
OID_DATA = ROOT / "OID"

for split, limit in [("train", 600), ("validation", 100)]:
    split_dir = OID_DATA / split / "Rabbit"
    if split_dir.exists() and any(split_dir.glob("*.jpg")):
        count = len(list(split_dir.glob("*.jpg")))
        print(f"  {split}: {count} images already downloaded, skipping.")
        continue
    run(
        f"{PYTHON} main.py downloader "
        f'--classes Rabbit --type_csv {split} --limit {limit} --Dataset "{OID_DATA}"',
        cwd=OID_TOOL_DIR,
        stdin_data="Y\nY\nY\n",
    )


# ── step 3: convert OIDv4 → YOLO format ──────────────────────────────────────

print("\n=== Step 3: Convert labels to YOLO format ===")

for d in ["images/train", "images/val", "labels/train", "labels/val"]:
    (DATASET_DIR / d).mkdir(parents=True, exist_ok=True)


def oid_to_yolo(src_dir, img_out, lbl_out):
    src_dir = Path(src_dir)
    lbl_dir = src_dir / "Label"
    converted = 0
    for img_path in src_dir.glob("*.jpg"):
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue
        with Image.open(img_path) as img:
            W, H = img.size
        yolo_lines = []
        for line in lbl_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            xmin, ymin, xmax, ymax = map(float, parts[1:])
            cx = (xmin + xmax) / 2 / W
            cy = (ymin + ymax) / 2 / H
            bw = (xmax - xmin) / W
            bh = (ymax - ymin) / H
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        if yolo_lines:
            shutil.copy(img_path, img_out)
            (Path(lbl_out) / (img_path.stem + ".txt")).write_text("\n".join(yolo_lines))
            converted += 1
    return converted


train_n = oid_to_yolo(
    OID_DATA / "train"      / "Rabbit",
    DATASET_DIR / "images" / "train",
    DATASET_DIR / "labels" / "train",
)
val_n = oid_to_yolo(
    OID_DATA / "validation" / "Rabbit",
    DATASET_DIR / "images" / "val",
    DATASET_DIR / "labels" / "val",
)
print(f"  Train: {train_n} images, Val: {val_n} images")


# ── step 4: write configs ─────────────────────────────────────────────────────

print("\n=== Step 4: Write EdgeYOLO configs ===")

dataset_yaml = f"""type: "yolo"

dataset_path: "{DATASET_DIR.as_posix()}"

kwargs:
  suffix: "jpg"
  use_cache: false

train:
  image_dir: "images/train"
  label: "labels/train"

val:
  image_dir: "images/val"
  label: "labels/val"

segmentaion_enabled: false

names: ['rabbit']
"""
(EDGEYOLO_DIR / "params" / "dataset" / "rabbit.yaml").write_text(dataset_yaml)

# Patch nc in tiny model config
src_cfg = EDGEYOLO_DIR / "params" / "model" / "edgeyolo_tiny.yaml"
dst_cfg = EDGEYOLO_DIR / "params" / "model" / "rabbit_tiny.yaml"
content = src_cfg.read_text()
content = re.sub(r"^nc:\s*\d+", "nc: 1", content, flags=re.MULTILINE)
dst_cfg.write_text(content)

train_yaml = f"""model_cfg: "params/model/rabbit_tiny.yaml"
weights: null
use_cfg: true

output_dir: "output/train/rabbit_tiny"
save_checkpoint_for_each_epoch: false
log_file: "log.txt"

dataset_cfg: "params/dataset/rabbit.yaml"
batch_size_per_gpu: 16
loader_num_workers: 4
num_threads: 1

device: [0]
fp16: false
cudnn_benchmark: false

optimizer: "SGD"
max_epoch: 100
close_mosaic_epochs: 15

lr_per_img: 0.00015625
warmup_epochs: 5
warmup_lr_ratio: 0.0
final_lr_ratio: 0.05

loss_use: ["bce", "bce", "giou"]
input_size: [416, 416]
multiscale_range: 5
weight_decay: 0.0005
momentum: 0.9
enhance_mosaic: false
use_ema: true
enable_mixup: true
mixup_scale: [0.5, 1.5]
mosaic_scale: [0.1, 2.0]
flip_prob: 0.5
mosaic_prob: 1
mixup_prob: 1
degrees: 10
hsv_gain: [0.0138, 0.664, 0.464]

eval_at_start: false
val_conf_thres: 0.001
val_nms_thres: 0.65
eval_only: false
obj_conf_enabled: true
eval_interval: 1

print_interval: 100
load_optimizer_params: true
train_backbone: true
force_start_epoch: -1
"""
(EDGEYOLO_DIR / "params" / "train" / "train_rabbit.yaml").write_text(train_yaml)

print("  Configs written.")


# ── step 5: train ─────────────────────────────────────────────────────────────

print("\n=== Step 5: Train (this will take a while) ===")
run(
    f"{PYTHON} train.py -c params/train/train_rabbit.yaml",
    cwd=EDGEYOLO_DIR,
)


# ── step 6: export to ONNX ────────────────────────────────────────────────────

print("\n=== Step 6: Export to ONNX ===")
runs = sorted((EDGEYOLO_DIR / "output").glob("**/best.pth"))
best = str(runs[-1])
print(f"  Best weights: {best}")

run(
    f"{PYTHON} export.py "
    f"--weights \"{best}\" "
    "--onnx-only --batch 1 --input-size 416 416",
    cwd=EDGEYOLO_DIR,
)

onnx_files = sorted((EDGEYOLO_DIR / "output").glob("**/*.onnx"))
onnx_path  = onnx_files[-1]
simplified = onnx_path.with_stem(onnx_path.stem + "_simplified")
run(f"{PYTHON} -m onnxsim \"{onnx_path}\" \"{simplified}\"")


# ── step 7: copy outputs ──────────────────────────────────────────────────────

print("\n=== Step 7: Copy model files to obs-rabbit/model/ ===")
MODEL_OUT.mkdir(exist_ok=True)
shutil.copy(simplified, MODEL_OUT / "rabbit.onnx")
(MODEL_OUT / "rabbit.json").write_text(json.dumps({"names": ["rabbit"]}))

print(f"\nDone!")
print(f"  {MODEL_OUT / 'rabbit.onnx'}")
print(f"  {MODEL_OUT / 'rabbit.json'}")
print()
print("In OBS: add Detect filter → External model file → point at rabbit.onnx")
print("Set the Object dropdown to 'rabbit'")
