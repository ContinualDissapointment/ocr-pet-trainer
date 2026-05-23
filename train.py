"""
OBS Animal Detector Trainer
============================
Trains an EdgeYOLO-Tiny model on any Open Images V7 animal class and
exports it as a simplified ONNX ready to drop into the OBS Detect plugin.

Usage
-----
    python train.py --animal Rabbit
    python train.py --animal Cat --epochs 150 --batch 8
    python train.py --animal Fox --train-limit 400 --val-limit 80

The animal name must match an Open Images V7 class exactly (title-case).
Common examples: Rabbit, Cat, Dog, Fox, Squirrel, Deer, Bird, Horse

Requirements (install before running)
--------------------------------------
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements.txt
    # Python 3.10 or 3.11 only — EdgeYOLO breaks on 3.12+
    # Git and AWS CLI must be on PATH (used to clone repos and download images)
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train an OBS animal detector from Open Images V7")
    p.add_argument("--animal",       required=True,
                   help="Open Images V7 class name, title-case (e.g. Rabbit, Cat, Fox)")
    p.add_argument("--epochs",       type=int, default=100)
    p.add_argument("--batch",        type=int, default=16,
                   help="Batch size per GPU")
    p.add_argument("--img-size",     type=int, default=416,
                   help="Square input resolution (must be divisible by 32)")
    p.add_argument("--train-limit",  type=int, default=600,
                   help="Max training images to download")
    p.add_argument("--val-limit",    type=int, default=100,
                   help="Max validation images to download")
    p.add_argument("--device",       type=int, default=0,
                   help="CUDA device index")
    p.add_argument("--fp16",         action="store_true",
                   help="Train with mixed precision (faster on Ampere+, unstable on older GPUs)")
    p.add_argument("--skip-download", action="store_true",
                   help="Skip image download if dataset already exists")
    p.add_argument("--skip-train",   action="store_true",
                   help="Skip training and go straight to export (requires best.pth to exist)")
    return p.parse_args()


# ── helpers ────────────────────────────────────────────────────────────────────

ROOT    = Path(__file__).parent.resolve()
PYTHON  = f'"{sys.executable}"'


def run(cmd, cwd=None, stdin_data=None):
    subprocess.run(
        cmd, shell=True, check=True,
        cwd=str(cwd or ROOT),
        input=stdin_data,
        encoding="utf-8" if stdin_data is not None else None,
    )


def clone_if_missing(url, dest):
    if not dest.exists():
        run(f'git clone --depth 1 {url} "{dest}"')
    else:
        print(f"  {dest.name} already cloned, skipping.")


def check_prerequisites():
    errors = []
    major, minor = sys.version_info[:2]
    if major != 3 or minor > 11:
        errors.append(
            f"Python 3.10 or 3.11 required (you have {major}.{minor}). "
            "EdgeYOLO is broken on 3.12+. Run with: py -3.11 train.py ..."
        )
    for tool in ("git", "aws"):
        if shutil.which(tool) is None:
            errors.append(
                f"'{tool}' not found on PATH. "
                + ("Install Git for Windows: https://git-scm.com"
                   if tool == "git"
                   else "Install AWS CLI: https://aws.amazon.com/cli/")
            )
    try:
        import torch
        if not torch.cuda.is_available():
            errors.append(
                "PyTorch can't see a CUDA GPU. "
                "Install the CUDA build: pip install torch torchvision "
                "--index-url https://download.pytorch.org/whl/cu121"
            )
    except ImportError:
        errors.append(
            "PyTorch not installed. Run: "
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
        )
    if errors:
        print("\nPrerequisite check failed:\n")
        for e in errors:
            print(f"  ✗ {e}")
        sys.exit(1)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    animal      = args.animal           # e.g. "Rabbit"
    slug        = animal.lower()        # e.g. "rabbit"  (used in filenames/dirs)
    img_size    = args.img_size

    EDGEYOLO_DIR = ROOT / "edgeyolo"
    OID_TOOL_DIR = ROOT / "OIDv4_ToolKit"
    OID_DATA     = ROOT / "OID"
    DATASET_DIR  = ROOT / f"dataset_{slug}"
    MODEL_OUT    = ROOT / "model"

    check_prerequisites()

    # ── step 1: clone dependencies ─────────────────────────────────────────────

    print("\n=== Step 1: Clone EdgeYOLO and OIDv4_ToolKit ===")
    clone_if_missing("https://github.com/LSH9832/edgeyolo.git",    EDGEYOLO_DIR)
    clone_if_missing("https://github.com/EscVM/OIDv4_ToolKit.git", OID_TOOL_DIR)

    # Patch OIDv4_ToolKit to handle piped stdin (no interactive terminal)
    _patch_oid_terminal_size(OID_TOOL_DIR)

    run(f"{PYTHON} -m pip install -q -r requirements.txt", cwd=OID_TOOL_DIR)
    run(f"{PYTHON} -m pip install -q -r requirements.txt", cwd=EDGEYOLO_DIR)

    # onnxscript is required by PyTorch 2.6+ for ONNX export
    run(f"{PYTHON} -m pip install -q onnxscript")

    # ── step 2: download images ────────────────────────────────────────────────

    print(f"\n=== Step 2: Download {animal} images from Open Images V7 ===")
    for split, limit in [("train", args.train_limit), ("validation", args.val_limit)]:
        split_dir = OID_DATA / split / animal
        if split_dir.exists() and any(split_dir.glob("*.jpg")):
            count = len(list(split_dir.glob("*.jpg")))
            print(f"  {split}: {count} images already present, skipping.")
            if args.skip_download:
                continue
            if count >= limit:
                continue
        run(
            f'{PYTHON} main.py downloader '
            f'--classes {animal} --type_csv {split} --limit {limit} --Dataset "{OID_DATA}"',
            cwd=OID_TOOL_DIR,
            stdin_data="Y\nY\nY\n",
        )

    # ── step 3: convert OIDv4 → YOLO format ────────────────────────────────────

    print("\n=== Step 3: Convert labels to YOLO format ===")
    for d in ["images/train", "images/val", "labels/train", "labels/val"]:
        (DATASET_DIR / d).mkdir(parents=True, exist_ok=True)

    train_n = _oid_to_yolo(
        OID_DATA / "train"      / animal,
        DATASET_DIR / "images" / "train",
        DATASET_DIR / "labels" / "train",
    )
    val_n = _oid_to_yolo(
        OID_DATA / "validation" / animal,
        DATASET_DIR / "images" / "val",
        DATASET_DIR / "labels" / "val",
    )
    print(f"  Train: {train_n} images,  Val: {val_n} images")
    if train_n == 0:
        sys.exit(
            f"No training images converted. Check that '{animal}' is a valid "
            "Open Images V7 class name (title-case, e.g. 'Rabbit', 'Cat')."
        )

    # ── step 4: write configs ──────────────────────────────────────────────────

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

names: ['{slug}']
"""
    (EDGEYOLO_DIR / "params" / "dataset" / f"{slug}.yaml").write_text(dataset_yaml)

    src_cfg = EDGEYOLO_DIR / "params" / "model" / "edgeyolo_tiny.yaml"
    dst_cfg = EDGEYOLO_DIR / "params" / "model" / f"{slug}_tiny.yaml"
    content = src_cfg.read_text()
    content = re.sub(r"^nc:\s*\d+", "nc: 1", content, flags=re.MULTILINE)
    dst_cfg.write_text(content)

    fp16_str = "true" if args.fp16 else "false"
    train_yaml = f"""model_cfg: "params/model/{slug}_tiny.yaml"
weights: null
use_cfg: true

output_dir: "output/train/{slug}_tiny"
save_checkpoint_for_each_epoch: false
log_file: "log.txt"

dataset_cfg: "params/dataset/{slug}.yaml"
batch_size_per_gpu: {args.batch}
loader_num_workers: 4
num_threads: 1

device: [{args.device}]
fp16: {fp16_str}
cudnn_benchmark: false

optimizer: "SGD"
max_epoch: {args.epochs}
close_mosaic_epochs: 15

lr_per_img: 0.00015625
warmup_epochs: 5
warmup_lr_ratio: 0.0
final_lr_ratio: 0.05

loss_use: ["bce", "bce", "giou"]
input_size: [{img_size}, {img_size}]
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
    (EDGEYOLO_DIR / "params" / "train" / f"train_{slug}.yaml").write_text(train_yaml)
    print("  Configs written.")

    # ── step 5: train ──────────────────────────────────────────────────────────

    best_pth = EDGEYOLO_DIR / "output" / "train" / f"{slug}_tiny" / "best.pth"

    if args.skip_train and best_pth.exists():
        print(f"\n=== Step 5: Skipping training (--skip-train, using {best_pth}) ===")
    else:
        print(f"\n=== Step 5: Train {args.epochs} epochs (this will take a while) ===")
        run(
            f'{PYTHON} train.py -c "params/train/train_{slug}.yaml"',
            cwd=EDGEYOLO_DIR,
        )

    # ── step 6: export to ONNX ────────────────────────────────────────────────

    print("\n=== Step 6: Export to ONNX ===")
    candidates = sorted((EDGEYOLO_DIR / "output").glob(f"**/best.pth"))
    if not candidates:
        sys.exit("No best.pth found — did training complete?")
    best = candidates[-1]
    print(f"  Best weights: {best}")

    run(
        f'{PYTHON} export.py --weights "{best}" '
        f"--onnx-only --batch 1 --input-size {img_size} {img_size} --opset 18",
        cwd=EDGEYOLO_DIR,
    )

    # export.py writes relative to cwd, find what it produced
    onnx_candidates = sorted(ROOT.glob("**/416x416_batch1.onnx")) + \
                      sorted(EDGEYOLO_DIR.glob("**/416x416_batch1.onnx"))
    if not onnx_candidates:
        onnx_candidates = sorted(ROOT.glob("**/*.onnx")) + sorted(EDGEYOLO_DIR.glob("**/*.onnx"))
    if not onnx_candidates:
        sys.exit("ONNX export produced no .onnx file — check export.py output above.")
    onnx_path = max(onnx_candidates, key=lambda p: p.stat().st_mtime)

    simplified = onnx_path.with_stem(onnx_path.stem + "_simplified")
    run(f'{PYTHON} -m onnxsim "{onnx_path}" "{simplified}"')

    # ── step 7: copy outputs ───────────────────────────────────────────────────

    print(f"\n=== Step 7: Copy model files to {MODEL_OUT.name}/ ===")
    MODEL_OUT.mkdir(exist_ok=True)
    shutil.copy(simplified, MODEL_OUT / f"{slug}.onnx")
    (MODEL_OUT / f"{slug}.json").write_text(json.dumps({"names": [slug]}))

    print(f"\nDone!")
    print(f"  {MODEL_OUT / f'{slug}.onnx'}")
    print(f"  {MODEL_OUT / f'{slug}.json'}")
    print()
    print("In OBS: add Detect filter → External model file → point at the .onnx above")
    print(f"Set the Object dropdown to '{slug}'")


# ── helpers (internal) ─────────────────────────────────────────────────────────

def _patch_oid_terminal_size(oid_tool_dir):
    """Patch OIDv4_ToolKit's downloader so it doesn't crash when stdin is piped."""
    dl = oid_tool_dir / "modules" / "downloader.py"
    if not dl.exists():
        return
    text = dl.read_text()
    bad  = "            columns, rows = os.get_terminal_size(1)"
    good = ("            try:\n"
            "                columns, rows = os.get_terminal_size(1)\n"
            "            except OSError:\n"
            "                columns, rows = 80, 24")
    if bad in text and good not in text:
        dl.write_text(text.replace(bad, good))


def _oid_to_yolo(src_dir, img_out, lbl_out):
    from PIL import Image
    src_dir = Path(src_dir)
    if not src_dir.exists():
        return 0
    lbl_dir   = src_dir / "Label"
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


if __name__ == "__main__":
    main()
