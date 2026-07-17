# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Run FoundationStereo on a left/right folder dataset such as assets/ep1."""

import argparse
import logging
import re
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm.auto import tqdm


CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR.parent))

from core.foundation_stereo import FoundationStereo  # noqa: E402
from core.utils.utils import InputPadder  # noqa: E402
from Utils import set_logging_format, set_seed, vis_disparity  # noqa: E402


def parse_calibration(calib_file, baseline_unit):
    """Parse cam0, baseline and doffs from the ep1 key=value calibration."""
    entries = {}
    with open(calib_file, "r", encoding="utf-8") as f:
        for line_number, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            match = re.fullmatch(r"([A-Za-z0-9_]+)\s*=\s*(.+)", line)
            if match is None:
                raise ValueError(
                    f"Invalid calibration entry at {calib_file}:{line_number}: {line}"
                )
            entries[match.group(1)] = match.group(2)

    missing = {"cam0", "baseline"} - entries.keys()
    if missing:
        raise ValueError(f"Missing calibration fields: {', '.join(sorted(missing))}")

    matrix_text = entries["cam0"].strip().removeprefix("[").removesuffix("]")
    matrix_values = np.fromstring(matrix_text.replace(";", " "), sep=" ")
    if matrix_values.size != 9:
        raise ValueError(f"cam0 must contain 9 values, got {matrix_values.size}")
    intrinsic = matrix_values.reshape(3, 3).astype(np.float32)

    baseline = abs(float(entries["baseline"]))
    if baseline_unit == "mm":
        baseline /= 1000.0
    doffs = float(entries.get("doffs", 0.0))
    width = int(entries["width"]) if "width" in entries else None
    height = int(entries["height"]) if "height" in entries else None
    return intrinsic, baseline, doffs, width, height


def find_stereo_pairs(dataset_dir):
    left_dir = dataset_dir / "left"
    right_dir = dataset_dir / "right"
    if not left_dir.is_dir() or not right_dir.is_dir():
        raise FileNotFoundError(
            f"Expected {left_dir} and {right_dir} to be existing directories"
        )

    left_files = {p.name: p for p in left_dir.glob("*.png")}
    right_files = {p.name: p for p in right_dir.glob("*.png")}
    left_only = sorted(left_files.keys() - right_files.keys())
    right_only = sorted(right_files.keys() - left_files.keys())
    if left_only or right_only:
        raise ValueError(
            "Stereo filenames do not match: "
            f"{len(left_only)} left-only and {len(right_only)} right-only files"
        )
    if not left_files:
        raise FileNotFoundError(f"No PNG images found under {left_dir}")
    return [(left_files[name], right_files[name]) for name in sorted(left_files)]


def load_rgb(path):
    image = imageio.imread(path)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = image[..., :3]
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an RGB or grayscale image, got {image.shape}: {path}")
    return image


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run FoundationStereo once per matched left/right PNG in a folder"
    )
    parser.add_argument("--dataset_dir", default=str(CODE_DIR.parent / "assets/ep1"))
    parser.add_argument(
        "--calib_file",
        default=None,
        help="defaults to <dataset_dir>/calib.txt",
    )
    parser.add_argument(
        "--baseline_unit",
        choices=("m", "mm"),
        default="mm",
        help="unit used by baseline in calib.txt (ep1 uses millimetres)",
    )
    parser.add_argument(
        "--ckpt_dir",
        default=str(
            CODE_DIR.parent / "pretrained_models/23-51-11/model_best_bp2.pth"
        ),
    )
    parser.add_argument("--out_dir", default=str(CODE_DIR.parent / "outputs/ep1"))
    parser.add_argument(
        "--scale",
        type=float,
        default=0.5,
        help="inference/output scale; 0 < scale <= 1 (0.5 is safer for 1600x1300)",
    )
    parser.add_argument("--hiera", action="store_true", help="hierarchical inference")
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument(
        "--save_disparity",
        action="store_true",
        help="save float32 disparity as .npy in addition to depth",
    )
    parser.add_argument(
        "--save_vis", action="store_true", help="save colorized disparity PNGs"
    )
    parser.add_argument(
        "--max_frames", type=int, default=None, help="process only the first N pairs"
    )
    parser.add_argument(
        "--start", type=int, default=0, help="start index in the sorted pair list"
    )
    return parser


def main():
    args = build_parser().parse_args()
    if not 0 < args.scale <= 1:
        raise ValueError("--scale must satisfy 0 < scale <= 1")
    if args.start < 0:
        raise ValueError("--start must be non-negative")
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max_frames must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("FoundationStereo inference requires a CUDA GPU")

    set_logging_format()
    set_seed(0)
    torch.autograd.set_grad_enabled(False)

    dataset_dir = Path(args.dataset_dir).resolve()
    calib_file = Path(args.calib_file or dataset_dir / "calib.txt").resolve()
    out_dir = Path(args.out_dir).resolve()
    depth_dir = out_dir / "depth_mm"
    disparity_dir = out_dir / "disparity"
    vis_dir = out_dir / "vis"
    depth_dir.mkdir(parents=True, exist_ok=True)
    if args.save_disparity:
        disparity_dir.mkdir(parents=True, exist_ok=True)
    if args.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    intrinsic, baseline_m, doffs, calib_width, calib_height = parse_calibration(
        calib_file, args.baseline_unit
    )
    pairs = find_stereo_pairs(dataset_dir)
    stop = None if args.max_frames is None else args.start + args.max_frames
    pairs = pairs[args.start:stop]
    if not pairs:
        raise ValueError("The requested --start/--max_frames range contains no pairs")

    first_image = load_rgb(pairs[0][0])
    image_height, image_width = first_image.shape[:2]
    if (calib_width, calib_height) != (None, None) and (
        image_width != calib_width or image_height != calib_height
    ):
        raise ValueError(
            f"Calibration is for {calib_width}x{calib_height}, but images are "
            f"{image_width}x{image_height}"
        )

    ckpt_dir = Path(args.ckpt_dir).resolve()
    cfg = OmegaConf.load(ckpt_dir.parent / "cfg.yaml")
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    model = FoundationStereo(cfg)
    checkpoint = torch.load(ckpt_dir, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.cuda().eval()

    logging.info(
        "Found %d pairs; K fx=%.6f fy=%.6f cx=%.6f cy=%.6f; baseline=%.9f m",
        len(pairs),
        intrinsic[0, 0],
        intrinsic[1, 1],
        intrinsic[0, 2],
        intrinsic[1, 2],
        baseline_m,
    )
    logging.info(
        "Depth output: %s (uint16 millimetres; 0 means invalid/out of range)",
        depth_dir,
    )

    for left_file, right_file in tqdm(pairs, desc="Estimating ep1 depth"):
        left = load_rgb(left_file)
        right = load_rgb(right_file)
        if left.shape != right.shape:
            raise ValueError(
                f"Shape mismatch for {left_file.name}: {left.shape} versus {right.shape}"
            )
        if left.shape[:2] != (image_height, image_width):
            raise ValueError(f"Image size changed at {left_file}: {left.shape[:2]}")

        if args.scale != 1:
            left = cv2.resize(left, dsize=None, fx=args.scale, fy=args.scale)
            right = cv2.resize(right, dsize=None, fx=args.scale, fy=args.scale)
        height, width = left.shape[:2]

        left_tensor = torch.as_tensor(left).cuda().float()[None].permute(0, 3, 1, 2)
        right_tensor = torch.as_tensor(right).cuda().float()[None].permute(0, 3, 1, 2)
        padder = InputPadder(left_tensor.shape, divis_by=32, force_square=False)
        left_tensor, right_tensor = padder.pad(left_tensor, right_tensor)

        with torch.cuda.amp.autocast(True):
            if args.hiera:
                disparity = model.run_hierachical(
                    left_tensor,
                    right_tensor,
                    iters=args.valid_iters,
                    test_mode=True,
                    small_ratio=0.5,
                )
            else:
                disparity = model.forward(
                    left_tensor,
                    right_tensor,
                    iters=args.valid_iters,
                    test_mode=True,
                )
        disparity = padder.unpad(disparity.float()).cpu().numpy().reshape(height, width)

        denominator = disparity + doffs * args.scale
        valid = np.isfinite(denominator) & (denominator > 0)
        depth_m = np.zeros_like(disparity, dtype=np.float32)
        depth_m[valid] = intrinsic[0, 0] * args.scale * baseline_m / denominator[valid]
        depth_mm = np.rint(depth_m * 1000.0)
        depth_mm[(depth_mm <= 0) | (depth_mm > np.iinfo(np.uint16).max)] = 0
        imageio.imwrite(depth_dir / f"{left_file.stem}.png", depth_mm.astype(np.uint16))

        if args.save_disparity:
            np.save(disparity_dir / f"{left_file.stem}.npy", disparity)
        if args.save_vis:
            imageio.imwrite(vis_dir / f"{left_file.stem}.png", vis_disparity(disparity))


if __name__ == "__main__":
    main()
