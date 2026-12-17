import argparse
import math
import os

import numpy as np
from PIL import Image


BIN_SIZE = 16.0
NUM_SAMPLE = 17

# Receptive-field anchor offsets (row, column) for the four rotations used by
# compute_sr / getLUT.py.  Keep in sync with getLUT.OFFSETS.
OFFSETS = [(0, 0), (0, -1), (-1, -1), (-1, 0)]


def _interpolation_params(values):
    """Return MSB index and normalized offsets for tetrahedral interpolation."""
    values = np.asarray(values, dtype=np.float64)
    msb = np.minimum(np.floor(values / BIN_SIZE).astype(np.int64), NUM_SAMPLE - 2)
    lsb = values - msb * BIN_SIZE
    # The last grid point is sampled at 255 instead of 256, so the final
    # interval is 15 wide. Without this, pixel value 255 never reaches LUT[16].
    width = np.where(msb == NUM_SAMPLE - 2, BIN_SIZE - 1.0, BIN_SIZE)
    offsets = lsb / width
    return msb, offsets


def tetrahedral_interpolation(LUT, I0, I1, I2, I3):
    """Interpolate one 2x2 receptive field (single pixel, scalar version)."""
    msb, offsets = _interpolation_params([I0, I1, I2, I3])
    order = np.argsort(-offsets, kind="stable")
    sorted_offsets = offsets[order]
    weights = [
        1.0 - sorted_offsets[0],
        sorted_offsets[0] - sorted_offsets[1],
        sorted_offsets[1] - sorted_offsets[2],
        sorted_offsets[2] - sorted_offsets[3],
        sorted_offsets[3],
    ]
    out = weights[0] * LUT[tuple(msb)]
    increment = np.zeros(4, dtype=np.int64)
    for k in range(1, 5):
        increment[order[k - 1]] += 1
        idx = msb + increment
        out = out + weights[k] * LUT[tuple(idx)]
    return out


def _interpolate_grid(lut_flat, receptive, scale):
    """Vectorized tetrahedral interpolation.

    ``receptive`` has shape (h, w, 4) holding the four LR values of each 2x2
    receptive field.  Returns the h*w output patches as (h, w, scale, scale).
    """
    h, w = receptive.shape[:2]
    msb, offsets = _interpolation_params(receptive)
    order = np.argsort(-offsets, axis=-1, kind="stable")
    sorted_offsets = np.take_along_axis(offsets, order, axis=-1)
    weights = np.stack(
        [
            1.0 - sorted_offsets[..., 0],
            sorted_offsets[..., 0] - sorted_offsets[..., 1],
            sorted_offsets[..., 1] - sorted_offsets[..., 2],
            sorted_offsets[..., 2] - sorted_offsets[..., 3],
            sorted_offsets[..., 3],
        ],
        axis=-1,
    )

    # Corner indices: base, then base incremented along the descending offset
    # coordinates one by one, ending at the opposite corner (MSB + 1).
    nodes = np.empty((h, w, 5, 4), dtype=np.int64)
    nodes[..., 0, :] = msb
    increment = np.zeros((h, w, 4), dtype=np.int64)
    for k in range(1, 5):
        coord = order[..., k - 1]
        increment += np.eye(4, dtype=np.int64)[coord]
        nodes[..., k, :] = msb + increment
    nodes = np.clip(nodes, 0, NUM_SAMPLE - 1)

    flat_idx = (
        ((nodes[..., 0] * NUM_SAMPLE + nodes[..., 1]) * NUM_SAMPLE + nodes[..., 2])
        * NUM_SAMPLE
        + nodes[..., 3]
    )
    corner_values = lut_flat[flat_idx]  # (H, W, 5, scale*scale)
    out = np.einsum("...k,...kf->...f", weights, corner_values)
    return out.reshape(h, w, scale, scale)


def interpolate_channel(LUT_flat, channel, scale):
    """Vectorized SR-LUT inference for one channel.

    ``LUT_flat`` has shape (4, 17**4, scale*scale) and ``channel`` is an HxW
    uint8 array.  The result has shape (H*scale, W*scale).
    """
    h, w = channel.shape
    padded = np.pad(channel, 1, mode="reflect")
    acc = np.zeros((h, w, scale, scale), dtype=np.float32)

    for r, (row_off, col_off) in enumerate(OFFSETS):
        row = 1 + row_off
        col = 1 + col_off
        receptive = np.stack(
            [
                padded[row:row + h, col:col + w],
                padded[row:row + h, col + 1:col + w + 1],
                padded[row + 1:row + h + 1, col:col + w],
                padded[row + 1:row + h + 1, col + 1:col + w + 1],
            ],
            axis=-1,
        ).astype(np.int64)
        acc += _interpolate_grid(LUT_flat[r], receptive, scale)

    acc /= len(OFFSETS)
    return acc.transpose(0, 2, 1, 3).reshape(h * scale, w * scale)


def psnr(img1, img2):
    """PSNR for images on the [0, 255] scale (always computed in float)."""
    img1 = np.asarray(img1, dtype=np.float64)
    img2 = np.asarray(img2, dtype=np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100.0
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


# Backwards-compatible name.
PSNR_LUT_test = psnr


def load_lut(path):
    LUT = np.load(path)
    if LUT.ndim != 7 or LUT.shape[0] != len(OFFSETS):
        raise ValueError(
            "Expected a rotation-aware LUT with shape (4, 17, 17, 17, 17, s, s); "
            "got {}. Regenerate it with getLUT.py.".format(LUT.shape)
        )
    scale = LUT.shape[-1]
    # Keep float32 for memory-efficient batched interpolation.
    LUT_flat = LUT.reshape(len(OFFSETS), -1, scale * scale).astype(np.float32)
    return LUT_flat, scale


def evaluate_lut(lut_path, lr_dir, hr_dir, out_dir=None):
    LUT_flat, scale = load_lut(lut_path)
    file_names = sorted(f for f in os.listdir(lr_dir) if not f.startswith("."))
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)

    psnrs = []
    for file_name in file_names:
        lr_img = np.array(Image.open(os.path.join(lr_dir, file_name)).convert("RGB"))
        hr_img = np.array(Image.open(os.path.join(hr_dir, file_name)).convert("RGB"))
        sr = np.stack(
            [interpolate_channel(LUT_flat, lr_img[..., c], scale) for c in range(3)],
            axis=-1,
        )
        h, w = sr.shape[:2]

        # The Set14 LR images were produced from the top-left HR crop of size
        # (scale * LR height, scale * LR width). Cropping (instead of the old
        # np.resize, which tiled/wrapped the array) keeps HR and SR aligned.
        hr_aligned = hr_img[:h, :w]
        if hr_aligned.shape[:2] != (h, w):
            raise ValueError(
                "HR image {} is smaller than the SR output {}x{}".format(file_name, h, w)
            )

        score = psnr(np.clip(sr, 0, 255), hr_aligned)
        psnrs.append(score)
        print("{}: {:.3f} dB".format(file_name, score))

        if out_dir is not None:
            Image.fromarray(np.uint8(np.clip(sr, 0, 255))).save(
                os.path.join(out_dir, file_name)
            )

    mean_psnr = float(np.mean(psnrs)) if psnrs else float("nan")
    print("mean PSNR over {} images: {:.3f} dB".format(len(psnrs), mean_psnr))
    return mean_psnr


def main():
    parser = argparse.ArgumentParser(description="Evaluate SR-LUTs on an image dataset.")
    parser.add_argument("--lut", default="LUT.npy")
    parser.add_argument("--lr", default="dataset/Set14/LRbicx4")
    parser.add_argument("--hr", default="dataset/Set14/original")
    parser.add_argument("--output-images", default="LUT_test")
    parser.add_argument("--no-save", action="store_true", help="do not write SR images")
    args = parser.parse_args()

    evaluate_lut(
        args.lut,
        args.lr,
        args.hr,
        None if args.no_save else args.output_images,
    )


if __name__ == "__main__":
    main()
