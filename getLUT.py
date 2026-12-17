import argparse

import numpy as np
import torch
import torch.nn.functional as F

from model.SR import SRNet


# 17 sampling points per input channel: 0, 16, ..., 240 and 255.
SAMPLE_PIXEL = list(range(0, 241, 16)) + [255]

# The trained model is evaluated with a 4-way rotation ensemble (compute_sr).
# For a given LR pixel, each rotated view uses the 2x2 receptive field that
# contains that pixel at a different corner, and predicts the HR block for
# that pixel.  A single 2x2 LUT entry cannot capture this 3x3-neighbourhood
# ensemble, so we build one LUT per rotation:
#   CORNERS[r] = block position in the rotated-back 2x2 block grid that
#                corresponds to the target pixel for rotation r.
#   OFFSETS[r] = where the 2x2 receptive field starts relative to the target
#                pixel (row offset, column offset) for rotation r.
CORNERS = [(0, 0), (0, 1), (1, 1), (1, 0)]
OFFSETS = [(0, 0), (0, -1), (-1, -1), (-1, 0)]


def build_lut(model, scale, sample_pixel=SAMPLE_PIXEL, batch_size=4096, device=None):
    """Transfer the trained SR network to rotation-aware SR-LUTs.

    Returns an array of shape (4, n, n, n, n, scale, scale), where the first
    axis indexes the rotation.  The network is trained on images normalized to
    [0, 1] (see dataset.py), so sampled pixel values are divided by 255 before
    being fed to it, and the outputs are stored back in 0-255 pixel units.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n = len(sample_pixel)
    grid = torch.tensor(sample_pixel, dtype=torch.float32, device=device) / 255.0
    i0, i1, i2, i3 = torch.meshgrid(grid, grid, grid, grid, indexing="ij")
    # Each receptive field is [[i0, i1], [i2, i3]]; stacking then reshaping in
    # row-major order produces exactly that layout for all n^4 points.
    patches = torch.stack((i0, i1, i2, i3), dim=-1).reshape(-1, 2, 2)

    # float16 halves the LUT size (21 MB -> 10.7 MB) with no measurable PSNR
    # loss on Set14; inference casts lookups to float32.
    LUT = np.zeros((4, n, n, n, n, scale, scale), dtype=np.float16)
    lut_flat = LUT.reshape(4, -1, scale * scale)

    model.eval()
    with torch.no_grad():
        for r in range(4):
            block_row, block_col = CORNERS[r]
            row_slice = slice(block_row * scale, (block_row + 1) * scale)
            col_slice = slice(block_col * scale, (block_col + 1) * scale)
            for start in range(0, patches.shape[0], batch_size):
                batch = patches[start:start + batch_size]
                rotated = torch.rot90(batch, r, [1, 2]).unsqueeze(1)
                sr = model(F.pad(rotated, (0, 1, 0, 1), mode="reflect"))
                sr = torch.rot90(sr, (4 - r) % 4, [2, 3])
                block = sr[:, :, row_slice, col_slice]
                lut_flat[r, start:start + batch.shape[0]] = (
                    block.squeeze(1).mul(255.0).reshape(batch.shape[0], -1).cpu().numpy()
                )

    return LUT


def main():
    parser = argparse.ArgumentParser(
        description="Transfer the trained SR network to rotation-aware SR-LUTs."
    )
    parser.add_argument("--model", default="best.pth", help="path to the trained SRNet state dict")
    parser.add_argument("--scale", type=int, default=4, help="upscaling factor")
    parser.add_argument("--output", default="LUT.npy", help="output .npy path")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SRNet(args.scale).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))

    LUT = build_lut(model, args.scale, batch_size=args.batch_size, device=device)
    np.save(args.output, LUT)
    print("Saved LUT with shape {} to {}".format(LUT.shape, args.output))


if __name__ == "__main__":
    main()
