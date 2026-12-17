import torch
import torch.nn as nn
import torch.nn.functional as F


class SRNet(nn.Module):
    def __init__(self, r):
        super(SRNet, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=2, stride=1, padding=0),
            # Due to the limited RF size, each color channel has to be processed independently.
            nn.ReLU(),

            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),

            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),

            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),

            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),

            nn.Conv2d(in_channels=64, out_channels=r*r, kernel_size=1, stride=1, padding=0),
        )
        self.pixel_shuffle = nn.PixelShuffle(r)

    def forward(self, x):
        out = self.conv(x)
        out = self.pixel_shuffle(out)
        return out


def compute_sr(model, lr_channel):
    """Run the model in the four right-angle orientations and average them."""
    sr_channel_rot0 = model(F.pad(lr_channel, (0, 1, 0, 1), mode='reflect'))

    sr_channel_rot90 = model(F.pad(torch.rot90(lr_channel, 1, [2, 3]), (0, 1, 0, 1), mode='reflect'))
    sr_channel_rot90 = torch.rot90(sr_channel_rot90, 3, [2, 3])

    sr_channel_rot180 = model(F.pad(torch.rot90(lr_channel, 2, [2, 3]), (0, 1, 0, 1), mode='reflect'))
    sr_channel_rot180 = torch.rot90(sr_channel_rot180, 2, [2, 3])

    sr_channel_rot270 = model(F.pad(torch.rot90(lr_channel, 3, [2, 3]), (0, 1, 0, 1), mode='reflect'))
    sr_channel_rot270 = torch.rot90(sr_channel_rot270, 1, [2, 3])

    return (sr_channel_rot0 + sr_channel_rot90 + sr_channel_rot180 + sr_channel_rot270) / 4.
