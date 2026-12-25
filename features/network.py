"""A small network that finds points worth remembering and describes what is around them."""

import torch
from torch import nn
from torch.nn import functional as F

CELL = 8  # pixels, the network gives one answer for each cell
DESCRIPTOR = 64


def mix(inputs, outputs, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(inplace=True),
    )


class FeatureNetwork(nn.Module):
    """Pixels from 0 to 255 in. For each cell: 64 places of a point and one for no point, and a
    descriptor."""

    def __init__(self):
        super().__init__()
        self.brightness = 1 / 255
        self.fine = nn.Sequential(
            mix(12, 16), mix(16, 32, 2), mix(32, 32), mix(32, 64, 2), mix(64, 64)
        )
        self.coarse = nn.Sequential(mix(64, 96, 2), mix(96, 96), mix(96, 96), mix(96, 64, kernel=1))
        self.join = mix(128, 64)
        self.point = nn.Sequential(mix(64, 64), nn.Conv2d(64, CELL * CELL + 1, 1))
        self.descriptor = nn.Sequential(mix(64, 64), nn.Conv2d(64, DESCRIPTOR, 1))

    def forward(self, image):
        corners = [image[..., y::2, x::2] for x in (0, 1) for y in (0, 1)]
        together = torch.cat(corners, 1)
        fine = self.fine(together * self.brightness if self.brightness else together)
        coarse = F.interpolate(self.coarse(fine), scale_factor=2, mode="nearest")
        both = self.join(torch.cat([fine, coarse], 1))
        return self.point(both), self.descriptor(both)


def sample(descriptors, points):
    """Unit descriptors at places in pixels, blended from the four cells around each: batch, points,
    numbers."""
    height, width = descriptors.shape[-2:]
    size = points.new_tensor([width * CELL, height * CELL])
    places = 2 * (points + 0.5) / size - 1
    values = F.grid_sample(descriptors, places[:, None], align_corners=False)
    return F.normalize(values[:, :, 0].transpose(1, 2), dim=-1)


def scores(point_answers):
    """How likely each pixel is a point worth remembering."""
    chances = point_answers.softmax(1)[:, :-1]
    return F.pixel_shuffle(chances, CELL)[:, 0]
