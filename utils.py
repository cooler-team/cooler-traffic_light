from __future__ import annotations

import colorsys
import random
import typing

import supervision as sv

if typing.TYPE_CHECKING:
    from models.lane import Lane


def get_color(seed: int | None = None) -> sv.Color:
    """
    Generates a random color based on a seed. Should be used with the group number to visually show groups in the preview.
    """
    random.seed(seed)
    h = random.random()
    s = 0.9
    v = 0.9

    r, g, b = colorsys.hsv_to_rgb(h, s, v)

    return sv.Color(r=int(r * 255), g=int(g * 255), b=int(b * 255))