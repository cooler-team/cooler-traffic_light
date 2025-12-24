import numpy as np

from models.lane import Lane


# Define lanes and their input source here
# Should support unlimited lanes
LANES: list[Lane] = [
    Lane(
        0,
        np.array([[0, 0], [1920, 0], [1920, 1080], [0, 1080]]),
        0,
    ),
    Lane(
        "data5.mp4",
        np.array([[0, 0], [1920, 0], [1920, 1080], [0, 1080]]),
        1,
    ),
]
