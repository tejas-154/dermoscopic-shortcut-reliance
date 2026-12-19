"""Functional excerpt from T2.4 and T2.2 saved outputs, not the original locked file.
The primary release uses this excerpt only for the schematic mask.
"""
import hashlib
import numpy as np
from PIL import Image, ImageDraw
import pandas as pd
GLOBAL_SEED = 20260919
PRIMARY_SEVERITY = "medium"

# Hair geometry
MIN_POINTS = 4
MAX_POINTS = 6

# Width range as fraction of 224-pixel image size
WIDTH_RANGE = {
    "low": (1.0, 2.0),
    "medium": (1.5, 3.0),
    "high": (2.0, 4.0)
}

# -------------------------------------------------------------------
# Deterministic seed
# -------------------------------------------------------------------
def artifact_seed(global_seed, image_id, severity):
    key = (
        f"{global_seed}|"
        f"{image_id}|"
        f"{severity}"
    ).encode("utf-8")

    digest = hashlib.sha256(key).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="big",
        signed=False
    )


# -------------------------------------------------------------------
# Cubic Bezier interpolation
# -------------------------------------------------------------------
def cubic_bezier(p0, p1, p2, p3, t):

    t = np.asarray(t)

    return (
        ((1 - t) ** 3)[:, None] * p0 +
        (3 * (1 - t) ** 2 * t)[:, None] * p1 +
        (3 * (1 - t) * t ** 2)[:, None] * p2 +
        (t ** 3)[:, None] * p3
    )


def generate_hair_mask(
    image_id,
    severity="medium",
    global_seed=GLOBAL_SEED,
    size=224
):

    assert severity in WIDTH_RANGE

    seed = artifact_seed(
        global_seed,
        image_id,
        severity
    )

    rng = np.random.Generator(
        np.random.PCG64(seed)
    )

    # ---------------------------------------------------------------
    # Start/end points on image borders
    # ---------------------------------------------------------------
    borders = ["top", "bottom", "left", "right"]

    start_border, end_border = rng.choice(
        borders,
        size=2,
        replace=False
    )

    def border_point(border):

        if border == "top":
            return np.array(
                [rng.uniform(0, size - 1), 0.0],
                dtype=np.float32
            )

        if border == "bottom":
            return np.array(
                [rng.uniform(0, size - 1), size - 1.0],
                dtype=np.float32
            )

        if border == "left":
            return np.array(
                [0.0, rng.uniform(0, size - 1)],
                dtype=np.float32
            )

        return np.array(
            [size - 1.0, rng.uniform(0, size - 1)],
            dtype=np.float32
        )

    p0 = border_point(start_border)
    p3 = border_point(end_border)

    # ---------------------------------------------------------------
    # Control points
    # ---------------------------------------------------------------
    direction = p3 - p0
    length = np.linalg.norm(direction)

    if length == 0:
        direction = np.array([1.0, 0.0])
        length = 1.0

    perpendicular = np.array(
        [-direction[1], direction[0]],
        dtype=np.float32
    )

    perpendicular /= np.linalg.norm(perpendicular)

    bend_scale = rng.uniform(
        0.10,
        0.30
    ) * length

    p1 = (
        p0
        + rng.uniform(0.20, 0.35) * direction
        + rng.uniform(-1.0, 1.0) * bend_scale * perpendicular
    )

    p2 = (
        p0
        + rng.uniform(0.65, 0.80) * direction
        + rng.uniform(-1.0, 1.0) * bend_scale * perpendicular
    )

    # ---------------------------------------------------------------
    # Sample curve
    # ---------------------------------------------------------------
    t = np.linspace(
        0,
        1,
        512,
        dtype=np.float32
    )

    curve = cubic_bezier(
        p0,
        p1,
        p2,
        p3,
        t
    )

    # ---------------------------------------------------------------
    # Draw mask
    # ---------------------------------------------------------------
    mask_img = Image.new(
        "L",
        (size, size),
        0
    )

    draw = ImageDraw.Draw(mask_img)

    width_min, width_max = WIDTH_RANGE[severity]

    width = rng.uniform(
        width_min,
        width_max
    )

    draw.line(
        [
            (float(x), float(y))
            for x, y in curve
        ],
        fill=255,
        width=max(1, int(round(width)))
    )

    # ---------------------------------------------------------------
    # Slightly irregular hair texture
    # ---------------------------------------------------------------
    mask = np.asarray(
        mask_img,
        dtype=np.uint8
    )

    return mask

def apply_hair(
    image,
    mask,
    severity="medium",
    global_seed=GLOBAL_SEED,
    image_id=None
):

    assert image.shape[:2] == mask.shape
    assert image.dtype == np.uint8
    assert image.shape[0] == 224
    assert image.shape[1] == 224

    # Deterministic appearance seed.
    appearance_seed = artifact_seed(
        global_seed,
        str(image_id),
        severity + "|appearance"
    )

    rng = np.random.Generator(
        np.random.PCG64(appearance_seed)
    )

    result = image.copy()

    mask_bool = mask > 0

    # Dark hair with slight channel variation.
    base = rng.integers(
        low=5,
        high=35,
        size=(mask_bool.sum(), 1),
        dtype=np.uint8
    )

    rgb_noise = rng.integers(
        low=0,
        high=8,
        size=(mask_bool.sum(), 3),
        dtype=np.uint8
    )

    hair_rgb = np.clip(
        base + rgb_noise,
        0,
        255
    ).astype(np.uint8)

    result[mask_bool] = hair_rgb

    return result
