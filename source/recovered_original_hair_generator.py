from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import json
from PIL import Image, ImageDraw

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
PROJECT_ROOT = Path("/content/isic_final_project")

LOCKED_MANIFEST = (
    PROJECT_ROOT
    / "step0I_locked_clean_population"
    / "LOCKED_CLEAN_development_population.csv"
)

STEP1A_DIR = PROJECT_ROOT / "step1A_artifact_spec"
STEP1A_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# Frozen artifact parameters
# -------------------------------------------------------------------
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


# -------------------------------------------------------------------
# Generate one synthetic hair mask
# -------------------------------------------------------------------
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


# -------------------------------------------------------------------
# Apply hair to image
#
# IMPORTANT:
# The returned image changes ONLY where mask == 1.
# -------------------------------------------------------------------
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


# -------------------------------------------------------------------
# Load locked population
# -------------------------------------------------------------------
manifest = pd.read_csv(LOCKED_MANIFEST)

assert len(manifest) == 23227

sample_ids = (
    manifest["image"]
    .astype(str)
    .sort_values()
    .head(20)
    .tolist()
)

IMAGE_DIR = Path(
    "/root/.cache/kagglehub/datasets/"
    "alifshahariar/isic-2019-dataset-full/versions/2/"
    "isic-2019-dataset-full/train"
)

# -------------------------------------------------------------------
# Determinism + causal integrity test
# -------------------------------------------------------------------
print("=" * 80)
print("STEP 1A — OTF ARTIFACT GENERATOR SPECIFICATION TEST")
print("=" * 80)

results = []

for image_id in sample_ids:

    path = IMAGE_DIR / f"{image_id}.jpg"

    if not path.exists():
        path = IMAGE_DIR / f"{image_id}.jpeg"

    assert path.exists()

    clean = np.asarray(
        Image.open(path)
        .convert("RGB")
        .resize(
            (224, 224),
            Image.Resampling.LANCZOS
        ),
        dtype=np.uint8
    )

    mask1 = generate_hair_mask(
        image_id=image_id,
        severity=PRIMARY_SEVERITY
    )

    mask2 = generate_hair_mask(
        image_id=image_id,
        severity=PRIMARY_SEVERITY
    )

    assert np.array_equal(mask1, mask2)

    hair1 = apply_hair(
        clean,
        mask1,
        severity=PRIMARY_SEVERITY,
        image_id=image_id
    )

    hair2 = apply_hair(
        clean,
        mask2,
        severity=PRIMARY_SEVERITY,
        image_id=image_id
    )

    assert np.array_equal(hair1, hair2)

    changed = np.any(
        hair1 != clean,
        axis=2
    )

    mask_bool = mask1 > 0

    # Exact causal integrity.
    assert not np.any(
        changed & ~mask_bool
    )

    assert np.all(
        hair1[~mask_bool] ==
        clean[~mask_bool]
    )

    results.append(
        {
            "image": image_id,
            "mask_fraction": float(mask_bool.mean()),
            "changed_fraction": float(changed.mean()),
            "changed_outside_mask": int(
                np.sum(changed & ~mask_bool)
            ),
            "deterministic_mask": True,
            "deterministic_image": True
        }
    )

results_df = pd.DataFrame(results)

print("\nSample count:", len(results_df))

print("\nMask fraction:")
print(results_df["mask_fraction"].describe())

print("\nChanged fraction:")
print(results_df["changed_fraction"].describe())

print(
    "\nMaximum changed pixels outside mask:",
    results_df["changed_outside_mask"].max()
)

assert results_df["changed_outside_mask"].max() == 0

# -------------------------------------------------------------------
# Save specification
# -------------------------------------------------------------------
spec = {
    "artifact": "synthetic_hair",
    "generation": "deterministic_OTF",
    "global_seed": GLOBAL_SEED,
    "primary_severity": PRIMARY_SEVERITY,
    "image_size": [224, 224],
    "geometry": "cubic_bezier_border_to_border",
    "width_range": WIDTH_RANGE,
    "seed_formula": (
        "SHA256(global_seed|image_id|severity), "
        "first 64 bits, PCG64"
    ),
    "causal_integrity": (
        "pixels outside binary hair mask remain exactly unchanged"
    ),
    "appearance": (
        "dark synthetic hair with deterministic RGB variation"
    ),
    "full_library_generation": False,
    "test_set_touched": False
}

spec_path = STEP1A_DIR / "step1A_artifact_generator_spec.json"

with open(spec_path, "w") as f:
    json.dump(spec, f, indent=2)

results_path = STEP1A_DIR / "step1A_generator_test_results.csv"

results_df.to_csv(
    results_path,
    index=False
)

print("\n" + "-" * 80)
print("SPEC SAVED:")
print(spec_path)

print("\nTEST RESULTS SAVED:")
print(results_path)

print("\n" + "=" * 80)
print("STEP 1A COMPLETE — GENERATOR TEST PASSED")
print("=" * 80)