import hashlib
import numpy as np
from scipy import ndimage


MDCA_VERSION = "MDCA-v1.1"
MASTER_SEED = 20260919

SIZE = 224
CANDIDATE_COUNT = 32

CENTER_MARGIN = 25

AXIS_SCALE_MIN = 0.85
AXIS_SCALE_MAX = 1.15

BOUNDARY_NOISE_STD = 0.08

GEOMETRY_PURPOSE = "T1.5-MDCA-geometry-v1"
APPEARANCE_PURPOSE = "T1.5-MDCA-appearance-v1"


def derive_seed(*parts):
    """
    SHA256-based deterministic seed derivation.

    Seed = first 8 bytes, big-endian integer.
    """
    message = "|".join(
        str(part)
        for part in parts
    ).encode("utf-8")

    digest = hashlib.sha256(
        message
    ).digest()

    return int.from_bytes(
        digest[:8],
        "big"
    )


def geometry_seed(
    master_seed,
    rho,
    replicate,
    image_id,
    candidate_index
):
    return derive_seed(
        master_seed,
        GEOMETRY_PURPOSE,
        rho,
        replicate,
        image_id,
        candidate_index
    )


def appearance_seed(
    master_seed,
    rho,
    replicate,
    image_id
):
    return derive_seed(
        master_seed,
        APPEARANCE_PURPOSE,
        rho,
        replicate,
        image_id
    )


def _exact_area_correct(
    mask,
    target_area,
    rng
):

    target_area = int(target_area)

    if target_area < 1:
        raise RuntimeError(
            "MDCA target area must be >= 1."
        )

    mask = np.asarray(
        mask,
        dtype=bool
    )

    current_area = int(
        mask.sum()
    )

    if current_area == target_area:
        return mask

    if current_area > target_area:

        coords = np.argwhere(
            mask
        )

        keep = rng.choice(
            len(coords),
            size=target_area,
            replace=False
        )

        corrected = np.zeros_like(
            mask,
            dtype=bool
        )

        selected = coords[keep]

        corrected[
            selected[:, 0],
            selected[:, 1]
        ] = True

        return corrected

    # current_area < target_area
    while int(mask.sum()) < target_area:

        before = int(
            mask.sum()
        )

        dilated = ndimage.binary_dilation(
            mask,
            structure=np.ones(
                (3, 3),
                dtype=bool
            )
        )

        candidates = np.argwhere(
            dilated & ~mask
        )

        if len(candidates) == 0:
            raise RuntimeError(
                "Unable to reach exact MDCA target area."
            )

        needed = (
            target_area -
            int(mask.sum())
        )

        if len(candidates) > needed:

            selected = rng.choice(
                len(candidates),
                size=needed,
                replace=False
            )

            candidates = candidates[
                selected
            ]

        mask[
            candidates[:, 0],
            candidates[:, 1]
        ] = True

        after = int(
            mask.sum()
        )

        if after <= before:
            raise RuntimeError(
                "MDCA area correction made no progress."
            )

    return mask


def _candidate_blob(
    target_area,
    rng,
    size=SIZE
):

    if target_area < 1:
        raise RuntimeError(
            "Invalid MDCA target area."
        )

    # -------------------------------------------------------------
    # Deterministic compact center
    # -------------------------------------------------------------

    cx = int(
        rng.integers(
            CENTER_MARGIN,
            size - CENTER_MARGIN
        )
    )

    cy = int(
        rng.integers(
            CENTER_MARGIN,
            size - CENTER_MARGIN
        )
    )

    radius = max(
        1.0,
        np.sqrt(
            target_area / np.pi
        )
    )

    yy, xx = np.ogrid[
        :size,
        :size
    ]

    ax = (
        radius *
        rng.uniform(
            AXIS_SCALE_MIN,
            AXIS_SCALE_MAX
        )
    )

    ay = (
        radius *
        rng.uniform(
            AXIS_SCALE_MIN,
            AXIS_SCALE_MAX
        )
    )

    theta = rng.uniform(
        0,
        2 * np.pi
    )

    xr = (
        (xx - cx) * np.cos(theta)
        +
        (yy - cy) * np.sin(theta)
    )

    yr = (
        -(xx - cx) * np.sin(theta)
        +
        (yy - cy) * np.cos(theta)
    )

    radial = np.sqrt(
        (xr / max(ax, 1e-6)) ** 2
        +
        (yr / max(ay, 1e-6)) ** 2
    )

    mask = (
        radial <= 1.0
    )

    boundary_noise = rng.normal(
        0,
        BOUNDARY_NOISE_STD,
        size=(size, size)
    )

    mask = (
        mask &
        (
            radial <=
            (1.0 + boundary_noise)
        )
    )

    mask = mask.astype(
        bool
    )

    mask = _exact_area_correct(
        mask,
        target_area,
        rng
    )

    return mask


def _border_contact(mask):

    mask = np.asarray(
        mask,
        dtype=bool
    )

    return bool(
        mask[0].any()
        or
        mask[-1].any()
        or
        mask[:, 0].any()
        or
        mask[:, -1].any()
    )


def _binary_mask(mask):

    values = np.unique(
        np.asarray(mask)
    )

    return (
        len(values) <= 2
        and
        set(
            values.tolist()
        ).issubset({False, True})
    )




def _component_count(mask):

    mask = np.asarray(
        mask,
        dtype=bool
    )

    _, count = ndimage.label(
        mask,
        structure=np.ones(
            (3, 3),
            dtype=np.uint8
        )
    )

    return int(count)


def _luma(rgb):

    rgb = np.asarray(
        rgb,
        dtype=np.float32
    )

    return (
        0.299 * rgb[..., 0]
        +
        0.587 * rgb[..., 1]
        +
        0.114 * rgb[..., 2]
    )


def _candidate_score(
    clean_luma,
    hair_mask,
    control_mask,
    hair_clean_luma,
    hair_artifact_luma,
    hair_luma_drop,
    artifact_rgb
):

    control_clean_luma = float(
        clean_luma[
            control_mask
        ].mean()
    )

    simulated_artifact_luma = float(
        _luma(
            np.asarray(
                artifact_rgb,
                dtype=np.float32
            )
        )
    )

    resulting_drop = (
        control_clean_luma
        -
        simulated_artifact_luma
    )

    drop_error = abs(
        resulting_drop
        -
        hair_luma_drop
    )

    clean_luminance_error = abs(
        control_clean_luma
        -
        hair_clean_luma
    )

    artifact_luminance_error = abs(
        simulated_artifact_luma
        -
        hair_artifact_luma
    )

    intersection = np.logical_and(
        hair_mask,
        control_mask
    ).sum()

    union = np.logical_or(
        hair_mask,
        control_mask
    ).sum()

    iou = (
        float(intersection / union)
        if union > 0
        else 0.0
    )

    score = (
        drop_error
        +
        0.25 * clean_luminance_error
        +
        0.25 * artifact_luminance_error
        +
        50.0 * iou
    )

    return {
        "score": float(score),
        "drop_error": float(drop_error),
        "clean_luminance_error":
            float(clean_luminance_error),
        "artifact_luminance_error":
            float(artifact_luminance_error),
        "iou": float(iou),
        "control_clean_luma":
            float(control_clean_luma),
        "control_artifact_luma":
            float(simulated_artifact_luma),
        "control_luma_drop":
            float(resulting_drop)
    }


def generate_mdca_mask(
    image_id,
    rho,
    replicate,
    target_area,
    hair_mask,
    clean_luma,
    hair_clean_luma,
    hair_artifact_luma,
    hair_luma_drop,
    artifact_rgb,
    master_seed=MASTER_SEED
):

    if clean_luma.shape != (
        SIZE,
        SIZE
    ):
        raise RuntimeError(
            "clean_luma must be 224x224."
        )

    hair_mask = np.asarray(
        hair_mask,
        dtype=bool
    )

    if hair_mask.shape != (
        SIZE,
        SIZE
    ):
        raise RuntimeError(
            "hair_mask must be 224x224."
        )

    target_area = int(
        target_area
    )

    candidates = []

    for candidate_index in range(
        CANDIDATE_COUNT
    ):

        seed = geometry_seed(
            master_seed,
            rho,
            replicate,
            image_id,
            candidate_index
        )

        rng = np.random.default_rng(
            seed
        )

        candidate = _candidate_blob(
            target_area,
            rng,
            SIZE
        )

        # ---------------------------------------------------------
        # Required validity checks
        # ---------------------------------------------------------

        if candidate.shape != (
            SIZE,
            SIZE
        ):
            continue

        if not _binary_mask(
            candidate
        ):
            continue

        if int(
            candidate.sum()
        ) != target_area:
            continue

        if _border_contact(
            candidate
        ):
            continue

        # ---------------------------------------------------------
        # Require one connected compact artifact.
        # Fragmented candidates are rejected before scoring.
        # ---------------------------------------------------------

        if _component_count(candidate) != 1:
            continue

        candidates.append(
            (
                candidate_index,
                candidate
            )
        )

    if len(candidates) == 0:
        raise RuntimeError(
            "MDCA HARD FAILURE: "
            "no valid candidate."
        )

    # -------------------------------------------------------------
    # Score every valid candidate.
    # -------------------------------------------------------------

    scored = []

    for candidate_index, candidate in candidates:

        metrics = _candidate_score(
            clean_luma,
            hair_mask,
            candidate,
            hair_clean_luma,
            hair_artifact_luma,
            hair_luma_drop,
            artifact_rgb
        )

        scored.append(
            (
                metrics["score"],
                candidate_index,
                candidate,
                metrics
            )
        )

    # Python tuple ordering gives deterministic candidate-index
    # tie-breaking after score.
    scored.sort(
        key=lambda x: (
            x[0],
            x[1]
        )
    )

    _, selected_index, selected_mask, metrics = scored[0]

    return {
        "mask": selected_mask,
        "candidate_index":
            int(selected_index),
        "metrics":
            metrics
    }


def apply_mdca(
    image,
    mask,
    artifact_rgb
):

    image = np.asarray(
        image
    ).copy()

    mask = np.asarray(
        mask,
        dtype=bool
    )

    if image.shape[:2] != (
        SIZE,
        SIZE
    ):
        raise RuntimeError(
            "image must be 224x224."
        )

    before = image.copy()

    rgb = np.clip(
        np.asarray(
            artifact_rgb,
            dtype=np.float32
        ),
        0,
        255
    )

    rgb = np.rint(
        rgb
    ).astype(
        np.uint8
    )

    image[
        mask
    ] = rgb

    # Integrity check:
    outside = ~mask

    if not np.array_equal(
        before[outside],
        image[outside]
    ):
        raise RuntimeError(
            "MDCA HARD FAILURE: "
            "pixels outside mask changed."
        )

    return image
