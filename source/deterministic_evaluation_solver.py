from fractions import Fraction
from hashlib import sha256


def eval_hash_key(seed, condition, lesion_id):
    payload = (
        f"eval-v1|{seed}|{condition}|{lesion_id}"
    ).encode("utf-8")

    return int.from_bytes(
        sha256(payload).digest()[:8],
        byteorder="big"
    )


def reachable_sums(weights):
    """
    Exact subset-sum reachability.

    Input order does not affect the returned set.
    """

    reachable = {0}

    for w in sorted(int(x) for x in weights):
        reachable |= {
            s + w
            for s in tuple(reachable)
        }

    return frozenset(reachable)


def subtype_dp(
    subtype_groups,
    subtype_order,
    target_hair,
    class_total,
    class_hair
):
    """
    Exact DP for subtype allocation.

    Returns:
        J2_c,
        subtype-count vector
    """

    if class_hair == 0:
        return (
            Fraction(0),
            tuple(0 for _ in subtype_order)
        )

    if class_hair == class_total:
        return (
            Fraction(0),
            tuple(
                sum(int(x) for x in subtype_groups[s])
                for s in subtype_order
            )
        )

    states = {
        0: (Fraction(0), tuple())
    }

    for subtype in subtype_order:

        weights = subtype_groups[subtype]

        N_cs = sum(
            int(x)
            for x in weights
        )

        possible_counts = sorted(
            reachable_sums(weights)
        )

        new_states = {}

        for cumulative, (
            old_cost,
            old_prefix
        ) in states.items():

            for H_cs in possible_counts:

                new_total = cumulative + H_cs

                if new_total > target_hair:
                    continue

                contribution = Fraction(
                    (
                        class_total * H_cs
                        - N_cs * class_hair
                    ) ** 2,
                    N_cs
                )

                candidate = (
                    old_cost + contribution,
                    old_prefix + (H_cs,)
                )

                existing = new_states.get(
                    new_total
                )

                if (
                    existing is None
                    or candidate[0] < existing[0]
                    or (
                        candidate[0] == existing[0]
                        and candidate[1] < existing[1]
                    )
                ):
                    new_states[new_total] = candidate

        states = new_states

    if target_hair not in states:
        raise ValueError(
            f"No feasible subtype allocation for "
            f"target={target_hair}"
        )

    Q_c = states[target_hair][0]

    J2_c = Q_c / (
        class_hair
        * (class_total - class_hair)
    )

    return (
        J2_c,
        states[target_hair][1]
    )


def canonical_group_selection(
    lesions,
    target_hair,
    seed,
    condition
):
    """
    Select the lexicographically maximal feasible
    inclusion vector in ascending hash order.
    """

    ordered = sorted(
        [
            {
                "lesion_id": str(x["lesion_id"]),
                "n_images": int(x["n_images"])
            }
            for x in lesions
        ],
        key=lambda x: (
            eval_hash_key(
                seed,
                condition,
                x["lesion_id"]
            ),
            x["lesion_id"]
        )
    )

    suffix = [None] * (
        len(ordered) + 1
    )

    suffix[-1] = frozenset({0})

    for i in range(
        len(ordered) - 1,
        -1,
        -1
    ):
        w = ordered[i]["n_images"]

        suffix[i] = frozenset(
            set(suffix[i + 1])
            |
            {
                w + s
                for s in suffix[i + 1]
            }
        )

    if target_hair not in suffix[0]:
        raise ValueError(
            "Requested target is not reachable "
            "for this group."
        )

    selected = []
    remaining = int(target_hair)

    for i, item in enumerate(ordered):

        w = item["n_images"]

        if (
            remaining >= w
            and
            (remaining - w)
            in suffix[i + 1]
        ):
            selected.append(
                item["lesion_id"]
            )

            remaining -= w

    if remaining != 0:
        raise RuntimeError(
            f"Canonical selection failed; "
            f"remaining={remaining}"
        )

    return selected


def solve_evaluation_assignment(
    lesions,
    condition,
    seed,
    target_hair_count=None
):
    """
    Exact deterministic A1.1 evaluation solver.

    lesions:
        lesion_id
        malignant
        subtype
        n_images

    The function is population-agnostic and therefore
    independently testable on synthetic populations.
    """

    lesions = [
        {
            "lesion_id": str(x["lesion_id"]),
            "malignant": int(x["malignant"]),
            "subtype": str(x["subtype"]),
            "n_images": int(x["n_images"])
        }
        for x in lesions
    ]

    if not lesions:
        raise ValueError(
            "Lesion population is empty."
        )

    lesion_ids = [
        x["lesion_id"]
        for x in lesions
    ]

    if len(lesion_ids) != len(
        set(lesion_ids)
    ):
        raise ValueError(
            "Duplicate lesion IDs detected."
        )

    if any(
        x["n_images"] <= 0
        for x in lesions
    ):
        raise ValueError(
            "Every lesion must have at least "
            "one image."
        )

    if any(
        x["malignant"] not in (0, 1)
        for x in lesions
    ):
        raise ValueError(
            "malignant must be binary."
        )

    N_M = sum(
        x["n_images"]
        for x in lesions
        if x["malignant"] == 1
    )

    N_B = sum(
        x["n_images"]
        for x in lesions
        if x["malignant"] == 0
    )

    N = N_M + N_B

    if N_M == 0 or N_B == 0:
        raise ValueError(
            "Both diagnosis classes must contain "
            "at least one image."
        )

    if target_hair_count is None:
        target_hair_count = N // 2

    if not (
        0 <= target_hair_count <= N
    ):
        raise ValueError(
            "Invalid target hair count."
        )

    # --------------------------------------------------------
    # Exact target probabilities
    # --------------------------------------------------------

    if condition == "reversed":

        p_M = Fraction(0, 1)
        p_B = Fraction(N, 2) / N_B

    elif condition == "matched":

        p_M = Fraction(1, 1)
        p_B = (
            Fraction(N, 2) - N_M
        ) / N_B

    elif condition == "neutral":

        p_M = Fraction(1, 2)
        p_B = Fraction(1, 2)

    else:
        raise ValueError(
            f"Unknown condition: {condition}"
        )

    # --------------------------------------------------------
    # Group lesions by class and subtype
    # --------------------------------------------------------

    class_groups = {
        "M": {},
        "B": {}
    }

    for x in lesions:

        c = (
            "M"
            if x["malignant"] == 1
            else "B"
        )

        class_groups[c].setdefault(
            x["subtype"],
            []
        ).append(x)

    # --------------------------------------------------------
    # Stage A — reachable class counts
    # --------------------------------------------------------

    class_reachable = {}

    for c in ["M", "B"]:

        weights = [
            x["n_images"]
            for subtype in sorted(
                class_groups[c]
            )
            for x in class_groups[c][subtype]
        ]

        class_reachable[c] = (
            reachable_sums(weights)
        )

    candidates = []

    for H_M in sorted(
        class_reachable["M"]
    ):

        H_B = (
            target_hair_count
            - H_M
        )

        if H_B not in class_reachable["B"]:
            continue

        J1 = (
            abs(
                Fraction(H_M, N_M)
                - p_M
            )
            +
            abs(
                Fraction(H_B, N_B)
                - p_B
            )
        )

        candidates.append(
            (J1, H_M, H_B)
        )

    if not candidates:
        raise ValueError(
            "No feasible class-level allocation."
        )

    min_J1 = min(
        x[0]
        for x in candidates
    )

    candidates = [
        x
        for x in candidates
        if x[0] == min_J1
    ]

    # --------------------------------------------------------
    # Stage B — exact subtype DP
    # --------------------------------------------------------

    evaluated = []

    for J1, H_M, H_B in candidates:

        allocations = {}
        total_J2 = Fraction(0)

        for c, H_c in [
            ("M", H_M),
            ("B", H_B)
        ]:

            subtype_order = sorted(
                class_groups[c]
            )

            subtype_groups = {
                s: [
                    x["n_images"]
                    for x in class_groups[c][s]
                ]
                for s in subtype_order
            }

            J2_c, vector = subtype_dp(
                subtype_groups,
                subtype_order,
                H_c,
                N_M if c == "M" else N_B,
                H_c
            )

            allocations[c] = {
                "order": subtype_order,
                "counts": vector
            }

            total_J2 += J2_c

        evaluated.append(
            (
                total_J2,
                H_M,
                allocations
            )
        )

    min_J2 = min(
        x[0]
        for x in evaluated
    )

    evaluated = [
        x
        for x in evaluated
        if x[0] == min_J2
    ]

    # --------------------------------------------------------
    # Stage B tie-breaking
    # --------------------------------------------------------

    evaluated.sort(
        key=lambda x: (
            x[1],
            tuple(
                value
                for c in ["B", "M"]
                for value
                in x[2][c]["counts"]
            )
        )
    )

    best_J2, H_M, allocations = (
        evaluated[0]
    )

    H_B = (
        target_hair_count
        - H_M
    )

    # --------------------------------------------------------
    # Stage C — canonical lesion selection
    # --------------------------------------------------------

    selected_lesions = []

    for c in ["M", "B"]:

        order = allocations[c]["order"]
        counts = allocations[c]["counts"]

        for subtype, target in zip(
            order,
            counts
        ):

            selected = (
                canonical_group_selection(
                    class_groups[c][subtype],
                    target,
                    seed,
                    condition
                )
            )

            selected_lesions.extend(
                selected
            )

    selected_set = set(
        selected_lesions
    )

    # --------------------------------------------------------
    # Final exact assertions
    # --------------------------------------------------------

    realized_H_M = sum(
        x["n_images"]
        for x in lesions
        if (
            x["lesion_id"] in selected_set
            and x["malignant"] == 1
        )
    )

    realized_H_B = sum(
        x["n_images"]
        for x in lesions
        if (
            x["lesion_id"] in selected_set
            and x["malignant"] == 0
        )
    )

    if realized_H_M != H_M:
        raise RuntimeError(
            "Realized malignant count does not "
            "match optimized count."
        )

    if realized_H_B != H_B:
        raise RuntimeError(
            "Realized benign count does not "
            "match optimized count."
        )

    if (
        realized_H_M
        + realized_H_B
        != target_hair_count
    ):
        raise RuntimeError(
            "Realized total hair count mismatch."
        )

    return {
        "selected_lesions": sorted(
            selected_set
        ),
        "realized": {
            "condition": condition,
            "H_M": realized_H_M,
            "H_B": realized_H_B,
            "total_hair": (
                realized_H_M
                + realized_H_B
            ),
            "overall_prevalence": Fraction(
                realized_H_M
                + realized_H_B,
                N
            ),
            "P_H_given_M": Fraction(
                realized_H_M,
                N_M
            ),
            "P_H_given_B": Fraction(
                realized_H_B,
                N_B
            ),
            "J1": min_J1,
            "J2": best_J2
        },
        "H_M": H_M,
        "H_B": H_B,
        "J1": min_J1,
        "J2": best_J2
    }
