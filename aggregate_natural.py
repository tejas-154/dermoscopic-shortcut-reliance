"""Recover the corrected natural-hair sensitivity contrasts from anonymous totals."""
import numpy as np
import pandas as pd

d = pd.read_csv("data/30_models.csv")
counts = pd.read_csv("data/natural_counts.csv")
assert len(d) == 30 and d.model.is_unique and d.model.equals(counts.model)
models = d[["model", "rho", "replicate", "delta_z_hair"]].copy()
strata = []
for group, size, positives in [("low", 2354, 861), ("high", 2359, 991)]:
    assert counts[group + "_n"].eq(size).all()
    assert counts[group + "_positive"].eq(positives).all()
    tp = counts[group + "_true_positive"]
    assert tp.between(0, positives).all() and (tp % 1 == 0).all()
    models["sens_" + group] = tp / positives
    strata.append([group == "high", size, positives, positives / size])
np.testing.assert_allclose(
    (counts.high_true_positive + counts.low_true_positive) / 1852,
    d.sens_clean, rtol=0, atol=1e-12
)
models["difference"] = models.sens_high - models.sens_low
models[["model", "rho", "replicate", "delta_z_hair", "sens_high", "sens_low",
        "difference"]].to_csv("natural_models.csv", index=False)
pd.DataFrame(strata, columns=["coverage", "size", "sum", "mean"]).to_csv(
    "natural_strata.csv", index=False)
print("Reconstructed 30 sensitivity contrasts from 4,713 evaluation images.")
