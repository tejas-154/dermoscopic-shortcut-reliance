"""Frozen analysis code - ISIC 2019 synthetic-hair dose-response study (A1 analysis-code freeze).

Pure numpy / scipy, except the three torch helpers at the bottom (torch is imported lazily inside them).
Conventions (all locked):
  z = z_malignant - z_benign          prediction = malignant  <=>  z >= 0   (probability >= 0.5)
  delta_z_hair = mean_i [ z(hair_i) - z(clean_i) ]  (per trained model, over all evaluation images)
  D = BA(clean) - BA(reversed)
"""
import hashlib
import numpy as np
from scipy import stats
from scipy.special import expit

MASTER_SEED = 20260919
RHO_LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
ALPHA = 0.05
N_PERM = 100_000
PRIMARY_PERM_SEED = 20260919
IG_STEPS = 50
IG_RETRY_STEPS = 100
IG_SIGMA = 10.0
IG_TOL_REL = 0.05
IG_TAU_ABS = 0.05
XAI_EPS = 1e-8
ANALYSIS_CODE_VERSION = "1.0"


def derive_seed(master, purpose, rho="", rep="", ident=""):
    rho_s = f"{rho:.1f}" if isinstance(rho, float) else str(rho)
    return int.from_bytes(hashlib.sha256(f"{master}|{purpose}|{rho_s}|{rep}|{ident}".encode()).digest()[:8], "big")


# ------------------------------------------------------------------ per-model endpoints
def predictions(z):
    return (np.asarray(z, dtype=float) >= 0.0).astype(int)


def sens_spec(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    return float(np.mean(pred[y == 1] == 1)), float(np.mean(pred[y == 0] == 0))


def balanced_accuracy(y_true, y_pred):
    s, p = sens_spec(y_true, y_pred)
    return 0.5 * (s + p)


def auroc(y_true, score):
    y = np.asarray(y_true); s = np.asarray(score, dtype=float)
    r = stats.rankdata(s)
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def model_endpoints(y, z_clean, z_hair, z_reversed, z_matched, z_neutral):
    y = np.asarray(y)
    zc = np.asarray(z_clean, dtype=float); zh = np.asarray(z_hair, dtype=float)
    dz = zh - zc
    pc, ph = predictions(zc), predictions(zh)
    out = {
        "delta_z_hair": float(dz.mean()),
        "sd_z_clean": float(np.std(zc, ddof=1)),
        "delta_z_norm": float(dz.mean() / np.std(zc, ddof=1)),
        "delta_p": float((expit(zh) - expit(zc)).mean()),
        "flip_fraction": float(np.mean(pc != ph)),
        "flip_benign_to_malignant": float(np.mean((pc == 0) & (ph == 1))),
        "flip_malignant_to_benign": float(np.mean((pc == 1) & (ph == 0))),
    }
    for name, z in (("clean", zc), ("reversed", z_reversed), ("matched", z_matched), ("neutral", z_neutral)):
        z = np.asarray(z, dtype=float)
        s, p = sens_spec(y, predictions(z))
        out[f"BA_{name}"] = 0.5 * (s + p)
        out[f"sens_{name}"] = s
        out[f"spec_{name}"] = p
        out[f"AUROC_{name}"] = auroc(y, z)
    out["D"] = out["BA_clean"] - out["BA_reversed"]
    out["D_AUROC"] = out["AUROC_clean"] - out["AUROC_reversed"]
    out["BA_neutral_minus_reversed"] = out["BA_neutral"] - out["BA_reversed"]
    return out


# ------------------------------------------------------------------ inference across models
def permutation_spearman(rho_values, endpoint_values, n_perm=N_PERM, seed=PRIMARY_PERM_SEED):
    """Two-sided Monte Carlo permutation Spearman test. p = (exceedances + 1) / (n_perm + 1)."""
    rho_values = np.asarray(rho_values, dtype=float)
    endpoint_values = np.asarray(endpoint_values, dtype=float)
    if np.ptp(endpoint_values) == 0 or np.ptp(rho_values) == 0:
        return float("nan"), 1.0
    observed, _ = stats.spearmanr(rho_values, endpoint_values)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        perm, _ = stats.spearmanr(rng.permutation(rho_values), endpoint_values)
        if abs(perm) >= abs(observed):
            hits += 1
    return float(observed), float((hits + 1) / (n_perm + 1))


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float); m = len(p)
    order = np.argsort(p, kind="stable"); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def welch_ci(a, b, conf=0.95):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    diff = float(a.mean() - b.mean())
    if va + vb == 0:
        return diff, diff, diff, float("nan")
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    t = stats.t.ppf(0.5 + conf / 2.0, df)
    se = np.sqrt(va + vb)
    return diff, float(diff - t * se), float(diff + t * se), float(df)


def churn_reference(clean_predictions_rho0):
    """R = median over the ten unordered pairs of rho=0 replicates of the fraction of clean evaluation
    images on which the two models' predicted classes disagree. Input: array (5, n_images) of 0/1 predictions."""
    P = np.asarray(clean_predictions_rho0)
    d = [float(np.mean(P[i] != P[j])) for i in range(len(P)) for j in range(i + 1, len(P))]
    assert len(d) == 10
    return float(np.median(d))


def case_F(flip_rho1, flip_rho0, R):
    C, lo, hi, df = welch_ci(flip_rho1, flip_rho0, 0.95)
    within = (lo > -R) and (hi < R)
    return {
        "C": C, "ci95": [lo, hi], "welch_df": df, "R": float(R),
        "classification": "no association-induced change larger than seed-to-seed retraining variability was detected"
                          if within else "inconclusive",
        "interval_excludes_zero": bool(lo > 0 or hi < 0),
        "absence_of_effect_claim": False,
    }


def primary_analysis(df, n_perm=N_PERM, R=None):
    """df: one row per trained model with columns rho, replicate, delta_z_hair, D (+ optional secondary columns)."""
    assert len(df) == 30 and sorted(df["rho"].unique()) == list(RHO_LEVELS)
    res = {}
    r1, p1 = permutation_spearman(df["rho"], df["delta_z_hair"], n_perm, PRIMARY_PERM_SEED)
    r2, p2 = permutation_spearman(df["rho"], df["D"], n_perm, derive_seed(MASTER_SEED, "perm-reversed-ba-v1"))
    adj = holm_adjust([p1, p2])
    res["confirmatory"] = {
        "H1_delta_z_hair": {"spearman": r1, "p_raw": p1, "p_holm": float(adj[0]), "reject": bool(adj[0] <= ALPHA)},
        "H2_reversed_BA_degradation_D": {"spearman": r2, "p_raw": p2, "p_holm": float(adj[1]), "reject": bool(adj[1] <= ALPHA)},
        "alpha": ALPHA, "multiplicity": "Holm over {H1, H2}",
    }
    sec = {}
    for col in ("delta_z_norm", "delta_p", "flip_fraction", "AUROC_reversed", "D_AUROC", "BA_neutral_minus_reversed", "xai_enrichment"):
        if col in df.columns:
            r, p = permutation_spearman(df["rho"], df[col], n_perm, derive_seed(MASTER_SEED, "perm-secondary-v1", ident=col))
            sec[col] = {"spearman": r, "p_raw_descriptive": p}
    res["secondary_descriptive"] = sec
    contrasts = {}
    for col in ("delta_z_hair", "D", "flip_fraction", "delta_z_norm", "delta_p"):
        if col in df.columns:
            d, lo, hi, dof = welch_ci(df.loc[df.rho == 1.0, col], df.loc[df.rho == 0.0, col])
            contrasts[col] = {"rho1_minus_rho0": d, "ci95": [lo, hi], "welch_df": dof}
    res["rho1_minus_rho0_descriptive"] = contrasts
    if (not res["confirmatory"]["H1_delta_z_hair"]["reject"]) and R is not None and "flip_fraction" in df.columns:
        res["case_F"] = case_F(df.loc[df.rho == 1.0, "flip_fraction"], df.loc[df.rho == 0.0, "flip_fraction"], R)
    return res


# ------------------------------------------------------------------ torch helpers (lazy import)
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def extract_condition_logits(model, clean, hair, rows, hair_flags, device, batch=256):
    """z = z_M - z_B for evaluation rows; sample i uses the hair array where hair_flags[i]==1, else the clean array."""
    import torch
    mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)
    rows = np.asarray(rows); flags = np.asarray(hair_flags).astype(bool)
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            r = rows[i:i + batch]; f = flags[i:i + batch]
            arr = np.where(f[:, None, None, None], hair[r], clean[r])
            x = torch.from_numpy(np.ascontiguousarray(arr)).to(device).permute(0, 3, 1, 2).float() / 255.0
            lg = model((x - mean) / std)
            out.append((lg[:, 1] - lg[:, 0]).double().cpu().numpy())
    return np.concatenate(out)


def ig_enrichment(model, hair_u8, mask_bool, device, steps=IG_STEPS, retry_steps=IG_RETRY_STEPS,
                  sigma=IG_SIGMA, chunk=25):
    """Integrated Gradients on ONE hair-inserted image (uint8 HxWx3), target z = z_M - z_B, blurred baseline.
    Returns per-image dict: enrichment (nan if undefined), completeness error, steps used, flags."""
    import math
    import torch
    import torchvision.transforms.functional as TF
    mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)
    model.eval()
    x = torch.from_numpy(np.ascontiguousarray(hair_u8)).to(device).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    k = 2 * int(math.ceil(3 * sigma)) + 1
    base = TF.gaussian_blur(x, kernel_size=[k, k], sigma=[sigma, sigma])
    xn, bn = (x - mean) / std, (base - mean) / std
    m = torch.from_numpy(np.ascontiguousarray(mask_bool)).to(device).bool()

    def zf(t):
        o = model(t)
        return o[:, 1] - o[:, 0]

    def run(n):
        acc = torch.zeros_like(xn)
        alphas = torch.arange(1, n + 1, device=device, dtype=torch.float32) / n
        for s in range(0, n, chunk):
            a = alphas[s:s + chunk].view(-1, 1, 1, 1)
            pts = (bn + a * (xn - bn)).requires_grad_(True)
            g = torch.autograd.grad(zf(pts).sum(), pts)[0]
            acc += g.sum(0, keepdim=True)
        ig = (xn - bn) * acc / n
        with torch.no_grad():
            delta = float((zf(xn) - zf(bn)).item())
        return ig, delta, abs(float(ig.sum().item()) - delta)

    ig, delta, err = run(steps); used = steps
    tol = max(IG_TOL_REL * abs(delta), IG_TAU_ABS)
    if err > tol:
        ig, delta, err = run(retry_steps); used = retry_steps
    a = ig.abs().sum(1)[0]
    total = float(a.sum().item())
    area_frac = float(m.float().mean().item())
    undefined = (total <= XAI_EPS) or (area_frac == 0.0)
    enrichment = float("nan") if undefined else float((a[m].sum().item() / total) / area_frac)
    signed_in = float(ig.sum(1)[0][m].sum().item())
    return {"enrichment": enrichment, "undefined": bool(undefined), "completeness_error": err, "delta": delta,
            "tolerance": tol, "steps_used": used, "completeness_failed": bool(err > tol),
            "signed_attribution_inside_mask": signed_in, "mask_area_fraction": area_frac}
