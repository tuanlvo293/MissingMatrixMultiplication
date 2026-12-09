import csv
from pathlib import Path
import numpy as np
from mmm import MMMConfig, mmm_multiply

R, D, S = 16, 256, 16
DISTRIBUTIONS = ("gaussian", "t5", "mixture", "skewed", "laplace")
MISSING_RATES = (0.2, 0.3, 0.5, 0.7)
SEEDS = range(10)
DEPENDENCE = 0.75


def _standardize(x):
    return (x - x.mean(axis=0, keepdims=True)) / np.maximum(x.std(axis=0, keepdims=True), 1e-8)


def generate_pair(r, d, s, rng, distribution, dependence=DEPENDENCE, mean_scale=0.7):
    load_a = rng.uniform(0.4, 1.0, size=r) * np.sqrt(dependence)
    load_b = rng.uniform(0.4, 1.0, size=s) * np.sqrt(dependence)
    mu_a, mu_b = rng.normal(scale=mean_scale, size=r), rng.normal(scale=mean_scale, size=s)
    shared = rng.normal(size=d)
    noise_a, noise_b = rng.normal(size=(d, r)), rng.normal(size=(d, s))
    if distribution == "gaussian":
        base_a = shared[:, None] * load_a + noise_a * np.sqrt(1.0 - load_a**2)
        base_b = shared[:, None] * load_b + noise_b * np.sqrt(1.0 - load_b**2)
    elif distribution == "t5":
        scale = np.sqrt(3.0 / rng.chisquare(df=5, size=d))[:, None]
        base_a = (shared[:, None] * load_a + noise_a * np.sqrt(1.0 - load_a**2)) * scale
        base_b = (shared[:, None] * load_b + noise_b * np.sqrt(1.0 - load_b**2)) * scale
    elif distribution == "mixture":
        shifted = shared + 1.5 * rng.choice([-1.0, 1.0], size=d, p=[0.55, 0.45])
        base_a = _standardize(shifted[:, None] * load_a + noise_a * np.sqrt(1.0 - load_a**2))
        base_b = _standardize(shifted[:, None] * load_b + noise_b * np.sqrt(1.0 - load_b**2))
    elif distribution == "skewed":
        latent = _standardize(np.exp(0.7 * shared)[:, None])[:, 0]
        base_a = latent[:, None] * load_a + noise_a * np.sqrt(1.0 - load_a**2)
        base_b = latent[:, None] * load_b + noise_b * np.sqrt(1.0 - load_b**2)
    elif distribution == "laplace":
        latent = rng.laplace(size=d) / np.sqrt(2.0)
        noise_a, noise_b = rng.laplace(size=(d, r)) / np.sqrt(2.0), rng.laplace(size=(d, s)) / np.sqrt(2.0)
        base_a = latent[:, None] * load_a + noise_a * np.sqrt(1.0 - load_a**2)
        base_b = latent[:, None] * load_b + noise_b * np.sqrt(1.0 - load_b**2)
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    return (base_a + mu_a).T, base_b + mu_b


def _enforce_minimum(mask, rng, axis, minimum=2):
    mask = mask.copy()
    length = mask.shape[0] if axis == 0 else mask.shape[1]
    for i in range(mask.shape[1 - axis]):
        values = mask[:, i] if axis == 0 else mask[i]
        missing = minimum - int(values.sum())
        if missing > 0:
            choices = np.flatnonzero(~values)
            chosen = rng.choice(choices, size=min(missing, choices.size), replace=False)
            if axis == 0:
                mask[chosen, i] = True
            else:
                mask[i, chosen] = True
    return mask


def mcar_mask(shape, missing_rate, rng):
    mask = rng.random(shape) >= missing_rate
    mask = _enforce_minimum(mask, rng, axis=1)
    return _enforce_minimum(mask, rng, axis=0)


def relative_frobenius(estimate, target):
    return float(np.linalg.norm(estimate - target, ord="fro") / max(np.linalg.norm(target, ord="fro"), 1e-12))


def run(output_dir="results"):
    rows = []
    config = MMMConfig(lambda_tau=10.0)
    for seed in SEEDS:
        for distribution in DISTRIBUTIONS:
            rng = np.random.default_rng(seed)
            a, b = generate_pair(R, D, S, rng, distribution)
            target = a @ b
            for missing_rate in MISSING_RATES:
                mask_a = mcar_mask(a.shape, missing_rate, rng)
                mask_b = mcar_mask(b.shape, missing_rate, rng)
                a_obs, b_obs = np.where(mask_a, a, np.nan), np.where(mask_b, b, np.nan)
                estimate = mmm_multiply(a_obs, b_obs, mask_a, mask_b, config)
                rows.append({"seed": seed, "distribution": distribution, "missing_rate": missing_rate, "relative_error": relative_frobenius(estimate, target)})

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "raw.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    summary = []
    for distribution in DISTRIBUTIONS:
        for missing_rate in MISSING_RATES:
            values = np.array([r["relative_error"] for r in rows if r["distribution"] == distribution and r["missing_rate"] == missing_rate])
            summary.append({"distribution": distribution, "missing_rate": missing_rate, "mean_relative_error": values.mean(), "std_relative_error": values.std(ddof=1)})
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader(); writer.writerows(summary)
    for row in summary:
        print(f'{row["distribution"]:8s} missing={row["missing_rate"]:.1f}  error={row["mean_relative_error"]:.3f} +/- {row["std_relative_error"]:.3f}')


if __name__ == "__main__":
    run()
