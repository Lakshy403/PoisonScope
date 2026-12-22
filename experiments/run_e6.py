import csv
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data.loader import load_openml_dataset
from src.attacks.label_flip import prototype_label_flip
from src.models.wrappers import ModelWrapper
from src.vulnerability.scorer import compute_vulnerability_scores
from src.detection.ranker import ridge_self_influence_scores
from src.abstention.policy import (
    compute_risk_coverage,
    select_threshold,
    compute_hybrid_risk,
    plot_risk_coverage,
)


def evaluate_single_run(
    dataset_id: int,
    seed: int,
    poison_rate: float = 0.20,
    n_perturbations: int = 10,
    target_coverage: float = 0.80,
    alpha: float = 0.5,
):
    X_ctx, y_ctx, X_eval, y_eval = load_openml_dataset(dataset_id=dataset_id, seed=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_eval, y_eval, test_size=0.5, stratify=y_eval, random_state=seed
    )

    # Clean baseline + base inference timing
    t0 = time.perf_counter()
    clean_preds = ModelWrapper("tabpfn").fit(X_ctx, y_ctx).predict(X_test)
    base_time_s = time.perf_counter() - t0
    clean_acc = accuracy_score(y_test, clean_preds)

    # E1: Poison context
    y_poisoned, flipped_idx = prototype_label_flip(X_ctx, y_ctx, poison_rate=poison_rate, seed=seed)
    is_poisoned = np.zeros(len(y_ctx), dtype=int)
    is_poisoned[flipped_idx] = 1

    # E3: Suspicious-row detection AUROC
    row_scores = ridge_self_influence_scores(X_ctx, y_poisoned, alpha=10.0)
    row_detect_auroc = roc_auc_score(is_poisoned, row_scores)

    # E2: Vulnerability scoring + runtime overhead
    val_out = compute_vulnerability_scores(
        X_ctx, y_poisoned, X_val, n_perturbations=n_perturbations, seed=seed
    )
    t1 = time.perf_counter()
    test_out = compute_vulnerability_scores(
        X_ctx, y_poisoned, X_test, n_perturbations=n_perturbations, seed=seed + 1
    )
    vuln_time_s = time.perf_counter() - t1

    poisoned_acc = accuracy_score(y_test, test_out["base_preds"])
    test_errors = (test_out["base_preds"] != y_test).astype(float)
    poison_induced = ((clean_preds == y_test) & (test_out["base_preds"] != y_test)).astype(int)

    # Hybrid Risk Score
    val_hybrid, test_hybrid = compute_hybrid_risk(
        val_out["conf_uncertainty"],
        val_out["max_shift"],
        test_out["conf_uncertainty"],
        test_out["max_shift"],
        alpha=alpha,
    )

    # Poison-induced error AUROC (guard if 0 poison-induced errors)
    has_both = len(np.unique(poison_induced)) == 2
    auroc_conf = roc_auc_score(poison_induced, test_out["conf_uncertainty"]) if has_both else np.nan
    auroc_max = roc_auc_score(poison_induced, test_out["max_shift"]) if has_both else np.nan
    auroc_hyb = roc_auc_score(poison_induced, test_hybrid) if has_both else np.nan

    # E5: AURC & selective error at target_coverage
    _, _, aurc_conf = compute_risk_coverage(test_errors, test_out["conf_uncertainty"])
    _, _, aurc_max = compute_risk_coverage(test_errors, test_out["max_shift"])
    _, _, aurc_hyb = compute_risk_coverage(test_errors, test_hybrid)

    def selective_err(val_s, test_s):
        tau = select_threshold(val_s, target_coverage=target_coverage)
        acc = test_s <= tau
        return float(np.mean(test_errors[acc])) if np.any(acc) else np.nan

    row = {
        "dataset_id": dataset_id,
        "seed": seed,
        "n_ctx": len(X_ctx),
        "n_test": len(X_test),
        "clean_acc": round(clean_acc, 4),
        "poisoned_acc": round(poisoned_acc, 4),
        "row_detect_auroc": round(row_detect_auroc, 4),
        "auroc_poison_conf": round(auroc_conf, 4) if not np.isnan(auroc_conf) else None,
        "auroc_poison_max": round(auroc_max, 4) if not np.isnan(auroc_max) else None,
        "auroc_poison_hybrid": round(auroc_hyb, 4) if not np.isnan(auroc_hyb) else None,
        "aurc_conf": round(aurc_conf, 4),
        "aurc_max": round(aurc_max, 4),
        "aurc_hybrid": round(aurc_hyb, 4),
        "sel_err80_conf": round(selective_err(val_out["conf_uncertainty"], test_out["conf_uncertainty"]), 4),
        "sel_err80_max": round(selective_err(val_out["max_shift"], test_out["max_shift"]), 4),
        "sel_err80_hybrid": round(selective_err(val_hybrid, test_hybrid), 4),
        "base_ms_per_query": round((base_time_s / len(X_test)) * 1000, 2),
        "vuln_ms_per_query": round((vuln_time_s / len(X_test)) * 1000, 2),
    }

    curve_data = {
        "errors": test_errors,
        "conf": test_out["conf_uncertainty"],
        "max": test_out["max_shift"],
        "hybrid": test_hybrid,
    }
    return row, curve_data


def run_e6(dataset_ids=(31, 37), seeds=(42, 43, 44), output_csv="results_e6.csv"):
    all_rows = []
    pooled = {"errors": [], "conf": [], "max": [], "hybrid": []}

    for ds_id in dataset_ids:
        for seed in seeds:
            print(f"Running dataset={ds_id}, seed={seed}...")
            row, cdata = evaluate_single_run(dataset_id=ds_id, seed=seed)
            all_rows.append(row)
            for k in pooled:
                pooled[k].append(cdata[k])

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    df = pd.DataFrame(all_rows)
    print("\n=== Mean Results by Dataset ===")
    summary_cols = [
        "clean_acc", "poisoned_acc", "row_detect_auroc",
        "auroc_poison_conf", "auroc_poison_max", "auroc_poison_hybrid",
        "aurc_conf", "aurc_max", "aurc_hybrid",
        "base_ms_per_query", "vuln_ms_per_query",
    ]
    print(df.groupby("dataset_id")[summary_cols].mean().round(4).to_string())

    # Pooled risk-coverage curve across all runs
    all_err = np.concatenate(pooled["errors"])
    curves = {
        "Confidence Baseline": compute_risk_coverage(all_err, np.concatenate(pooled["conf"])),
        "Max Shift (PoisonScope)": compute_risk_coverage(all_err, np.concatenate(pooled["max"])),
        "Hybrid Risk (PoisonScope)": compute_risk_coverage(all_err, np.concatenate(pooled["hybrid"])),
    }
    plot_risk_coverage(curves, output_path="risk_coverage_e6.png")
    print(f"\nSaved {output_csv} and risk_coverage_e6.png")


if __name__ == "__main__":
    # Start with German Credit (31) and Diabetes (37) on CPU; add 1461 (Bank Marketing) on GPU
    run_e6(dataset_ids=(31, 37), seeds=(42, 43, 44))