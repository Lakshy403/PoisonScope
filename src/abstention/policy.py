import numpy as np
import matplotlib.pyplot as plt


def compute_risk_coverage(errors: np.ndarray, risk_scores: np.ndarray):
    """
    Sort queries from lowest risk_score (most certain) to highest (most vulnerable).
    Returns coverage array, risk (error rate on accepted queries) array, and AURC.
    """
    order = np.argsort(risk_scores)
    sorted_errors = errors[order]
    n = len(sorted_errors)

    coverages = np.arange(1, n + 1) / n
    risks = np.cumsum(sorted_errors) / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risks, coverages))
    return coverages, risks, aurc

def compute_hybrid_risk(
    val_conf: np.ndarray,
    val_vuln: np.ndarray,
    test_conf: np.ndarray,
    test_vuln: np.ndarray,
    alpha: float = 0.5,
):
    """Combine normalized confidence uncertainty and perturbation vulnerability."""
    eps = 1e-12
    c_min, c_max = val_conf.min(), val_conf.max()
    v_min, v_max = val_vuln.min(), val_vuln.max()

    val_c_norm = (val_conf - c_min) / (c_max - c_min + eps)
    val_v_norm = (val_vuln - v_min) / (v_max - v_min + eps)
    test_c_norm = (test_conf - c_min) / (c_max - c_min + eps)
    test_v_norm = (test_vuln - v_min) / (v_max - v_min + eps)

    val_hybrid = (1.0 - alpha) * val_c_norm + alpha * val_v_norm
    test_hybrid = (1.0 - alpha) * test_c_norm + alpha * test_v_norm
    return val_hybrid, test_hybrid


def select_threshold(val_scores: np.ndarray, target_coverage: float = 0.80) -> float:
    """Pick threshold tau on validation scores to answer target_coverage of queries."""
    return float(np.quantile(val_scores, target_coverage))


def plot_risk_coverage(curves: dict, output_path: str = "risk_coverage_e5.png"):
    plt.figure(figsize=(7, 5))
    for label, (cov, risk, aurc) in curves.items():
        # Start plotting from 20% coverage to avoid noisy small-sample spikes
        mask = cov >= 0.20
        plt.plot(cov[mask] * 100, risk[mask] * 100, label=f"{label} (AURC={aurc:.4f})", linewidth=2)

    plt.xlabel("Coverage (% of queries answered)")
    plt.ylabel("Selective Risk (% error on answered queries)")
    plt.title("Risk–Coverage Curve Under 20% Prototype Poisoning")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()