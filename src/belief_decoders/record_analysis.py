"""Post-hoc checks for saved records; never a decoder or training rerun."""

from __future__ import annotations

import itertools
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence


def whole_shots(rate: float, n_shots: int) -> int:
    """Recover an integer count from a sufficiently precise saved error rate."""
    value = rate * n_shots
    count = round(value)
    if not math.isclose(value, count, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Saved rate does not resolve to a unique integer shot count")
    return count


def discordance_counts(
    n_shots: int, agreement: float, target_ler: float, comparator_ler: float
) -> dict[str, int]:
    """Check a paired decoder table; impossible saved summaries raise an error."""
    n_agree = whole_shots(agreement, n_shots)
    e_target = whole_shots(target_ler, n_shots)
    e_comparator = whole_shots(comparator_ler, n_shots)
    n_discordant = n_shots - n_agree
    both_wrong = e_target + e_comparator - n_discordant
    if both_wrong % 2:
        raise ValueError("Impossible paired prediction contingency table: parity")
    both_wrong //= 2
    target_only = e_target - both_wrong
    comparator_only = e_comparator - both_wrong
    if min(n_agree, n_discordant, both_wrong, target_only, comparator_only) < 0:
        raise ValueError("Impossible paired prediction contingency table")
    assert both_wrong + target_only + comparator_only + n_agree - both_wrong == n_shots
    return {"n_shots": n_shots, "agree": n_agree, "discordant": n_discordant,
            "both_correct": n_agree - both_wrong, "both_wrong": both_wrong,
            "target_only": target_only, "comparator_only": comparator_only}


def exact_balanced_sign_test(n_nonzero: int, n_positive: int) -> dict[str, int | float]:
    """Exact equal-probability sign diagnostic, not a device randomization test."""
    if not 0 <= n_positive <= n_nonzero or n_nonzero < 1:
        raise ValueError("Invalid nonzero and positive cluster counts")
    upper = sum(math.comb(n_nonzero, k) for k in range(n_positive, n_nonzero + 1)) / 2 ** n_nonzero
    return {"n_nonzero": n_nonzero, "n_positive": n_positive,
            "one_sided_p": upper, "two_sided_p": min(1.0, 2.0 * upper)}


def saved_stage1_decision_disagreements(
    records: Sequence[Mapping[str, float]],
) -> dict[str, object]:
    """Recover decision disagreements from full-precision saved model summaries.

    These are output disagreements with exact counterfactual decisions, not
    directed sign changes. Contrast-pair selection is a separate imposed filter.
    """
    if not records:
        raise ValueError("At least one saved decision summary is required")
    weak_fractions = [1.0 - float(row["matched_bayes_agreement"]) for row in records]
    contrast_fractions = [1.0 - float(row["contrast_counterfactual_agreement"]) for row in records]
    if any(not 0.0 <= fraction <= 1.0 for fraction in weak_fractions + contrast_fractions):
        raise ValueError("Saved decision fractions must lie between zero and one")
    counts = []
    for row, fraction in zip(records, contrast_fractions, strict=True):
        n_pairs = int(row["n_contrast_pairs"])
        if n_pairs <= 0:
            raise ValueError("Saved pair counts must be positive")
        count = n_pairs * fraction
        if not math.isclose(count, round(count), rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("Saved agreement and pair count do not resolve to an integer")
        counts.append(round(count))
    n_contrast_pairs = sum(int(row["n_contrast_pairs"]) for row in records)
    n_contrast_disagreements = sum(counts)
    exact_changes = sum(int(row["n_contrast_0to1"]) + int(row["n_contrast_1to0"]) for row in records)
    if exact_changes != n_contrast_pairs:
        raise ValueError("Contrast selection must change every exact counterfactual decision")
    return {
        "n_seeds": len(records),
        "weak_mean_of_seed_fractions": statistics.fmean(weak_fractions),
        "weak_selector": "Arithmetic mean of one minus matched_bayes_agreement over saved seeds; no weak count identities survive",
        "contrast_disagreement_counts": counts,
        "n_contrast_pairs": n_contrast_pairs,
        "n_contrast_disagreements": n_contrast_disagreements,
        "contrast_pooled_fraction": n_contrast_disagreements / n_contrast_pairs,
        "contrast_mean_of_seed_fractions": statistics.fmean(contrast_fractions),
        "contrast_selector": "Recovered integer disagreements divided by pooled n_contrast_pairs, with the five-seed arithmetic mean given separately",
        "exact_decision_change_from_selection": exact_changes / n_contrast_pairs,
        "interpretation": "Model-output disagreement with an exact counterfactual decision, never a directed model sign-flip rate",
    }


def paired_net_cluster_comparison(
    records: Iterable[Mapping[str, float | str]], *, t_critical: float
) -> dict[str, object]:
    """Derive signed net error differences from paired marginals within patches.

    This does not reconstruct missing shot-level discordance counts. The exact
    sign-flip null additionally assumes symmetry of cluster effects about zero.
    """
    clusters: dict[str, list[Mapping[str, float | str]]] = defaultdict(list)
    for record in records:
        clusters[str(record["cluster"])].append(record)
    if len(clusters) < 2:
        raise ValueError("At least two clusters are required")
    rows = []
    for name, group in sorted(clusters.items()):
        net = sum(int(record["net_target_errors_avoided"]) for record in group)
        n_shots = sum(int(record["n_shots"]) for record in group)
        rows.append({"cluster": name, "n_datasets": len(group), "n_shots": n_shots,
                     "net_target_errors_avoided": net,
                     "net_errors_avoided_per_100k": 100000.0 * net / n_shots})
    effects = [float(row["net_errors_avoided_per_100k"]) for row in rows]
    mean, sd = statistics.fmean(effects), statistics.stdev(effects)
    if len(rows) <= 20:
        signs = list(itertools.product((-1.0, 1.0), repeat=len(effects)))
        observed = sum(effects)
        extreme = sum(
            abs(sum(s * value for s, value in zip(sign, effects, strict=True)))
            >= abs(observed) - 1e-9 for sign in signs
        )
        flip_p = extreme / len(signs)
    else:
        flip_p = None
    sign_test = exact_balanced_sign_test(n_nonzero=len(effects), n_positive=sum(x > 0 for x in effects))
    return {
        **sign_test,
        "n_clusters": len(rows), "n_datasets": sum(row["n_datasets"] for row in rows),
        "n_shots": sum(row["n_shots"] for row in rows),
        "mean_net_errors_avoided": sum(row["net_target_errors_avoided"] for row in rows) / len(rows),
        "mean_net_errors_avoided_per_100k": mean,
        "sd_net_errors_avoided_per_100k": sd,
        "student_t_95_interval_per_100k": [mean - t_critical * sd / math.sqrt(len(rows)),
                                            mean + t_critical * sd / math.sqrt(len(rows))],
        "student_t_df": len(rows) - 1,
        "net_target_errors_avoided": sum(row["net_target_errors_avoided"] for row in rows),
        "clusters_with_nonnegative_effect": sum(value >= 0 for value in effects),
        "one_sided_sign_test_p_upper_tail": sign_test["one_sided_p"],
        "two_sided_sign_test_p": sign_test["two_sided_p"],
        "sign_test_assumption": "Null signs have equal probability under exchangeability; not hardware randomization",
        "sign_flip_reference": "Centered effects with all 2^n sign assignments; exhaustive two-sided sign flips assume symmetric distribution about zero",
        "sign_flip_permutations": 2 ** len(effects), "two_sided_sign_flip_p": flip_p,
        "exact_centered_sign_flip_p_two_sided": flip_p,
        "exact_centered_sign_flip_region_size": extreme if len(rows) <= 20 else None,
        "exact_centered_sign_flip_reference_size": len(signs) if len(rows) <= 20 else None,
        "statistic_note": "The sign test counts positive patch improvements; the separate sign-flip statistic sums signed patch effects.",
        "clusters": rows,
    }


def assert_three_rung_shares(
    forward_hyperedge: float, forward_two_detector: float, forward_residual: float,
    shapley_hyperedge: float, shapley_two_detector: float, shapley_residual: float,
    shapley_forward_hyperedge: float, shapley_reverse_hyperedge: float,
    *, atol: float = 1e-10,
) -> None:
    """Check two-order identities without clamping the saved shares."""
    for label, values in (("forward", (forward_hyperedge, forward_two_detector, forward_residual)),
                          ("Shapley", (shapley_hyperedge, shapley_two_detector, shapley_residual))):
        if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=atol):
            raise AssertionError(f"{label} shares do not add to one: {sum(values)}")
    for label, a, b, tolerance in (
        ("Shapley hyperedge order mean", shapley_hyperedge,
         (shapley_forward_hyperedge + shapley_reverse_hyperedge) / 2, 1e-8),
    ):
        if not math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance):
            raise AssertionError(f"Saved rounding is inconsistent: {label}: {a} != {b}")


def posterior_state_count(lower_slice_bits: int, upper_slice_bits: int) -> int:
    """Exact joint carry-over and logical states when powers of two commute."""
    if lower_slice_bits < 0 or upper_slice_bits < 0:
        raise ValueError("Bit counts must be non-negative")
    count = (2 ** upper_slice_bits) * (2 ** lower_slice_bits) * 2
    assert math.isclose(count, 2 ** (lower_slice_bits + upper_slice_bits + 1))
    return count
