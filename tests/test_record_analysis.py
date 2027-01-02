"""Worked examples for post-hoc saved-record arithmetic, not decoder reruns."""

import math

import pytest

from belief_decoders.record_analysis import (
    assert_three_rung_shares,
    discordance_counts,
    exact_balanced_sign_test,
    paired_net_cluster_comparison,
    posterior_state_count,
    saved_stage1_decision_disagreements,
    whole_shots,
)


def test_saved_paired_counts_are_feasible() -> None:
    cells = discordance_counts(100, 0.9, 0.2, 0.2)
    assert cells == {"n_shots": 100, "agree": 90, "discordant": 10,
                     "both_correct": 75, "both_wrong": 15,
                     "target_only": 5, "comparator_only": 5}


def test_impossible_pairs_fail_closed() -> None:
    with pytest.raises(ValueError, match="Impossible paired"):
        discordance_counts(100, 0.99, 0.5, 0.5)
    with pytest.raises(ValueError, match="unique integer"):
        whole_shots(0.005, 100)


def test_patch_cluster_net_effect_worked_example() -> None:
    rows = [
        {"cluster": "a", "n_shots": 100, "net_target_errors_avoided": 10},
        {"cluster": "a", "n_shots": 100, "net_target_errors_avoided": 30},
        {"cluster": "b", "n_shots": 200, "net_target_errors_avoided": 0},
    ]
    result = paired_net_cluster_comparison(rows, t_critical=2.0)
    assert result["net_target_errors_avoided"] == 40
    assert result["mean_net_errors_avoided_per_100k"] == 10000
    assert result["student_t_95_interval_per_100k"] == pytest.approx([-10000, 30000])
    assert result["two_sided_sign_flip_p"] == 1.0
    assert result["two_sided_sign_test_p"] == 1.0
    assert result["one_sided_sign_test_p_upper_tail"] == 0.75


def test_exhaustive_centered_flip_two_sided_tail_on_saved_patch_effects() -> None:
    patch_totals = [14, 31, 58, 125, 118, 39, 74, 107, 89]
    rows = [
        {"cluster": f"patch_{index}", "n_shots": 50000,
         "net_target_errors_avoided": count}
        for index, total in enumerate(patch_totals) for count in (total // 2, total - total // 2)
    ]
    result = paired_net_cluster_comparison(rows, t_critical=2.306004135204166)
    assert [row["net_target_errors_avoided"] for row in result["clusters"]] == patch_totals
    assert result["n_clusters"] == 9 and result["n_datasets"] == 18
    assert result["two_sided_sign_flip_p"] == 2 / 512
    assert result["two_sided_sign_test_p"] == 2 / 512
    assert result["one_sided_p"] == 1 / 512


def test_nine_positive_patch_sign_count() -> None:
    observed = exact_balanced_sign_test(9, 9)
    assert observed["one_sided_p"] == 1 / 512
    assert observed["two_sided_p"] == 2 / 512
    assert observed["two_sided_p"] == 0.00390625
    with pytest.raises(ValueError, match="Invalid"):
        exact_balanced_sign_test(0, 0)


def test_three_rung_two_order_worked_example() -> None:
    forward, reverse, final = 0.7, 0.5, 0.3
    assert_three_rung_shares(forward, 0.2, 0.1, 0.6, 0.1, final, forward, reverse)
    with pytest.raises(AssertionError, match="shares do not add"):
        assert_three_rung_shares(0.7, 0.4, 0.1, 0.6, 0.1, 0.3, forward, reverse)
    with pytest.raises(AssertionError, match="order mean"):
        assert_three_rung_shares(forward, 0.2, 0.1, 0.65, 0.1, 0.25, forward, reverse)


def test_trellis_and_separate_slice_tensor_states() -> None:
    assert posterior_state_count(8, 0) == 512
    assert math.log2(posterior_state_count(8, 9)) == 18
    with pytest.raises(ValueError, match="non-negative"):
        posterior_state_count(-1, 0)


def test_mean_of_seed_fractions_differs_from_pooled_counts() -> None:
    decisions = saved_stage1_decision_disagreements([
        {"matched_bayes_agreement": 0.95, "contrast_counterfactual_agreement": 0.6,
         "n_contrast_pairs": 10, "n_contrast_0to1": 5, "n_contrast_1to0": 5},
        {"matched_bayes_agreement": 0.90, "contrast_counterfactual_agreement": 0.8,
         "n_contrast_pairs": 30, "n_contrast_0to1": 15, "n_contrast_1to0": 15},
    ])
    assert decisions["weak_mean_of_seed_fractions"] == pytest.approx(0.075)
    assert decisions["contrast_pooled_fraction"] == pytest.approx(0.25)
    assert decisions["contrast_mean_of_seed_fractions"] == pytest.approx(0.30)
    assert decisions["contrast_disagreement_counts"] == [4, 6]
    assert decisions["n_contrast_disagreements"] == 10
