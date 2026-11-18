import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def test_behavior_grid_and_table_cells():
    sweep = read("experiments/0_failure/outputs/sweep.json")
    design = sweep["design"]
    assert len(design["bands"]) == 60
    assert len(design["deltas"]) == 20
    assert design["n_phase"] == 16
    assert set(sweep["models"]) == {"timesfm", "bolt", "timestral"}
    for model in sweep["models"].values():
        assert len(model["cells"]) == 1200


def test_geometry_claim_ranges_and_association():
    geometry = read("experiments/2_representation/outputs/geometry.json")
    p0 = [record["p0"]["harmonic_r2"] for record in geometry["bands"]]
    p20 = [record["p20"]["harmonic_r2"] for record in geometry["bands"]]
    assert min(p0) == pytest.approx(0.99398, abs=1e-4)
    assert max(p0) == pytest.approx(0.99958, abs=1e-4)
    assert min(p20) == pytest.approx(0.38372, abs=1e-4)
    assert max(p20) == pytest.approx(0.99937, abs=1e-4)
    row = next(
        row
        for row in geometry["correlations"]
        if row["layer"] == 20 and row["group"] == "pooled"
    )
    assert row["rho"] == pytest.approx(-0.81978, abs=1e-4)
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(
        (-0.89096, -0.66010), abs=1e-4
    )


def test_reader_counts_and_branch():
    readout = read("experiments/2_representation/outputs/readout.json")
    summary = readout["summary"]
    assert summary["within_best_beats_e_in_fraction"] == 1.0
    assert summary["within_ring_beats_e_in_fraction"] == pytest.approx(59 / 60)
    assert summary["within_pca2_beats_e_in_fraction"] == pytest.approx(59 / 60)
    assert summary["within_pca4_beats_e_in_fraction"] == 1.0
    assert summary["pooled_beats_e_in_fraction"] == pytest.approx(17 / 60)
    assert summary["p0_within_best_beats_e_in_fraction"] == 1.0
    assert summary["branch"] == "A"
    assert summary["pooled_failing_beats_e_in_fraction"] == 1.0
    assert summary["pooled_failing_beats_model_and_shuffle_fraction"] == pytest.approx(
        10 / 11
    )
    assert summary["pooled_working_beats_e_in_fraction"] == 0.0
    assert summary["failing_n"] == 11
    assert summary["working_n"] == 24


def test_intervention_scope_and_outlier():
    summary = read("experiments/2_representation/outputs/figure3_summary.json")
    intervention = summary["intervention"]
    assert intervention["n_bands"] == 20
    rows = {row["b"]: row for row in intervention["rows"]}
    assert 15.0 in rows
    assert rows[15.0]["ring_r2"] == pytest.approx(0.38372, abs=1e-4)
    assert rows[15.0]["tangent_phase"] == pytest.approx(-0.68974, abs=1e-4)
    assert intervention["median_abs_radial_gain"] == pytest.approx(1.00473, abs=1e-4)
    assert intervention["median_abs_tangent_phase"] == pytest.approx(1.00274, abs=1e-4)


def test_table1_mean_nmse():
    sweep = read("experiments/0_failure/outputs/sweep.json")
    expected = {
        "timesfm": (0.1605, 0.6552, 0.7010, 0.6828),
        "bolt": (0.7165, 0.6279, 0.8775, 0.8889),
        "timestral": (0.0016, 0.2148, 0.1360, 0.0609),
    }
    for name, cells in sweep["models"].items():
        rows = [
            [cell for cell in cells["cells"] if cell["natural"] and cell["b"] % 1],
            [cell for cell in cells["cells"] if cell["natural"] and not cell["b"] % 1],
            cells["cells"],
            [
                cell
                for cell in cells["cells"]
                if not cell["natural"] and not cell["b"] % 1
            ],
        ]
        means = tuple(sum(cell["mse_mean"] for cell in row) / len(row) for row in rows)
        assert means == pytest.approx(expected[name], abs=1e-3)


def test_reprojection_is_not_a_repair():
    reprojection = read("experiments/2_representation/outputs/reprojection.json")
    summary = reprojection["summary"]
    assert summary["baseline_mean_nmse"] == pytest.approx(0.28418, abs=1e-4)
    assert summary["filtered_mean_nmse"] == pytest.approx(0.27872, abs=1e-4)
    assert summary["random_mean_nmse"] == pytest.approx(0.32850, abs=1e-4)
    assert summary["bands_improved"] == 60
    assert summary["failing_bands_improved"] == 11
    assert summary["failing_bands"] == 11
    assert summary["median_delta_norm_over_radius"] == pytest.approx(0.14407, abs=1e-4)


def test_kappa_calibration_and_collapse_counts():
    kappa = read("experiments/1_residual/outputs/kappa.json")
    summary = kappa["models"]["timesfm"]["summary"]
    assert summary["failing_n"] == 11
    assert summary["calibration_n"] == 6
    assert summary["partial_n"] == 1
    assert summary["collapse_n"] == 4
    assert kappa["models"]["bolt"]["summary"]["failing_n"] == 40
    assert kappa["models"]["timestral"]["summary"]["failing_n"] == 3
    rows = {row["b"]: row for row in kappa["models"]["timesfm"]["failing"]}
    assert rows[5.0]["e_in_after"] == pytest.approx(0.054, abs=2e-3)
    assert rows[5.0]["abs_kappa"] == pytest.approx(0.359, abs=2e-3)
    assert rows[10.0]["e_in_after"] == pytest.approx(0.033, abs=2e-3)
    assert rows[15.0]["e_in_after"] == pytest.approx(1.247, abs=2e-2)
    assert rows[15.0]["classification"] == "collapse"
    assert rows[6.0]["classification"] == "collapse"
    assert rows[11.0]["classification"] == "partial"


def test_superposition_is_partial_not_a_repair():
    superposition = read("experiments/1_residual/outputs/superposition.json")
    timesfm = superposition["models"]["timesfm"]["summary"]
    assert timesfm["mean_e_super"] == pytest.approx(0.090, abs=2e-3)
    assert timesfm["mean_e_joint"] == pytest.approx(0.624, abs=2e-3)
    assert timesfm["mean_e_shuffle"] == pytest.approx(0.466, abs=2e-3)
    assert timesfm["mean_e_inverse"] > 1.0
