import matplotlib
matplotlib.use("Agg")
import torch

from src.sim_explain import curves, results, show_frames, show_points


def test_plot_helpers_run():
    out = {"x": torch.randn(8, 256, 64), "labels": [[{"range_bin": 100.0, "doppler_bin": 40.0}]] * 8}
    show_frames(out)
    show_points({"a": (torch.zeros(3), torch.ones(3), torch.zeros(3))})
    curves(torch.arange(3), {"y": torch.arange(3)}, "x", "y")


def test_results_table_has_three_simulators():
    assert [r[0] for r in results().rows][:3] == ["old spec", "old tuned (best)", "new"]
