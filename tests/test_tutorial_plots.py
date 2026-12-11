import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.tutorial_plots import rd, top_view  # noqa: E402


def test_rd_extent_and_box():
    fig, ax = plt.subplots()
    m = np.zeros((256, 64))
    im = rd(ax, m, boxes=[[10, 30, 12, 34]], points=[(11, 32)], r_res=0.2, v_res=0.42, zero=32)
    left, right, bottom, top = im.get_extent()
    assert np.isclose(left, -32.5 * 0.42) and np.isclose(right, 31.5 * 0.42)
    assert np.isclose(bottom, -0.1) and np.isclose(top, 255.5 * 0.2)
    box = ax.patches[0]
    assert np.isclose(box.get_x(), -2.5 * 0.42) and np.isclose(box.get_width(), 5 * 0.42)
    assert np.isclose(box.get_y(), 9.5 * 0.2) and np.isclose(box.get_height(), 3 * 0.2)
    plt.close(fig)


def test_top_view_runs():
    fig, ax = plt.subplots()
    top_view(ax, [1, 2], [3, 4], v=[-1, 1])
    assert len(ax.collections) == 1
    plt.close(fig)
