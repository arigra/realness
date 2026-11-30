import numpy as np
import pytest

from src.rd_metric import box_iou, class_ap, evaluate, _ap
from src.rd_yardstick import seg_to_objects

CL = ("a", "b")


def det_from_gt(g, score=0.9, dr=0.0, dd=0.0, cls=None):
    c = [(g[1] + g[3]) / 2 + dr, (g[2] + g[4]) / 2 + dd]
    return [g[0] if cls is None else cls, score, *c, g[1] + dr, g[2] + dd, g[3] + dr, g[4] + dd]


def test_perfect_is_one():
    gts = [np.array([[0, 10, 5, 14, 8], [1, 50, 30, 52, 31]]), np.zeros((0, 5)), np.array([[0, 3, 3, 3, 3]])]
    dets = [np.array([det_from_gt(g) for g in gt]).reshape(-1, 8) for gt in gts]
    s = evaluate(dets, gts, CL)
    assert s["primary"] == 1.0
    assert s["box_ap@0.5"] == 1.0


def test_radius_boundary():
    gts = [np.array([[0, 10, 10, 10, 10]])]
    for shift, hit in ((1.0, True), (1.5, False)):
        dets = [np.array([det_from_gt(gts[0][0], dr=shift)])]
        assert class_ap(dets, gts, 0, "centre", 1.0) == (1.0 if hit else 0.0)
        assert class_ap(dets, gts, 0, "centre", 2.0) == 1.0


def test_class_swap_scores_zero():
    gts = [np.array([[0, 10, 10, 12, 12]])]
    dets = [np.array([det_from_gt(gts[0][0], cls=1)])]
    assert class_ap(dets, gts, 0, "centre", 4.0) == 0.0
    assert np.isnan(class_ap(dets, gts, 1, "centre", 4.0))     # no object of class b: excluded from the mean
    assert evaluate(dets, gts, CL)["primary"] == 0.0


def test_doppler_wrap_only_when_asked():
    gts = [np.array([[0, 10, 0, 10, 0]])]
    dets = [np.array([[0, 0.9, 10, 63, 10, 63, 10, 63]])]
    assert class_ap(dets, gts, 0, "centre", 1.0, doppler_period=64) == 1.0
    assert class_ap(dets, gts, 0, "centre", 1.0) == 0.0


def test_inclusive_iou():
    assert box_iou(np.array([0, 0, 0, 0.]), np.array([[0, 0, 0, 0.]]))[0] == 1.0
    # 3x3 vs the same box dilated by 2 cells (7x7): 9 / 49
    assert box_iou(np.array([10, 10, 12, 12.]), np.array([[8, 8, 14, 14.]]))[0] == pytest.approx(9 / 49)
    assert box_iou(np.array([0, 0, 1, 1.]), np.array([[2, 2, 3, 3.]]))[0] == 0.0


def test_duplicates_are_false_positives_and_ap_interpolates():
    gts = [np.array([[0, 10, 10, 10, 10], [0, 30, 30, 30, 30]])]
    dets = [np.array([det_from_gt(gts[0][0], 0.9), det_from_gt(gts[0][0], 0.8), det_from_gt(gts[0][1], 0.7)])]
    # ranks: TP (P=1, R=.5), FP, TP (P=2/3, R=1) -> AP = .5 * 1 + .5 * 2/3
    assert class_ap(dets, gts, 0, "centre", 1.0) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert _ap([], 3) == 0.0


def test_seg_to_objects_inverts_mask_dilation():
    # box [r1, d1, r2, d2] = [20, 10, 22, 12] dilated by 2 -> mask 18..24 x 8..14; one at the Doppler edge
    p = np.zeros((4, 64, 32), np.float32)
    p[0] = 1
    p[3, 18:25, 8:15], p[0, 18:25, 8:15] = 1, 0
    p[1, 40:47, 28:32], p[0, 40:47, 28:32] = 1, 0      # box 42..44 x 30..31 (+2 clipped at 31)
    objs = seg_to_objects(p, mode="argmax", score="mean", min_size=1)
    got = sorted(map(tuple, objs[:, [0, 4, 5, 6, 7]].tolist()))
    assert got == [(0.0, 42, 30, 44, 31), (2.0, 20, 10, 22, 12)]


def test_join_merges_fragments_and_box_centre():
    p = np.zeros((4, 64, 32), np.float32)
    p[0] = 1
    for r0 in (10, 16):                                   # two car fragments 3 cells apart
        p[3, r0:r0 + 3, 5:8], p[0, r0:r0 + 3, 5:8] = 1, 0
    assert len(seg_to_objects(p)) == 2
    objs = seg_to_objects(p, centre="box", join={2: 2})
    assert len(objs) == 1
    assert objs[0, [2, 3]].tolist() == [(12 + 16) / 2, 6.0]   # bbox 10..18 x 5..7 -> shrunk 12..16, Doppler collapses to 6
