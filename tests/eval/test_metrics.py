from uuid import uuid4

import pytest

from eval.metrics import (
    GoldSpan,
    StartTolerance,
    first_hit_rank,
    is_hit,
    mean_reciprocal_rank,
    recall_at_k,
)
from video_search.common.schema import Chunk, Hit

VIDEO = uuid4()
OTHER_VIDEO = uuid4()

# 6:52 to 7:51, the example span from LABELING.md.
GOLD = GoldSpan(VIDEO, 412_000, 471_000)

# Spelled out rather than using PRIMARY_TOLERANCE, so these tests check the rule itself and
# keep passing if the primary values change.
TOL = StartTolerance(before_ms=30_000, after_ms=10_000)


def chunk_at(start_ms: int, end_ms: int | None = None, video_id=VIDEO) -> Chunk:
    if end_ms is None:
        end_ms = start_ms + 30_000
    return Chunk(0, video_id, start_ms, end_ms, "")


def hits_at(*starts: int) -> list[Hit]:
    return [Hit(chunk_at(s), 1.0) for s in starts]


# --- validation ---


@pytest.mark.parametrize(("start", "end"), [(10, 10), (20, 10), (-1, 10)])
def test_gold_span_rejects_bad_bounds(start, end):
    with pytest.raises(ValueError):
        GoldSpan(VIDEO, start, end)


@pytest.mark.parametrize(("before", "after"), [(-1, 0), (0, -1)])
def test_tolerance_rejects_negative(before, after):
    with pytest.raises(ValueError):
        StartTolerance(before, after)


# --- is_hit ---


@pytest.mark.parametrize(
    ("start_ms", "expected"),
    [
        (412_000, True),  # exactly at the gold start
        (400_000, True),  # 12 s early
        (382_000, True),  # exactly before_ms early
        (381_999, False),  # 1 ms too early
        (420_000, True),  # 8 s late
        (422_000, True),  # exactly after_ms late
        (422_001, False),  # 1 ms too late
    ],
)
def test_is_hit_start_window(start_ms, expected):
    assert is_hit(chunk_at(start_ms), GOLD, TOL) is expected


def test_is_hit_ignores_chunk_end():
    assert is_hit(chunk_at(412_000, end_ms=413_000), GOLD, TOL)
    assert is_hit(chunk_at(412_000, end_ms=900_000), GOLD, TOL)


def test_long_chunk_covering_the_answer_is_a_miss():
    # It contains the whole gold span, but jumping to 0:00 doesn't find the answer.
    assert not is_hit(chunk_at(0, end_ms=600_000), GOLD, TOL)


def test_is_hit_requires_same_video():
    assert not is_hit(chunk_at(412_000, video_id=OTHER_VIDEO), GOLD, TOL)


def test_start_after_short_gold_span_is_a_miss():
    short_gold = GoldSpan(VIDEO, 412_000, 417_000)  # a 5 s answer
    assert is_hit(chunk_at(416_999), short_gold, TOL)
    assert not is_hit(chunk_at(417_000), short_gold, TOL)  # inside after_ms, but answer is over


# --- first_hit_rank ---


def test_first_hit_rank_is_one_based():
    assert first_hit_rank(hits_at(412_000), [GOLD], TOL) == 1


def test_first_hit_rank_returns_first_of_several_hits():
    assert first_hit_rank(hits_at(0, 410_000, 412_000), [GOLD], TOL) == 2


def test_first_hit_rank_none_when_nothing_hits():
    assert first_hit_rank(hits_at(0, 100_000), [GOLD], TOL) is None
    assert first_hit_rank([], [GOLD], TOL) is None


def test_first_hit_rank_skips_other_videos():
    hits = [Hit(chunk_at(412_000, video_id=OTHER_VIDEO), 1.0), *hits_at(412_000)]
    assert first_hit_rank(hits, [GOLD], TOL) == 2


def test_first_hit_rank_requires_a_gold_span():
    with pytest.raises(ValueError):
        first_hit_rank(hits_at(412_000), [], TOL)


# --- several gold spans ---

# The same answer given again later in the lecture, at 30:00.
LATER_GOLD = GoldSpan(VIDEO, 1_800_000, 1_830_000)


def test_hitting_any_span_counts():
    assert first_hit_rank(hits_at(0, 1_800_000), [GOLD, LATER_GOLD], TOL) == 2
    assert first_hit_rank(hits_at(0, 1_800_000), [LATER_GOLD, GOLD], TOL) == 2


def test_first_hit_is_earliest_rank_across_spans():
    assert first_hit_rank(hits_at(1_800_000, 412_000), [GOLD, LATER_GOLD], TOL) == 1


def test_unlabeled_span_is_a_miss():
    # Without LATER_GOLD in the labels, finding the second answer doesn't count.
    assert first_hit_rank(hits_at(1_800_000), [GOLD], TOL) is None


def test_spans_in_different_videos():
    other_lecture = GoldSpan(OTHER_VIDEO, 95_000, 130_000)
    hits = [Hit(chunk_at(95_000, video_id=OTHER_VIDEO), 1.0)]
    assert first_hit_rank(hits, [GOLD, other_lecture], TOL) == 1


# --- aggregation ---

RANKS = [1, 3, None, 6]


def test_recall_at_k():
    assert recall_at_k(RANKS, 1) == pytest.approx(0.25)
    assert recall_at_k(RANKS, 5) == pytest.approx(0.5)
    assert recall_at_k(RANKS, 6) == pytest.approx(0.75)


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank(RANKS) == pytest.approx((1 + 1 / 3 + 0 + 1 / 6) / 4)


def test_all_misses_score_zero():
    assert recall_at_k([None, None], 5) == 0.0
    assert mean_reciprocal_rank([None, None]) == 0.0


def test_recall_rejects_k_below_one():
    with pytest.raises(ValueError):
        recall_at_k(RANKS, 0)


@pytest.mark.parametrize("ranks", [[], [0], [1, -2]])
def test_aggregates_reject_bad_ranks(ranks):
    with pytest.raises(ValueError):
        recall_at_k(ranks, 1)
    with pytest.raises(ValueError):
        mean_reciprocal_rank(ranks)
