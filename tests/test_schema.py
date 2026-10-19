from video_search.common.schema import Chunk, Hit


def test_hit_wraps_chunk():
    c = Chunk("c1", "v1", 0.0, 30.0, "hello")
    assert Hit(c, 1.0).chunk.video_id == "v1"
