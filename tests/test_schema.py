from uuid import uuid4

from video_search.common.schema import Chunk, Hit


def test_hit_wraps_chunk():
    video_id = uuid4()
    c = Chunk(1, video_id, 0, 30_000, "hello")
    assert Hit(c, 1.0).chunk.video_id == video_id
