import numpy as np
import pytest

pytest.importorskip("torch", reason='needs pip install -e ".[extract]"')
pytest.importorskip("open_clip")
pytest.importorskip("datasets")

from conformallab import extract  # noqa: E402


class FakeStream:
    """Stands in for a streamed dataset whose rows are grouped by class."""

    def __init__(self, rows):
        self.rows = rows

    def shuffle(self, seed, buffer_size):
        assert buffer_size >= len(self.rows)
        order = np.random.default_rng(seed).permutation(len(self.rows))
        return FakeStream([self.rows[i] for i in order])

    def take(self, count):
        return self.rows[:count]


def test_samples_cover_many_classes_and_are_repeatable(monkeypatch):
    rows = [{"jpg": f"image {i}", "cls": i // 50} for i in range(10_000)]
    monkeypatch.setattr(extract, "load_dataset", lambda *args, **kwargs: FakeStream(rows))
    items = extract.sample_images("imagenet_a")
    assert len(items) == 1000
    assert len({label for _, label in items}) > 150  # taking the first 1,000 rows would give 20
    assert items == extract.sample_images("imagenet_a")
