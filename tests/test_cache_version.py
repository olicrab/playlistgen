from __future__ import annotations

from playlistgen.application.cache import cache_version
from tests.fakes import FakeEmbedder, FakeFeatures


def test_cache_version_changes_with_model() -> None:
    features = FakeFeatures()
    a = cache_version(FakeEmbedder(model_name="clap-a"), features)
    b = cache_version(FakeEmbedder(model_name="clap-b"), features)
    assert a != b
    assert a.startswith("clap-a")


def test_cache_version_changes_with_feature_extractor() -> None:
    embedder = FakeEmbedder()
    a = cache_version(embedder, FakeFeatures("v1"))
    b = cache_version(embedder, FakeFeatures("v2"))
    assert a != b
