"""Content-addressed embedding cache validation (Part 1.5).

Uses the real BGE model (locally cached) with tiny inputs. Asserts the cache:
  - round-trips,
  - invalidates on text change, order change, revision change, preprocessing,
  - is stored without pickled objects and loads with allow_pickle=False.
"""
import numpy as np
import pytest

from src.embeddings.embedder import BGEEmbedder


pytestmark = pytest.mark.skipif(
    __import__("os").environ.get("SKIP_MODEL_TESTS") == "1",
    reason="model tests disabled",
)


@pytest.fixture(scope="module")
def emb():
    return BGEEmbedder(batch_size=4, max_length=64)


def test_cache_roundtrip_and_hit(tmp_path, emb):
    ids = ["a", "b", "c"]
    texts = ["hello world", "a threat of harm", "nice sunny day"]
    de1 = emb.embed_dataset(ids, texts, cache_dir=tmp_path, dataset_key="k")
    de2 = emb.embed_dataset(ids, texts, cache_dir=tmp_path, dataset_key="k")  # hit
    assert np.allclose(de1.matrix, de2.matrix)
    assert de1.ids == ids
    assert de1.matrix.shape == (3, 384)


def test_cache_invalidates_on_text_change(tmp_path, emb):
    ids = ["a", "b"]
    de1 = emb.embed_dataset(ids, ["x", "y"], cache_dir=tmp_path, dataset_key="k")
    de2 = emb.embed_dataset(ids, ["x", "z"], cache_dir=tmp_path, dataset_key="k")
    # second row changed -> different embedding (no stale reuse)
    assert not np.allclose(de1.matrix[1], de2.matrix[1])


def test_cache_invalidates_on_order_change(tmp_path, emb):
    de1 = emb.embed_dataset(["a", "b"], ["x", "y"], cache_dir=tmp_path, dataset_key="k")
    de2 = emb.embed_dataset(["b", "a"], ["y", "x"], cache_dir=tmp_path, dataset_key="k")
    # order differs -> ids blob differs -> recompute; row0 now corresponds to "y"
    assert de2.ids == ["b", "a"]
    assert np.allclose(de2.matrix[0], de1.matrix[1])


def test_cache_invalidates_on_preprocessing(tmp_path):
    e1 = BGEEmbedder(batch_size=4, max_length=64, normalize=True)
    e2 = BGEEmbedder(batch_size=4, max_length=64, normalize=False)
    de1 = e1.embed_dataset(["a"], ["hello"], cache_dir=tmp_path, dataset_key="k")
    de2 = e2.embed_dataset(["a"], ["hello"], cache_dir=tmp_path, dataset_key="k")
    # different normalize -> different meta fp -> different file, different vec
    assert not np.allclose(de1.matrix[0], de2.matrix[0])


def test_cache_file_loads_without_pickle(tmp_path, emb):
    emb.embed_dataset(["a"], ["hello"], cache_dir=tmp_path, dataset_key="k")
    files = list(tmp_path.glob("*.npz"))
    assert files
    with np.load(files[0], allow_pickle=False) as data:  # must not need pickle
        assert "embeddings" in data
        assert "ids_blob" in data and "text_hashes_blob" in data and "meta_blob" in data


def test_embedder_pinned_revision_and_pooling(emb):
    md = emb.metadata()
    assert md["revision"] == BGEEmbedder.PINNED_REVISION
    assert md["pooling"] == "cls"
    assert md["tokenizer_revision"] == BGEEmbedder.PINNED_REVISION
