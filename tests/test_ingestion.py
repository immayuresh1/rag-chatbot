import pytest

from rag.config import load_settings
from rag.ingestion.chunking import chunk_document, fixed, recursive, split_sections
from rag.providers.offline import OfflineProvider
from rag.text import approx_tokens as count
from rag.types import Document

TEXT = "\n\n".join(
    f"Paragraph {i} talks about topic {i}. It has a second sentence. And a third one here."
    for i in range(12)
)


async def embed(texts):
    return (await OfflineProvider(256, "").embed(texts))[0]


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "markdown", "semantic"])
async def test_chunks_fit_and_lose_nothing(strategy):
    cfg = load_settings({}).chunking.model_copy(
        update={"strategy": strategy, "max_tokens": 50, "overlap_tokens": 10}
    )
    doc = Document("d.md", "Doc", f"# Doc\n\n{TEXT}")
    chunks = await chunk_document(doc, cfg, count, embed)
    assert all(c.tokens <= 50 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(word in joined for word in TEXT.split())
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_overlap_repeats_the_end_of_the_previous_chunk():
    words = " ".join(f"w{i}" for i in range(100))
    first, second = fixed(words, 20, 5, count)[:2]
    assert second.split()[0] in first.split()


def test_recursive_keeps_paragraphs_whole():
    for chunk in recursive(TEXT, 60, 0, count):
        assert chunk.startswith("Paragraph") and chunk.endswith("here.")


def test_sections_keep_their_path_and_ignore_code():
    text = "# A\nintro\n## B\nbody\n```\n# not a heading\n```\n## C\nend"
    assert [s for s, _ in split_sections(text)] == ["A", "A > B", "A > C"]


async def test_sync_only_touches_what_changed(make, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nAlpha facts.")
    (tmp_path / "b.md").write_text("# B\n\nBeta facts.")
    c = await make()
    await c.indexer.sync(tmp_path)
    again = await c.indexer.sync(tmp_path)
    assert (again.indexed, again.unchanged) == (0, 2)

    (tmp_path / "a.md").write_text("# A\n\nGamma facts.")
    (tmp_path / "b.md").unlink()
    changed = await c.indexer.sync(tmp_path)
    assert (changed.indexed, changed.removed) == (1, 1)
    assert changed.corpus_version != again.corpus_version
    hits = await c.store.sparse("alpha beta gamma", 10)
    assert [h.text for h, _ in hits] == ["Gamma facts."]


async def test_interrupted_write_is_redone(make, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\n## One\nFirst.\n\n## Two\nSecond.")
    c = await make()
    await c.indexer.sync(tmp_path)
    chunk = (await c.store.sparse("second", 1))[0][0]
    await c.qdrant.delete(c.store.name, [chunk.chunk_id])
    assert (await c.indexer.sync(tmp_path)).indexed == 1
    assert await c.store.sparse("second", 1)
