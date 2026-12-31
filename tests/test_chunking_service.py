import pytest
from pydantic import ValidationError

from researchiq.core.config import Settings
from researchiq.services.chunking_service import chunk_pages, get_encoding


def page(text, number=1):
    return {"page": number, "text": text}


WORDS = " ".join(f"word{i}" for i in range(600))


@pytest.mark.parametrize("pages", [[], [page("")], [page("  \n ")]])
def test_empty_text(pages):
    assert chunk_pages(pages, 100, 20) == []


def test_short_document_is_one_chunk():
    [chunk] = chunk_pages([page("A short document.")], 800, 120)
    assert chunk.content == "A short document."
    assert (chunk.page_start, chunk.page_end, chunk.chunk_index) == (1, 1, 0)


def test_long_document_respects_limit_overlaps_and_loses_nothing():
    chunks = chunk_pages([page(WORDS)], 100, 20)
    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c.token_count == len(get_encoding().encode(c.content)) <= 100

    covered = 0
    for c in chunks:
        [source] = c.sources
        assert source["start_char"] <= covered + 1  # no gap beyond whitespace
        if c.chunk_index:
            assert source["start_char"] < covered  # overlap with the previous one
        assert WORDS[source["start_char"] : source["end_char"]] == c.content
        covered = source["end_char"]
    assert covered == len(WORDS)


def test_multibyte_text_is_never_corrupted():
    text = "नमस्ते दुनिया 🚀👩‍🔬 研究 " * 80
    chunks = chunk_pages([page(text)], 16, 8)
    assert all(c.content in text and "\ufffd" not in c.content for c in chunks)
    assert chunks[-1].content.endswith(text.strip()[-5:])


def test_special_token_text_is_treated_as_text():
    [chunk] = chunk_pages([page("before <|endoftext|> after")], 100, 0)
    assert "<|endoftext|>" in chunk.content


def test_page_metadata_spans_pages_and_skips_blank_ones():
    pages = [page("first page", 1), page("", 2), page("third page", 3)]
    [chunk] = chunk_pages(pages, 800, 120)
    assert (chunk.page_start, chunk.page_end) == (1, 3)
    assert [s["page"] for s in chunk.sources] == [1, 3]


def test_formats_without_pages_have_null_references():
    [chunk] = chunk_pages([page("plain text", None)], 800, 120)
    assert chunk.page_start is None and chunk.page_end is None


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValidationError):
        Settings(chunk_size_tokens=100, chunk_overlap_tokens=100)
