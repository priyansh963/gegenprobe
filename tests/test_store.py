import pytest

from gegenprobe.loading import LoadError
from gegenprobe.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.db")


def make(tmp_path, name, text):
    f = tmp_path / name
    f.write_text(text)
    return f


def test_added_document_returns_its_passages(store, tmp_path):
    result = store.add(make(tmp_path, "a.txt", "One.\n\nTwo."), "member")
    assert result.added
    assert [p.text for _, p in store.passages()] == ["One.", "Two."]


def test_same_bytes_twice_is_one_document_even_under_another_name(store, tmp_path):
    first = store.add(make(tmp_path, "a.txt", "One."), "member")
    second = store.add(make(tmp_path, "b.txt", "One."), "member")
    assert (second.doc_id, second.added) == (first.doc_id, False)
    assert len(store.passages()) == 1


def test_new_document_leaves_earlier_passages_unchanged(store, tmp_path):
    store.add(make(tmp_path, "a.txt", "One."), "member")
    before = store.passages()
    store.add(make(tmp_path, "b.txt", "Two."), "member")
    assert store.passages()[: len(before)] == before
    assert len(store.passages()) == 2


def test_failed_load_changes_nothing(store, tmp_path):
    with pytest.raises(LoadError):
        store.add(make(tmp_path, "empty.txt", ""), "member")
    assert store.passages() == []


def test_data_survives_reopening(tmp_path):
    Store(tmp_path / "x.db").add(make(tmp_path, "a.txt", "One."), "member")
    assert len(Store(tmp_path / "x.db").passages()) == 1


@pytest.mark.parametrize("first, second", [("member", "official"), ("official", "member")])
def test_origin_not_arrival_order_decides(store, tmp_path, first, second):
    f = make(tmp_path, "a.txt", "One.")
    doc_id = store.add(f, first).doc_id
    store.add(f, second)
    assert store.origin(doc_id) == "official"


def test_unknown_origin_is_refused(store, tmp_path):
    with pytest.raises(ValueError, match="origin"):
        store.add(make(tmp_path, "a.txt", "One."), "reviewer")
    assert store.passages() == []
