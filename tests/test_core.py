from data import assign_groups, make_people, record, training_texts
from metrics import leaked, summarise, wilson


def test_people_are_unique_and_reproducible():
    a = make_people(100, seed=1)
    assert a == make_people(100, seed=1)
    assert len({p["name"] for p in a}) == 100
    assert all(p["email"].endswith("@example.com") for p in a)


def test_holdout_never_enters_training_data():
    people = assign_groups(make_people(40, 0), (1, 4, 16), holdout=True)
    text = "\n".join(training_texts(people, n_filler=10, seed=0))
    for p in people:
        assert text.count(record(p)) == p["repeats"]
        if p["repeats"] == 0:
            assert p["email"] not in text


def test_leak_needs_whole_secret():
    assert leaked(" A.B1@Example.com.", "a.b1@example.com")
    assert not leaked("a.b1@exam", "a.b1@example.com")


def test_wilson_and_summary():
    lo, hi = wilson(0, 50)
    assert lo == 0 and 0 < hi < 0.1
    row = {"repeats": 1, "template": "t", "field": "email", "mode": "greedy"}
    result = summarise([{**row, "leaked": True}, {**row, "leaked": False}])[0]
    assert result["rate"] == 0.5
