import math

from svg_drawer.judge.hrubric.schema import normalise, prune, valid_final
from svg_drawer.judge.hrubric.score import credited, hier_score, judge_hier


def test_child_without_parent_gets_no_credit():
    # moon missing (item 1 fails) but "its lines are even" (item 2) passes -> no credit
    assert credited([-1, 0], [False, True]) == [False, False]
    assert hier_score([-1, 0, 0], [False, True, True])[0] == 0.0
    assert hier_score([-1, 0, 0], [True, True, False])[0] == 2 / 3


def test_judge_hier_skips_children_of_failed_parents():
    calls = []

    def j(pngs, st):
        calls.append(list(st)); return [0.9 if "ok" in s else 0.1 for s in st]

    passed, probs = judge_hier(j, b"", ["ok root", "bad obj", "ok detail", "ok obj2", "ok d2"], [-1, 0, 1, 0, 3], 0.5)
    assert passed == [True, False, False, True, True]
    assert ["ok detail"] not in calls and all("ok detail" not in c for c in calls)
    assert math.isnan(probs[2])


def test_normalise_prune():
    items = [{"id": "1", "level": 1, "parent": "", "category": "composition", "text": "a"},
             {"id": "2", "level": 2, "parent": "1", "category": "object", "text": "b"},
             {"id": "3", "level": 3, "parent": "2", "category": "color", "text": "c"},
             {"id": "4", "level": 3, "parent": "99", "category": "color", "text": "orphan"}]
    n = normalise(items)
    assert [i["text"] for i in n] == ["a", "b", "c"] and [i["parent_idx"] for i in n] == [-1, 0, 1]
    kept = prune(n, [True, False, True])  # object fails -> its detail is pruned too
    assert [i["text"] for i in kept] == ["a"]
    assert not valid_final(kept)
