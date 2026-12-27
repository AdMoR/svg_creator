import random

import pytest

from svg_drawer.judge.data.svg_mutate import mutate
from svg_drawer.generative_svg.rl.rewards import extract_svg, reward, reward_batch
from svg_drawer.common.seeds.filter import blank_check, structural_check
from svg_drawer.common.seeds.normalize import normalize_svg, seed_id
from svg_drawer.common.seeds.render import Renderer, render_png
from svg_drawer.common.seeds.split import cluster_hashes, split_by_cluster
from svg_drawer.generative_svg.teacher.schemas import Annotation, annotation_json_schema

DUCK = ('<?xml version="1.0"?><!-- c --><svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        'viewBox="0 0 100.04 100"><metadata>x</metadata><rect y="60" width="100" height="40" fill="#aaddff"/>'
        '<circle cx="50.26" cy="50" r="30" fill="#ffcc00" inkscape:label="duck"/></svg>')


def test_normalize_strips_and_rounds_but_keeps_colors():
    n = normalize_svg(DUCK)
    assert n and "metadata" not in n and "inkscape" not in n and "<!--" not in n
    assert 'cx="50.26"' in n and "#ffcc00" in n and "#aaddff" in n and 'viewBox="0 0 100.04 100"' in n
    assert seed_id(n) == seed_id(n) and len(seed_id(n)) == 16


def test_normalize_rejects_non_svg():
    assert normalize_svg("<html/>") is None and normalize_svg("not xml") is None


def test_structural_filter():
    assert structural_check(normalize_svg(DUCK)) is None
    assert structural_check('<svg xmlns="http://www.w3.org/2000/svg"><text>a</text></svg>').startswith("banned_tag")
    assert structural_check('<svg xmlns="http://www.w3.org/2000/svg"><script/></svg>').startswith("banned_tag")
    assert structural_check('<svg xmlns="http://www.w3.org/2000/svg" xmlns:x="http://www.w3.org/1999/xlink"><use x:href="http://e.com/a.svg#b"/></svg>') == "external_href"


def test_render_and_blank_check():
    png = render_png(normalize_svg(DUCK))
    assert png and png[:4] == b"\x89PNG"
    assert blank_check(png, 8.0, 0.02, 0.98) is None
    blank = render_png('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"/>')
    assert blank_check(blank, 8.0, 0.02, 0.98) is not None


def test_extract_svg():
    assert extract_svg("```svg\n<svg a='1'><g/></svg>\n```") == "<svg a='1'><g/></svg>"
    assert extract_svg("hello <svg><g/></svg> bye") == "<svg><g/></svg>"
    assert extract_svg("<think>x<svg/></think><svg><g/></svg>") == "<svg><g/></svg>"
    assert extract_svg("no svg here") is None


def stub_judge(png, stmts):
    return [0.9 if "yellow" in s else 0.1 for s in stmts]


def test_reward_cases():
    rub = ["a yellow circle", "a yellow sun", "a red hat"]
    assert reward(None, rub, stub_judge, 0.5)[0] == 0.0
    png = render_png(normalize_svg(DUCK))
    r, info = reward(png, rub, stub_judge, 0.5)
    assert r == pytest.approx((1 + 2) / 4) and info["r0"]
    # controls: judge rejecting a control counts as a pass
    r2, _ = reward(png, rub, stub_judge, 0.5, controls=["a blue hat"])
    assert r2 == pytest.approx((1 + 2 + 1) / 5)


def test_reward_batch_invalid_and_blank():
    rend = Renderer(workers=2)
    try:
        out = reward_batch(["garbage", "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 5 5'/>", "```svg\n" + DUCK.split("?>")[1] + "\n```"],
                           [["a yellow circle"]] * 3, stub_judge, 0.5, rend)
    finally:
        rend.close()
    assert out[0][0] == 0.0                      # no svg -> R0 fail
    assert out[1][1]["r0"] and out[1][0] == pytest.approx(1.0)  # empty svg is valid (R0 true); the stub judge ignores pixels
    assert out[2][0] == pytest.approx(1.0)       # fenced, correct


def test_mutations():
    n = normalize_svg(DUCK)
    rng = random.Random(0)
    for k in ["recolor", "delete", "mirror", "translate"]:
        m = mutate(n, k, rng)
        assert m and m != n and render_png(m)


def test_schema_and_clustering():
    s = annotation_json_schema()
    assert s["properties"]["rubric"]["minItems"] == 5 and s["properties"]["rubric"]["maxItems"] == 15
    assert Annotation  # constructible
    c = cluster_hashes([0, 1, (1 << 40) - 1, ((1 << 40) - 1) ^ 3], 4)
    assert c[0] == c[1] and c[2] == c[3] and c[0] != c[2]
    sp = split_by_cluster(c * 50 if False else list(range(100)), seed=1)
    assert {"train", "val", "test"} == set(sp) and sp.count("train") == 80


def test_text_penalty():
    svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 50 50'><text x='5' y='30'>K</text></svg>"
    rend = Renderer(workers=2)
    try:
        plain = reward_batch([svg], [["a K"]], stub_judge, 0.5, rend)[0][0]
        pen = reward_batch([svg], [["a K"]], stub_judge, 0.5, rend, text_penalty=0.3)[0][0]
    finally:
        rend.close()
    assert pen == pytest.approx(max(0.0, plain - 0.3))


def test_weighted_reward():
    from svg_drawer.generative_svg.rl.rewards import item_weight, reward
    assert [item_weight(c) for c in ("shape", "count", "color", "background", "weird")] == [3.0, 2.0, 1.0, 0.5, 1.0]
    yes_first = lambda png, stmts: [1.0] + [0.0] * (len(stmts) - 1)
    rub = ["id item", "structure item", "bg item"]
    r_plain, _ = reward(b"x", rub, yes_first, 0.5)
    r_w, _ = reward(b"x", rub, yes_first, 0.5, weights=[3.0, 2.0, 0.5])
    assert r_plain == pytest.approx(2 / 4) and r_w == pytest.approx(4 / 6.5)  # R0 + identity pass vs everything else fail
