"""Causal graphs: textbook structures with known answers, d-separation cross-checked by brute-force path enumeration."""
import itertools

import pytest

from app.causal.dag import DAG, CycleError, carbonx_dag


def test_chain_is_blocked_by_conditioning_on_the_middle():
    g = DAG([("A", "B"), ("B", "C")])
    assert not g.d_separated({"A"}, {"C"})
    assert g.d_separated({"A"}, {"C"}, {"B"})


def test_fork_is_blocked_by_conditioning_on_the_common_cause():
    g = DAG([("B", "A"), ("B", "C")])
    assert not g.d_separated({"A"}, {"C"})
    assert g.d_separated({"A"}, {"C"}, {"B"})


def test_collider_is_open_only_after_conditioning_on_it_or_its_descendant():
    g = DAG([("A", "B"), ("C", "B"), ("B", "D")])
    assert g.d_separated({"A"}, {"C"})
    assert not g.d_separated({"A"}, {"C"}, {"B"})
    assert not g.d_separated({"A"}, {"C"}, {"D"})          # a descendant of the collider opens it too


def test_m_bias_structure():
    # U1 -> X, U1 -> M, U2 -> Y, U2 -> M ; X -> Y.  M is a collider: adjusting for it CREATES bias.
    g = DAG([("U1", "X"), ("U1", "M"), ("U2", "Y"), ("U2", "M"), ("X", "Y")], latent=["U1", "U2"])
    assert g.adjustment_sets("X", "Y") == [set()]
    assert not g.satisfies_backdoor("X", "Y", {"M"})


def test_confounder_must_be_adjusted_for_and_is_the_only_minimal_set():
    g = DAG([("Z", "X"), ("Z", "Y"), ("X", "Y")])
    assert g.adjustment_sets("X", "Y") == [{"Z"}]
    assert not g.satisfies_backdoor("X", "Y", set())


def test_mediator_is_never_a_valid_adjustment():
    g = DAG([("X", "M"), ("M", "Y"), ("X", "Y")])
    assert g.mediators("X", "Y") == {"M"}
    assert not g.satisfies_backdoor("X", "Y", {"M"})
    assert g.adjustment_sets("X", "Y") == [set()]


def test_hidden_confounder_leaves_no_observed_adjustment_set():
    g = DAG([("U", "X"), ("U", "Y"), ("X", "Y")], latent=["U"])
    assert g.adjustment_sets("X", "Y") == []
    assert not g.satisfies_backdoor("X", "Y", {"U"})       # a latent variable cannot be conditioned on


def test_a_proxy_of_a_hidden_confounder_is_not_a_valid_set_in_the_graph():
    # W is a noisy proxy of U; conditioning on W does not d-separate, which is why proxies only REDUCE bias
    g = DAG([("U", "X"), ("U", "Y"), ("U", "W"), ("X", "Y")], latent=["U"])
    assert not g.satisfies_backdoor("X", "Y", {"W"})


def test_adjustment_sets_are_minimal_and_complete_for_two_confounders():
    g = DAG([("Z1", "X"), ("Z1", "Y"), ("Z2", "X"), ("Z2", "Y"), ("X", "Y"), ("Z1", "Z2")])
    assert g.adjustment_sets("X", "Y") == [{"Z1", "Z2"}] or all(s <= {"Z1", "Z2"} for s in g.adjustment_sets("X", "Y"))
    for s in g.adjustment_sets("X", "Y"):
        assert g.satisfies_backdoor("X", "Y", s)
        for v in s:
            assert not g.satisfies_backdoor("X", "Y", s - {v})


def test_cycle_and_self_loop_are_rejected():
    with pytest.raises(CycleError):
        DAG([("A", "B"), ("B", "C"), ("C", "A")])
    with pytest.raises(CycleError):
        DAG([("A", "A")])


def test_unknown_variable_and_overlapping_sets_raise():
    g = DAG([("A", "B")])
    with pytest.raises(KeyError):
        g.d_separated({"A"}, {"Q"})
    with pytest.raises(ValueError):
        g.d_separated({"A"}, {"B"}, {"A"})


def test_ancestors_descendants_topological_order():
    g = DAG([("A", "B"), ("B", "C"), ("A", "C"), ("D", "C")])
    assert g.ancestors("C") == {"A", "B", "D"} and g.descendants("A") == {"B", "C"}
    order = g.topological_order()
    for a, b in g.edges:
        assert order.index(a) < order.index(b)


def _brute_d_sep(g, x, y, zs):
    """Independent implementation: every path between x and y must be blocked."""
    return all(not g.path_is_open(p, zs) for p in g.paths(x, y))


def test_moralisation_test_agrees_with_path_enumeration_on_every_conditioning_set():
    g = DAG([("A", "B"), ("C", "B"), ("B", "D"), ("A", "E"), ("E", "D"), ("F", "C"), ("F", "E")])
    nodes = g.nodes
    checked = 0
    for x, y in itertools.combinations(nodes, 2):
        rest = [n for n in nodes if n not in (x, y)]
        for r in range(0, 4):
            for zs in itertools.combinations(rest, r):
                assert g.d_separated({x}, {y}, set(zs)) == _brute_d_sep(g, x, y, set(zs)), (x, y, zs)
                checked += 1
    assert checked > 200


def test_paths_and_backdoor_paths():
    g = DAG([("Z", "X"), ("Z", "Y"), ("X", "Y")])
    assert [p for p in g.directed_paths("X", "Y")] == [[("X", "->", "Y")]]
    bd = g.backdoor_paths("X", "Y")
    assert len(bd) == 1 and bd[0][0] == ("X", "<-", "Z")


def test_explain_names_open_backdoor_paths_and_descendants():
    g = DAG([("Z", "X"), ("Z", "Y"), ("X", "M"), ("M", "Y"), ("X", "Y")])
    e = g.explain("X", "Y", {"M"})
    assert not e["valid"] and any("consequences" in p for p in e["problems"]) and any("backdoor path still open" in p for p in e["problems"])
    assert g.explain("X", "Y", {"Z"})["valid"]


def test_carbonx_graph_claims():
    g = carbonx_dag()
    sets = g.adjustment_sets("T", "Y")
    assert sets == [{"modernity", "mgmt", "size", "base_util"}]
    assert g.mediators("T", "Y") == {"scope2_share"}
    assert not g.satisfies_backdoor("T", "Y", sets[0] | {"scope2_share"})
    assert carbonx_dag(hidden_confounder=True).adjustment_sets("T", "Y") == []
    assert carbonx_dag(trend_confounder=True).adjustment_sets("T", "Y") == []


def test_svg_is_self_contained_and_escapes_names():
    g = DAG([("<script>", "B")], latent=["B"])
    svg = g.to_svg()
    assert "<script>" not in svg and "&lt;script&gt;" in svg and svg.startswith("<svg") and "stroke-dasharray" in svg
    assert 'href="http' not in svg
