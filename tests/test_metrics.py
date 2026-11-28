import math

import networkx as nx
import pytest

from reddit_polarization.analysis.metrics import (
    assortativity_by_ideology,
    basic_stats,
    cross_cutting_fraction,
    echo_index,
    modularity_louvain,
    modularity_partition,
)


@pytest.fixture
def graph():
    """Two directed triangles (left a-b-c, right d-e-f), one cross edge c->d,
    and an unlabelled 'general' user g pointing at a."""
    G = nx.DiGraph()
    for n in "abc":
        G.add_node(n, ideology_label="left")
    for n in "def":
        G.add_node(n, ideology_label="right")
    G.add_node("g", ideology_label="general")
    G.add_edges_from([("a", "b"), ("b", "c"), ("c", "a"),
                      ("d", "e"), ("e", "f"), ("f", "d"),
                      ("c", "d"), ("g", "a")])
    return G


def test_basic_stats(graph):
    s = basic_stats(graph)
    assert s["n_nodes"] == 7
    assert s["n_edges"] == 8
    assert s["giant_frac"] == 1.0


def test_cross_cutting_and_echo(graph):
    # political subgraph: 7 edges, 1 crosses
    assert cross_cutting_fraction(graph) == pytest.approx(1 / 7)
    assert echo_index(graph) == pytest.approx(6 / 7)


def test_assortativity(graph):
    # mixing matrix e = [[3, 1], [0, 3]] / 7 gives r = 18/25
    assert assortativity_by_ideology(graph) == pytest.approx(0.72)


def test_modularity_of_label_partition(graph):
    # two communities with 3 internal edges and degree sum 7 each, m = 7
    assert modularity_partition(graph) == pytest.approx(5 / 14)


def test_louvain_recovers_the_two_triangles(graph):
    H = graph.subgraph("abcdef")
    Q, part = modularity_louvain(H)
    assert Q == pytest.approx(5 / 14)
    assert part["a"] == part["b"] == part["c"] != part["d"] == part["e"] == part["f"]


def test_empty_graph_gives_nan():
    G = nx.DiGraph()
    G.add_node("x", ideology_label="left")
    assert math.isnan(cross_cutting_fraction(G))
    assert math.isnan(assortativity_by_ideology(G))
