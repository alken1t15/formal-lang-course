"""Regression cases for type inference and word-constrained graph queries."""

import pytest

from project.task11 import program_to_tree
from project.task12 import exec_program, execute_tree, infer_types, typing_program


def test_tree_api_and_forward_mutual_recursion():
    tree, valid = program_to_tree("""
        let g is graph
        add edge (0,"a",1) to g
        add edge (1,"b",2) to g
        let p = "a" . q
        let q = "b" | p
        let r = return u,v where u reachable from v in g by p
    """)
    assert valid
    assert infer_types(tree) == {
        "g": "graph",
        "p": "RSM",
        "q": "RSM",
        "r": "Set<int * int>",
    }
    assert execute_tree(tree) == {"r": {(0, 2)}}


@pytest.mark.parametrize(
    "program, message",
    [
        ("let p = nope", "unknown name"),
        ('let p = n . "a" let n = 1', "forward reference"),
        ('let p = "a" . p let q = "b" . q let r = p & q', "regular operand"),
        ('let g is graph add edge (1,2,"a") to g', "expected char"),
        (
            'let g is graph let r = for x in ["a"] return x where x reachable from y in g by "a"',
            "expected int",
        ),
        (
            'let g is graph let r = for x in [1] for x in [2] return x where x reachable from y in g by "a"',
            "repeated filter",
        ),
        (
            'let g is graph let r = return z where x reachable from y in g by "a"',
            "unknown result vertex",
        ),
        ('let p = "a"^[2..1]', "repetition bound"),
    ],
)
def test_type_errors_are_located(program, message):
    assert not typing_program(program)
    with pytest.raises(TypeError, match=rf"Line 1, column \d+: .*{message}"):
        exec_program(program)


def test_invalid_syntax_reports_lexer_location():
    assert not typing_program("let n = @1")
    with pytest.raises(SyntaxError, match=r"Line 1, column 9"):
        exec_program("let n = @1")


def test_intersection_matches_words_even_on_parallel_edges():
    assert exec_program("""
        let g is graph
        add edge (0,"a",1) to g
        add edge (0,"b",1) to g
        let r = return u,v where u reachable from v in g by "a" & "b"
    """) == {"r": set()}


def test_recursive_intersection_applies_at_each_invocation():
    assert exec_program("""
        let g is graph
        add edge (0,"a",1) to g
        add edge (1,"a",2) to g
        add edge (2,"b",3) to g
        let p = ("a" . p | "b") & ("a" . "a" . "b" | "b")
        let r = return u,v where u reachable from v in g by p
    """) == {"r": {(2, 3)}}


def test_star_in_regular_guard_does_not_restart_another_alternative():
    assert exec_program("""
        let g is graph
        add edge (0,"a",1) to g
        add edge (1,"b",2) to g
        let q = ("a" . "b" | "b") & ("a"^[0..] | "b")
        let r = return u,v where u reachable from v in g by q
    """) == {"r": {(1, 2)}}


def test_nested_intersections_keep_epsilon():
    assert exec_program("""
        let g is graph
        add vertex 7 to g
        let p = "a" . p . "b" | "a"^[0]
        let q = p & ("a"^[0] & "b"^[0])
        let r = return u where u reachable from v in g by q
    """) == {"r": {7}}


def test_rebinding_graph_mutations_and_empty_filter():
    assert exec_program("""
        let g is graph
        let c = "a"
        let p = c^[1..]
        let c = "b"
        add edge (0,"a",1) to g
        add edge (0,c,1) to g
        remove edge (0,c,1) from g
        let r = for v in [0] return u where u reachable from v in g by p
        let none = return u where u reachable from v in g by c
        let empty = for v in none return u where u reachable from v in g by p
        remove vertices r from g
        let r = for v in r return u where u reachable from v in g by p
    """) == {"r": set(), "none": set(), "empty": set()}


def test_explicit_isolated_vertices_do_not_mutate_graph():
    assert exec_program("""
        let g is graph
        let p = "a"^[0]
        let r = for v in [1,2] for u in [2,3]
                return u,v where u reachable from v in g by p
        let s = return u where u reachable from v in g by p
    """) == {"r": {(2, 2)}, "s": set()}


def test_bounded_repetition_nested_select_and_return_projection():
    assert exec_program("""
        let g is graph
        add edge (0,"a",1) to g
        add edge (1,"a",2) to g
        add edge (2,"a",3) to g
        let r = for v in [0] return u where u reachable from v in g by "a"^[1..2]
        let s = for v in return u where u reachable from v in g by "a"^[2]
                for u in [3] return v,v where u reachable from v in g by "a"
    """) == {"r": {1, 2}, "s": {(2, 2)}}
