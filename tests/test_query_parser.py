"""Syntax, ANTLR traversal and exact text round trips for task 11."""

import pytest
from antlr4 import ParserRuleContext

from project.generated.GraphQueryParser import GraphQueryParser
from project.task11 import nodes_count, program_to_tree, tree_to_program


@pytest.mark.parametrize(
    "program",
    [
        "",
        " \t\r\n",
        "let g is graph",
        "let v123 = 0",
        'let c = "z"',
        "add vertex 12 to g",
        'add edge (1,"a",2) to g',
        "remove vertex 1 from g",
        'remove edge (1,"a",2) from g',
        "remove vertices [1,2] from g",
        'let x = [1,"a",(1,"b",2),[3,4]]',
        'let q = ("a" . p)^[0..] & q | "c"^[1..3]',
        "let r = return u where u reachable from v in g by q",
        "let r = for v in [1,2] return u,v where u reachable from v in g by q",
        "let r = for v in [1] for u in [2] return u,v where u reachable from v in g by q",
        "let r = for v in return x where x reachable from y in g by q return u where u reachable from v in g by q",
        '\n\tlet g is graph\r\nadd edge ( 1 , "a" , 2 ) to g  \n',
        "let g is graph <EOF>\n",
    ],
)
def test_valid_program_round_trip_preserves_text_and_tree(program):
    tree, valid = program_to_tree(program)
    assert valid and isinstance(tree, ParserRuleContext)
    restored = tree_to_program(tree)
    assert restored == program
    reparsed, valid_again = program_to_tree(restored)
    assert valid_again
    assert reparsed.toStringTree(recog=reparsed.parser) == tree.toStringTree(
        recog=tree.parser
    )
    assert nodes_count(tree) == nodes_count(reparsed)


@pytest.mark.parametrize(
    "program",
    [
        "let g is",
        "let = 1",
        "let a 1",
        "let a =",
        "let a = 01",
        "let a = -1",
        "let A = 1",
        "let a_b = 1",
        "let let = 1",
        'let a = "ab"',
        'let a = "A"',
        'let a = ""',
        'let a = "a',
        "let a = @1",
        "let a = 1 @",
        "let a = []",
        "let a = [1,]",
        "let a = [1 2]",
        'let a = (1,"a")',
        'let a = (1,"a",2,3)',
        'let a = "a"^[1]',
        'let a = "a"^[..3]',
        'let a = "a"^[1...3]',
        'let a = "a" |',
        'let a = "a" "b"',
        'let a = ("a"',
        "add vertices [1] to g",
        "remove vertex 1 to g",
        "let r = return u,v,w where u reachable from v in g by q",
        "let r = return u where u reachable from v in g",
        "<EOF> let g is graph",
        "let g is graph <EOF> <EOF>",
    ],
)
def test_invalid_program_reports_false_without_diagnostics(program, capsys):
    tree, valid = program_to_tree(program)
    assert isinstance(tree, ParserRuleContext)
    assert not valid
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_node_count_includes_rule_nodes_terminals_and_eof():
    tree, valid = program_to_tree("let g is graph")
    assert valid
    # prog, stmt, declare; four keyword/name terminals; EOF.
    assert nodes_count(tree) == 8
    empty, valid = program_to_tree("")
    assert valid and nodes_count(empty) == 2


def test_node_counter_agrees_with_independent_iterative_tree_walk():
    tree, valid = program_to_tree('let q = ("a" | "b")^[1..] . q let s = [1,2,3]')
    assert valid
    pending, expected = [tree], 0
    while pending:
        node = pending.pop()
        expected += 1
        pending.extend(node.getChild(i) for i in range(node.getChildCount()))
    assert nodes_count(tree) == expected


def test_regexp_precedence_and_associativity():
    tree, valid = program_to_tree('let q = "a" | "b" & "c" . "d"^[1..2]')
    assert valid
    union = tree.stmt(0).bind().expr().regexp()
    assert union.getChild(1).getText() == "|"
    intersection = union.regexp(1)
    assert intersection.getChild(1).getText() == "&"
    concatenation = intersection.regexp(1)
    assert concatenation.getChild(1).getText() == "."
    repeat = concatenation.regexp(1)
    assert repeat.getChild(1).getText() == "^"
    tree, valid = program_to_tree('let q = "a" . "b" . "c"')
    assert valid
    concat = tree.stmt(0).bind().expr().regexp()
    assert concat.regexp(0).getChild(1).getText() == "."


def test_type_errors_are_left_for_the_interpreter_task():
    # Parsing checks syntax only; neither bindings nor types are evaluated here.
    _, valid = program_to_tree('let x = unknown let y = ("a",1,[2])')
    assert valid


def test_tree_functions_use_antlr_walker(monkeypatch):
    import project.task11 as task11

    original = task11.ParseTreeWalker.DEFAULT.walk
    calls = []

    def walk(listener, tree):
        calls.append(type(listener))
        return original(listener, tree)

    monkeypatch.setattr(task11.ParseTreeWalker.DEFAULT, "walk", walk)
    tree, valid = program_to_tree("let g is graph")
    assert valid
    assert nodes_count(tree) == 8
    assert tree_to_program(tree) == "let g is graph"
    assert task11._NodeCounter in calls and task11._ProgramWriter in calls


def test_reconstruction_does_not_write_eof_as_program_text():
    tree, valid = program_to_tree('  let x = "a"  ')
    assert valid
    assert tree.EOF().getSymbol().type == GraphQueryParser.EOF
    assert tree_to_program(tree) == '  let x = "a"  '
