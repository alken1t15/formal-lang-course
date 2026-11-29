"""ANTLR parsing and parse-tree traversal for the graph query language."""

from antlr4 import (
    CommonTokenStream,
    InputStream,
    ParserRuleContext,
    ParseTreeWalker,
    Token,
)
from antlr4.error.ErrorListener import ErrorListener

from project.generated.GraphQueryLexer import GraphQueryLexer
from project.generated.GraphQueryListener import GraphQueryListener
from project.generated.GraphQueryParser import GraphQueryParser


class _SyntaxErrors(ErrorListener):
    def __init__(self):
        self.found = False

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        self.found = True


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    """Parse the entire input; report lexer errors as well as parser errors.

    Invalid input still returns ANTLR's recovered tree with a False flag.
    Diagnostics are collected rather than printed to stderr.
    """
    errors = _SyntaxErrors()
    lexer = GraphQueryLexer(InputStream(program))
    lexer.removeErrorListeners()
    lexer.addErrorListener(errors)
    parser = GraphQueryParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(errors)
    tree = parser.prog()
    return tree, not errors.found


class _NodeCounter(GraphQueryListener):
    def __init__(self):
        self.count = 0

    def enterEveryRule(self, ctx):
        self.count += 1

    def visitTerminal(self, node):
        self.count += 1

    def visitErrorNode(self, node):
        self.count += 1


def nodes_count(tree: ParserRuleContext) -> int:
    """Count rule and terminal nodes, including ANTLR's EOF terminal."""
    listener = _NodeCounter()
    ParseTreeWalker.DEFAULT.walk(listener, tree)
    return listener.count


class _ProgramWriter(GraphQueryListener):
    def __init__(self, start):
        self.position = start
        self.parts = []

    def visitTerminal(self, node):
        token = node.getSymbol()
        source = token.getInputStream()
        if token.type == Token.EOF:
            # EOF has no source text, but preserves trailing whitespace.
            self.parts.append(source.getText(self.position, source.size - 1))
        else:
            # Whitespace is skipped by the lexer; recover the gap using source
            # offsets while the listener visits actual terminals in tree order.
            self.parts.append(source.getText(self.position, token.stop))
            self.position = token.stop + 1


def tree_to_program(tree: ParserRuleContext) -> str:
    """Restore a valid parsed program, including its original whitespace."""
    start = 0 if isinstance(tree, GraphQueryParser.ProgContext) else tree.start.start
    listener = _ProgramWriter(start)
    ParseTreeWalker.DEFAULT.walk(listener, tree)
    return "".join(listener.parts)
