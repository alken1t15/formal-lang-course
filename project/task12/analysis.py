"""Read the ANTLR tree into expressions and infer binding types."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

from antlr4 import Token

from project.generated.GraphQueryVisitor import GraphQueryVisitor


@dataclass(eq=False)
class Expr:
    op: str
    token: Token
    args: tuple = ()
    value: object = None


@dataclass
class Query:
    graph: Token
    source: Token
    target: Token
    returns: tuple[Token, ...]
    filters: tuple[tuple[Token, Expr], ...]


class ReadExpressions(GraphQueryVisitor):
    def visitExpr(self, ctx):
        if ctx.NUM():
            return Expr("int", ctx.start, value=int(ctx.start.text))
        return self.visit(ctx.getChild(0))

    def visitEdge_expr(self, ctx):
        return Expr("edge", ctx.start, tuple(map(self.visit, ctx.expr())))

    def visitSet_expr(self, ctx):
        return Expr("set", ctx.start, tuple(map(self.visit, ctx.expr())))

    def visitRegexp(self, ctx):
        if ctx.CHAR():
            return Expr("char", ctx.start, value=ctx.start.text[1])
        if ctx.VAR():
            return Expr("name", ctx.start)
        children = tuple(map(self.visit, ctx.regexp()))
        if ctx.repeat_range():
            bounds = ctx.repeat_range()
            numbers = [int(token.getText()) for token in bounds.NUM()]
            high = (
                numbers[-1]
                if len(numbers) == 2 or bounds.getChildCount() == 3
                else None
            )
            return Expr("^", bounds.start, children, (numbers[0], high))
        if len(children) == 1:
            return Expr("group", ctx.start, children)
        return Expr(ctx.getChild(1).getText(), ctx.getChild(1).symbol, children)

    def visitSelect(self, ctx):
        *returns, target, source, graph = (node.symbol for node in ctx.VAR())
        filters = tuple(
            (item.VAR().symbol, self.visit(item.expr())) for item in ctx.v_filter()
        )
        return Expr(
            "select",
            ctx.start,
            (self.visit(ctx.expr()),),
            Query(graph, source, target, tuple(returns), filters),
        )


class Kind(Enum):
    INT = "int"
    CHAR = "char"
    EDGE = "edge"
    GRAPH = "graph"
    VERTICES = "Set<int>"
    PAIRS = "Set<int * int>"
    FA = "FA"
    RSM = "RSM"


LANGUAGE_KINDS = {Kind.CHAR, Kind.FA, Kind.RSM}
LANGUAGE_OPS = {"name", "group", "^", ".", "|", "&"}


def type_error(token, message):
    raise TypeError(f"Line {token.line}, column {token.column + 1}: {message}")


class Analysis:
    """Resolve each reference to a particular definition, even after rebinding."""

    def __init__(self, tree):
        if error := getattr(tree, "syntax_error", None):
            raise SyntaxError(error)
        reader = ReadExpressions()
        self.statements = []
        self.definitions = defaultdict(list)
        self.positions = defaultdict(list)
        self.references = {}
        self.kinds = {}
        self.active = set()
        for wrapper in tree.stmt():
            stmt = wrapper.getChild(0)
            token = stmt.VAR().symbol
            expr = reader.visit(stmt.expr()) if hasattr(stmt, "expr") else None
            op = stmt.getChild(0).getText()
            if op == "let":
                op = "declare" if expr is None else "bind"
            item = Expr(
                op, token, () if expr is None else (expr,), stmt.getChild(1).getText()
            )
            self.statements.append(item)
            if op in {"declare", "bind"}:
                self.definitions[token.text].append(item)
                self.positions[token.text].append(token.tokenIndex)

        for item in self.statements:
            if item.op in {"declare", "bind"}:
                self.binding_kind(item)
            else:
                self.require(
                    item.token, self.binding_kind(self.resolve(item.token)), Kind.GRAPH
                )
                expected = {
                    "vertex": Kind.INT,
                    "edge": Kind.EDGE,
                    "vertices": Kind.VERTICES,
                }
                operand = item.args[0]
                self.require(operand.token, self.infer(operand), expected[item.value])

    def resolve(self, token, binding=None, *, forward=False):
        boundary = token if binding is None else binding.token
        index = bisect_left(self.positions.get(token.text, ()), boundary.tokenIndex)
        definitions = self.definitions.get(token.text, ())
        if index:
            definition = definitions[index - 1]
        elif forward and definitions:
            definition = definitions[0]
            if self.binding_kind(definition) not in LANGUAGE_KINDS:
                type_error(
                    token, f"forward reference '{token.text}' must name a language"
                )
        else:
            type_error(token, f"unknown name '{token.text}'")
        self.references[token] = definition
        return definition

    def binding_kind(self, binding):
        if binding.op == "declare":
            return Kind.GRAPH
        if binding in self.active:
            return Kind.RSM
        if binding not in self.kinds:
            self.active.add(binding)
            expr = binding.args[0]
            self.kinds[binding] = self.infer(expr, binding)
            self.active.remove(binding)
        return self.kinds[binding]

    @staticmethod
    def require(token, actual, expected):
        if actual is not expected:
            type_error(token, f"expected {expected.value}, got {actual.value}")

    def language_kind(self, expr, binding):
        kind = self.infer(expr, binding)
        if kind not in LANGUAGE_KINDS:
            type_error(expr.token, f"expected a path expression, got {kind.value}")
        return Kind.FA if kind is Kind.CHAR else kind

    def infer(self, expr, binding=None):
        if expr in self.kinds:
            return self.kinds[expr]
        kind = self._infer(expr, binding)
        self.kinds[expr] = kind
        return kind

    def _infer(self, expr, binding):
        op = expr.op
        if op == "int":
            return Kind.INT
        if op == "char":
            return Kind.CHAR
        if op == "name":
            forward = binding is not None and binding.args[0].op in LANGUAGE_OPS
            definition = self.resolve(expr.token, binding, forward=forward)
            return self.binding_kind(definition)
        if op in {"edge", "set"}:
            expected = (
                (Kind.INT, Kind.CHAR, Kind.INT)
                if op == "edge"
                else (Kind.INT,) * len(expr.args)
            )
            for operand, kind in zip(expr.args, expected):
                self.require(operand.token, self.infer(operand, binding), kind)
            return Kind.EDGE if op == "edge" else Kind.VERTICES
        if op == "select":
            return self.check_query(expr, binding)
        kinds = [self.language_kind(operand, binding) for operand in expr.args]
        if op == "^":
            low, high = expr.value
            if high is not None and low > high:
                type_error(expr.token, "lower repetition bound exceeds upper bound")
        if op == "&" and kinds == [Kind.RSM, Kind.RSM]:
            type_error(expr.token, "intersection requires at least one regular operand")
        return Kind.RSM if Kind.RSM in kinds else Kind.FA

    def check_query(self, expr, binding):
        query = expr.value
        self.require(
            query.graph,
            self.binding_kind(self.resolve(query.graph, binding)),
            Kind.GRAPH,
        )
        endpoints = {query.source.text, query.target.text}
        seen = set()
        for token, vertices in query.filters:
            if token.text not in endpoints or token.text in seen:
                type_error(
                    token, f"invalid or repeated filter for vertex '{token.text}'"
                )
            seen.add(token.text)
            self.require(vertices.token, self.infer(vertices, binding), Kind.VERTICES)
        for token in query.returns:
            if token.text not in endpoints:
                type_error(token, f"unknown result vertex '{token.text}'")
        self.language_kind(expr.args[0], binding)
        return Kind.VERTICES if len(query.returns) == 1 else Kind.PAIRS

    def binding_types(self):
        return {
            name: self.binding_kind(items[-1]).value
            for name, items in self.definitions.items()
        }
