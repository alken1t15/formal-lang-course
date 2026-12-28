"""Type-check and execute GraphQuery programs."""

from networkx import MultiDiGraph

from project.task7 import matrix_based_cfpq
from project.task11 import program_to_tree
from project.task12.analysis import Analysis, Kind
from project.task12.language import GrammarCompiler


def infer_types(tree) -> dict[str, str]:
    """Infer binding types from an ANTLR tree or raise a located error."""
    return Analysis(tree).binding_types()


def typing_program(program: str) -> bool:
    """Check syntax and types without evaluating queries or mutating graphs."""
    try:
        infer_types(program_to_tree(program, allow_exact_repeat=True)[0])
    except (SyntaxError, TypeError):
        return False
    return True


def execute_tree(tree) -> dict[str, set]:
    """Execute a parsed program after checking all of its types."""
    analysis = Analysis(tree)
    return _Interpreter(analysis).execute()


def exec_program(program: str) -> dict[str, set]:
    """Return results of select bindings, or raise a located program error."""
    return execute_tree(program_to_tree(program, allow_exact_repeat=True)[0])


class _Interpreter:
    def __init__(self, analysis):
        self.analysis = analysis
        self.values = {}

    def execute(self):
        results = {}
        for statement in self.analysis.statements:
            op = statement.op
            if op == "declare":
                self.values[statement] = MultiDiGraph()
                continue
            expr = statement.args[0]
            if op == "bind":
                if self.analysis.kinds[statement] not in {Kind.FA, Kind.RSM}:
                    value = self.evaluate(expr)
                    self.values[statement] = value
                    if expr.op == "select":
                        results[statement.token.text] = value
                continue
            graph = self.lookup(statement.token)
            value = self.evaluate(expr)
            self.update_graph(graph, op, statement.value, value)
        return results

    def lookup(self, token):
        binding = self.analysis.references[token]
        if binding not in self.values:
            # A forward reference can resolve to a literal character or alias.
            self.values[binding] = self.evaluate(binding.args[0])
        return self.values[binding]

    def evaluate(self, expr):
        if expr.op in {"int", "char"}:
            return expr.value
        if expr.op == "name":
            return self.lookup(expr.token)
        if expr.op == "edge":
            return tuple(map(self.evaluate, expr.args))
        if expr.op == "set":
            return set(map(self.evaluate, expr.args))
        return self.select(expr)

    @staticmethod
    def update_graph(graph, op, kind, value):
        if kind == "edge":
            source, label, target = value
            if op == "add":
                graph.add_edge(source, target, key=label, label=label)
            elif graph.has_edge(source, target, label):
                graph.remove_edge(source, target, key=label)
        elif op == "add":
            graph.add_node(value)
        else:
            graph.remove_nodes_from(value if kind == "vertices" else [value])

    def select(self, expr):
        query = expr.value
        graph = self.lookup(query.graph)
        filters = {token.text: self.evaluate(value) for token, value in query.filters}
        if any(not vertices for vertices in filters.values()):
            return set()
        starts = filters.get(query.source.text)
        finals = filters.get(query.target.text)

        # A filter can mention an isolated vertex absent from edge declarations.
        # It exists for this query only. Unfiltered endpoints use the actual graph.
        actual_nodes = set(graph)
        extra = ((starts or set()) | (finals or set())) - actual_nodes
        if extra:
            graph = graph.copy()
            graph.add_nodes_from(extra)
        if starts is None:
            starts = actual_nodes
        if finals is None:
            finals = actual_nodes
        if not starts or not finals:
            return set()

        grammar = GrammarCompiler(self.analysis).build(expr.args[0])
        pairs = matrix_based_cfpq(grammar, graph, starts, finals)
        if query.source.text == query.target.text:
            pairs = {(a, b) for a, b in pairs if a == b}
        first = query.returns[0].text
        if len(query.returns) == 1:
            return {a if first == query.source.text else b for a, b in pairs}
        if first == query.returns[1].text:
            projected = {a if first == query.source.text else b for a, b in pairs}
            return {(node, node) for node in projected}
        # Existing course algorithms expose pairs in source, target order.
        return pairs
