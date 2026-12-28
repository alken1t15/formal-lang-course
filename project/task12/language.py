"""Compile path expressions to a CFG, including regular word constraints."""

from collections import defaultdict, deque
from itertools import count, product

from pyformlang.cfg import CFG, Production, Terminal, Variable
from pyformlang.finite_automaton import Epsilon, EpsilonNFA

from project.task12.analysis import Kind


class RegularCompiler:
    """Build epsilon-NFA fragments for a regular operand of intersection."""

    def __init__(self, analysis):
        self.analysis = analysis
        self.cache = {}

    def automaton(self, expr):
        if expr not in self.cache:
            machine = EpsilonNFA()
            states = count()

            def fragment(item, start, end):
                op = item.op
                if op == "name":
                    definition = self.analysis.references[item.token]
                    fragment(definition.args[0], start, end)
                elif op == "char":
                    machine.add_transition(start, item.value, end)
                elif op == "group":
                    fragment(item.args[0], start, end)
                elif op == ".":
                    middle = next(states)
                    fragment(item.args[0], start, middle)
                    fragment(item.args[1], middle, end)
                elif op == "|":
                    for child in item.args:
                        fragment(child, start, end)
                elif op == "&":
                    left, right = map(self.automaton, item.args)
                    intersection = left.get_intersection(right)
                    indices = {state: next(states) for state in intersection.states}
                    for entry in intersection.start_states:
                        machine.add_transition(start, Epsilon(), indices[entry])
                    for final in intersection.final_states:
                        machine.add_transition(indices[final], Epsilon(), end)
                    for source, symbol, target in intersection:
                        machine.add_transition(indices[source], symbol, indices[target])
                else:
                    low, high = item.value
                    child = item.args[0]
                    repetitions = low if high is None else high
                    current = start
                    for index in range(repetitions):
                        if index >= low:
                            machine.add_transition(current, Epsilon(), end)
                        following = next(states)
                        fragment(child, current, following)
                        current = following
                    machine.add_transition(current, Epsilon(), end)
                    if high is None:
                        # A private loop avoids returning to a shared union
                        # entry after consuming a symbol.
                        loop, repeat_end = next(states), next(states)
                        machine.add_transition(current, Epsilon(), loop)
                        fragment(child, loop, repeat_end)
                        machine.add_transition(repeat_end, Epsilon(), loop)
                        machine.add_transition(repeat_end, Epsilon(), end)

            entry, exit_ = next(states), next(states)
            machine.add_start_state(entry)
            machine.add_final_state(exit_)
            fragment(expr, entry, exit_)
            self.cache[expr] = machine.minimize()
        return self.cache[expr]


class GrammarCompiler:
    """Build binary productions and attach a DFA guard to each intersection."""

    def __init__(self, analysis):
        self.analysis = analysis
        self.regular = RegularCompiler(analysis)
        self.rules = defaultdict(list)
        self.guards = {}
        self.variables = count()
        self.heads = {}

    def concat(self, left, right):
        head = next(self.variables)
        self.rules[head].append((left, right))
        return head

    def repeat(self, atom, low, high):
        empty = next(self.variables)
        self.rules[empty].append(())
        powers = [atom]

        def power(length):
            result = empty
            bit = 0
            while length:
                if bit == len(powers):
                    powers.append(self.concat(powers[-1], powers[-1]))
                if length & 1:
                    result = self.concat(result, powers[bit])
                length >>= 1
                bit += 1
            return result

        prefix = power(low)
        tail = next(self.variables)
        if high is None:
            self.rules[tail].extend([(), (atom, tail)])
        else:
            # 0..n is the union of 0..(2^k-1) and 2^k + (0..n-2^k).
            # The first interval is built from independent optional powers.
            def up_to(limit):
                if not limit:
                    return empty
                bit = limit.bit_length() - 1
                smaller = empty
                for index in range(bit):
                    optional = next(self.variables)
                    self.rules[optional].extend([(), (power(1 << index),)])
                    smaller = self.concat(smaller, optional)
                head = next(self.variables)
                self.rules[head].extend(
                    [(smaller,), (power(1 << bit), up_to(limit - (1 << bit)))]
                )
                return head

            self.rules[tail].append((up_to(high - low),))
        return prefix, tail

    def build(self, root):
        start = self.emit(root)
        if self.guards:
            return self.materialize_guards(start)
        return CFG(
            start_symbol=Variable(start),
            productions={
                Production(
                    Variable(head),
                    [
                        Terminal(item) if isinstance(item, str) else Variable(item)
                        for item in body
                    ],
                )
                for head, bodies in self.rules.items()
                for body in bodies
            },
        )

    def emit(self, expr):
        if expr in self.heads:
            return self.heads[expr]
        head = next(self.variables)
        self.heads[expr] = head  # Reserve before following recursive bindings.
        op = expr.op
        if op == "name":
            definition = self.analysis.references[expr.token]
            body = (self.emit(definition.args[0]),)
        elif op == "char":
            body = (expr.value,)
        elif op == "|":
            self.rules[head].extend((self.emit(child),) for child in expr.args)
            return head
        elif op == "&":
            left, right = expr.args
            if self.analysis.kinds[right] is Kind.RSM:
                left, right = right, left
            self.guards[head] = self.regular.automaton(right)
            body = (self.emit(left),)
        elif op == "^":
            body = self.repeat(self.emit(expr.args[0]), *expr.value)
        else:
            body = tuple(map(self.emit, expr.args))
        self.rules[head].append(body)
        return head

    def materialize_guards(self, start):
        """Expand only requested products of grammar variables and DFA runs.

        A run (guard, p, q) requires the derived word to take that DFA from p
        to q. A recursive guarded rule adds its own run at every invocation.
        """
        transitions = {guard: dfa.to_dict() for guard, dfa in self.guards.items()}
        pending = deque()
        names = {}

        def variable(head, runs):
            key = head, runs
            if key not in names:
                names[key] = Variable(len(names))
                pending.append(key)
            return names[key]

        root = variable(start, frozenset())
        productions = set()
        while pending:
            head, runs = pending.popleft()
            lhs = names[head, runs]
            if len({(guard, source) for guard, source, _ in runs}) < len(runs):
                continue  # A DFA cannot assign two destinations to one run.
            for body in self.rules[head]:
                if head in self.guards:
                    dfa = self.guards[head]
                    for final in dfa.final_states:
                        child = variable(
                            body[0], runs | {(head, dfa.start_state, final)}
                        )
                        productions.add(Production(lhs, [child]))
                elif not body:
                    if all(source == target for _, source, target in runs):
                        productions.add(Production(lhs, []))
                elif isinstance(body[0], str):
                    letter = body[0]
                    if all(
                        transitions[g].get(p, {}).get(letter) == q for g, p, q in runs
                    ):
                        productions.add(Production(lhs, [Terminal(letter)]))
                elif len(body) == 1:
                    productions.add(Production(lhs, [variable(body[0], runs)]))
                else:
                    ordered_runs = tuple(runs)
                    for middle in product(
                        *(self.guards[g].states for g, _, _ in ordered_runs)
                    ):
                        left = frozenset(
                            (g, p, m) for (g, p, _), m in zip(ordered_runs, middle)
                        )
                        right = frozenset(
                            (g, m, q) for (g, _, q), m in zip(ordered_runs, middle)
                        )
                        productions.add(
                            Production(
                                lhs, [variable(body[0], left), variable(body[1], right)]
                            )
                        )
        return CFG(start_symbol=root, productions=productions)
