"""Resolve literal bindings for the refactor checks without importing the scanned code."""

import ast

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def walk_module_scope(tree, *, enter_classes=False, enter_comprehensions=True):
    """Visit module bindings and optionally the code that defines classes."""
    yield tree
    if isinstance(tree, FUNCTIONS):
        children = [tree.args, *tree.decorator_list]
    elif isinstance(tree, ast.Lambda):
        children = [tree.args]
    elif isinstance(tree, ast.arguments):
        children = [*tree.defaults, *(node for node in tree.kw_defaults if node is not None)]
    elif isinstance(tree, ast.comprehension):
        children = [tree.iter, *tree.ifs]
    elif isinstance(tree, ast.ClassDef) and not enter_classes:
        children = [*tree.decorator_list, *tree.bases, *tree.keywords]
    elif not enter_comprehensions and isinstance(tree, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        children = [tree.generators[0].iter]
    else:
        children = ast.iter_child_nodes(tree)
    for child in children:
        yield from walk_module_scope(child, enter_classes=enter_classes, enter_comprehensions=enter_comprehensions)


def get_binding(node):
    """A module or class binding, including names stored as strings in the AST."""
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        return node.id
    if isinstance(node, ast.alias):
        return node.asname or node.name.partition('.')[0]
    if isinstance(node, (*FUNCTIONS, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        return node.name
    if isinstance(node, ast.MatchMapping):
        return node.rest
    return None


def get_assigned_values(target, value):
    """Pair bare names with their RHS, including fixed-length literal unpacking."""
    if isinstance(target, ast.Name):
        yield target.id, value
    elif (isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List))
          and len(target.elts) == len(value.elts)):
        for item, part in zip(target.elts, value.elts, strict=True):
            yield from get_assigned_values(item, part)


def get_literal_truth(node):
    """Return None when the result depends on a runtime binding."""
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        truth = get_literal_truth(node.operand)
        return None if truth is None else not truth
    if isinstance(node, ast.Dict):
        if not node.keys or any(key is not None for key in node.keys):
            return bool(node.keys)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        if not node.elts or any(not isinstance(item, ast.Starred) for item in node.elts):
            return bool(node.elts)
    return None


def _get_guard_truth(node):
    """Test a match guard's result after visiting its side effects."""
    if isinstance(node, ast.NamedExpr):
        return _get_guard_truth(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        truth = _get_guard_truth(node.operand)
        return None if truth is None else not truth
    if isinstance(node, ast.IfExp):
        test = _get_guard_truth(node.test)
        if test is not None:
            return _get_guard_truth(node.body if test else node.orelse)
        yes = _get_guard_truth(node.body)
        return yes if yes is _get_guard_truth(node.orelse) else None
    if isinstance(node, ast.BoolOp):
        stopping_value = isinstance(node.op, ast.Or)
        values = [_get_guard_truth(value) for value in node.values]
        if stopping_value in values:
            return stopping_value
        return None if None in values else not stopping_value
    return get_literal_truth(node)


def get_copy_source(call):
    """The source object for dict.copy and the copy module's copy functions."""
    if call.args:
        return call.args[0]
    return next((kw.value for kw in call.keywords if kw.arg == 'x'), None)


def get_operands(node, *, nonempty=False, results_only=False):
    """Yield evaluated operands or possible results of the expression."""
    if isinstance(node, ast.IfExp):
        truth = _get_guard_truth(node.test)
        if truth is not False:
            yield node.body
        if truth is not True:
            yield node.orelse
        return
    stop_when = isinstance(node.op, ast.Or)
    for value in node.values[:-1]:
        truth = _get_guard_truth(value)
        can_return = truth is None or truth is stop_when
        # A false 'and' operand is empty on an immediate read of its keys.
        if (not results_only or can_return) and (not nonempty or stop_when):
            yield value
        if truth is stop_when:
            return
    yield node.values[-1]


class BindingVisitor(ast.NodeVisitor):
    """Track aliases at definition time, then visit bodies with their enclosing bindings."""

    def __init__(self, initial):
        self.aliases = initial.copy()
        self.choices = {}
        self.deferred = []
        self.class_parent = None

    def _get_sources(self, source):
        """Resolve each possible binding once, even if choices refer to each other."""
        if source not in self.choices:
            return {source}
        pending = [source]
        seen = set()
        results = set()
        while pending:
            candidate = pending.pop()
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate in self.choices:
                pending.extend(self.choices[candidate])
            else:
                results.add(candidate)
        return results

    def visit_Module(self, node):
        self._visit_scope(node.body)

    def _visit_scope(self, body, args=None):
        outer, pending = self.aliases, self.deferred
        self.aliases, self.deferred = outer.copy(), []
        if args:
            self._shadow_parameters(args)
        for item in body:
            self.visit(item)
        for function in self.deferred:
            self._visit_scope(function.body, function.args)
        self.aliases, self.deferred = outer, pending

    def _shadow_parameters(self, args):
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
            if arg:
                self.aliases[arg.arg] = ''

    def _shadow_target(self, target):
        for node in ast.walk(target):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                self.aliases[node.id] = ''

    def visit_FunctionDef(self, node):
        # Decorators and defaults use the current bindings. Later test calls
        # resolve global names after the module has finished importing.
        for item in node.decorator_list:
            self.visit(item)
        self.visit(node.args)
        if node.returns:
            self.visit(node.returns)
        self.aliases[node.name] = ''
        self.deferred.append(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        for item in [*node.decorator_list, *node.bases, *node.keywords]:
            self.visit(item)
        # Methods close over the enclosing function or module, not the class.
        outer, parent = self.aliases, self.class_parent
        self.class_parent = outer if parent is None else parent
        self.aliases = self.class_parent.copy()
        for item in node.body:
            self.visit(item)
        self.aliases, self.class_parent = outer, parent
        self.aliases[node.name] = ''

    def _bind_iteration(self, target, iterable):
        self._shadow_target(target)

    def visit_Lambda(self, node):
        self.visit(node.args)
        outer, parent = self.aliases, self.class_parent
        self.aliases = (outer if parent is None else parent).copy()
        self.class_parent = None
        self._shadow_parameters(node.args)
        self.visit(node.body)
        self.aliases, self.class_parent = outer, parent

    def _visit_comprehension(self, node, *values):
        # Only the outermost iterable is evaluated in the class body.
        self.visit(node.generators[0].iter)
        outer, parent = self.aliases, self.class_parent
        self.aliases = (outer if parent is None else parent).copy()
        self.class_parent = None
        for index, generator in enumerate(node.generators):
            if index:
                self.visit(generator.iter)
            self._bind_iteration(generator.target, generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        for value in values:
            self.visit(value)
        self.aliases, self.class_parent = outer, parent

    def visit_ListComp(self, node):
        self._visit_comprehension(node, node.elt)

    visit_SetComp = visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node):
        self._visit_comprehension(node, node.key, node.value)

    def visit_ExceptHandler(self, node):
        if node.type:
            self.visit(node.type)
        if node.name:
            self.aliases[node.name] = ''
        for item in node.body:
            self.visit(item)
        if node.name:
            # Python deletes the exception target when leaving the handler.
            self.aliases[node.name] = ''

    def visit_Delete(self, node):
        self.generic_visit(node)
        for target in node.targets:
            self._shadow_target(target)

    def visit_Import(self, node):
        for item in node.names:
            root = item.name.partition('.')[0]
            self.aliases[item.asname or root] = item.name if item.asname else root

    def visit_ImportFrom(self, node):
        for item in node.names:
            self.aliases[item.asname or item.name] = f'{node.module}.{item.name}'

    def visit_Assign(self, node):
        # A rebinding such as reset = reset() calls the old value first.
        self.generic_visit(node)
        if node.value is None:
            return
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        bindings = {name: self.get_dotted(value) for target in targets
                    for name, value in get_assigned_values(target, node.value)}
        for target in targets:
            self._shadow_target(target)
        self.aliases.update(bindings)

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def get_dotted(self, node):
        if isinstance(node, ast.NamedExpr):
            return self.get_dotted(node.value)
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f'{self.get_dotted(node.value)}.{node.attr}'
        return ''


class WriteVisitor(BindingVisitor):
    """Track aliases and possible keys across control-flow paths."""

    def __init__(self, initial):
        super().__init__(initial)
        self.mappings = {}
        self.parts = {}
        self.breaks = []
        self.continues = []
        self.interrupted = None

    def _get_choice(self, sources):
        if len(sources) == 1:
            return next(iter(sources))
        token = f'<path>{len(self.choices)}'
        self.choices[token] = sources
        return token

    def _visit_scope(self, body, args=None):
        # A function under inspection does not execute while its siblings
        # are defined. Keep its changes to known keys local to this walk.
        outer = self.mappings
        self.mappings = outer.copy()
        super()._visit_scope(body, args)
        self.mappings = outer

    def _snapshot(self):
        # Writes replace key sets, so snapshots can share them.
        return self.aliases.copy(), self.mappings.copy()

    def _join_paths(self, paths):
        aliases, mappings = zip(*paths, strict=True)
        self.aliases = {name: self._get_choice({branch.get(name, name) for branch in aliases})
                        for name in set().union(*aliases)}
        self.mappings = {owner: set().union(*(branch.get(owner, ()) for branch in mappings))
                         for owner in set().union(*mappings)}

    def _visit_paths(self, *paths):
        incoming = self.aliases, self.mappings
        exits = []
        for body in paths:
            self.aliases, self.mappings = self._snapshot()
            for stmt in body:
                self.visit(stmt)
            exits.append((self.aliases, self.mappings))
            self.aliases, self.mappings = incoming
        self._join_paths(exits)

    def visit_If(self, node):
        self.visit(node.test)
        truth = get_literal_truth(node.test)
        if truth is not None:
            for stmt in node.body if truth else node.orelse:
                self.visit(stmt)
            return
        self._visit_paths(node.body, node.orelse)

    def visit_IfExp(self, node):
        self.visit(node.test)
        self._visit_paths(*((arm,) for arm in get_operands(node)))

    def visit_BoolOp(self, node):
        # Each unknown operand can short circuit before a later overwrite.
        exits = []
        for value in get_operands(node):
            self.visit(value)
            if value is not node.values[-1] and _get_guard_truth(value) is None:
                exits.append(self._snapshot())
        if exits:
            self._join_paths([*exits, self._snapshot()])

    def _visit_guard(self, node):
        """Keep the effects of operands evaluated on each way out of a guard."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            passed, failed = self._visit_guard(node.operand)
            return failed, passed
        if isinstance(node, ast.BoolOp):
            stop_on_true = isinstance(node.op, ast.Or)
            stops = []
            for value in node.values:
                passed, failed = self._visit_guard(value)
                stops.extend(passed if stop_on_true else failed)
                onward = failed if stop_on_true else passed
                if not onward:
                    break
                self._join_paths(onward)
            return (stops, onward) if stop_on_true else (onward, stops)
        if isinstance(node, ast.IfExp):
            passed, failed = [], []
            for paths, arm in zip(self._visit_guard(node.test), (node.body, node.orelse), strict=True):
                if paths:
                    self._join_paths(paths)
                    yes, no = self._visit_guard(arm)
                    passed.extend(yes)
                    failed.extend(no)
            return passed, failed
        self.visit(node)
        truth = _get_guard_truth(node)
        state = self._snapshot()
        if truth is not None:
            return ([state], []) if truth else ([], [state])
        # A known dictionary that tested false cannot contribute any keys
        # on that path. Keep its original contents on the successful path.
        target = node.target if isinstance(node, ast.NamedExpr) else node
        if isinstance(target, ast.Name):
            owner = self.get_dotted(target)
            if owner in self.mappings:
                empty = self.mappings.copy()
                empty[owner] = set()
                return [state], [(state[0], empty)]
        return [state], [state]

    def visit_Match(self, node):
        def irrefutable(pattern):
            if isinstance(pattern, ast.MatchAs):
                return pattern.pattern is None or irrefutable(pattern.pattern)
            return isinstance(pattern, ast.MatchOr) and any(irrefutable(p) for p in pattern.patterns)

        self.visit(node.subject)
        # The subject is evaluated once. A failed guard can rebind its
        # input names before a later case examines the original object.
        subject = self.get_dotted(node.subject)
        exits = []
        for case in node.cases:
            remaining = []
            if not irrefutable(case.pattern):
                remaining.append(self._snapshot())
            self._bind_match_pattern(case.pattern, subject)
            if case.guard is None:
                passed = [self._snapshot()]
            else:
                passed, failed = self._visit_guard(case.guard)
                remaining.extend(failed)
            if passed:
                self._join_paths(passed)
                for stmt in case.body:
                    self.visit(stmt)
                exits.append(self._snapshot())
            if not remaining:
                break
            self._join_paths(remaining)
        else:
            exits.append(self._snapshot())
        self._join_paths(exits)

    @staticmethod
    def _get_key(node):
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int)):
            return -node.operand.value
        return node.value if isinstance(node, ast.Constant) else None

    def _remember_parts(self, token, node):
        # Keep one level of evaluated references per object. In particular,
        # do not re-resolve a name in a literal when matching its alias.
        if isinstance(node, (ast.List, ast.Tuple)) and not any(isinstance(item, ast.Starred) for item in node.elts):
            self.parts[token] = tuple(self.get_dotted(item) for item in node.elts)
        elif isinstance(node, ast.Dict) and all(isinstance(key, ast.Constant) for key in node.keys):
            self.parts[token] = {key.value: self.get_dotted(value)
                                 for key, value in zip(node.keys, node.values, strict=True)}

    def _get_parts(self, owner):
        return self.parts.get(owner)

    def _get_sequence_options(self, owner):
        parts = self._get_parts(owner)
        return (parts,) if isinstance(parts, tuple) else ()

    def _get_item(self, owner, key):
        parts = self._get_parts(owner)
        if isinstance(parts, tuple) and isinstance(key, int) and -len(parts) <= key < len(parts):
            return parts[key]
        if isinstance(parts, dict):
            return parts.get(key, '')
        return ''

    def _get_subscript(self, subject, index):
        key = self._get_key(index)
        return self._get_choice({self._get_item(owner, key) for owner in self._get_sources(subject)})

    def _get_rest(self, owner, excluded):
        token = f'<rest>{len(self.parts)}'
        parts = self.parts.get(owner, {})
        self.parts[token] = {key: value for key, value in parts.items() if key not in excluded}
        self.mappings[token] = set(self.mappings.get(owner, ())) - excluded
        return token

    def _get_star(self, items):
        token = f'<star>{len(self.parts)}'
        self.parts[token] = items
        return token

    def _get_match_captures(self, pattern, subject):
        if isinstance(pattern, ast.MatchAs):
            if pattern.name:
                yield pattern.name, subject
            if pattern.pattern:
                yield from self._get_match_captures(pattern.pattern, subject)
        elif isinstance(pattern, ast.MatchOr):
            for arm in pattern.patterns:
                yield from self._get_match_captures(arm, subject)
        elif isinstance(pattern, ast.MatchMapping):
            keys = [self._get_key(key) for key in pattern.keys]
            for owner in self._get_sources(subject):
                parts = self._get_parts(owner)
                if self._get_sequence_options(owner) or isinstance(parts, dict) and not set(keys).issubset(parts):
                    continue
                for key, subpattern in zip(keys, pattern.patterns, strict=True):
                    yield from self._get_match_captures(subpattern, self._get_item(owner, key))
                if pattern.rest:
                    yield pattern.rest, self._get_rest(owner, set(keys))
        elif isinstance(pattern, ast.MatchSequence):
            for part, item in self._get_unpacked_items(pattern.patterns, subject):
                if isinstance(part, ast.MatchStar):
                    if part.name:
                        yield part.name, item
                else:
                    yield from self._get_match_captures(part, item)

    def _get_unpacked_items(self, targets, subject):
        # Matching and assignment split each possible length the same way.
        star = next((i for i, target in enumerate(targets) if isinstance(target, (ast.Starred, ast.MatchStar))), None)
        for owner in self._get_sources(subject):
            if isinstance(self._get_parts(owner), dict):
                continue
            for parts in self._get_sequence_options(owner) or (None,):
                fixed = isinstance(parts, tuple)
                if fixed:
                    extra = len(parts) - len(targets)
                    if (star is None and extra != 0) or extra < -1:
                        continue
                for i, target in enumerate(targets):
                    if i == star:
                        # The new list still aliases its members.
                        items = parts[i:i + extra + 1] if fixed else parts
                        if items is None:
                            items = frozenset({self._get_item(owner, None)})
                        yield target, self._get_star(items)
                    else:
                        key = i if star is None or i < star else i - len(targets)
                        yield target, parts[key] if fixed else self._get_item(owner, key)

    def _bind_match_pattern(self, node, subject):
        self.visit(node)
        # OR alternatives bind the same names to potentially different objects.
        bindings = {name: set() for pattern in ast.walk(node) if (name := get_binding(pattern))}
        for name, source in self._get_match_captures(node, subject):
            bindings[name].add(source)
        self.aliases.update({name: self._get_choice(sources or {''}) for name, sources in bindings.items()})

    def _bind_iteration(self, target, iterable):
        bindings = {}
        if isinstance(iterable, (ast.Tuple, ast.List)):
            for item in iterable.elts:
                for name, value in get_assigned_values(target, item):
                    bindings.setdefault(name, set()).add(self.get_dotted(value))
        elif isinstance(target, ast.Name):
            for owner in self._get_sources(self.get_dotted(iterable)):
                for parts in self._get_sequence_options(owner):
                    if parts:
                        bindings.setdefault(target.id, set()).update(parts)
        super()._bind_iteration(target, iterable)
        for name, sources in bindings.items():
            self.aliases[name] = self._get_choice(sources)

    def visit_For(self, node):
        self.visit(node.iter)
        self._visit_loop(node, get_literal_truth(node.iter))

    visit_AsyncFor = visit_For

    def visit_While(self, node):
        self.visit(node.test)
        self._visit_loop(node, get_literal_truth(node.test))

    def _visit_loop(self, node, truth):
        # A loop may never bind its target. Only normal exits run its else.
        outer = self.breaks, self.continues
        self.breaks, self.continues = [], []
        if truth is not True:
            self.continues.append(self._snapshot())
        if truth is not False:
            self._visit_loop_body(node)
        breaks, normal = self.breaks, self.continues
        self.breaks, self.continues = outer
        self._visit_loop_else(node, breaks, normal)

    def _visit_loop_body(self, node):
        start = len(self.continues)
        if not isinstance(node, ast.While):
            self._bind_iteration(node.target, node.iter)
        for stmt in node.body:
            self.visit(stmt)
            if isinstance(stmt, (ast.Break, ast.Continue)):
                break
        else:
            self.continues.append(self._snapshot())
        if isinstance(node, ast.While) and len(self.continues) > start:
            # Only fallthrough and continue evaluate the condition again.
            # Its side effects reach both a later iteration and loop else.
            self._join_paths(self.continues[start:])
            self.visit(node.test)
            self.continues[start:] = [self._snapshot()]

    def visit_Break(self, node):
        self.breaks.append(self._snapshot())

    def visit_Continue(self, node):
        self.continues.append(self._snapshot())

    def _visit_loop_else(self, node, breaks, normal):
        if normal:
            self._join_paths(normal)
            for stmt in node.orelse:
                self.visit(stmt)
            if not breaks:
                return
            self._join_paths([*breaks, self._snapshot()])
        else:
            self._join_paths(breaks)

    def _may_interrupt(self, stmt):
        if isinstance(stmt, ast.If):
            return not isinstance(stmt.test, (ast.Name, ast.Constant))
        if isinstance(stmt, ast.Match) and isinstance(stmt.subject, (ast.Name, ast.Constant)):
            complex_patterns = (ast.MatchClass, ast.MatchMapping, ast.MatchSequence, ast.Attribute)
            return any(case.guard or any(isinstance(p, complex_patterns) for p in ast.walk(case.pattern))
                       for case in stmt.cases)
        if isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
            value = stmt.value
            if isinstance(value, ast.Name) and value.id in self.aliases:
                return False
            if isinstance(value, ast.Constant) or get_literal_truth(value) is False:
                return False
        return not isinstance(stmt, (ast.Pass, ast.Try, getattr(ast, 'TryStar', ast.Try)))

    def visit(self, node):
        # Include prefixes inside a branch, even when the branch clears a
        # borrowed value again before it joins the other paths.
        if self.interrupted is not None and isinstance(node, ast.stmt) and self._may_interrupt(node):
            self.interrupted.append(self._snapshot())
        return super().visit(node)

    def visit_With(self, node):
        # The first __enter__ has to succeed. After that an earlier manager
        # can suppress a failure entering a later one or running the body.
        outer = self.interrupted
        self.interrupted = []
        for index, item in enumerate(node.items):
            if index:
                self.interrupted.append(self._snapshot())
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self._shadow_target(item.optional_vars)
        for stmt in node.body:
            self.visit(stmt)
        if self.interrupted:
            self._join_paths([*self.interrupted, self._snapshot()])
        self.interrupted = outer
        if outer is not None:
            outer.append(self._snapshot())

    visit_AsyncWith = visit_With

    def visit_Try(self, node):
        # A handler can observe any completed prefix of the try block. Only
        # normal completion reaches else. All exits pass through finally.
        outer = self.interrupted
        self.interrupted = []
        for stmt in node.body:
            self.visit(stmt)
        if node.handlers:
            prefixes = self.interrupted
            # Typed handlers can leave an exception (or part of a group)
            # unhandled. The handlers and else block can also raise.
            self.interrupted = prefixes.copy() if node.handlers[-1].type else []
            for stmt in node.orelse:
                self.visit(stmt)
            success = self._snapshot()
            if prefixes:
                self._join_paths(prefixes)
                self._visit_paths(*((handler,) for handler in node.handlers))
                self._join_paths((success, (self.aliases, self.mappings)))
        interrupted, self.interrupted = self.interrupted, outer
        if interrupted and (node.finalbody or outer is not None):
            # An unhandled failure runs finally and propagates out. It
            # cannot reach the statement following the try on its own.
            normal = self._snapshot()
            self._join_paths(interrupted)
            for stmt in node.finalbody:
                self.visit(stmt)
            if outer is not None:
                outer.append(self._snapshot())
            self.aliases, self.mappings = normal
        for stmt in node.finalbody:
            self.visit(stmt)

    visit_TryStar = visit_Try


class NamespaceWrites(WriteVisitor):
    """Check explicit writes to special names. Plain reads are harmless.

    State names are reserved on objects as well as modules. A lazy hook
    matters only on the current module, since classes may define their own.
    """

    def __init__(self, names, label, *, module_only):
        super().__init__({'__name__': '<module name>'})
        self.names = names
        self.label = label
        self.module_only = module_only

    def visit_Module(self, node):
        # vars() and locals() without an argument expose the current scope.
        self.module_calls = {item for item in walk_module_scope(node, enter_comprehensions=False)
                             if isinstance(item, ast.Call)}
        super().visit_Module(node)

    def _get_star(self, items):
        # A captured list of pairs may itself feed globals().update().
        token = super()._get_star(items)
        self.mappings[token] = {key.removeprefix('<key>') for item in items
                                for owner in self._get_sources(item)
                                for key in self._get_sources(self._get_item(owner, 0)) if key.startswith('<key>')}
        return token

    def get_dotted(self, node):
        if isinstance(node, ast.Constant) and node.value in self.names:
            return '<key>' + node.value
        if isinstance(node, (ast.IfExp, ast.BoolOp)):
            # Keep references to live sources. Taking the union of their
            # keys here would freeze a view before a later clear or update.
            token = f'<choice>{id(node)}'
            # An enclosing assignment can revisit a named expression after
            # it has rebound its own input. Keep the original alternatives.
            if token in self.choices:
                return token
            sources = {self.get_dotted(value) for value in get_operands(node, results_only=True)}
            if len(sources) == 1:
                return sources.pop()
            self.choices[token] = sources
            return token
        if isinstance(node, ast.Subscript):
            owner = self.get_dotted(node.value)
            if owner == 'sys.modules' and '<module name>' in self._get_sources(self.get_dotted(node.slice)):
                return '<module>'
            return self._get_subscript(owner, node.slice)
        functions = self._get_sources(self.get_dotted(node.func)) if isinstance(node, ast.Call) else set()
        results = set()
        if functions:
            if 'globals' in functions or (functions & {'vars', 'locals'} and not node.args and node in self.module_calls):
                return '<namespace>'
            if 'vars' in functions and len(node.args) == 1 and self._is_target(node.args[0]):
                return '<namespace>'
            if not (node.args or node.keywords):
                # A bound items method still returns a live view, even when
                # the original variable has since been rebound.
                results.update('<items>' + func.removesuffix('.items')
                               for func in functions if func.endswith('.items'))
        if isinstance(node, ast.Attribute) and node.attr == '__dict__' and self._is_target(node.value):
            return '<namespace>'
        if (isinstance(node, (ast.Dict, ast.List, ast.Tuple))
                or isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr)
                or any(source in {'dict', 'list', 'tuple', 'copy.deepcopy'} or source.endswith('.copy')
                       for source in functions)):
            # Aliases share a mapping. Two equal literals and a copy of
            # the original must each have their own set of protected keys.
            token = f'<mapping>{id(node)}'
            if results:
                keys = (key for func in functions if not func.endswith('.items')
                        for key in self._get_call_keys(node, func, pairs_only=False))
            else:
                keys = self._get_mapping_keys(node)
            self.mappings[token] = self.names.intersection(keys)
            self._remember_parts(token, node)
            results.add(token)
        if results:
            return self._get_choice(results)
        return super().get_dotted(node).removeprefix('builtins.')

    def _is_target(self, node):
        return not self.module_only or '<module>' in self._get_sources(self.get_dotted(node))

    def _may_interrupt(self, stmt):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            method = call.func
            if (isinstance(method, ast.Attribute) and method.attr == 'clear'
                    and isinstance(method.value, ast.Name) and not (call.args or call.keywords)):
                owners = self._get_sources(self.get_dotted(method.value))
                if owners <= self.mappings.keys():
                    return False
        return super()._may_interrupt(stmt)

    def _get_keys(self, node):
        # Keep a string assigned to a local distinct from a variable of the
        # same spelling. Keep unknown choices when testing a removal.
        for value in self._get_sources(self.get_dotted(node)):
            yield value.removeprefix('<key>') if value.startswith('<key>') else None

    def _get_source_keys(self, source, *, pairs_only=False):
        for candidate in self._get_sources(source):
            if candidate.startswith('<items>'):
                for owner in self._get_sources(candidate.removeprefix('<items>')):
                    yield from self.mappings.get(owner, ())
            elif not pairs_only:
                yield from self.mappings.get(candidate, ())

    def _get_mapping_keys(self, value, *, pairs_only=False):
        if isinstance(value, (ast.IfExp, ast.BoolOp)):
            for operand in get_operands(value, nonempty=True, results_only=True):
                yield from self._get_mapping_keys(operand, pairs_only=pairs_only)
        elif isinstance(value, (ast.Name, ast.NamedExpr, ast.Subscript)):
            yield from self._get_source_keys(self.get_dotted(value), pairs_only=pairs_only)
        elif pairs_only and not isinstance(value, (ast.Call, ast.List, ast.Tuple)):
            return
        elif isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr):
            yield from self._get_mapping_keys(value.left)
            yield from self._get_mapping_keys(value.right)
        elif isinstance(value, ast.Dict):
            for key, item in zip(value.keys, value.values, strict=True):
                if key is None:
                    yield from self._get_mapping_keys(item)
                else:
                    yield from self._get_keys(key)
        elif isinstance(value, (ast.List, ast.Tuple)):
            for pair in value.elts:
                if isinstance(pair, ast.Starred):
                    yield from self._get_mapping_keys(pair.value, pairs_only=True)
                elif isinstance(pair, (ast.List, ast.Tuple)) and len(pair.elts) == 2:
                    yield from self._get_keys(pair.elts[0])
        elif isinstance(value, ast.Call):
            for func in self._get_sources(self.get_dotted(value.func)):
                yield from self._get_call_keys(value, func, pairs_only=pairs_only)

    def _get_call_keys(self, value, func, *, pairs_only):
        if func.endswith('.items'):
            if isinstance(value.func, ast.Attribute) and not (value.args or value.keywords):
                yield from self._get_mapping_keys(value.func.value)
            else:
                yield from self._get_source_keys('<items>' + func.removesuffix('.items'))
        elif func in {'list', 'tuple'} and len(value.args) == 1 and not value.keywords:
            yield from self._get_mapping_keys(value.args[0], pairs_only=True)
        elif not pairs_only:
            if func == 'dict':
                yield from self._get_mutation_keys(value, 'update')
            elif func in {'dict.copy', 'copy.copy', 'copy.deepcopy'}:
                yield from self._get_mapping_keys(get_copy_source(value))
            elif func.endswith('.copy') and not (value.args or value.keywords):
                if isinstance(value.func, ast.Attribute):
                    yield from self._get_mapping_keys(value.func.value)
                else:
                    yield from self._get_source_keys(func.removesuffix('.copy'))

    def _get_mutation_keys(self, call, method):
        if method in {'update', '__ior__'}:
            yield from (kw.arg for kw in call.keywords if kw.arg is not None)
            for value in [*call.args, *(kw.value for kw in call.keywords if kw.arg is None)]:
                yield from self._get_mapping_keys(value)
        elif method in {'setdefault', 'pop', '__setitem__', '__delitem__'} and call.args:
            yield from self._get_keys(call.args[0])

    def _check(self, node, keys):
        changed = self.names.intersection(keys)
        if changed:
            raise AssertionError(f'{self.label}:{node.lineno} namespace write to {sorted(changed)}')

    def _apply_write(self, node, target, method, keys, *, conditional=False):
        owners = self._get_sources(target)
        mappings = owners.intersection(self.mappings)
        if '<namespace>' not in owners and not mappings:
            return
        keys = set(keys)
        protected = self.names.intersection(keys)
        if '<namespace>' in owners:
            self._check(node, protected)
        for owner in mappings:
            current = self.mappings[owner]
            if method in {'clear', 'pop', '__delitem__'}:
                # A different destination or key can leave the entry intact.
                if len(owners) == 1 and not conditional:
                    if method == 'clear':
                        self.mappings[owner] = set()
                    elif len(keys) == 1:
                        self.mappings[owner] = current.difference(protected)
            else:
                self.mappings[owner] = current | protected

    def visit_Global(self, node):
        if not self.module_only:
            self._check(node, node.names)

    def visit_Attribute(self, node):
        if self.module_only and isinstance(node.ctx, (ast.Store, ast.Del)) and self._is_target(node.value):
            self._check(node, [node.attr])
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            method = '__setitem__' if isinstance(node.ctx, ast.Store) else '__delitem__'
            self._apply_write(node, self.get_dotted(node.value), method, self._get_keys(node.slice))
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        if isinstance(node.op, ast.BitOr):
            self._apply_write(node, self.get_dotted(node.target), '__ior__', self._get_mapping_keys(node.value))
        self.generic_visit(node)

    def visit_Call(self, node):
        functions = self._get_sources(self.get_dotted(node.func))
        for func in functions:
            if func in {'setattr', 'delattr'} and len(node.args) >= 2 and self._is_target(node.args[0]):
                self._check(node, self._get_keys(node.args[1]))
            owner, _, method = func.rpartition('.')
            self._apply_write(node, owner, method, self._get_mutation_keys(node, method),
                              conditional=len(functions) > 1)
        self.generic_visit(node)
