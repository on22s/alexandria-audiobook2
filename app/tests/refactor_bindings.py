"""Resolve literal bindings for the refactor checks without importing the scanned code."""

import ast

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def walk_module_scope(tree, *, enter_classes=False):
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
        children = []
    else:
        children = ast.iter_child_nodes(tree)
    for child in children:
        yield from walk_module_scope(child, enter_classes=enter_classes)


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


def get_local_bindings(nodes, args=None):
    names = {name for node in nodes if isinstance(name := get_binding(node), str)}
    names.update(node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del))
    if args is not None:
        names.update(arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                                        args.vararg, args.kwarg) if arg is not None)
    declarations = {name for node in nodes if isinstance(node, (ast.Global, ast.Nonlocal)) for name in node.names}
    return names - declarations


class BindingVisitor(ast.NodeVisitor):
    """Track aliases at definition time, then visit bodies with their enclosing bindings."""

    def __init__(self, initial):
        self.aliases = initial.copy()
        self.deferred = []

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
        outer = self.aliases
        self.aliases = outer.copy()
        for item in node.body:
            self.visit(item)
        self.aliases = outer
        self.aliases[node.name] = ''

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self._shadow_target(item.optional_vars)
        for item in node.body:
            self.visit(item)

    visit_AsyncWith = visit_With

    def visit_For(self, node):
        self.visit(node.iter)
        self._shadow_target(node.target)
        for item in (*node.body, *node.orelse):
            self.visit(item)

    visit_AsyncFor = visit_For

    def visit_Lambda(self, node):
        self.visit(node.args)
        outer = self.aliases
        self.aliases = outer.copy()
        self._shadow_parameters(node.args)
        self.visit(node.body)
        self.aliases = outer

    def _visit_comprehension(self, node, *values):
        outer = self.aliases
        self.aliases = outer.copy()
        for generator in node.generators:
            self.visit(generator.iter)
            self._shadow_target(generator.target)
            for condition in generator.ifs:
                self.visit(condition)
        for value in values:
            self.visit(value)
        self.aliases = outer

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
        self.generic_visit(node)
        if node.value is None:
            return
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                self.aliases[target.id] = self.get_dotted(node.value)
            elif (isinstance(target, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List))
                  and len(target.elts) == len(node.value.elts)):
                values = [self.get_dotted(item) for item in node.value.elts]
                self._shadow_target(target)
                for item, value in zip(target.elts, values, strict=True):
                    if isinstance(item, ast.Name):
                        self.aliases[item.id] = value
            else:
                self._shadow_target(target)

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def get_dotted(self, node):
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f'{self.get_dotted(node.value)}.{node.attr}'
        return ''


class NamespaceWrites(BindingVisitor):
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
        self.module_calls = {item for item in walk_module_scope(node) if isinstance(item, ast.Call)}
        super().visit_Module(node)

    def get_dotted(self, node):
        if isinstance(node, ast.Constant) and node.value in self.names:
            return '<key>' + node.value
        if isinstance(node, ast.Subscript) and self.get_dotted(node.value) == 'sys.modules':
            if self.get_dotted(node.slice) == '<module name>':
                return '<module>'
        if isinstance(node, ast.Call):
            func = self.get_dotted(node.func)
            if func == 'globals' or (func in {'vars', 'locals'} and not node.args and node in self.module_calls):
                return '<namespace>'
            if func == 'vars' and len(node.args) == 1 and (
                    not self.module_only or self.get_dotted(node.args[0]) == '<module>'):
                return '<namespace>'
        if isinstance(node, ast.Attribute) and node.attr == '__dict__':
            if not self.module_only or self.get_dotted(node.value) == '<module>':
                return '<namespace>'
        return super().get_dotted(node).removeprefix('builtins.')

    def _get_key(self, node):
        # Keep a string assigned to a local distinct from a variable of the
        # same spelling. Only literal keys and their known aliases count.
        value = self.get_dotted(node)
        if value.startswith('<key>'):
            return value.removeprefix('<key>')
        return None

    def _get_mapping_keys(self, value):
        if isinstance(value, ast.Dict):
            for key, item in zip(value.keys, value.values, strict=True):
                if key is None:
                    yield from self._get_mapping_keys(item)
                else:
                    yield self._get_key(key)
        elif isinstance(value, (ast.List, ast.Tuple)):
            for pair in value.elts:
                if isinstance(pair, (ast.List, ast.Tuple)) and len(pair.elts) == 2:
                    yield self._get_key(pair.elts[0])
        elif isinstance(value, ast.Call) and self.get_dotted(value.func) == 'dict':
            yield from self._get_mutation_keys(value, 'update')

    def _get_mutation_keys(self, call, method):
        if method in {'update', '__ior__'}:
            yield from (kw.arg for kw in call.keywords if kw.arg is not None)
            for value in [*call.args, *(kw.value for kw in call.keywords if kw.arg is None)]:
                yield from self._get_mapping_keys(value)
        elif method in {'setdefault', 'pop', '__setitem__', '__delitem__'} and call.args:
            yield self._get_key(call.args[0])

    def _check(self, node, keys):
        changed = self.names.intersection(keys)
        if changed:
            raise AssertionError(f'{self.label}:{node.lineno} namespace write to {sorted(changed)}')

    def visit_Global(self, node):
        self._check(node, node.names)

    def visit_Attribute(self, node):
        if (self.module_only and isinstance(node.ctx, (ast.Store, ast.Del))
                and self.get_dotted(node.value) == '<module>'):
            self._check(node, [node.attr])
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)) and self.get_dotted(node.value) == '<namespace>':
            self._check(node, [self._get_key(node.slice)])
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        if isinstance(node.op, ast.BitOr) and self.get_dotted(node.target) == '<namespace>':
            self._check(node, self._get_mapping_keys(node.value))
        self.generic_visit(node)

    def visit_Call(self, node):
        func = self.get_dotted(node.func)
        if (func in {'setattr', 'delattr'} and len(node.args) >= 2
                and (not self.module_only or self.get_dotted(node.args[0]) == '<module>')):
            self._check(node, [self._get_key(node.args[1])])
        owner, _, method = func.rpartition('.')
        if owner == '<namespace>':
            self._check(node, self._get_mutation_keys(node, method))
        self.generic_visit(node)
