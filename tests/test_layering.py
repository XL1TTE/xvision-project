"""Import-lint: enforces the module layering contract (plan §3, deltas §0).

Layers (import direction, top may import bottom, never the reverse):
    cli       -> web, forge, inference, core     (client 1)
    web       -> forge, inference, core          (client 2)
    forge     -> core
    inference -> core
    core      -> (nothing inside xvision)
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).parent.parent / "src" / "xvision"

LAYERS = {
    "core": frozenset(),
    "inference": frozenset({"core"}),
    "forge": frozenset({"core"}),
    "web": frozenset({"core", "forge", "inference"}),
    "cli": frozenset({"core", "forge", "inference", "web"}),
}

PACKAGE = "xvision"


def _iter_module_files():
    for path in PACKAGE_ROOT.rglob("*.py"):
        rel = path.relative_to(PACKAGE_ROOT)
        if rel.parts[0] == "__pycache__":
            continue
        module_parts = rel.with_suffix("").parts
        module = ".".join(module_parts[:-1]) if path.stem == "__init__.py" else ".".join(module_parts)
        if not module:
            continue
        yield module, path


def _module_layer(module: str) -> str | None:
    parts = module.split(".")
    if len(parts) < 2:
        return None  # top-level xvision/__init__
    return parts[1] if parts[1] in LAYERS else None


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()

    rel = path.relative_to(PACKAGE_ROOT).with_suffix("")
    package_parts = rel.parts[:-1]  # the module's own package, as parts

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module)
            elif node.level > 0:
                # relative import: resolve against the file's package.
                # `from .x import y` (level=1) -> package.x
                up = node.level - 1
                base = package_parts[: len(package_parts) - up] if up <= len(package_parts) else ()
                target_parts = list(base) + ([node.module] if node.module else [])
                if target_parts:
                    found.add(".".join([PACKAGE] + target_parts))
    return found


def test_layering_contract():
    violations: list[str] = []

    for module, path in _iter_module_files():
        layer = _module_layer(module)
        if layer is None:
            continue
        for imported in _imported_modules(path):
            if not imported.startswith(PACKAGE):
                continue
            imported_parts = imported.split(".")
            target = imported_parts[1] if len(imported_parts) > 1 else None
            if target is None or target == layer:
                continue
            if target not in LAYERS.get(layer, frozenset()):
                violations.append(f"{module} ({layer}) imports {imported}")

    assert not violations, "Layering violations:\n" + "\n".join(violations)
