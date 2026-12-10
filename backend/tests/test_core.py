"""`nitomatch.core`: what every sport shares imports alone, and the registry finds the sports.

What is checked here is mostly about import order, and the other test modules import the
engine long before this one runs, so every check an earlier import would defeat happens in a
fresh interpreter: the core alone, the beach tennis package alone, a profile resolved without
anybody importing its package.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from nitomatch.core import CourtSpec, FlightSpec, Sport
from nitomatch.core import sport as core_sport
from nitomatch.core.sport import SPORTS, knows, register, sport

BACKEND = Path(__file__).resolve().parents[1]
CORE_DIR = BACKEND / "nitomatch" / "core"
PACKAGE_DIR = BACKEND / "nitomatch" / "sports" / "beach_tennis"


def run(code: str) -> subprocess.CompletedProcess:
    """Run `code` in a fresh interpreter started from the backend, as a script would be."""
    return subprocess.run([sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True)


# ---------------------------------------------------------------- import orders
def test_the_core_imports_alone_and_loads_the_sport_packages():
    out = run(
        "import sys, nitomatch.core as core;"
        "print(sorted(core.SPORTS), any(m.split('.')[0] == 'nitobad' for m in sys.modules))"
    )
    assert out.returncode == 0, out.stderr
    # the core alone knows the sports that ship as packages; badminton is the engine's, and
    # appears when the engine is imported (the pipeline always does)
    assert out.stdout.strip() == "['beach_tennis', 'beach_tennis_men'] False"


def test_a_profile_resolves_without_importing_its_package():
    out = run("from nitomatch.core.sport import sport; print(sport('beach_tennis').id)")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "beach_tennis"


def test_the_beach_tennis_package_imports_first_without_a_cycle():
    out = run(
        "import sys, nitomatch.sports.beach_tennis as bt;"
        "print(bt.SPORT.id, [m for m in sys.modules if m.split('.')[0] == 'nitobad'])"
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "beach_tennis []"  # and not one module of the engine


def test_the_engine_imported_first_ends_with_every_sport_registered():
    out = run(
        "from nitobad import sports;"
        "print(sorted(sports.SPORTS), sports.sport('beach_tennis').id, sports.sport(None).id)"
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "['badminton', 'beach_tennis', 'beach_tennis_men'] beach_tennis badminton"


# ---------------------------------------------------------------- the registry
def test_an_empty_sport_is_badminton():
    from nitobad import sports  # the engine registers the badminton profile on import

    assert sports.sport(None) is sports.DEFAULT is sports.BADMINTON
    assert sports.sport("") is sports.BADMINTON
    assert sport(None) is sport("") is sport("badminton")


def test_the_registry_lists_badminton_and_the_sport_packages():
    from nitobad import sports

    assert {"badminton", "beach_tennis", "beach_tennis_men"} <= set(SPORTS)
    assert sports.SPORTS is SPORTS  # one registry, re-exported by the engine


def test_an_unknown_sport_raises_the_value_error_the_api_turns_into_a_400():
    with pytest.raises(ValueError, match="unknown sport 'padel'"):
        sport("padel")
    assert not knows("padel")
    assert knows("beach_tennis") and knows(None) and knows("")  # an empty id is badminton


def test_registering_a_profile_twice_replaces_it(monkeypatch):
    """Idempotent by id: a profile is replaced, never duplicated (a package imported twice)."""
    monkeypatch.setattr(core_sport, "_REGISTRY", {})
    small = CourtSpec(id="small", length=10.0, width=5.0, net_post_h=1.0, net_center_h=1.0, singles_inset=0.5, lines=())
    first = Sport(id="small", court=small, object="ball", scoring="tennis", flight=FlightSpec(drag_l=49.0))
    second = Sport(id="small", court=small, object="shuttle", scoring="rally21", flight=FlightSpec(drag_l=4.6))

    register(first)
    register(second)

    assert sport("small") is second
    assert list(SPORTS) == ["small"]


# ------------------------------------------------------------------ the hard rule
def _imports(path: Path, deep: bool = True) -> set[str]:
    """The modules `path` imports, at module level only when `deep` is False."""
    tree = ast.parse(path.read_text())
    nodes = ast.walk(tree) if deep else tree.body
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_neither_the_core_nor_the_beach_tennis_package_imports_the_engine():
    """The engine imports the core and the core loads the packages: the other way is a cycle."""
    paths = sorted(CORE_DIR.glob("*.py")) + sorted(PACKAGE_DIR.glob("*.py"))
    for path in paths:
        engine = {m for m in _imports(path) if m.split(".")[0] == "nitobad"}
        assert not engine, f"{path.name} imports {sorted(engine)}"


def test_the_core_imports_no_sport_at_module_level():
    for path in sorted(CORE_DIR.glob("*.py")):
        sports = {m for m in _imports(path, deep=False) if m.startswith("nitomatch.sports")}
        assert not sports, f"{path.name} imports {sorted(sports)} at module level"
