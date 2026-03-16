"""Regression tests for the PHCpack-based Nash solver refactor.

These tests compare the refactored implementation in `pygambit.nashphc`
against the preserved legacy implementation in `pygambit.nashphc_old`.
The goal is to verify that the refactoring preserves behavior for the core
PHC-related building blocks without requiring a PHCpack binary.
"""

from __future__ import annotations

import pathlib

import pytest

gbt = pytest.importorskip("pygambit")
nashphc = pytest.importorskip("pygambit.nashphc")
nashphc_old = pytest.importorskip("pygambit.nashphc_old")

from . import games


TOL = 1e-13


@pytest.mark.nash
@pytest.mark.parametrize(
    "game_factory",
    [
        games.create_2x2x2_nfg,
        lambda: games.read_from_file("2x2.nfg"),
    ],
)
def test_phcpack_support_solver_matches_legacy_for_pure_supports(game_factory):
    """Pure-support solving should match the legacy implementation exactly.

    This path does not require invoking an external PHCpack binary, so it is a
    reliable regression target for the refactoring.
    """
    game = game_factory()
    support = next(gbt.nash.possible_nash_supports(game))

    legacy_profiles = nashphc_old._solve_support(
        support,
        phcpack_path=pathlib.Path("phc"),
        maxregret=1.0e-6,
        negtol=1.0e-6,
    )
    solver = nashphc.PHCpackSolver(pathlib.Path("phc"))
    refactored_profiles = nashphc._solve_support_with_solver(
        support,
        solver,
        game,
        maxregret=1.0e-6,
        negtol=1.0e-6,
    )

    assert len(refactored_profiles) == len(legacy_profiles)
    for found, expected in zip(refactored_profiles, legacy_profiles, strict=True):
        for player in game.players:
            for strategy in player.strategies:
                assert abs(found[strategy] - expected[strategy]) <= TOL


@pytest.mark.nash
@pytest.mark.parametrize(
    "game_factory",
    [
        lambda: games.read_from_file("2x2.nfg"),
        games.create_2x2x2_nfg,
    ],
)
def test_phcpack_equation_generation_matches_legacy(game_factory):
    """Equation formulation should remain unchanged after the refactor."""
    game = game_factory()
    support = next(
        support
        for support in gbt.nash.possible_nash_supports(game)
        if len(support) > len(game.players)
    )
    solver = nashphc.PHCpackSolver(pathlib.Path("phc"))

    legacy_equations = [
        equation
        for player in game.players
        for equation in nashphc_old._equilibrium_equations(support, player)
    ]
    refactored_equations = solver.formulate(support)

    assert refactored_equations == legacy_equations


@pytest.mark.nash
def test_phcpack_serialization_matches_legacy_format():
    """Serialized PHCpack input should match the legacy `_run_phc` contract."""
    equations = ["x1+x2-1", "(2*x1)-(3*x2)"]
    solver = nashphc.PHCpackSolver(pathlib.Path("phc"))

    serialized = solver.serialize(equations)
    expected = f"{len(equations)}\n" + ";\n".join(equations) + ";\n\n\n"

    assert serialized == expected


@pytest.mark.nash
def test_phcpack_output_parser_matches_legacy_mapping():
    """Parsing and profile mapping should preserve the legacy behavior."""
    game = games.read_from_file("2x2.nfg")
    solver = nashphc.PHCpackSolver(pathlib.Path("phc"))

    raw_output = (
        "THE SOLUTIONS :\n\n"
        "solution 1 : start residual = 0.0 iterations = 1 success\n"
        "t : 1.0 0.0\n"
        "m : 1\n"
        "== err : 0.0 = rco : 1.0 = res : 0.0 = real regular\n"
        "a1 : 0.5 0.0\n"
        "a2 : 0.5 0.0\n"
        "b1 : 0.25 0.0\n"
        "b2 : 0.75 0.0\n"
        "TIMING\n"
    )

    legacy_entries = nashphc_old._process_phc_output(raw_output)
    legacy_profiles = [nashphc_old._solution_to_profile(game, entry) for entry in legacy_entries]
    refactored_profiles = solver.parse_and_map(raw_output, game)

    assert len(refactored_profiles) == len(legacy_profiles) == 1
    for player in game.players:
        for strategy in player.strategies:
            assert abs(refactored_profiles[0][strategy] - legacy_profiles[0][strategy]) <= TOL


@pytest.mark.nash
def test_phcpack_value_error_is_treated_as_singular():
    """A solver ValueError should be converted into an empty result, matching legacy behavior."""
    game = games.read_from_file("2x2.nfg")
    support = next(
        support
        for support in gbt.nash.possible_nash_supports(game)
        if len(support) > len(game.players)
    )

    class FailingSolver(nashphc.PolynomialSystemSolver):
        def formulate(self, support):
            return ["dummy"]

        def serialize(self, equations):
            return "dummy"

        def call_solver(self, serialized_input):
            raise ValueError("simulated singular failure")

        def parse_and_map(self, raw_output, game):
            return []

    result = nashphc._solve_support_with_solver(
        support,
        FailingSolver(),
        game,
        maxregret=1.0e-6,
        negtol=1.0e-6,
    )

    assert result == []


@pytest.mark.nash
def test_phcpack_non_value_error_is_reraised():
    """Unexpected solver exceptions should still be re-raised after the refactor."""
    game = games.read_from_file("2x2.nfg")
    support = next(
        support
        for support in gbt.nash.possible_nash_supports(game)
        if len(support) > len(game.players)
    )

    class ExplodingSolver(nashphc.PolynomialSystemSolver):
        def formulate(self, support):
            return ["dummy"]

        def serialize(self, equations):
            return "dummy"

        def call_solver(self, serialized_input):
            raise RuntimeError("simulated unexpected failure")

        def parse_and_map(self, raw_output, game):
            return []

    with pytest.raises(RuntimeError, match="simulated unexpected failure"):
        nashphc._solve_support_with_solver(
            support,
            ExplodingSolver(),
            game,
            maxregret=1.0e-6,
            negtol=1.0e-6,
        )
