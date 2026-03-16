"""Enumerate Nash equilibria by solving systems of polynomial equations using external solvers.
Refactored to support a modular pipeline architecture.
"""

from __future__ import annotations

import contextlib
import itertools
import pathlib
import string
import subprocess
import sys
import typing
from abc import ABC, abstractmethod

import pygambit as gbt
import pygambit.util as util


# ============================================================================
# 1. Interface / Abstract Base Class
# ============================================================================
class PolynomialSystemSolver(ABC):
    """
    Abstract base class for external polynomial equation solvers.
    Defines the standard 4-step pipeline for solving games via external tools.
    """

    def solve(self, support: gbt.StrategySupportProfile, game: gbt.Game, maxregret: float, negtol: float) -> list[gbt.MixedStrategyProfileDouble]:
        """Main orchestration pipeline for a single support."""
        # Step 1: Formulate the system of equations
        equations = self.formulate(support)

        # Step 2: Serialise that system to the file format required by the solver
        serialized_input = self.serialize(equations)

        # Step 3: Call the solver
        raw_output = self.call_solver(serialized_input)

        # Step 4: Parse the output and map back into Gambit objects
        profiles = self.parse_and_map(raw_output, game)

        # Filter for actual Nash equilibria
        return [p for p in profiles if self._is_nash(p, maxregret, negtol)]

    @abstractmethod
    def formulate(self, support: gbt.StrategySupportProfile) -> list[str]:
        pass

    @abstractmethod
    def serialize(self, equations: list[str]) -> str:
        pass

    @abstractmethod
    def call_solver(self, serialized_input: str) -> str:
        pass

    @abstractmethod
    def parse_and_map(self, raw_output: str, game: gbt.Game) -> list[gbt.MixedStrategyProfileDouble]:
        pass

    def _is_nash(self, profile: gbt.MixedStrategyProfile, maxregret: float, negtol: float) -> bool:
        """Check if the profile is an (approximate) Nash equilibrium."""
        for player in profile.game.players:
            for strategy in player.strategies:
                if profile[strategy] < -negtol:
                    return False
        return profile.max_regret() < maxregret


# ============================================================================
# 2. Concrete Implementation for PHCpack
# ============================================================================
class PHCpackSolver(PolynomialSystemSolver):
    """
    Concrete implementation of the PolynomialSystemSolver using PHCpack.
    """

    def __init__(self, binary_path: pathlib.Path | str = "./phc"):
        self.binary_path = binary_path
        # Skip 'e', 'i', and 'j', because PHC doesn't allow these in variable names.
        self._playerletters = [c for c in string.ascii_lowercase if c not in ["e", "i", "j"]]

    def _contingencies(self, support: gbt.StrategySupportProfile, skip_player: gbt.Player) -> typing.Generator[list[gbt.Strategy], None, None]:
        """Generate all contingencies of strategies in `support` for all players except `skip_player`."""
        for profile in itertools.product(
                *[[strategy for strategy in player.strategies if strategy in support]
                  if player != skip_player else [None]
                  for player in support.game.players]
        ):
            yield list(profile)

    def _equilibrium_equations(self, support: gbt.StrategySupportProfile, player: gbt.Player) -> list[str]:
        """Generate the equations that the strategy of `player` must satisfy in any totally-mixed equilibrium."""
        payoffs = {strategy: [] for strategy in player.strategies if strategy in support}
        strategies = list(support[player])

        for profile in self._contingencies(support, player):
            contingency = "*".join(f"{self._playerletters[strat.player.number]}{strat.number}"
                                   for strat in profile if strat is not None)
            for strategy in strategies:
                profile[player.number] = strategy
                if support.game[profile][player] != 0:
                    payoffs[strategy].append(f"({support.game[profile][player]}*{contingency})")

        payoffs = {s: "+".join(v) for s, v in payoffs.items()}
        equations = [f"({payoffs[strategies[0]]})-({payoffs[s]})" for s in strategies[1:]]
        equations.append("+".join(self._playerletters[player.number] + str(strat.number)
                                  for strat in strategies) + "-1")
        return equations

    def formulate(self, support: gbt.StrategySupportProfile) -> list[str]:
        """Step 1: Formulate the system of equations for all players."""
        equations = [
            eqn
            for player in support.game.players
            for eqn in self._equilibrium_equations(support, player)
        ]
        return equations

    def serialize(self, equations: list[str]) -> str:
        """Step 2: Serialize that system to the file format required by PHCpack."""
        if not equations:
            return ""
        return f"{len(equations)}\n" + ";\n".join(equations) + ";\n\n\n"

    def call_solver(self, serialized_input: str) -> str:
        """Step 3: Call the PHCpack binary via subprocess."""
        if not serialized_input:
            return ""

        with (
            util.make_temporary(serialized_input) as infn,
            util.make_temporary() as outfn
        ):
            result = subprocess.run([self.binary_path, "-b", infn, outfn])
            if result.returncode != 0:
                raise ValueError(f"PHC run failed with return code {result.returncode}")
            with outfn.open() as outfile:
                return outfile.read()

    def parse_and_map(self, raw_output: str, game: gbt.Game) -> list[gbt.MixedStrategyProfileDouble]:
        """Step 4: Parse the PHCpack output and map back into Gambit objects."""
        if not raw_output:
            return []

        startsol = raw_output.find("THE SOLUTIONS :\n\n")
        if startsol == -1:
            startsol = raw_output.find("THE SOLUTIONS :\n")

        solns = raw_output[startsol:]
        firstequals = solns.find("solution")
        firstcut = solns[firstequals:]

        secondequals = firstcut.find("=====")
        if secondequals >= 0:
            secondcut = firstcut[:secondequals]
        else:
            secondequals = firstcut.find("TIMING")
            secondcut = firstcut[:secondequals]

        solutions = []
        for line in secondcut.split("\n"):
            tokens = [x.strip() for x in line.split() if x and not x.isspace()]

            if not tokens:
                continue

            if tokens[0] == "solution":
                if len(tokens) == 3:
                    solutions.append({"vars": {}})
                else:
                    solutions.append({
                        "startresidual": float(tokens[6]),
                        "iterations":    int(tokens[9]),
                        "result":        tokens[10],
                        "vars":          {}
                    })
            elif tokens[0] == "t":
                solutions[-1]["t"] = complex(float(tokens[2]), float(tokens[3]))
            elif tokens[0] == "m":
                solutions[-1]["m"] = int(tokens[2])
            elif tokens[0] == "the":
                pass
            elif tokens[0] == "==":
                solutions[-1]["err"] = float(tokens[3])
                solutions[-1]["rco"] = float(tokens[7])
                solutions[-1]["res"] = float(tokens[11])
                with contextlib.suppress(IndexError):
                    solutions[-1]["type"] = " ".join([tokens[13], tokens[14]])
            else:
                solutions[-1]["vars"][tokens[0]] = complex(float(tokens[2]), float(tokens[3]))

        # Map to Gambit profile
        profiles = []
        for entry in solutions:
            profile = game.mixed_strategy_profile()
            for player in game.players:
                playerchar = self._playerletters[player.number]
                for strategy in player.strategies:
                    try:
                        profile[strategy] = entry["vars"][playerchar + str(strategy.number)].real
                    except KeyError:
                        profile[strategy] = 0.0
            profiles.append(profile)

        return profiles


# ============================================================================
# 3. Main Orchestration and Entry Point
# ============================================================================

def _profile_from_support(support: gbt.StrategySupportProfile) -> gbt.MixedStrategyProfileDouble:
    """Construct a mixed strategy profile corresponding to the (pure strategy) equilibrium on `support`."""
    profile = support.game.mixed_strategy_profile()
    for player in support.game.players:
        for strategy in player.strategies:
            profile[strategy] = 1.0 if strategy in support else 0.0
    return profile


def _solve_support_with_solver(support: gbt.StrategySupportProfile,
                               solver: PolynomialSystemSolver,
                               game: gbt.Game,
                               maxregret: float,
                               negtol: float,
                               onsupport=lambda x, label: None,
                               onequilibrium=lambda x, label: None) -> list[gbt.MixedStrategyProfileDouble]:
    """Execute the solver pipeline for a single support, preserving original callbacks and exception handling."""
    onsupport(support, "candidate")

    # Fast-path for pure strategies: bypass the polynomial solver entirely
    if len(support) == len(support.game.players):
        profiles = [_profile_from_support(support)]
    else:
        try:
            # Standard 4-step modular pipeline for mixed strategies
            profiles = solver.solve(support, game, maxregret, negtol)
        except ValueError:
            # Original behavior: ValueError is treated as a singular matrix, returns empty list
            onsupport(support, "singular")
            profiles = []
        except Exception:
            # Original behavior: Other exceptions are re-raised after logging the state
            onsupport(support, "singular")
            raise

    # Filter for actual Nash equilibria and trigger the equilibrium callback
    valid_profiles = [p for p in profiles if solver._is_nash(p, maxregret, negtol)]
    for profile in valid_profiles:
        onequilibrium(profile, "NE")

    return valid_profiles


def phcpack_solve(game: gbt.Game, phcpack_path: pathlib.Path | str,
                  maxregret: float) -> list[gbt.MixedStrategyProfileDouble]:
    """
    Original API entry point. Now acts as a wrapper that instantiates the
    modular PHCpackSolver and delegates to the generic orchestration loop.
    """
    negtol = 1.0e-6
    solver = PHCpackSolver(phcpack_path)

    return [
        eqm
        for support in gbt.nash.possible_nash_supports(game)
        for eqm in _solve_support_with_solver(support, solver, game, maxregret, negtol)
    ]


def _read_game(fn: str) -> gbt.Game:
    for reader in [gbt.read_efg, gbt.read_nfg, gbt.read_agg]:
        try:
            return reader(fn)
        except Exception:
            pass
    raise OSError(f"Unable to read or parse {fn}")


def main():
    game = _read_game(sys.argv[1])
    # The original script executed phcpack_solve silently
    phcpack_solve(game, "./phc", maxregret=1.0e-6)


if __name__ == "__main__":
    main()