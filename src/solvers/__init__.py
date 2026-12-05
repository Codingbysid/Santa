"""Portfolio solvers for Santa 2026 - The Elf Calculator."""

from .base_solver import solve_base
from .diff_solver import solve_diff
from .hybrid_solver import solve_hybrid
from .mult_solver import solve_mult
from .tiny_solver import solve_tiny

__all__ = [
    "solve_base",
    "solve_diff",
    "solve_mult",
    "solve_hybrid",
    "solve_tiny",
]
