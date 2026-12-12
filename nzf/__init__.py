"""
Neural Zero Finder PRO (v17.6.0) — API Python Unifiée
"""
from optimizer_kkt import minimize_constrained as _minimize_raw
from nash_and_inverse_design import (
    solve_nash_equilibrium as nash,
    inverse_design_solve as inverse_design,
)
from demo_5_tests import DEMO_CASES

def minimize(objective_str, var_names, bounds, eq=None, ineq=None, eq_constraints=None, ineq_constraints=None, eps_fb=1e-14):
    """Enveloppe ergonomique acceptant les noms courts (eq, ineq) ou longs (eq_constraints, ineq_constraints)."""
    final_eq = eq if eq is not None else eq_constraints
    final_ineq = ineq if ineq is not None else ineq_constraints
    return _minimize_raw(
        objective_str=objective_str,
        var_names=var_names,
        bounds=bounds,
        eq_constraints=final_eq,
        ineq_constraints=final_ineq,
        eps_fb=eps_fb
    )

__version__ = "17.6.0"
__all__ = ["minimize", "nash", "inverse_design", "DEMO_CASES"]

from nash_and_inverse_design import solve_bilevel_stackelberg as bilevel, solve_pareto_frontier as pareto

from nash_and_inverse_design import solve_optimal_control as optimal_control
