"""Public entry point for the unified EvoWorld world-state facade.

The implementation lives in :mod:`evoworld_lean.world_state` so there is one
canonical state representation and one numerical path.
"""

from evoworld_lean.world_state import EvoWorldWorldModel, WorldState


def unified_state_equation() -> str:
    """Return the mathematical state-transition contract."""
    return (
        "W_t=(X_t,Z_t,J_t,E_t,Pi_t,Theta); "
        "W_{t+1}=T_Theta(W_t,x_t); C_t=G_Theta(W_t); "
        "yhat_t=R_Theta(C_t,E_t). "
        "For each 12-step block, P=11^T/12 and Q=I-P, "
        "yhat=B+sum_i[w_i^L P(R_i-B)+w_i^W Q(R_i-B)]."
    )


__all__ = ["EvoWorldWorldModel", "WorldState", "unified_state_equation"]
