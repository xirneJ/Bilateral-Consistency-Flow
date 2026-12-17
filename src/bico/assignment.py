"""Pure routing/assignment step shared by the V3 trainer and unit tests.

The trainer owns the optimizers/checkpoints; this module only performs the
per-sample ownership decision, buffer append and routing counters.  Keeping it
here makes the freeze/no-reassignment contract directly testable without
importing the full training stack.
"""
from __future__ import annotations

from typing import Any

from src.bico.sampling import route_by_raw_delta


def assign_samples(
    experts: dict[str, Any],
    global_state: dict[str, Any],
    x,
    cond,
    t,
    r,
    is_diag,
    *,
    tau_train: float,
    mode: str,
) -> None:
    """Append each sample to exactly one expert buffer or discard it.

    Frozen experts still receive their routed samples in the global account,
    but the samples are counted as discarded and are never appended to the
    other expert.  A diagonal sample (r == t) always routes to B in dual mode.
    """
    if mode == 'single':
        exp = experts['S']
        b = int(x.shape[0])
        global_state['routed']['S'] += b
        if exp.frozen:
            global_state['discarded']['S'] += b
        else:
            exp.buffer.append(x, cond, t, r, is_diag)
        return

    a_mask = route_by_raw_delta(t, r, float(tau_train))
    b_mask = ~a_mask
    if int(a_mask.sum().item()):
        n_a = int(a_mask.sum().item())
        global_state['routed']['A'] += n_a
        if experts['A'].frozen:
            global_state['discarded']['A'] += n_a
        else:
            experts['A'].buffer.append(
                x[a_mask], cond[a_mask], t[a_mask], r[a_mask], is_diag[a_mask]
            )
    if int(b_mask.sum().item()):
        n_b = int(b_mask.sum().item())
        global_state['routed']['B'] += n_b
        # Diagonal samples are a subset of B's route.  Count them even if B is
        # frozen; they are never reassigned to A.
        global_state['diag_routed_B'] += int(is_diag[b_mask].sum().item())
        if experts['B'].frozen:
            global_state['discarded']['B'] += n_b
        else:
            experts['B'].buffer.append(
                x[b_mask], cond[b_mask], t[b_mask], r[b_mask], is_diag[b_mask]
            )
