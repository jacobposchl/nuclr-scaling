# Ported from the lab ZEN implementation; see docs/ZEN_DECODING.md.
import torch
from torch import nn


def get_model_copy(model: nn.Module) -> nn.Module:
    r"""Returns a deepcopy of the model, with requires_grad=False for all parameters."""
    import copy

    model_copy = copy.deepcopy(model)
    for p in model_copy.parameters():
        p.requires_grad = False
    return model_copy


@torch.no_grad()
def ema_update(
    ema_model: nn.Module,
    source_model: nn.Module,
    decay: float,
) -> None:
    assert 0.0 <= decay <= 1.0

    for src_p, ema_p in zip(source_model.parameters(), ema_model.parameters()):
        ema_p.data.mul_(decay).add_(src_p.data, alpha=1.0 - decay)


@torch.no_grad()
def switch_ema(ema_model: nn.Module, model: nn.Module):
    """Copy EMA weights back into the main training model (SEMA step).
    Call this at the end of each epoch, after ema_update."""
    for p, p_ema in zip(model.parameters(), ema_model.parameters()):
        p.data.copy_(p_ema.data)


@torch.no_grad()
def reset_adamw_state(optimizer):
    """Zero out AdamW's first and second moment estimates and step counts."""
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state[p]
            if len(state) == 0:
                continue  # parameter never had a step yet
            state["exp_avg"].zero_()
            state["exp_avg_sq"].zero_()
            (
                state["step"].zero_()
                if torch.is_tensor(state["step"])
                else state.update(step=0)
            )
            # If using amsgrad:
            if "max_exp_avg_sq" in state:
                state["max_exp_avg_sq"].zero_()
