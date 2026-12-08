"""S4: scalar Dr. GRPO aggregation exercise (beta=0), no GPU training.

Reference: https://huggingface.co/docs/trl/grpo_trainer
loss_type=dr_grpo normalizes by a fixed max_completion_length per sequence.
This isolates aggregation; it does not implement a complete Dr. GRPO trainer.
"""

import math


def aggregate_dr_grpo(per_token, mask, max_completion_length=128):
    """Return sum(masked token losses) / (batch_size * fixed length).

    Input losses already include the negative clipped policy surrogate.
    Empty/all-masked rows still count in batch_size. Masks contain int 0/1,
    losses are finite numbers excluding bool; rows cannot exceed the fixed
    length. Empty batch returns 0.0. Invalid inputs raise ValueError.
    """
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("Fixed length must be a positive integer")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("Expected lists")
    if len(per_token) != len(mask):
        raise ValueError("Batch shapes differ")
    total = 0.0
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list):
            raise ValueError("Expected list rows")
        if len(losses) != len(flags) or len(losses) > max_completion_length:
            raise ValueError("Invalid row length")
        for value, keep in zip(losses, flags):
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or type(keep) is not int or keep not in (0, 1)):
                raise ValueError("Invalid loss or mask")
            if keep:
                total += value
    return float(total / (len(per_token) * max_completion_length)) if per_token else 0.0
