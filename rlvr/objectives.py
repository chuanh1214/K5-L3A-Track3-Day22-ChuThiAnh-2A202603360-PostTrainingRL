"""Scalar exercises for grouped policy objectives."""

import math
import statistics

def _finite_number(value):
    """Số hữu hạn, không chấp nhận bool."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )

def _sample_std(values):
    """Độ lệch chuẩn mẫu; một phần tử có std bằng 0."""
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)

def group_advantages(
    rewards: list[float],
    G: int,
    scale: str = "group",
    eps: float = 1e-4,
) -> tuple[list[float], float]:
    """Tính advantage theo nhóm và tỷ lệ nhóm zero-std."""
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list.")

    if any(not _finite_number(value) for value in rewards):
        raise ValueError("Reward phải là số hữu hạn.")

    if type(G) is not int or G < 1:
        raise ValueError("G phải là int dương.")

    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")

    if scale not in ("group", "batch", "none"):
        raise ValueError("scale không hợp lệ.")

    if not _finite_number(eps) or eps < 0:
        raise ValueError("eps phải hữu hạn và không âm.")

    if not rewards:
        return [], 0.0

    batch_std = _sample_std(rewards) if scale == "batch" else None
    advantages = []
    zero_groups = 0
    num_groups = len(rewards) // G

    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        mean = statistics.mean(group)
        group_std = _sample_std(group)

        used_std = batch_std if scale == "batch" else group_std

        if used_std <= 1e-8:
            zero_groups += 1

        denominator = 1.0 if scale == "none" else used_std + eps

        for reward in group:
            advantage = (
                (reward - mean) / denominator
                if denominator != 0
                else 0.0
            )
            advantages.append(float(advantage))

    return advantages, zero_groups / num_groups

def clipped_token_loss(
    ratio: float,
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Tính âm của PPO clipped surrogate."""
    if eps_high is None:
        eps_high = eps_low

    if not all(
        _finite_number(value)
        for value in (ratio, adv, eps_low, eps_high)
    ):
        raise ValueError("Các tham số phải là số hữu hạn.")

    if ratio < 0 or eps_low < 0 or eps_high < 0:
        raise ValueError("ratio và epsilon phải không âm.")

    clipped_ratio = min(
        max(ratio, 1 - eps_low),
        1 + eps_high,
    )

    return float(-min(ratio * adv, clipped_ratio * adv))

def aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    loss_type: str,
) -> float:
    """Gộp theo completion với GRPO, theo token với DAPO."""
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo.")

    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token và mask phải là list.")

    if len(per_token) != len(mask):
        raise ValueError("Hai batch phải cùng số hàng.")

    completion_means = []
    total_loss = 0.0
    total_tokens = 0

    for losses, token_mask in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(token_mask, list):
            raise ValueError("Mỗi hàng phải là list.")

        if len(losses) != len(token_mask):
            raise ValueError("Loss và mask phải cùng độ dài từng hàng.")

        if any(not _finite_number(value) for value in losses):
            raise ValueError("Token loss phải là số hữu hạn.")

        if any(type(value) is not int or value not in (0, 1)
               for value in token_mask):
            raise ValueError("Mask chỉ nhận int 0 hoặc 1.")

        kept = [
            value
            for value, keep in zip(losses, token_mask)
            if keep == 1
        ]

        row_sum = sum(kept)
        row_count = len(kept)

        completion_means.append(
            row_sum / row_count if row_count else 0.0
        )
        total_loss += row_sum
        total_tokens += row_count

    if loss_type == "grpo":
        return float(
            sum(completion_means) / len(completion_means)
            if completion_means else 0.0
        )

    return float(total_loss / total_tokens if total_tokens else 0.0)