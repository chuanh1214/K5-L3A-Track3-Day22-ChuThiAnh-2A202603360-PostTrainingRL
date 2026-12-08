"""Online Dynamic Sampling as a pure-Python batch planner."""

import math


def _finite_number(value):
    """Kiểm tra số hữu hạn, loại bool."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def is_signal_group(
    rewards: list[float],
    tol: float = 1e-6,
) -> bool:
    """Nhóm có tín hiệu khi khoảng reward lớn hơn tol."""
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards phải là list có ít nhất 2 phần tử.")

    if any(not _finite_number(value) for value in rewards):
        raise ValueError("Reward phải là số hữu hạn, không nhận bool.")

    if not _finite_number(tol) or tol < 0:
        raise ValueError("tol phải hữu hạn và không âm.")

    return max(rewards) - min(rewards) > tol


class DynamicSampler:
    """Gom nhóm có tín hiệu, lưu nhóm đồng điểm để bù khi hết vòng."""

    def __init__(
        self,
        need: int,
        max_rounds: int = 3,
        tol: float = 1e-6,
    ):
        if type(need) is not int or need < 1:
            raise ValueError("need phải là int dương.")

        if type(max_rounds) is not int or max_rounds < 1:
            raise ValueError("max_rounds phải là int dương.")

        if not _finite_number(tol) or tol < 0:
            raise ValueError("tol phải hữu hạn và không âm.")

        self.need = need
        self.max_rounds = max_rounds
        self.tol = tol

        self.rounds = 0
        self.groups_generated = 0

        self._kept = []
        self._spare = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận một vòng sinh và trả chỉ số nhóm được giữ."""
        if self.done():
            raise RuntimeError("Sampler đã kết thúc.")

        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards phải là list.")

        # Kiểm tra hết dữ liệu trước khi thay đổi trạng thái.
        signals = [
            is_signal_group(rewards, self.tol)
            for rewards in group_rewards
        ]

        accepted = []
        offset = self.groups_generated

        for position, signal in enumerate(signals):
            global_index = offset + position

            if signal:
                if len(self._kept) < self.need:
                    self._kept.append(global_index)
                    accepted.append(global_index)
            else:
                self._spare.append(global_index)

        self.rounds += 1
        self.groups_generated += len(group_rewards)

        return accepted

    def done(self) -> bool:
        """Dừng khi đủ nhóm có tín hiệu hoặc hết số vòng."""
        return (
            len(self._kept) >= self.need
            or self.rounds >= self.max_rounds
        )

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu."""
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        """Trả kế hoạch batch; bù nhóm đồng điểm nếu cần."""
        if not self.done():
            raise RuntimeError("Chưa thể lấy batch khi sampler chưa kết thúc.")

        return {
            "kept": list(self._kept),
            "filled": list(self._spare[:self.missing()]),
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(self._kept) / self.need,
        }