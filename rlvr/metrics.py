"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def pass_at_k(n: int, c: int, k: int) -> float:
    """Ước lượng xác suất có ít nhất một đáp án đúng trong k mẫu."""
    if any(type(value) is not int for value in (n, c, k)):
        raise ValueError("n, c, k phải là int, không nhận bool.")

    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")

    if n - c < k:
        return 1.0

    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def _finite_number(value):
    """Kiểm tra số hữu hạn, không nhận bool."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def paired_bootstrap(
    a: dict[str, float],
    b: dict[str, float],
    families: dict[str, str],
    iters: int = 2000,
    seed: int = 2209,
) -> tuple[float, float, float]:
    """Trả mean(a-b) và CI 95% bằng bootstrap ghép cặp theo họ."""
    if not all(isinstance(value, dict) for value in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")

    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải có cùng tập ID và không rỗng.")

    if any(not isinstance(key, str) or not key for key in a):
        raise ValueError("ID phải là chuỗi khác rỗng.")

    if any(not _finite_number(value) for value in a.values()):
        raise ValueError("a phải chứa số hữu hạn.")

    if any(not _finite_number(value) for value in b.values()):
        raise ValueError("b phải chứa số hữu hạn.")

    if any(
        not isinstance(value, str) or not value
        for value in families.values()
    ):
        raise ValueError("Tên họ phải là chuỗi khác rỗng.")

    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương.")

    if type(seed) is not int:
        raise ValueError("seed phải là int.")

    grouped = defaultdict(list)

    for task_id in sorted(a):
        grouped[families[task_id]].append(a[task_id] - b[task_id])

    groups = [grouped[family] for family in sorted(grouped)]
    count = len(a)

    point_estimate = sum(
        delta for group in groups for delta in group
    ) / count

    rng = random.Random(seed)
    bootstrap_means = []

    for _ in range(iters):
        total = 0.0

        for group in groups:
            size = len(group)
            for _ in range(size):
                total += group[rng.randrange(size)]

        bootstrap_means.append(total / count)

    bootstrap_means.sort()

    lo_index = math.ceil(0.025 * iters) - 1
    hi_index = math.ceil(0.975 * iters) - 1

    return (
        float(point_estimate),
        float(bootstrap_means[lo_index]),
        float(bootstrap_means[hi_index]),
    )


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp metric theo checkpoint và họ, tách greedy khỏi pass@k."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    if not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là list hoặc tuple.")

    if any(type(k) is not int or k < 1 for k in k_list):
        raise ValueError("k phải là int dương.")

    if len(set(k_list)) != len(k_list):
        raise ValueError("k_list không được trùng.")

    checkpoints = defaultdict(list)
    pairs = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")

        for field in ("checkpoint", "family", "id"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"{field} phải là chuỗi khác rỗng.")

        for field in ("sample_idx", "length"):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"{field} phải là int không âm.")

        for field in ("greedy", "formatted", "truncated"):
            if type(row.get(field)) is not bool:
                raise ValueError(f"{field} phải là bool.")

        if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")

        checkpoints[row["checkpoint"]].append(row)
        pairs[(row["checkpoint"], row["id"])].append(row)

    for group in pairs.values():
        if len({row["family"] for row in group}) != 1:
            raise ValueError("Một ID trong checkpoint phải có đúng một họ.")

        indices = [row["sample_idx"] for row in group]
        if len(set(indices)) != len(indices):
            raise ValueError("sample_idx bị trùng.")

        greedy_count = sum(row["greedy"] for row in group)
        sampled_count = len(group) - greedy_count

        if greedy_count != 1 or sampled_count < 1:
            raise ValueError("Mỗi ID cần đúng một greedy và ít nhất một mẫu thường.")

        if any(k > sampled_count for k in k_list):
            raise ValueError("k lớn hơn số mẫu thường.")

    def compute(group):
        sampled_by_id = defaultdict(list)
        greedy = []

        for row in group:
            if row["greedy"]:
                greedy.append(row)
            else:
                sampled_by_id[row["id"]].append(row)

        metrics = {}

        for k in k_list:
            estimates = [
                pass_at_k(
                    len(samples),
                    sum(row["correct"] for row in samples),
                    k,
                )
                for samples in sampled_by_id.values()
            ]
            metrics[f"pass_at_{k}"] = sum(estimates) / len(estimates)

        metrics["greedy_accuracy"] = (
            sum(row["correct"] for row in greedy) / len(greedy)
        )
        metrics["format_rate"] = (
            sum(row["formatted"] for row in group) / len(group)
        )
        metrics["truncation_rate"] = (
            sum(row["truncated"] for row in group) / len(group)
        )
        metrics["mean_length"] = (
            sum(row["length"] for row in group) / len(group)
        )

        return metrics

    result = {}

    for checkpoint in sorted(checkpoints):
        group = checkpoints[checkpoint]
        metrics = compute(group)

        by_family = defaultdict(list)
        for row in group:
            by_family[row["family"]].append(row)

        metrics["by_family"] = {
            family: compute(by_family[family])
            for family in sorted(by_family)
        }

        result[checkpoint] = metrics

    return result