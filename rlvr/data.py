"""Split tasks and calibrate offline group sampling."""

import json
import math
import re
from collections import defaultdict, deque

from rlvr.prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Chuẩn hóa biểu thức, giữ cấu trúc và tính giao hoán của +, *."""
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")

    # Tách token và kiểm tra toàn bộ ký tự đầu vào.
    tokens = []
    position = 0

    while position < len(expr):
        char = expr[position]

        if char.isspace():
            position += 1
            continue

        if "0" <= char <= "9":
            end = position + 1
            while end < len(expr) and "0" <= expr[end] <= "9":
                end += 1
            tokens.append(("number", expr[position:end]))
            position = end
            continue

        # Dấu âm phải liền trước literal số.
        if char == "-":
            tokens.append(("-", "-"))
            position += 1
            continue

        if char in "+*()":
            tokens.append((char, char))
            position += 1
            continue

        raise ValueError("Ký tự không hợp lệ trong biểu thức.")

    # Giữ vị trí token để phân biệt -12 với - 12.
    raw_tokens = list(re.finditer(r"[0-9]+|[+*()-]", expr))
    index = 0

    def combine(left, operator, right):
        if operator in ("+", "*"):
            left, right = sorted((left, right))
        return f"({left}{operator}{right})"

    def parse_atom():
        nonlocal index

        if index >= len(tokens):
            raise ValueError("Thiếu toán hạng.")

        kind, value = tokens[index]

        if kind == "number":
            index += 1
            return str(int(value))

        if kind == "-":
            minus_index = index
            index += 1

            if index >= len(tokens) or tokens[index][0] != "number":
                raise ValueError("Dấu âm phải đứng trước literal số.")

            if raw_tokens[minus_index].end() != raw_tokens[index].start():
                raise ValueError("Dấu âm phải liền trước literal số.")

            value = str(-int(tokens[index][1]))
            index += 1
            return value

        if kind == "(":
            index += 1
            value = parse_sum()

            if index >= len(tokens) or tokens[index][0] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc.")

            index += 1
            return value

        raise ValueError("Toán hạng không hợp lệ.")

    def parse_product():
        nonlocal index

        left = parse_atom()

        while index < len(tokens) and tokens[index][0] == "*":
            index += 1
            left = combine(left, "*", parse_atom())

        return left

    def parse_sum():
        nonlocal index

        left = parse_product()

        while index < len(tokens) and tokens[index][0] in ("+", "-"):
            operator = tokens[index][0]
            index += 1
            left = combine(left, operator, parse_product())

        return left

    try:
        result = parse_sum()
        if index != len(tokens):
            raise ValueError("Biểu thức còn token không hợp lệ.")
        return result
    except RecursionError as error:
        raise ValueError("Biểu thức quá sâu.") from error


def build_splits(
    rows: list[dict],
    heldout_families: tuple[str, ...],
) -> dict[str, list[dict]]:
    """Chia theo họ bài và loại trùng toàn cục, không sửa rows."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    if not isinstance(heldout_families, tuple) or any(
        not isinstance(family, str) or not family
        for family in heldout_families
    ):
        raise ValueError("heldout_families phải là tuple tên họ bài.")

    heldout_set = set(heldout_families)
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")

        for field in ("id", "family"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"{field} phải là chuỗi khác rỗng.")

        split = row.get("split")
        if not isinstance(split, str) or split not in priority:
            raise ValueError("split không hợp lệ.")

        if row["family"] in heldout_set:
            destination = "heldout"
        else:
            if split not in ("train_pool", "dev"):
                raise ValueError("Họ ngoài heldout phải thuộc train_pool hoặc dev.")
            destination = split

        prompt = row.get("prompt")
        if not isinstance(prompt, list) or any(
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or not message["role"]
            or not isinstance(message.get("content"), str)
            for message in prompt
        ):
            raise ValueError("prompt phải là danh sách message hợp lệ.")

        try:
            fingerprint = expr_fingerprint(row.get("expr"))
            digest = prompt_hash(prompt)
            canonical_row = json.dumps(
                row, ensure_ascii=False, sort_keys=True
            )
        except (TypeError, ValueError) as error:
            raise ValueError("Dòng dữ liệu không hợp lệ.") from error

        prepared.append(
            (
                row["id"],
                priority[destination],
                canonical_row,
                destination,
                digest,
                fingerprint,
                row,
            )
        )

    prepared.sort(key=lambda item: item[:3])

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids = set()
    seen_prompts = set()
    seen_fingerprints = set()

    for (
        task_id,
        _,
        _,
        destination,
        digest,
        fingerprint,
        row,
    ) in prepared:
        if (
            task_id in seen_ids
            or digest in seen_prompts
            or fingerprint in seen_fingerprints
        ):
            continue

        result[destination].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Xác suất toàn đúng hoặc toàn sai trong G lượt độc lập."""
    if (
        isinstance(p, bool)
        or not isinstance(p, (int, float))
        or not 0 <= p <= 1
        or not math.isfinite(p)
    ):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")

    if type(G) is not int or G < 1:
        raise ValueError("G phải là int ít nhất 1.")

    return float(p**G + (1 - p)**G)


def _validate_passrates(passrates: list[dict]) -> dict[str, dict]:
    """Kiểm tra calibration và tạo ánh xạ ID sang dòng dữ liệu."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")

    by_id = {}

    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi passrate phải là dict.")

        task_id = row.get("id")
        family = row.get("family")
        count = row.get("c")

        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là chuỗi khác rỗng.")

        if not isinstance(family, str) or not family:
            raise ValueError("family phải là chuỗi khác rỗng.")

        if task_id in by_id:
            raise ValueError("ID calibration bị trùng.")

        if type(count) is not int or not 0 <= count <= 8:
            raise ValueError("c phải là int trong [0, 8].")

        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("n của calibration phải bằng 8.")

        by_id[task_id] = row

    return by_id


def select_training_ids(
    passrates: list[dict],
    n: int = 240,
    lo: int = 1,
    hi: int = 7,
    per_family: bool = True,
) -> list[str]:
    """Lọc bài vừa sức, ưu tiên c gần 4 và cân bằng theo họ."""
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm.")

    if (
        type(lo) is not int
        or type(hi) is not int
        or not 0 <= lo <= hi <= 8
    ):
        raise ValueError("Cần 0 <= lo <= hi <= 8.")

    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")

    by_id = _validate_passrates(passrates)

    eligible = sorted(
        (row for row in by_id.values() if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )

    if len(eligible) < n:
        raise ValueError("Không đủ bài đạt điều kiện.")

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues = defaultdict(deque)
    for row in eligible:
        queues[row["family"]].append(row["id"])

    families = sorted(queues)
    selected = []

    while len(selected) < n:
        for family in families:
            if queues[family]:
                selected.append(queues[family].popleft())
                if len(selected) == n:
                    break

    return selected


def predict_zero_std(
    passrates: list[dict],
    ids: list[str],
    G: int = 8,
) -> float:
    """Trung bình xác suất zero-std của các ID được yêu cầu."""
    by_id = _validate_passrates(passrates)

    # Kiểm tra G ngay cả khi ids rỗng.
    zero_std_prob(0.5, G)

    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")

    seen = set()
    probabilities = []

    for task_id in ids:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("ID phải là chuỗi khác rỗng.")

        if task_id in seen:
            raise ValueError("ID được yêu cầu bị trùng.")

        if task_id not in by_id:
            raise ValueError("ID không có trong calibration.")

        seen.add(task_id)
        p = by_id[task_id]["c"] / 8
        probabilities.append(zero_std_prob(p, G))

    if not probabilities:
        return 0.0

    return sum(probabilities) / len(probabilities)