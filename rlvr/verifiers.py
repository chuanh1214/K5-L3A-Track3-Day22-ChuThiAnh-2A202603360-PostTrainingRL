"""Integer and final-line verifiers."""

import re


INTEGER_PATTERN = r"(?:0|-?[1-9][0-9]*)"

def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0

def verify_integer(text: str, answer: str) -> float:
    """Chấm C0: toàn bộ text phải là số nguyên ASCII chuẩn."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0

    value = text.strip()

    if re.fullmatch(INTEGER_PATTERN, value) is None:
        return 0.0

    if re.fullmatch(INTEGER_PATTERN, answer) is None:
        return 0.0

    return float(value == answer)

def parse_final_line(text: str) -> int | None:
    """Đọc số nguyên từ dòng cuối hợp lệ theo C1."""
    if not isinstance(text, str):
        return None

    lines = text.splitlines()

    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        return None

    label_count = sum(
        line.lstrip().startswith("Đáp số:")
        for line in lines
    )

    if label_count != 1:
        return None

    match = re.fullmatch(
        rf"Đáp số: ({INTEGER_PATTERN})",
        lines[-1],
    )

    if match is None:
        return None

    try:
        return int(match.group(1))
    except ValueError:
        return None

def verify_final_line(
    text: str,
    answer: str,
    truncated: bool = False,
) -> float:
    """Chấm C1; completion bị truncated luôn nhận 0."""
    if (
        not isinstance(text, str)
        or not isinstance(answer, str)
        or type(truncated) is not bool
        or truncated
    ):
        return 0.0

    if re.fullmatch(INTEGER_PATTERN, answer) is None:
        return 0.0

    value = parse_final_line(text)

    return float(value is not None and str(value) == answer)

def is_truncated(
    completion_ids: list[int],
    eos_token_id: int,
    max_len: int,
) -> bool:
    """Bị cắt khi chạm giới hạn và không gặp EOS."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")

    if any(type(token) is not int or token < 0 for token in completion_ids):
        raise ValueError("Token ID phải là int không âm.")

    if type(eos_token_id) is not int or eos_token_id < 0:
        raise ValueError("EOS phải là int không âm.")

    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")

    return (
        len(completion_ids) >= max_len
        and eos_token_id not in completion_ids
    )