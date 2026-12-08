"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line

def _completion_texts(completions):
    """Kiểm tra cấu trúc completion và lấy content."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")

    texts = []

    for completion in completions:
        if (
            not isinstance(completion, list)
            or len(completion) != 1
            or not isinstance(completion[0], dict)
            or not isinstance(completion[0].get("content"), str)
        ):
            raise ValueError("Mỗi completion cần một message có content str.")

        texts.append(completion[0]["content"])

    return texts

def _validate_token_batch(completion_ids):
    """Kiểm tra batch gồm các list token ID không âm."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")

    for ids in completion_ids:
        if not isinstance(ids, list):
            raise ValueError("Mỗi completion_ids phải là list.")

        if any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("Token ID phải là int không âm.")

def correctness_reward(
    completions,
    answer,
    completion_ids,
    **kwargs,
) -> list[float]:
    """Chấm correctness C1, giữ nguyên thứ tự batch."""
    texts = _completion_texts(completions)
    _validate_token_batch(completion_ids)

    if not isinstance(answer, list):
        raise ValueError("answer phải là list.")

    if not (len(texts) == len(answer) == len(completion_ids)):
        raise ValueError("Ba batch phải có cùng độ dài.")

    max_len = kwargs.get("max_len", 128)
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")

    eos_values = []

    eos_token_id = kwargs.get("eos_token_id")
    if eos_token_id is not None:
        eos_values.append(eos_token_id)

    eos_token_ids = kwargs.get("eos_token_ids")
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, list):
            raise ValueError("eos_token_ids phải là list hoặc None.")
        eos_values.extend(eos_token_ids)

    if any(type(token) is not int or token < 0 for token in eos_values):
        raise ValueError("EOS phải là int không âm.")

    eos_set = set(eos_values)
    scores = []

    for text, expected, ids in zip(texts, answer, completion_ids):
        truncated = (
            len(ids) >= max_len
            and not any(token in eos_set for token in ids)
        )
        scores.append(verify_final_line(text, expected, truncated))

    return scores

def format_reward(completions, **kwargs) -> list[float]:
    """Chấm format độc lập với đáp án và metadata truncated."""
    texts = _completion_texts(completions)

    return [
        0.1 if parse_final_line(text) is not None else 0.0
        for text in texts
    ]

def overlong_penalty(
    completion_ids,
    max_len: int = 128,
    cache: int = 16,
    **kwargs,
) -> list[float]:
    """Phạt tuyến tính từ 0 xuống -1 trong vùng cache cuối."""
    _validate_token_batch(completion_ids)

    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")

    if type(cache) is not int or not 1 <= cache <= max_len:
        raise ValueError("Cần 1 <= cache <= max_len.")

    start = max_len - cache

    return [
        -float(min(1.0, max(0.0, (len(ids) - start) / cache)))
        for ids in completion_ids
    ]