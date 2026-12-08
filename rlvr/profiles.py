"""Build default GRPO and DAPO trainer configuration."""


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Tạo cấu hình mới cho GRPO hoặc DAPO."""
    if not isinstance(name, str) or name not in ("grpo", "dapo"):
        raise ValueError("name phải là grpo hoặc dapo.")

    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir phải là chuỗi khác rỗng.")

    if type(seed) is not int or seed < 0:
        raise ValueError("seed phải là int không âm.")

    config = {
        "output_dir": out_dir,
        "seed": seed,
        "fp16": False,
        "bf16": False,
        "beta": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "importance_sampling_level": "token",
        "learning_rate": 2e-5,
        "logging_steps": 1,
        "max_completion_length": 128,
        "max_steps": 60,
        "num_generations": 8,
        "num_iterations": 2,
        "optim": "adamw_torch",
        "per_device_train_batch_size": 8,
        "remove_unused_columns": False,
        "report_to": "none",
        "scale_rewards": "group",
        "temperature": 0.8,
        "top_k": 0,
        "top_p": 1.0,
        "use_vllm": False,
        "loss_type": name,
        "epsilon": 0.2,
        "epsilon_high": 0.2 if name == "grpo" else 0.28,
        "mask_truncated_completions": name == "dapo",
    }

    return config

def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả tên callback và trọng số theo thứ tự."""
    if not isinstance(name, str) or name not in ("grpo", "dapo"):
        raise ValueError("name phải là grpo hoặc dapo.")

    names = ["correctness_reward", "format_reward"]

    if name == "dapo":
        names.append("overlong_penalty")

    return names, [1.0] * len(names)