from __future__ import annotations

import argparse
import json
import re
import textwrap
import urllib.request
from pathlib import Path


PROMPT_TEMPLATE = """Write a compact Eureka-style reward for SAC.

Task: Humanoid must move forward, jump over a fixed hurdle, avoid contact, stay upright, and stay healthy.

Implement exactly one function:
    compute_reward(ctx) -> (float_reward, reward_terms_dict)

ctx keys:
    x_velocity, distance_to_obstacle, torso_x, torso_z, min_foot_z,
    obstacle_x, obstacle_height, upright, is_healthy, hurdle_contact_count,
    action, passed_obstacle_once

Rules:
    - Return only Python code.
    - You may import numpy as np.
    - reward_terms_dict keys are strings and values are floats.
    - Keep per-step reward roughly within -20 to +20, except one-time pass bonuses.
    - Do not use simulator objects, torch, file IO, networking, or randomness.
    - Prefer dense terms for approach, takeoff/clearance, post-hurdle progress, uprightness, contacts, and action cost.

Current code:
```python
{current_reward}
```

Latest feedback only:
{feedback}

Return improved code.
"""


def call_ollama(model: str, prompt: str, host: str, timeout: int = 900, think: bool = False) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": think,
        "options": {"temperature": 0.4},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["response"]


def extract_python(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = match.group(1) if match else text
    code = code.strip()
    if "def compute_reward(ctx)" not in code:
        raise ValueError("Model response did not define compute_reward(ctx).")
    return code + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma4:26b")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--reward-path", default="reward_functions/current_reward.py")
    parser.add_argument("--feedback", default="No feedback yet. Improve obstacle crossing while preserving stable locomotion.")
    args = parser.parse_args()

    reward_path = Path(args.reward_path)
    current_reward = reward_path.read_text(encoding="utf-8")
    prompt = PROMPT_TEMPLATE.format(
        current_reward=current_reward,
        feedback=textwrap.fill(args.feedback, width=100),
    )
    raw = call_ollama(args.model, prompt, args.host, timeout=args.timeout, think=args.think)
    code = extract_python(raw)

    archive_dir = reward_path.parent / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    next_idx = len(list(archive_dir.glob("reward_*.py"))) + 1
    archived_path = archive_dir / f"reward_{next_idx:03d}.py"
    archived_path.write_text(code, encoding="utf-8")
    reward_path.write_text(code, encoding="utf-8")

    print(f"Wrote {reward_path}")
    print(f"Archived copy: {archived_path}")


if __name__ == "__main__":
    main()
