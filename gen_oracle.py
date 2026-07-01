"""Generate oracle (golden) trajectories for the SciAgentGym GEM env.

For each case we replay the dataset's golden tool-use trace: the tools listed in
``metadata.tool_expected`` are issued in order with the golden ``inputs`` from
``metadata.golden_answer``, followed by the reference ``answer`` wrapped in
``\\boxed{...}``. Every action goes through the *real* ``env.step`` so the tool
outputs and final reward are produced by the environment exactly as in a normal
rollout.

The output JSON layout is byte-for-byte compatible with ``infer.py`` (same
``meta`` / ``episodes`` / ``steps`` schema) so oracle and model trajectories can
be diffed directly. The file is written to
``<output_dir>/<env>/oracle.json``.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import gem
from tqdm import tqdm


def sanitize_name(name: str) -> str:
    return name.replace(":", "__").replace("/", "__")


def to_text(value) -> str:
    if isinstance(value, str):
        return value
    return str(value)


def to_jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        try:
            return {str(k): to_jsonable(v) for k, v in value.items()}
        except Exception:
            return str(value)
    if isinstance(value, (list, tuple, set)):
        try:
            return [to_jsonable(v) for v in value]
        except Exception:
            return str(value)
    try:
        items = value.items()
    except Exception:
        items = None
    if items is not None:
        try:
            return {str(k): to_jsonable(v) for k, v in items}
        except Exception:
            return str(value)
    try:
        return [to_jsonable(v) for v in value]
    except Exception:
        return str(value)


def build_golden_actions(case: dict) -> list[str]:
    """Build the ordered list of golden actions for a case.

    Tool calls (in ``tool_expected`` order, then any remaining golden keys) are
    serialized as ``{"name": ..., "arguments": ...}`` JSON; the final action is
    the reference answer wrapped in ``\\boxed{...}``.
    """
    metadata = case.get("metadata") or {}
    golden = metadata.get("golden_answer") or {}
    if not isinstance(golden, dict):
        golden = {}

    order = list(metadata.get("tool_expected") or [])
    for name in golden.keys():
        if name not in order:
            order.append(name)

    actions: list[str] = []
    for name in order:
        entry = golden.get(name) or {}
        inputs = entry.get("inputs") if isinstance(entry, dict) else {}
        if not isinstance(inputs, dict):
            inputs = {}
        actions.append(json.dumps({"name": name, "arguments": inputs}, ensure_ascii=False))

    answer = case.get("answer")
    actions.append(f"\\boxed{{{to_text(answer)}}}")
    return actions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="domain:sciagentgym")
    parser.add_argument("--max_steps", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default="trajs")
    args = parser.parse_args()

    env = gem.make(args.env, max_steps=args.max_steps)

    try:
        num_examples = len(env)
        env_max_steps = getattr(env, "max_steps", None)
        rollout_max_steps = (
            env_max_steps if isinstance(env_max_steps, int) and env_max_steps > 0
            else args.max_steps
        )

        env_dir = Path(args.output_dir) / args.env
        env_dir.mkdir(parents=True, exist_ok=True)
        output_file = env_dir / "oracle.json"

        run_meta = {
            "env": args.env,
            "model": "oracle",
            "seed": 0,
            "num_examples": num_examples,
            "max_steps": rollout_max_steps,
            "temperature": 0.0,
            "max_tokens": 0,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        all_reward = []
        episodes = []
        for i in tqdm(range(num_examples)):
            observation = None
            reset_info = {}
            messages = []
            steps = []
            terminated = False
            truncated = False
            total_reward = 0.0
            final_reward = 0.0
            error_info = None

            try:
                observation, reset_info = env.reset(seed=i)
                case = getattr(env, "_case", None) or {}
                actions = build_golden_actions(case)

                messages = [{"role": "user", "content": to_text(observation)}]
                for step_idx, action in enumerate(actions):
                    next_observation, reward, terminated, truncated, info = env.step(action)
                    steps.append({
                        "step": step_idx,
                        "observation": to_text(observation),
                        "action": to_text(action),
                        "reward": to_jsonable(reward),
                        "terminated": terminated,
                        "truncated": truncated,
                        "next_observation": to_text(next_observation),
                        "info": to_jsonable(info),
                    })
                    final_reward = reward
                    try:
                        total_reward += float(reward)
                    except (TypeError, ValueError):
                        pass
                    messages.append({"role": "assistant", "content": to_text(action)})
                    messages.append({"role": "user", "content": to_text(next_observation)})
                    observation = next_observation
                    if terminated or truncated:
                        break

            except Exception as e:
                import traceback
                error_info = {
                    "type": type(e).__name__,
                    "message": str(e),
                    "traceback": traceback.format_exc(),
                }
                tqdm.write(f"[episode {i}] {type(e).__name__}: {e}")

            episode = {
                "episode_id": i,
                "num_steps": len(steps),
                "terminated": terminated,
                "truncated": truncated,
                "final_reward": to_jsonable(final_reward),
                "total_reward": total_reward,
                "reset_info": to_jsonable(reset_info),
                "messages": messages,
                "steps": steps,
                "error": to_jsonable(error_info),
            }
            episodes.append(episode)
            all_reward.append(final_reward)

        run_meta["avg_reward"] = round(sum(all_reward) / num_examples, 2) if num_examples else 0.0
        with output_file.open("w", encoding="utf-8") as f:
            json.dump({"meta": run_meta, "episodes": episodes}, f, indent=2, ensure_ascii=False)
        print(f"Saved oracle trajectories to {output_file}")
    finally:
        if hasattr(env, "close"):
            try:
                env.close()
            except Exception:
                pass
