import argparse
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import gem
from tqdm import tqdm

from gem.utils.model import Model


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
            out = {}
            for k, v in value.items():
                out[str(k)] = to_jsonable(v)
            return out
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
        out = {}
        try:
            for k, v in items:
                out[str(k)] = to_jsonable(v)
            return out
        except Exception:
            return str(value)
    try:
        return [to_jsonable(v) for v in value]
    except Exception:
        return str(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="deepresearch:GAIA")
    parser.add_argument("--model", type=str, default="gemini-3-flash")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_examples", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default="trajs")
    parser.add_argument("--format", type=str, choices=["json", "jsonl"], default="json")
    parser.add_argument("--save_every", type=int, default=10)
    args = parser.parse_args()
    if args.save_every <= 0:
        raise ValueError("--save_every must be a positive integer")

    env_dir = Path(args.output_dir) / args.env
    env_dir.mkdir(parents=True, exist_ok=True)
    output_file = env_dir / f"{sanitize_name(args.model)}.{args.format}"
    if output_file.exists():
        output_file.unlink()

    is_clawgym = 'clawgym' in args.env
    if is_clawgym:
        env = gem.make(args.env, max_steps=args.max_steps, openclaw_model=f"custom/{args.model}")
    else:
        env = gem.make(args.env, max_steps=args.max_steps)

    try:
        env_max_steps = getattr(env, "max_steps", None)
        if isinstance(env_max_steps, int) and env_max_steps > 0:
            rollout_max_steps = env_max_steps
        else:
            rollout_max_steps = args.max_steps

        model = Model(
            config=SimpleNamespace(
                model_name=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed,
            )
        )
        run_meta = {
            "env": args.env,
            "model": args.model,
            "seed": args.seed,
            "num_examples": args.num_examples,
            "max_steps": rollout_max_steps,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        all_reward = []
        episodes = []
        for i in tqdm(range(args.num_examples)):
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

                if is_clawgym:
                    rollout = env.run_openclaw()
                    messages = rollout.get("messages") or [{"role": "user", "content": to_text(observation)}]
                    next_observation, reward, terminated, truncated, info = env.step("done")
                    steps.append({
                        "step": 0,
                        "observation": to_text(observation),
                        "action": "openclaw",
                        "reward": to_jsonable(reward),
                        "terminated": terminated,
                        "truncated": truncated,
                        "next_observation": to_text(next_observation),
                        "info": to_jsonable(info),
                        "rollout": to_jsonable(rollout),
                    })
                    final_reward = reward
                    try:
                        total_reward += float(reward)
                    except (TypeError, ValueError):
                        pass

                else:
                    messages = [{"role": "user", "content": to_text(observation)}]
                    for step_idx in range(rollout_max_steps):
                        action = model.generate(messages)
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
                    else:
                        truncated = True

            except Exception as e:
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

            if args.format == "jsonl" and ((i + 1) % args.save_every == 0 or i == args.num_examples - 1):
                with output_file.open("a", encoding="utf-8") as f:
                    for item in episodes[-args.save_every:]:
                        f.write(json.dumps({"meta": run_meta, "episode": item}, ensure_ascii=False) + "\n")

        run_meta['avg_reward'] = round(sum(all_reward) / args.num_examples, 2)
        if args.format == "json":
            with output_file.open("w", encoding="utf-8") as f:
                json.dump({"meta": run_meta, "episodes": episodes}, f, indent=2, ensure_ascii=False)
    finally:
        if hasattr(env, "close"):
            env.close()
