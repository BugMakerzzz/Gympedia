#!/usr/bin/env python3
"""
exp_infer.py — Load trajectories/oracle.json as experience for inference.

This script loads arbitrary trajs/sub-environment/oracle.json files,
extracts messages from successful episodes as experience, and uses them
to augment inference similar to infer.py.

Usage:
  python exp_infer.py --env game:Wordle --exp_source trajs/game:Wordle/oracle.json --model gpt-4o-mini --num_examples 20
  python exp_infer.py --env deepresearch:GAIA --exp_source trajs/deepresearch:gaia/oracle.json --max_exp_episodes 5
  python exp_infer.py --env game:Wordle --exp_source_dir trajs/game:Wordle --use_best_episodes --top_k 3
"""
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


def load_oracle_json(oracle_path: Path) -> dict | None:
    """Load oracle.json file and return the parsed data."""
    if not oracle_path.exists():
        return None
    try:
        with open(oracle_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[Warning] Failed to load {oracle_path}: {e}")
        return None


def extract_successful_episodes(oracle_data: dict, min_reward: float | None = None) -> list[dict]:
    """Extract episodes that were successful (terminated with positive reward or no error)."""
    if not oracle_data or "episodes" not in oracle_data:
        return []
    
    episodes = oracle_data["episodes"]
    successful = []
    
    for ep in episodes:
        # Check if episode was successful:
        # - No error
        # - Either terminated (not truncated) or has positive final_reward
        has_error = ep.get("error") is not None
        final_reward = ep.get("final_reward", 0)
        terminated = ep.get("terminated", False)
        
        # Determine success criteria
        if has_error:
            continue
        
        if min_reward is not None:
            try:
                if float(final_reward) < min_reward:
                    continue
            except (TypeError, ValueError):
                continue
        
        # Consider it successful if terminated (completed) or has positive reward
        if terminated or (isinstance(final_reward, (int, float)) and final_reward > 0):
            successful.append(ep)
    
    return successful


def extract_messages_from_episode(episode: dict) -> list[dict]:
    """Extract messages from an episode."""
    return episode.get("messages", [])


def format_experience_messages(episodes: list[dict], max_turns: int | None = None) -> str:
    """
    Format messages from episodes into a string that can be prepended to the observation.
    
    Args:
        episodes: List of successful episodes
        max_turns: Maximum number of turns to include per episode (None for all)
    
    Returns:
        Formatted experience string
    """
    if not episodes:
        return ""
    
    chunks = []
    
    for idx, ep in enumerate(episodes):
        messages = extract_messages_from_episode(ep)
        if not messages:
            continue
        
        # Limit turns if specified
        if max_turns is not None:
            # Each turn consists of user + assistant message (2 entries)
            max_messages = max_turns * 2
            messages = messages[:max_messages]
        
        # Format this episode's messages
        ep_lines = [f"=== Example {idx + 1} ==="]
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            ep_lines.append(f"[{role.upper()}]\n{content}\n")
        
        chunks.append("\n".join(ep_lines))
    
    if not chunks:
        return ""
    
    header = (
        "[EXPERIENCE]\n"
        "The following are successful example trajectories from similar tasks. "
        "Use them as reference to understand the task patterns and expected behavior. "
        "Do not copy actions verbatim, but learn from the reasoning and approach.\n\n"
    )
    
    return header + "\n\n---\n\n".join(chunks) + "\n[/EXPERIENCE]\n\n"


def inject_experience(observation: str, experience: str) -> str:
    """Prepend experience to the observation."""
    if not experience:
        return observation
    return experience + observation


def load_experience_from_source(
    source_path: Path,
    max_episodes: int = 3,
    min_reward: float | None = None,
    max_turns_per_episode: int | None = None,
    use_best_only: bool = False,
) -> str | None:
    """
    Load experience from an oracle.json file.
    
    Args:
        source_path: Path to oracle.json
        max_episodes: Maximum number of episodes to include
        min_reward: Minimum reward threshold for success
        max_turns_per_episode: Maximum turns to include per episode
        use_best_only: If True, only use the single best episode
    
    Returns:
        Formatted experience string or None
    """
    oracle_data = load_oracle_json(source_path)
    if not oracle_data:
        return None
    
    successful = extract_successful_episodes(oracle_data, min_reward)
    if not successful:
        print(f"[Warning] No successful episodes found in {source_path}")
        return None
    
    # Sort by reward if using best only
    if use_best_only:
        try:
            successful.sort(key=lambda x: float(x.get("final_reward", 0)), reverse=True)
            successful = successful[:1]
        except (TypeError, ValueError):
            successful = successful[:1]
    else:
        successful = successful[:max_episodes]
    
    return format_experience_messages(successful, max_turns_per_episode)


def run_episode(
    env,
    model: Model,
    rollout_max_steps: int,
    seed: int,
    experience: str | None,
) -> dict:
    """Run a single episode with optional experience injection."""
    observation = None
    messages = []
    steps = []
    terminated = False
    truncated = False
    total_reward = 0.0
    final_reward = 0.0
    error_info = None
    reset_info = {}

    try:
        observation, reset_info = env.reset(seed=seed)
        first_obs = inject_experience(to_text(observation), experience) if experience else to_text(observation)
        messages = [{"role": "user", "content": first_obs}]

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
        tqdm.write(f"  [seed={seed}] {type(e).__name__}: {e}")

    return {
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


def main():
    parser = argparse.ArgumentParser(
        description="Load trajectories/oracle.json as experience for inference"
    )
    parser.add_argument("--env", type=str, required=True,
                        help="Target environment ID to evaluate")
    parser.add_argument("--exp_source", type=str, default=None,
                        help="Path to oracle.json file containing experience trajectories")
    parser.add_argument("--exp_source_dir", type=str, default=None,
                        help="Directory containing oracle.json (will use <dir>/oracle.json)")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="Model name to use for inference")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Temperature for model generation")
    parser.add_argument("--max_tokens", type=int, default=4096,
                        help="Max tokens for model generation")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base seed for reproducibility")
    parser.add_argument("--num_examples", type=int, default=10,
                        help="Number of episodes to run")
    parser.add_argument("--max_steps", type=int, default=10,
                        help="Maximum steps per episode")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory to save results")
    parser.add_argument("--format", type=str, choices=["json", "jsonl"], default="json",
                        help="Output format")
    parser.add_argument("--save_every", type=int, default=10,
                        help="Save interval for jsonl format")
    
    # Experience-related arguments
    parser.add_argument("--max_exp_episodes", type=int, default=3,
                        help="Maximum number of experience episodes to use")
    parser.add_argument("--max_exp_turns", type=int, default=None,
                        help="Maximum turns per experience episode (None for all)")
    parser.add_argument("--min_exp_reward", type=float, default=None,
                        help="Minimum reward threshold for experience episodes")
    parser.add_argument("--use_best_exp_only", action="store_true",
                        help="Use only the single best experience episode")
    parser.add_argument("--no_experience_baseline", action="store_true",
                        help="Also run baseline without experience for comparison")
    
    args = parser.parse_args()

    if args.save_every <= 0:
        raise ValueError("--save_every must be a positive integer")

    # Resolve experience source path
    exp_source_path = None
    if args.exp_source:
        exp_source_path = Path(args.exp_source)
    elif args.exp_source_dir:
        exp_source_path = Path(args.exp_source_dir) / "oracle.json"
    else:
        # Default: look in trajs/<env>/oracle.json
        env_safe = sanitize_name(args.env).replace("__", ":", 1)  # Try to restore format
        exp_source_path = Path("trajs") / args.env / "oracle.json"
        if not exp_source_path.exists():
            # Try lowercase variant for env name
            exp_source_path = Path("trajs") / args.env.lower() / "oracle.json"
    
    # Load experience
    experience = None
    if exp_source_path and exp_source_path.exists():
        print(f"[Info] Loading experience from: {exp_source_path}")
        experience = load_experience_from_source(
            exp_source_path,
            max_episodes=args.max_exp_episodes,
            min_reward=args.min_exp_reward,
            max_turns_per_episode=args.max_exp_turns,
            use_best_only=args.use_best_exp_only,
        )
        if experience:
            print(f"[Info] Experience loaded successfully")
        else:
            print(f"[Warning] No valid experience loaded from {exp_source_path}")
    else:
        print(f"[Warning] Experience source not found: {exp_source_path}")

    # Setup output directory
    output_dir = Path(args.output_dir) / sanitize_name(args.env)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup model
    model = Model(
        config=SimpleNamespace(
            model_name=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
    )

    # Setup environment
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

        # Determine conditions to run
        conditions = [("with_experience", experience)]
        if args.no_experience_baseline:
            conditions.insert(0, ("baseline", None))

        all_results = {}
        
        for condition_name, exp in conditions:
            print(f"\n{'='*60}")
            print(f"CONDITION: {condition_name}")
            print(f"{'='*60}")
            
            output_file = output_dir / f"{sanitize_name(condition_name)}__{sanitize_name(args.model)}.{args.format}"
            if output_file.exists():
                output_file.unlink()

            run_meta = {
                "env": args.env,
                "model": args.model,
                "seed": args.seed,
                "num_examples": args.num_examples,
                "max_steps": rollout_max_steps,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "condition": condition_name,
                "has_experience": exp is not None,
                "experience_source": str(exp_source_path) if exp_source_path else None,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }

            all_reward = []
            episodes = []
            
            for i in tqdm(range(args.num_examples), desc=f"{args.env}/{condition_name}"):
                ep = run_episode(
                    env,
                    model,
                    rollout_max_steps,
                    seed=i,
                    experience=exp,
                )
                ep["episode_id"] = i
                ep["condition"] = condition_name
                episodes.append(ep)
                
                try:
                    all_reward.append(float(ep["final_reward"]))
                except (TypeError, ValueError):
                    all_reward.append(0.0)

                # Save periodically for jsonl
                if args.format == "jsonl" and ((i + 1) % args.save_every == 0 or i == args.num_examples - 1):
                    with output_file.open("a", encoding="utf-8") as f:
                        for item in episodes[-args.save_every:]:
                            f.write(json.dumps({"meta": run_meta, "episode": item}, ensure_ascii=False) + "\n")

            # Calculate statistics
            avg_reward = round(sum(all_reward) / len(all_reward), 4) if all_reward else 0.0
            success_rate = sum(1 for r in all_reward if r > 0) / len(all_reward) if all_reward else 0.0
            
            run_meta["avg_reward"] = avg_reward
            run_meta["success_rate"] = round(success_rate, 4)
            
            print(f"  Average reward: {avg_reward}")
            print(f"  Success rate: {success_rate:.2%}")

            # Save final results
            if args.format == "json":
                with output_file.open("w", encoding="utf-8") as f:
                    json.dump({"meta": run_meta, "episodes": episodes}, f, indent=2, ensure_ascii=False)
            
            print(f"  Saved → {output_file}")
            
            all_results[condition_name] = {
                "avg_reward": avg_reward,
                "success_rate": success_rate,
                "output_file": str(output_file),
            }

        # Print comparison if baseline was run
        if args.no_experience_baseline and len(all_results) > 1:
            print(f"\n{'='*60}")
            print("COMPARISON SUMMARY")
            print(f"{'='*60}")
            print(f"{'Condition':<20} {'Avg Reward':>12} {'Success Rate':>12}")
            print("-" * 60)
            for cond, res in all_results.items():
                print(f"{cond:<20} {res['avg_reward']:>12.4f} {res['success_rate']:>11.2%}")

    finally:
        if hasattr(env, "close"):
            env.close()


if __name__ == "__main__":
    main()
