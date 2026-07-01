#!/usr/bin/env python3
"""
skill_sim_infer.py — Compare prompt conditions across environments:
  baseline : no skill / experience augmentation
  current  : prepend skill from the target env's own SKILL.md
  similar  : prepend skill from the most semantically similar env (similarity_matrix.npz)
  traj     : prepend successful trajectories from the most traj-similar env (traj_similarity)

Usage:
  python skill_sim_infer.py --envs game:Wordle --model gpt-4o-mini --num_examples 20 --conditions baseline current similar traj
  python skill_sim_infer.py --envs game:Wordle --max_traj 5  # load up to 5 trajectories for 'traj' condition
"""
import argparse
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import gem
from tqdm import tqdm

from gem.utils.model import Model


SKILLS_DIR = Path(__file__).parent / "skills"
SIMILARITY_NPZ = Path(__file__).parent / "demo" / "similarity_matrix.npz"
TRAJS_DIR = Path(__file__).parent / "demo" / "trajs"
ALL_CONDITIONS = ["baseline", "current", "similar", "traj"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sanitize_name(name: str) -> str:
    return name.replace(":", "__").replace("/", "__")


def to_text(value) -> str:
    return value if isinstance(value, str) else str(value)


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
        return {str(k): to_jsonable(v) for k, v in value.items()}
    except Exception:
        pass
    try:
        return [to_jsonable(v) for v in value]
    except Exception:
        return str(value)


def load_similarity_index():
    data = np.load(SIMILARITY_NPZ, allow_pickle=True)
    return data["similarity"], list(data["env_names"])


def load_skill(env_id: str) -> str | None:
    if env_id is None:
        return None
    skill_path = SKILLS_DIR / env_id / "SKILL.md"
    return skill_path.read_text(encoding="utf-8").strip() if skill_path.exists() else None


def load_traj_index():
    data = np.load(SIMILARITY_NPZ, allow_pickle=True)
    return data["traj_similarity"], list(data["traj_env_names"])


def find_similar_env_with_skill(
    env_id: str,
    sim_matrix: np.ndarray,
    env_names: list[str],
    require_skill: bool = True,
) -> tuple[str | None, float | None]:
    """Return (env_name, score) of the most similar env that has a SKILL.md."""
    if env_id not in env_names:
        return None, None
    idx = env_names.index(env_id)
    scores = sim_matrix[idx].copy()
    scores[idx] = -1.0  # exclude self

    for candidate_idx in np.argsort(scores)[::-1]:
        candidate = env_names[candidate_idx]
        if require_skill and not (SKILLS_DIR / candidate / "SKILL.md").exists():
            continue
        return candidate, float(scores[candidate_idx])
    return None, None


def find_similar_env_with_traj(env_id: str, traj_matrix: np.ndarray, traj_names: list[str]) -> str | None:
    """Return env_name of the most traj-similar env that has trajectories."""
    if env_id not in traj_names:
        return None
    idx = traj_names.index(env_id)
    scores = traj_matrix[idx].copy()
    scores[idx] = -1.0

    for candidate_idx in np.argsort(scores)[::-1]:
        candidate = traj_names[candidate_idx]
        traj_dir = TRAJS_DIR / candidate
        if traj_dir.exists() and list(traj_dir.glob("trajectory_*.txt")):
            return candidate
    return None


def load_trajectories(env_id: str, max_traj: int = 3) -> str | None:
    """Load up to max_traj successful trajectories from env_id's trajs dir, joined into one string."""
    traj_dir = TRAJS_DIR / env_id
    if not traj_dir.exists():
        return None
    traj_files = sorted(traj_dir.glob("trajectory_*.txt"))
    if not traj_files:
        return None

    chunks = []
    for traj_file in traj_files[:max_traj]:
        try:
            chunks.append(traj_file.read_text(encoding="utf-8").strip())
        except Exception:
            continue
    if not chunks:
        return None
    return "\n\n---\n\n".join(chunks)


def inject_experience(observation: str, trajectories: str | None) -> str:
    if not trajectories:
        return observation
    meta = (
        "The following trajectories are from a *similar* environment. "
        "Use them as *reference examples* to understand the task patterns — "
        "do not copy actions verbatim, as the specific state or context may differ.\n\n"
    )
    return f"[TRAJECTORY_EXPERIENCE]\n{meta}{trajectories}\n[/TRAJECTORY_EXPERIENCE]\n\n{observation}"


def inject_skill(observation: str, skill: str | None) -> str:
    if not skill:
        return observation
    return f"[SKILL]\n{skill}\n[/SKILL]\n\n{observation}"


# ---------------------------------------------------------------------------
# Single episode runner
# ---------------------------------------------------------------------------

def run_episode(
    env,
    model: Model,
    rollout_max_steps: int,
    seed: int,
    skill: str | None,
    experience: str | None,
) -> dict:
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
        first_obs = inject_skill(inject_experience(to_text(observation), experience), skill)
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=str, nargs="+", default=["game:Wordle"],
                        help="One or more gem env IDs to evaluate")
    parser.add_argument("--conditions", type=str, nargs="+", default=ALL_CONDITIONS,
                        choices=ALL_CONDITIONS,
                        help="Subset of conditions to run (default: all three)")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_examples", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--require_skill_for_similar", action="store_true", default=True,
                        help="Skip similar envs that lack a SKILL.md (default: True)")
    parser.add_argument("--max_traj", type=int, default=3,
                        help="Max number of trajectories to load for 'traj' condition (default: 3)")
    args = parser.parse_args()

    sim_matrix, sim_env_names = load_similarity_index()

    traj_matrix, traj_env_names = load_traj_index()

    model = Model(
        config=SimpleNamespace(
            model_name=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []

    for env_id in args.envs:
        print(f"\n{'='*60}")
        print(f"ENV: {env_id}")

        # Resolve skills for this env
        current_skill = load_skill(env_id)
        similar_env_id, similar_score = find_similar_env_with_skill(
            env_id, sim_matrix, sim_env_names,
            require_skill=args.require_skill_for_similar,
        )
        similar_skill = load_skill(similar_env_id)

        similar_traj_env_id = find_similar_env_with_traj(env_id, traj_matrix, traj_env_names)
        similar_traj = load_trajectories(similar_traj_env_id, max_traj=args.max_traj) if similar_traj_env_id else None

        skill_map = {
            "baseline": None,
            "current": current_skill,
            "similar": similar_skill,
            "traj": None,
        }

        print(f"  current skill : {'found' if current_skill else 'NOT FOUND'}")
        if similar_env_id:
            print(f"  similar env   : {similar_env_id} (score={similar_score:.4f})")
            print(f"  similar skill : {'found' if similar_skill else 'NOT FOUND'}")
        else:
            print(f"  similar env   : NOT FOUND (env not in similarity matrix)")
        if similar_traj_env_id:
            print(f"  similar traj  : {similar_traj_env_id} (loaded {args.max_traj} trajs)")
        else:
            print(f"  similar traj  : NOT FOUND (no trajectories found)")

        env = gem.make(env_id, max_steps=args.max_steps)
        try:
            env_max_steps = getattr(env, "max_steps", None)
            rollout_max_steps = (
                env_max_steps
                if isinstance(env_max_steps, int) and env_max_steps > 0
                else args.max_steps
            )

            env_result = {
                "env": env_id,
                "model": args.model,
                "num_examples": args.num_examples,
                "max_steps": rollout_max_steps,
                "similar_env": similar_env_id,
                "similar_score": similar_score,
                "has_current_skill": current_skill is not None,
                "has_similar_skill": similar_skill is not None,
                "similar_traj_env": similar_traj_env_id,
                "has_similar_traj": similar_traj is not None,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "conditions": {},
            }

            for condition in args.conditions:
                skill = skill_map[condition]
                experience = similar_traj if condition == "traj" else None
                print(f"\n  [{condition}] running {args.num_examples} episodes ...")

                all_final_rewards: list[float] = []
                episodes: list[dict] = []

                for i in tqdm(range(args.num_examples), desc=f"{env_id}/{condition}", leave=False):
                    ep = run_episode(env, model, rollout_max_steps, seed=i, skill=skill, experience=experience)
                    ep["episode_id"] = i
                    ep["condition"] = condition
                    episodes.append(ep)
                    try:
                        all_final_rewards.append(float(ep["final_reward"]))
                    except (TypeError, ValueError):
                        all_final_rewards.append(0.0)

                avg = round(sum(all_final_rewards) / len(all_final_rewards), 4) if all_final_rewards else 0.0
                print(f"    avg_final_reward = {avg}")

                env_result["conditions"][condition] = {
                    "avg_reward": avg,
                    "rewards": all_final_rewards,
                    "episodes": episodes,
                }
                summary_rows.append({
                    "env": env_id,
                    "condition": condition,
                    "similar_env": similar_env_id,
                    "similar_traj_env": similar_traj_env_id,
                    "similar_score": similar_score,
                    "avg_reward": avg,
                })

            # Save per-condition output under results/<env_name>/
            env_dir = output_dir / sanitize_name(env_id)
            env_dir.mkdir(parents=True, exist_ok=True)

            for cond_name, cond_data in env_result["conditions"].items():
                cond_file = env_dir / f"{sanitize_name(cond_name)}__{sanitize_name(args.model)}.json"
                cond_payload = {
                    "env": env_id,
                    "model": args.model,
                    "condition": cond_name,
                    "num_examples": args.num_examples,
                    "max_steps": rollout_max_steps,
                    "similar_env": similar_env_id,
                    "similar_score": similar_score,
                    "has_current_skill": current_skill is not None,
                    "has_similar_skill": similar_skill is not None,
                    "similar_traj_env": similar_traj_env_id,
                    "has_similar_traj": similar_traj is not None,
                    "created_at": env_result["created_at"],
                    "avg_reward": cond_data["avg_reward"],
                    "rewards": cond_data["rewards"],
                    "episodes": cond_data["episodes"],
                }
                with cond_file.open("w", encoding="utf-8") as f:
                    json.dump(cond_payload, f, indent=2, ensure_ascii=False)
                print(f"  Saved → {cond_file}")

        finally:
            if hasattr(env, "close"):
                env.close()

    # Save cross-env summary
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    summary_file = output_dir / f"summary__{sanitize_name(args.model)}__{ts}.json"
    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)

    # Print comparison table
    print(f"\n{'='*60}")
    print(f"{'ENV':<35} {'COND':<8} {'AVG_REWARD':>12}  SIMILAR_ENV")
    print("-" * 90)
    for row in summary_rows:
        print(
            f"{row['env']:<35} {row['condition']:<8} {row['avg_reward']:>12.4f}"
            f"  {row.get('similar_traj_env') or row.get('similar_env') or '—'}"
        )

    print(f"\nSummary → {summary_file}")
