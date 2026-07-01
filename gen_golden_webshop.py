"""Generate golden (oracle) WebShop trajectories.

This script mirrors the output format of `infer.py` exactly, but instead of
calling a real LLM (`model.generate`), it uses an oracle policy that knows the
session goal (target asin / options / query) and walks the optimal path:

    search[query] -> click[asin] -> click[option]* -> click[buy now]

Each oracle action is wrapped as "reasoning + \\boxed{action}" so the produced
trajectories look like real model rollouts and can be consumed by the same
pipeline that reads `infer.py` outputs.

Usage:
    python gen_golden_webshop.py --env gui:webshop-train-text \
        --num_examples 100 --max_steps 15 --output_dir trajs --format json

Output file: <output_dir>/<env>/oracle.<format>
"""

import argparse
import json
import traceback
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


# --------------------------------------------------------------------------- #
# Oracle policy
# --------------------------------------------------------------------------- #
BUY_NOW = "buy now"
NEXT_PAGE = "next >"
PREV_PAGE = "< prev"


def _goal_option_values(goal):
    """Return desired option values as a list, regardless of dict/list form."""
    opts = goal.get("goal_options")
    if not opts:
        return []
    if isinstance(opts, dict):
        return [str(v) for v in opts.values()]
    return [str(v) for v in opts]


def _find_clickable(clickables, value):
    """Match `value` against the env's clickable keys (exact, then case-insensitive)."""
    if value in clickables:
        return value
    low = value.lower()
    for c in clickables:
        if c.lower() == low:
            return c
    return None


def compose_user_content(observation, info, include_task_context):
    """Build the user-turn content. When `include_task_context` is on, wrap the
    observation with the env-provided task prefix/suffix (matching how the
    ObservationWrapper would present it)."""
    text = to_text(observation)
    if not include_task_context:
        return text
    prefix = to_text(info.get("prefix", "")) if isinstance(info, dict) else ""
    suffix = to_text(info.get("suffix", "")) if isinstance(info, dict) else ""
    return f"{prefix}{text}{suffix}"


def oracle_action(env, goal, max_search_pages=5):
    """Produce a golden action string (reasoning + \\boxed{action}) for the
    current page of `env`, driving toward the goal product."""
    base = env.unwrapped
    avail = base.get_available_actions()
    clickables = avail["clickables"]
    has_search = avail["has_search_bar"]

    session = base.server.user_sessions[base.session]
    page_name = base.server.get_page_name(base.browser.current_url)

    asin = str(goal["asin"])
    asin_l = asin.lower()
    query = to_text(goal.get("query") or goal.get("instruction_text") or "")
    instruction = to_text(goal.get("instruction_text") or "")

    # 1) Search page / index page -> issue the goal query.
    if has_search or page_name in ("", None):
        reason = (
            f"My goal is to buy: {instruction}. "
            f"I should start by searching for the most relevant keywords."
        )
        return f"{reason}\n\\boxed{{search[{query}]}}"

    # 2) Search results page -> click the goal product, paginate if needed.
    if page_name == "search_results":
        match = _find_clickable(clickables, asin_l)
        if match is not None:
            reason = (
                f"The product {asin} in the results matches the requested item. "
                f"I will open its product page."
            )
            return f"{reason}\n\\boxed{{click[{match}]}}"
        cur_page = session.get("page") or 1
        nxt = _find_clickable(clickables, NEXT_PAGE)
        if nxt is not None and cur_page < max_search_pages:
            reason = (
                f"The target product {asin} is not on this page. "
                f"I will go to the next page of results."
            )
            return f"{reason}\n\\boxed{{click[{nxt}]}}"
        # Fallback: attempt to click the asin anyway (will be flagged invalid).
        reason = f"I will try to open the target product {asin}."
        return f"{reason}\n\\boxed{{click[{asin_l}]}}"

    # 3) Item sub page (description/features/reviews) -> go back to the item page.
    if page_name == "item_sub_page":
        prev = _find_clickable(clickables, PREV_PAGE) or PREV_PAGE
        reason = "I have seen the details. I will go back to the product page."
        return f"{reason}\n\\boxed{{click[{prev}]}}"

    # 4) Item page -> select remaining goal options, then buy.
    desired = _goal_option_values(goal)
    selected_values = {str(v).lower() for v in session.get("options", {}).values()}
    for val in desired:
        if val.lower() in selected_values:
            continue
        match = _find_clickable(clickables, val)
        if match is not None:
            reason = (
                f"I need to configure the product to match the goal. "
                f"I will select the option '{val}'."
            )
            return f"{reason}\n\\boxed{{click[{match}]}}"

    buy = _find_clickable(clickables, BUY_NOW) or BUY_NOW
    reason = (
        "All required options are selected and the product matches the goal. "
        "I will purchase it now."
    )
    return f"{reason}\n\\boxed{{click[{buy}]}}"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="gui:webshop-train-text")
    parser.add_argument("--model", type=str, default="oracle")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_examples", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--max_search_pages", type=int, default=5)
    parser.add_argument(
        "--min_reward",
        type=float,
        default=None,
        help="If set, only keep episodes whose final_reward >= this value.",
    )
    parser.add_argument("--output_dir", type=str, default="trajs")
    parser.add_argument("--format", type=str, choices=["json", "jsonl"], default="json")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument(
        "--include_task_context",
        action="store_true",
        help=(
            "Prepend the task instruction (info['prefix']) and append the "
            "admissible-actions hint (info['suffix']) to each user observation in "
            "`messages`. Off by default to stay byte-aligned with infer.py."
        ),
    )
    args = parser.parse_args()
    if args.save_every <= 0:
        raise ValueError("--save_every must be a positive integer")
    if "webshop" not in args.env:
        raise ValueError("This generator only supports WebShop envs (gui:webshop-*).")

    env_dir = Path(args.output_dir) / args.env
    env_dir.mkdir(parents=True, exist_ok=True)
    output_file = env_dir / f"{sanitize_name(args.model)}.{args.format}"
    if output_file.exists():
        output_file.unlink()

    env = gem.make(args.env, max_steps=args.max_steps)

    try:
        env_max_steps = getattr(env, "max_turns", None) or getattr(
            env, "max_steps", None
        )
        rollout_max_steps = (
            env_max_steps
            if isinstance(env_max_steps, int) and env_max_steps > 0
            else args.max_steps
        )

        run_meta = {
            "env": args.env,
            "model": args.model,
            "seed": args.seed,
            "num_examples": args.num_examples,
            "max_steps": rollout_max_steps,
            "policy": "oracle",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        all_reward = []
        episodes = []
        saved_count = 0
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
                base = env.unwrapped
                goal = base.server.user_sessions[base.session]["goal"]

                messages = [
                    {
                        "role": "user",
                        "content": compose_user_content(
                            observation, reset_info, args.include_task_context
                        ),
                    }
                ]
                for step_idx in range(rollout_max_steps):
                    action = oracle_action(
                        env, goal, max_search_pages=args.max_search_pages
                    )
                    next_observation, reward, terminated, truncated, info = env.step(
                        action
                    )
                    steps.append(
                        {
                            "step": step_idx,
                            "observation": to_text(observation),
                            "action": to_text(action),
                            "reward": to_jsonable(reward),
                            "terminated": terminated,
                            "truncated": truncated,
                            "next_observation": to_text(next_observation),
                            "info": to_jsonable(info),
                        }
                    )
                    final_reward = reward
                    try:
                        total_reward += float(reward)
                    except (TypeError, ValueError):
                        pass
                    messages.append({"role": "assistant", "content": to_text(action)})
                    messages.append(
                        {
                            "role": "user",
                            "content": compose_user_content(
                                next_observation, info, args.include_task_context
                            ),
                        }
                    )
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

            keep = True
            if args.min_reward is not None:
                try:
                    keep = float(final_reward) >= args.min_reward
                except (TypeError, ValueError):
                    keep = False
            if not keep:
                continue

            episodes.append(episode)
            all_reward.append(final_reward)

            if args.format == "jsonl" and (
                (saved_count + 1) % args.save_every == 0
                or i == args.num_examples - 1
            ):
                with output_file.open("a", encoding="utf-8") as f:
                    for item in episodes[saved_count:]:
                        f.write(
                            json.dumps(
                                {"meta": run_meta, "episode": item},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                saved_count = len(episodes)

        kept = len(all_reward)
        numeric = [float(r) for r in all_reward if isinstance(r, (int, float))]
        run_meta["kept_episodes"] = kept
        run_meta["avg_reward"] = round(sum(numeric) / kept, 4) if kept else 0.0
        if args.format == "json":
            with output_file.open("w", encoding="utf-8") as f:
                json.dump(
                    {"meta": run_meta, "episodes": episodes},
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        print(
            f"Saved {kept} golden episode(s) to {output_file} "
            f"(avg_reward={run_meta['avg_reward']})."
        )
    finally:
        if hasattr(env, "close"):
            env.close()


if __name__ == "__main__":
    main()
