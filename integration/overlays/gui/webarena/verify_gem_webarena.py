"""End-to-end smoke test for the GEM WebArena wrapper against live servers.

Picks a ``string_match`` (exact) task, resets the env (loads the page on the
live server), then issues ``\\boxed{stop [<reference answer>]}`` and asserts the
evaluator returns 1.0; a wrong answer should return 0.0. This validates the
reset -> parse_action -> evaluator pipeline without needing a model.

Run inside the ``webarena`` conda env with the site env vars set:
    source setup_env.sh <HOST>
    python verify_gem_webarena.py
"""
import glob
import json
import os
import sys

import gem


def _find_exact_match_task():
    here = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(glob.glob(os.path.join(here, "config_files", "*.json"))):
        base = os.path.basename(f)
        if not base[0].isdigit():
            continue
        cfg = json.load(open(f))
        sites = cfg.get("sites", [])
        if "map" in sites:
            continue
        ev = cfg.get("eval", {})
        if "string_match" not in ev.get("eval_types", []):
            continue
        ref = ev.get("reference_answers", {})
        if isinstance(ref, dict) and "exact_match" in ref:
            return cfg["task_id"], sites, ref["exact_match"]
    return None


def main():
    found = _find_exact_match_task()
    if not found:
        print("No exact_match task found; did you generate config_files?")
        sys.exit(1)
    task_id, sites, answer = found
    print(f"Verify task_id={task_id} sites={sites} expected_answer={answer!r}")

    env = gem.make("gui:webarena", task_ids=[task_id], auto_login_on_reset=True)
    obs, info = env.reset(seed=0)
    print(f"reset OK; obs chars={len(obs)}; intent={info['intent'][:60]!r}")

    obs, reward, term, trunc, info = env.step(f"\\boxed{{stop [{answer}]}}")
    print(f"correct-answer step -> reward={reward} term={term} trunc={trunc}")
    assert reward == 1.0, f"expected reward 1.0, got {reward}"

    env.reset(seed=0)
    obs, reward, term, trunc, info = env.step("\\boxed{stop [definitely wrong answer xyz]}")
    print(f"wrong-answer step   -> reward={reward}")
    assert reward == 0.0, f"expected reward 0.0, got {reward}"

    env.close()
    print("VERIFY PASSED: GEM WebArena wrapper reset/step/evaluator all work.")


if __name__ == "__main__":
    main()
