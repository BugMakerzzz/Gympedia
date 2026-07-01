#!/bin/bash
# 批量为所有环境的 oracle.json 生成 SKILL.md
# 用法: bash run_oracle_skills.sh --model <model_name> [其他参数]
#
# 示例:
#   bash run_oracle_skills.sh --model gpt-4o
#   bash run_oracle_skills.sh --model gpt-4o --max_workers 8 --target_map_batches 5

set +e

TRAJS_DIR="/data/ljc/code/Gympedia/trajs"
OUTPUT_BASE="/data/ljc/code/Gympedia/skills/"
SCRIPT="/data/ljc/code/Gympedia/extract_success_skills.py"

# 透传额外参数（--model 等）
EXTRA_ARGS="$@"

all_oracles=$(find "$TRAJS_DIR" -name "oracle.json" | sort)
total=0
for oracle_json in $all_oracles; do
    env_name=$(basename "$(dirname "$oracle_json")")
    if [[ "${env_name,,}" != synthetic:* ]]; then
        total=$((total + 1))
    fi
done

count=0
skipped=0

for oracle_json in $all_oracles; do
    env_name=$(basename "$(dirname "$oracle_json")")

    # 排除 synthetic: 开头的环境（不区分大小写）
    if [[ "${env_name,,}" == synthetic:* ]]; then
        continue
    fi

    output_dir="$OUTPUT_BASE/$env_name"
    skill_output="$output_dir/SKILL.md"

    count=$((count + 1))
    echo "[$count/$total] $env_name"

    # 已生成且非空则跳过
    if [ -f "$skill_output" ] && [ -s "$skill_output" ]; then
        echo "  -> skipped (SKILL.md exists)"
        skipped=$((skipped + 1))
        continue
    fi

    python3 "$SCRIPT" \
        --input_json "$oracle_json" \
        --output_dir "$output_dir" \
        --skill_output "$skill_output" \
        --sample_episodes 20 \
        $EXTRA_ARGS

    echo "  -> done: $skill_output"
done

echo ""
echo "Finished. Total: $total, Skipped: $skipped, Processed: $((count - skipped))"
