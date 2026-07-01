import os
import json
import random
import hashlib
import pandas as pd
from openai import OpenAI
from tqdm import tqdm
import re
import time

API_KEY = os.getenv("BAIDU_API_KEY_1")

BASE_URL = ""
MODEL_NAME = ""

INPUT_FILE = ""
OUTPUT_CSV = ""

os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

if not API_KEY:
    raise ValueError("Missing Error")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
GENERATED_HASHES = set()


def safe_json_loads(text):
    if not text:
        return None
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    try:
        return json.loads(text.strip())
    except:
        json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        bracket_match = re.search(r'(\{.*\})', text, re.DOTALL)
        if bracket_match:
            try:
                return json.loads(bracket_match.group(1))
            except:
                pass
    return None


def extract_entities_via_api(question, answer):
    prompt = f"Identify named entities in this QA pair: Q: {question}, A: {answer}. Return JSON: {{\"entities\": [\"Name\"]}}"
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        data = safe_json_loads(response.choices[0].message.content)
        return data.get("entities", []) if data else []
    except:
        return []


def check_difficulty_fast(question, level):
    if not question or len(question) < 40:
        return False

    if level == 3:
        forbidden_patterns = [
            r"\(A\)", r"\(B\)", r"\(1\)", r"^\d+\.", r"Solution:", r"Riddle:",
            r"Step \d", r"First,", r"Finally,"
        ]
        for p in forbidden_patterns:
            if re.search(p, question, re.M | re.I):
                return False
        if "\n" in question.strip():
            return False
    return True


def generate_aligned_data(seed_entity, target_level, force_simple=False):
    if target_level == 1:
        fact_prompt = f"Using '{seed_entity}', provide 3 specific factual attributes. Include at least one lesser-known synonym or technical term for these attributes."
    elif target_level == 2:
        fact_prompt = f"Start from '{seed_entity}'. Find a related Entity B, then hop to Entity C. Describe A->B->C chain explicitly."
    elif target_level == 3:
        fact_prompt = f"""Start from '{seed_entity}'. Construct a 'Relay Race' chain of 5-6 entities (A->B->C->D->E->Target). 
        - **The Hard Link Rule**: Every jump must require a NEW independent search query. 
        Example: Entity B is the person who designed the logo of Company C, which was founded in the city where Event D took place.
        - **Verification**: No single Wikipedia page or article should contain more than 2 consecutive entities.
        - **Target**: Must be a specific, verifiable entity name."""
    else:
        fact_prompt = f"Using '{seed_entity}', provide 3 specific factual attributes."

    try:
        facts = ""
        if not force_simple:
            fact_res = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": fact_prompt}],
                temperature=0.7
            )
            facts = fact_res.choices[0].message.content

        qa_prompts = {
            1: """Task: Level 1. 
                    - Question: Direct but use synonyms for the subject.
                    - Short Answer: A single specific name/noun.
                    - JSON: {"question": "...", "short_answer": "...", "explanation": "..."}""",

            2: """Task: Level 2. Multi-hop.
            - Question: Bridge the entities using attributes. 
            - Short Answer: Only the final target entity name.
            - JSON: {"question": "...", "short_answer": "...", "explanation": "..."}""",

            3: """Task: Level 3 (Deep Research). Narrative Factual Enigma.
            - **Objective**: Write a SINGLE DENSE paragraph mystery that encodes the provided relay chain.
            - **Short Answer Requirement**: Output ONLY the FINAL TARGET ENTITY NAME. Do NOT output the chain, arrows (→), or lists.
            - **Style**: Use sophisticated, nested sentence structures (relative clauses like 'whose', 'where', 'that').
            - **High Obfuscation**: 
                1. NO Proper Names: Use roles/attributes (e.g., "the winner of the 19th century Fields Medal").
                2. NO Exact Dates: Use eras ("the mid-Victorian age").
                3. NO Exact Locations: Use descriptions ("a city founded on seven hills").
            - **Difficulty Assessment**: The mystery should be designed such that a human researcher would need at least 15+ search queries to resolve the identity of the final target.
            - **Forbidden**: NO lists, NO sequencing (First, Then), NO arrows.
            **OUTPUT JSON**: {"question": "...", "short_answer": "ACTUAL_FACT_VALUE", "explanation": "Step-by-step logic map..."}
            **IMPORTANT**: Output the ACTUAL fact. Do NOT output "ACTUAL_FACT_VALUE"."""
        }

        if force_simple:
            qa_instr = f"Identify a specific fact about '{seed_entity}' related to its {target_level}-hop connections. Output ONLY JSON: {{'question': '...', 'short_answer': '...', 'explanation': '...'}}"
        else:
            qa_instr = f"Based on these facts: {facts}\nTask: {qa_prompts[target_level]}\nOutput ONLY JSON: {{'question': '...', 'short_answer': '...', 'explanation': '...'}}"

        qa_res = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": qa_instr}],
            response_format={"type": "json_object"},
            temperature=0.2 if force_simple else 0.8
        )
        data = safe_json_loads(qa_res.choices[0].message.content)

        if data and data.get('question'):
            return {
                "question": data.get("question"),
                "answer": str(data.get("short_answer") or data.get("answer", "")).strip(" ."),
                "explanation": data.get("explanation", ""),
                "facts_trace": facts,
                "level": target_level
            }
    except Exception as e:
        print(f"  [Error L{target_level}]: {e}")
    return None


def format_to_csv_schema(row_id, question, answer, level, seed, explanation):
    user_p = f"Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"

    return {
        "id": row_id,
        "question": question,
        "golden_answers": str([answer]),
        "data_source": f"synthetic_level_{level}",
        "prompt": json.dumps([{"content": user_p, "role": "user"}]),
        "ability": "fact-reasoning",
        "reward_model": str({'ground_truth': {'target': [answer]}, 'style': 'rule'}),
        "extra_info": str({'index': row_id, 'seed_entity': seed, 'level': level, 'explanation': explanation[:200]})
    }


def main():
    try:
        data_list = []
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data_list.append(json.loads(line))
        print(f"Loaded {len(data_list)} samples from JSONL.")
    except Exception as e:
        print(f"Error loading JSONL: {e}")
        return

    final_results = []

    for idx, item in tqdm(enumerate(data_list), total=len(data_list), desc="Generating"):
        oq, oa = item.get('question'), item.get('answer')

        entities = extract_entities_via_api(oq, oa)
        seeds = list(set([str(s) for s in entities if len(str(s)) > 1]))
        if not seeds:
            seeds = [str(oa)]

        for level in [1, 2, 3]:
            success = False
            retries = 5 if level >= 3 else 2

            for _ in range(retries):
                seed = random.choice(seeds)
                data = generate_aligned_data(seed, level)

                if data and data.get('question'):
                    if not check_difficulty_fast(data['question'], level):
                        continue

                    q_hash = hashlib.md5(data['question'].encode()).hexdigest()
                    if q_hash in GENERATED_HASHES:
                        continue

                    GENERATED_HASHES.add(q_hash)
                    entry = format_to_csv_schema(f"{idx}_L{level}", data['question'], data['answer'], level, seed, data.get('explanation', ""))
                    final_results.append(entry)
                    success = True
                    break

            if not success:
                print(f"  [Fallback] Running fallback generation for {idx}_L{level}...")
                fallback_seed = seeds[0]
                data = generate_aligned_data(fallback_seed, level, force_simple=True)

                if data and data.get('question'):
                    entry = format_to_csv_schema(f"{idx}_L{level}", data['question'], data['answer'], level, fallback_seed, data.get('explanation', ""))
                else:
                    entry = format_to_csv_schema(f"{idx}_L{level}", f"Search for specific details about {fallback_seed}.", oa, level, fallback_seed, "Manual fallback.")

                final_results.append(entry)

        if (idx + 1) % 10 == 0:
            pd.DataFrame(final_results).to_csv(OUTPUT_CSV, index=False)

    pd.DataFrame(final_results).to_csv(OUTPUT_CSV, index=False)
    print(f"Success! Saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()