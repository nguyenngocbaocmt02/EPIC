import json
import os
import argparse
import logging
from datetime import datetime
from collections import defaultdict
from typing import Any

def setup_logging():
    os.makedirs("output/log", exist_ok=True)
    log_file = os.path.join("output/log", "run_group_config.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def find_run_directories(root_dir: str, name: str = "record.jsonl") -> list[str]:
    run_dirs = []
    for dirpath, _, filenames in os.walk(root_dir):
        if name in filenames:
            run_dirs.append(dirpath)
    return run_dirs

def json_hashable(obj: Any):
    return json.dumps(obj, sort_keys=True)

def create_grouping_key(config: dict) -> str:
    """Create a config key for grouping, excluding n and num_sequence."""
    config_copy = json.loads(json.dumps(config)) 
    
    # Remove n and num_sequence from the copy for grouping
    if "gen_config" in config_copy and "n" in config_copy["gen_config"] and (config["method"] != "beam_search" and config["method"] != "vanila_mcts"):
        del config_copy["gen_config"]["n"]
    if "method_config" in config_copy and "num_sequence" in config_copy["method_config"]:
        del config_copy["method_config"]["num_sequence"]
    
    return json_hashable(config_copy)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_folder", type=str, default="openr/eval/MATH_math_test500")
    parser.add_argument("--output_dir", type=str, default="datasets/MATH_math_test500")
    args = parser.parse_args()

    setup_logging()

    root_folder = args.root_folder
    output_folder = args.output_dir
    record_format = "record.jsonl"
    config_format = "config.json"
    run_directories = find_run_directories(root_folder)
    logging.info(f"Found {len(run_directories)} runs in {root_folder}")

    config_to_runs = defaultdict(list)
    config_to_full_configs = defaultdict(list)
    
    for run_dir in run_directories:
        config_path = os.path.join(run_dir, config_format)
        with open(config_path, "r") as f:
            config = json.load(f)
        
        # Use grouping key (without n and num_sequence)
        config_key = create_grouping_key(config)
        config_to_runs[config_key].append(run_dir)
        config_to_full_configs[config_key].append(config)

    for config_key, runs_with_config in config_to_runs.items():
        logging.info(f"Processing config group with {len(runs_with_config)} runs")
        
        # Calculate summed n and num_sequence
        total_n = 0
        total_num_sequence = 0
        full_configs = config_to_full_configs[config_key]
        
        for config in full_configs:
            if "method_config" in config and "num_sequence" in config["method_config"]:
                total_num_sequence += config["method_config"]["num_sequence"]
        
        logging.info(f"Summed num_sequence: {total_num_sequence}")
        
        question_outputs = {}
        for run_dir in runs_with_config:
            logging.info(f"Processing run {run_dir}")
            record_path = os.path.join(run_dir, record_format)
            with open(record_path, "r") as f:
                for line in f:
                    record = json.loads(line)
                    question = record["question"]
                    groundtruth = record["groundtruth"]
                    if question not in question_outputs:
                        question_outputs[question] = {
                            "question": question,
                            "groundtruth": groundtruth,
                            "output": []
                        }
                    
                    question_outputs[question]["output"].extend(record["output"])

        import uuid

        datetime_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = uuid.uuid4().hex[:8]  # Short unique identifier (8 chars)
        output_subdir = os.path.join(output_folder, f"group_{datetime_str}_{unique_id}")
        os.makedirs(output_subdir, exist_ok=True)

        config_path = os.path.join(output_subdir, config_format)
        record_path = os.path.join(output_subdir, record_format)

        merged_config = json.loads(config_key)
        if total_num_sequence > 0:
            if "method_config" not in merged_config:
                merged_config["method_config"] = {}
            merged_config["method_config"]["num_sequence"] = total_num_sequence

        with open(config_path, "w") as f:
            json.dump(merged_config, f, indent=2)

        with open(record_path, "w") as f:
            for question in sorted(question_outputs.keys()):
                json.dump(question_outputs[question], f)
                f.write("\n")

        logging.info(f"Written merged results for config group to {output_subdir}")

        import gc
        del question_outputs
        gc.collect()

    logging.info("All config groups processed successfully.")