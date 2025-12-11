import os
import argparse
import json
import logging
from typing import Dict, List, Any
from tqdm import tqdm

from epic.data_schemas.question_response import RawItem, RawOutput, EnrichedItem, EnrichedOutput
from epic.openr.reason.evaluation.evaluator import Task
from epic.data_preprocess.utils import run_with_timeout

IS_TREE_METHOD=False

def setup_logging() -> None:
    os.makedirs("output/log", exist_ok=True)
    log_file = os.path.join("output/log", "enrich_runs.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

class ProcessingStats:
    total_runs: int = 0
    success_runs: int = 0
    skipped_runs: int = 0
    resumed_runs: int = 0
    total_questions: int = 0


def count_lines(filepath: str) -> int:
    with open(filepath, 'r') as f:
        return sum(1 for _ in f)

def process_output(
    raw_output: RawOutput,
    question: str,
    groundtruth_answer: str,
    task: Task
) -> EnrichedOutput:
    final_answer = task.extract_answer(raw_output.text)

    is_correct = run_with_timeout(
        task.judge_correct,
        problem_str=question,
        extracted_groundtruth=groundtruth_answer,
        answer=final_answer,
    )
    
    return EnrichedOutput.from_raw(raw_output, final_answer, is_correct)

def process_item(raw_item: RawItem, task: Task) -> EnrichedItem:
    groundtruth_answer = task.extract_groundtruth(raw_item.groundtruth)
    
    enriched_outputs = []
    
    for raw_output in raw_item.output:
        enriched_output = process_output(
            raw_output, 
            raw_item.question, 
            groundtruth_answer, 
            task
        )
        enriched_outputs.append(enriched_output)
    
    return EnrichedItem.from_raw(raw_item, groundtruth_answer, enriched_outputs)


def enrich_run(run_dir: str, task_name: str = 'MATH') -> Dict[str, Any]:
    """
    Enrich a single run directory with evaluation data.
    """
    global IS_TREE_METHOD
    record_path = os.path.join(run_dir, "record.jsonl")
    enriched_path = os.path.join(run_dir, "record_enriched.jsonl")
    config_path = os.path.join(run_dir, "config.json")
    config_enriched_path = os.path.join(run_dir, "config_enriched.json")
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        if config["method"] == "beam_search" or config["method"] == "vanila_mcts":
            IS_TREE_METHOD = True
        else:
            IS_TREE_METHOD = False
        n_value = config.get("method_config", {}).get("num_sequence")
        
        if n_value is not None:
            # Create enriched config (remove n and num_sequence)
            enriched_config = config.copy()
            if "n" in enriched_config.get("gen_config", {}):
                del enriched_config["gen_config"]["n"]
            if "num_sequence" in enriched_config.get("method_config", {}):
                del enriched_config["method_config"]["num_sequence"]
            method = enriched_config["method"]
            del enriched_config["method"]
            enriched_config["method"] = method
            enriched_config["N"] = n_value
            with open(config_enriched_path, 'w') as f:
                json.dump(enriched_config, f, indent=2)
            
            logging.info(f"Created enriched configs in {run_dir}: N={n_value}")
        else:
            logging.warning(f"No N value found in config: {config_path}")
    else:
        logging.warning(f"Config file not found: {config_path}")

    # Determine starting point
    resume_from = 0
    if os.path.exists(enriched_path):
        resume_from = count_lines(enriched_path)
    
    total_lines = count_lines(record_path)
    
    # Check if already complete
    if resume_from >= total_lines:
        logging.info(f"Skipping {run_dir} - already complete ({resume_from} questions)")
        return {
            'questions_processed': resume_from,
            'was_resumed': False,
            'was_skipped': True
        }
    
    was_resumed = resume_from > 0
    if was_resumed:
        logging.info(f"Resuming {run_dir} from line {resume_from}")
    
    task = Task(task_name=task_name)
    file_mode = "a" if was_resumed else "w"
    
    with open(record_path, "r") as fin, open(enriched_path, file_mode) as fout:
        for _ in range(resume_from):
            next(fin)
        
        line_num = resume_from - 1
        for line_num, line in enumerate(
            tqdm(fin, desc=f"Processing {run_dir}", initial=resume_from),
            start=resume_from
        ):
            raw_dict = json.loads(line.strip())
            raw_item = RawItem.model_validate(raw_dict)
            enriched_item = process_item(raw_item, task)
            fout.write(enriched_item.model_dump_json() + "\n")
            fout.flush()

        
        total_processed = line_num + 1
    
    logging.info(f"Created enriched file: {enriched_path} ({total_processed} questions)")
    
    return {
        'questions_processed': total_processed,
        'was_resumed': was_resumed,
        'was_skipped': False
    }


def find_run_directories(root_dir: str, name: str = "record.jsonl") -> List[str]:
    run_dirs = []
    for dirpath, _, filenames in os.walk(root_dir):
        if name in filenames:
            run_dirs.append(dirpath)
    return run_dirs


def recursively_enrich(root_dir: str, task_name: str = 'MATH') -> None:
    stats = ProcessingStats()
    
    logging.info(f"Starting recursive enrichment under: {root_dir}")
    
    run_dirs = find_run_directories(root_dir)
    stats.total_runs = len(run_dirs)
    
    logging.info(f"Found {stats.total_runs} directories with record.jsonl files")

    for i, dirpath in enumerate(run_dirs, 1):
        logging.info(f"Processing run {i}/{stats.total_runs}: {dirpath}")
    
        result = enrich_run(dirpath, task_name)
        
        if result['was_skipped']:
            stats.skipped_runs += 1
        else:
            stats.success_runs += 1
            stats.total_questions += result['questions_processed']
            if result['was_resumed']:
                stats.resumed_runs += 1
            
        
        if i % 10 == 0:
            logging.info(f"Progress: {i}/{stats.total_runs} runs processed")

    log_summary(stats)


def log_summary(stats: ProcessingStats) -> None:
    logging.info("=" * 50)
    logging.info("SUMMARY")
    logging.info("=" * 50)
    logging.info(f"Total run folders found: {stats.total_runs}")
    logging.info(f"Successfully processed: {stats.success_runs}")
    logging.info(f"Resumed from partial: {stats.resumed_runs}")
    logging.info(f"Skipped (already done): {stats.skipped_runs}")
    logging.info(f"Total questions processed: {stats.total_questions}")
    logging.info("=" * 50)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrich evaluation runs with canonical answers and correctness judgments"
    )
    parser.add_argument(
        "--root_dir",
        default="datasets/MATH_math_test500",
        help="Root directory containing run folders"
    )
    parser.add_argument(
        "--task_name",
        default="MATH",
        help="Name of the evaluation task"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    setup_logging()
    recursively_enrich(args.root_dir, args.task_name)
