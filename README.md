## Reasoning Planning for Language Models

Official codebase for **Reasoning Planning for Language Models**
(Bao Nguyen, Hieu Trung Nguyen, Ruifeng She, Xiaojin Fu, Viet Anh Nguyen —
NeurIPS 2025).  

📄 Paper: https://arxiv.org/abs/2511.00521

Huggingface model: https://huggingface.co/baonn/epic

## Quick start

```bash
conda create -n epic_quick python=3.10
conda activate epic_quick
git clone https://github.com/nguyenngocbaocmt02/epic.git
cd epic
pip install -e .
```

The minimal runtime dependencies are managed via `pyproject.toml`.
For a hands-on demo, run the repository-level script:

```bash
python quick_start.py
```

## Full Framework

### Environment setup

```
curl -LsSf https://astral.sh/uv/install.sh | sh
conda env create -n environment.yml
conda activate epic
uv pip install flash-attn --no-build-isolation
uv pip install  "fschat[model_worker,webui]"
uv pip install -U pydantic
cd openr/envs/MATH/latex2sympy
pip install -e .
cd -
```

Only install if you have `cuda_13.0`.
```
uv pip install flashinfer-python
uv pip uninstall pynvml
``` 

### Generate OpenR data

1. Start LLM services
   ```
   cd openr
   export PYTHONPATH="$(pwd)"
   sh epic/openr/reason/llm_service/create_service_qwen2.5_math_hf.sh
   ```
2. Create training data.
   ```
   sh scripts/eval/data_generation.sh
   ```
3. Create eval data.
   ```
   sh scripts/eval/data_generation_test.sh
   ```

Both scripts default to `LM="Qwen2.5-Math-7B-Instruct"` and `RM="math-shepherd-mistral-7b-prm"`. Please download them in advance using hugging-face. Check the README from openr project for the details.

### Preprocess and enrich generated runs

1. Aggregate duplicate configs for every train/test run directory you created above. Run the grouping script separately for each split so the merged outputs land in the matching `datasets/` subtree.
   ```
   python data_preprocess/group_runs_per_config.py \
     --root_folder openr/eval/MATH_math_train \
     --output_dir datasets/MATH_math_train

   python data_preprocess/group_runs_per_config.py \
     --root_folder openr/eval/MATH_math_test500 \
     --output_dir datasets/MATH_math_test500
   ```
   Replace the folder names if you created additional subsets; the key requirement is to point `--root_folder` at the raw OpenR run tree and `--output_dir` at the destination bucket for grouped runs.
2. Enrich every grouped run with canonical answers and correctness signals. This pass can be executed per split or over a parent folder that contains both.
   ```
   python data_preprocess/enrich.py --root_dir datasets/MATH_math_train
   python data_preprocess/enrich.py --root_dir datasets/MATH_math_test500
   ```

### Inspect `main_script/`

- `main_script/evaluate_config.py`: evaluate a specific reasoning config on a dataset.
- `main_script/evaluate_pool.py`: evaluate the pool of methods extracted from a folder for a dataset.
- `main_script/evaluate_router.py`: evaluate the folder.
- `main_script/train_router.py`: trains the router.
- `main_script/test_bounds.py`: helper script that probes theoretical/empirical upper bounds.

## Acknowledgments

Thanks to Openr team for releasing their official implementation of the [OpenR: An Open Source Framework for Advanced Reasoning with Large Language Models](https://openreasoner.github.io/) repository.

## Contact

Questions or collaboration ideas? Email 📧 [nbnguyen@se.cuhk.edu.hk](mailto:nbnguyen@se.cuhk.edu.hk).
