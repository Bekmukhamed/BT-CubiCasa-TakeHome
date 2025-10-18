# CubiCasa Take-Home

## Please read the complete `README.md`, before starting the task!

## Overview
Your task is to build a **Converter** that processes the original [CubiCasa5k](https://github.com/CubiCasa/CubiCasa5k) SVG annotations and produces three structured JSONL files:
 - `train.jsonl` - first 100 valid samples from `train.txt`
 - `val.jsonl`  - first 100 valid samples from `val.txt`
 - `test.jsonl` - first 100 valid samples from `test.txt`

Each JSON line must contain:
- **image_path**: relative path to the floorplan raster
- **rooms**: list of room polygons 
- **walls**: list of wall polygons
- **icons**: list of icon bounding boxes or polygons

See `src/tests/val_jsonschema.py` and `src/tests/val_sample.py` for the expected schema and shape rules; your output files **must** pass `src/tests/test_jsonl.py`. See [How to Validate (locally)](#how-to-validate-locally) for tests implementation. See [Evaluation Criteria](#evaluation-criteria) for grading criteria.

Additionally, please see the `examples/` folder for illustrations of a sample image mapped with icons, walls, and room polygons.

## Submission 
Create a new **private** repo from this codebase (template/fork/clone), and share your repo with Genesis (`nguyengenesis10@gmail.com`) as a collaborator.

**Name your submission**: `FirstnameLastname-CubiCasa-Takehome` e.g. with Genesis' name `GenesisNguyen-CubiCasa-TakeHome`. 


## Deliverables
1. Produce exactly the three structured JSONL files. Running `main.py` three times is acceptable (once per split).
2. A CLI entry point:
   ```bash
   python main.py \
       --data-folder /LOCATION/OF/DATASET/cubicasa5k \
       --data-file train.txt \
       --break-num 100 \
       --out_path train.jsonl
    
   python main.py \
       --data-folder /LOCATION/OF/DATASET/cubicasa5k \
       --data-file val.txt \
       --break-num 100 \
       --out_path val.jsonl
    
   python main.py \
       --data-folder /LOCATION/OF/DATASET/cubicasa5k \
       --data-file test.txt \
       --break-num 100 \ 
       --out_path test.jsonl
   ```
3. Deterministic, reproducible code that is clearly organized.
4. A short `README.md` or design doc describing your approach and trade-offs.
5. (Optional) Visualization helpers: use `add_outside_legend` and OpenCV/Matplotlib to render examples.


## Docstrings & Imports
The repository has **docstrings** strung across functions and classes. These describe the intended behavior and should be treated as “fill-in-the-blank” guidance. 

Each module also comes with **pre-populated imports** and **functions**. These are the libraries and functions you are expected to use when completing the assignment. You should not need to install or import additional external dependencies beyond what is already provided in `requirements.txt`. 

If you find yourself reaching for something outside the provided imports, double-check whether it’s already available in the scaffolding or described in the docstrings.

## Repository Layout
 You are expected to **implement**:
 - `src/convert.py`: complete `Converter`, `AnnotatedSample` (core contract), and helper methods.
 - `src/utils.py`: serialization helpers (`build_serializable_rooms_cls_polys_and_icons`).
 - `src/draw_utils.py`: optional drawing helpers, wire as a method for `AnnotatedSample` for visualization.
 - `main.py` CLI that streams from `Converter` and writes JSONL using the `run_convert` function.

 Provided for you **(DO NOT MODIFY)**:
 - `src/tests/`: schema shape validators.
 - any files under `setup/` and `examples/`


## Setup
Run on a Lambda Labs instance with 1× A100-40GB (credits provided, please ping Genesis for details, you should've been added to his Lambda team via email).

1. Launch an instance at [https://cloud.lambda.ai](https://cloud.lambda.ai/).
2. Name your instance: `FirstInitialLastInitial-CubiCasa-takehome` e.g. with Genesis' intials `GN-CubiCasa-takehome`
3. Clone this repo.
4. Create and activate a virtualenv:
   ```bash
   python3 -m venv venv/
   source venv/bin/activate
   pip install -r setup/requirements.txt
   ```
5. Download and unzip the dataset:
   ```bash
   python3 -m setup.download
   ```
The `train.txt`, `val.txt`, and `test.txt` files will be inside the `cubicasa5k_extracted` folder after unzipping the dataset.


## Jupyter Notebook Setup
Jupyter autoreload instructions if you prefer notebooks, prefered for testing.

1. Build custom jupyter kernel using virtualenv config. For this example, named kernel `venvCubiCasa`.
   ```bash
   python -m ipykernel install --user --name=venvCubiCasa --display-name="venvCubiCasa"
   ```
2. Setup autoreload and disable generic warnings in the notebook, in the first cell.
   ```python
    %load_ext autoreload
    %autoreload 2

    import os
    import warnings
    from tqdm import TqdmWarning

    # Suppress TensorFlow informational messages
    # (must be set before importing tensorflow or any library that imports it)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

    # Suppress the TqdmWarning and general UserWarning from PyTorch
    warnings.filterwarnings('ignore', category=TqdmWarning)
    warnings.filterwarnings('ignore', category=UserWarning, module='torch.nn.modules.module')
   ```
3. First line of any python module to ensure proper autoreload in jupyter notebook:
   ```python
   from __future__ import annotations
   ```

## Background: CubiCasa5k Dataset
A modified version of the original CubiCasa5k repo is included in `raw/`. Use `samples.ipynb` (with your custom Jupyter kernel) if you want to explore the data and see examples of polygons, icons, and walls. 

### Setup `samples.ipynb`:
1. Fetch the original model weights by running `get_model_weights.py` in your CLI:
```bash
python get_model_weights.py
```
2. Instantiate `samples.ipynb` and switch to the custom kernel.


## How to Validate (locally)
Generate a single serialized sample and check:
```python
from src.tests.val_sample import validate_sample 
from src.tests.val_jsonschema import jsonschema_validate_sample
"""
Your 'sample' generation logic here
"""
errs = validate_sample(sample) + jsonschema_validate_sample(sample)
print(errs) # should be [], if no errors
```


Validate all three JSONL:
```bash
pytest -q src/tests --jsonl train.jsonl -k jsonl
pytest -q src/tests --jsonl val.jsonl -k jsonl
pytest -q src/tests --jsonl test.jsonl -k jsonl
```

If all tests pass locally, you’re “done” for the public portion, see [Submission](#submission) for how to submit.


## Evaluation Criteria
- **Correctness**: schema validity, post-serialization correctness i.e. polygon vertices and cls labels align within reasonable margin of the answer key. 
- **Robustness**: handles invalid polygons, stable ordering, bounded memory.
- **Performance**: runs in reasonable time on full splits.
- **Design**: clean CLI, modular code, logging/errors.
- **Documentation**: README/design notes.

