import os
import json
import time
import argparse


from pathlib import Path
from typing import List
from tqdm import tqdm

from src.convert import Converter, AnnotatedSample
from src.utils import build_serializable_rooms_cls_polys_and_icons


def run_convert(
    data_folder: str,
    data_file: str,
    out_path: str,
    break_num: int=None,
) -> tuple[list[AnnotatedSample], list[dict]]:
    """
    Convert CubiCasa samples to a JSONL suitable for training.

    Args:
        data_folder: Root path to CubiCasa5k (the folder containing ONLY 'train.txt', 'test.txt', 'val.txt').
        data_file:   The split file name, e.g., 'train.txt' or 'val.txt'.
        break_num:   Number of samples to process (stop early for quick tests), defaults to None for the whole dataset.
        out_path:    Where to write the JSONL file.
    
    
    Psuedo Code Workflow:
    1. Ensure data_folder & data_file are valid file. 
    
    2. Intialize Converter object.
    
    3. Intialize a tqdm progress bar to track conversion, length method for the Converter should be used!
    
    4. Iterate on the Converter object and append each AnnotatedSample to a list. 
    
    5. Call 'build_serializable_rooms_cls_polys_and_icons' to convert list[AnnotatedSample] -> serializable json that 
       passes json tests.
    
    6. Export jsonl file. 
    
    Returns -> tuple(list[AnnotatedSample] , list[dict])
        list[AnnotatedSample] : Appended outputs from step 4.
        list[dict]) : List of dict where each dict should align with the json schema in the src/test directory.
    """
    
    data_folder_path = Path(data_folder)
    if not data_folder_path.exists():
        raise FileNotFoundError(f"Data folder not found: {data_folder}")
        
    data_file_path = data_folder_path / data_file
    if not data_file_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_file_path}")
    
    print(f"# starting conversion of {data_file} with limit {break_num}")
    

    converter = Converter(data_folder, data_file, break_num)
    

    # start_time = time.time()
    # converter_cache = {}
    
    # for i, sample_path in enumerate(converter.sample_paths):
    #     converter_cache[sample_path] = i
    # print(f"cached {len(converter_cache)} samples in {time.time() - start_time:.2f}s")

    total_samples = len(converter) 
    print(f"# processing {total_samples} samples from {data_file}")
    
    annotated_samples = []
    
    with tqdm(total=total_samples, desc=f"Converting {data_file}") as pbar:
        for sample in converter:
            # if len(sample.rooms) == 0:
            #     failed_samples.append(sample.image_path)
            #     error_count += 1
            # else:
            #     successful_count += 1
            
            annotated_samples.append(sample)
            pbar.update(1)
    
    print(f"# converted {len(annotated_samples)} samples successfully")
    serialized_records = build_serializable_rooms_cls_polys_and_icons(annotated_samples)
    
    print(f"# serialized {len(serialized_records)} records")

    with open(out_path, 'w') as f:
        for record in serialized_records:
            json.dump(record, f, separators=(',', ':'))
            f.write('\n')
    
    print(f"# exported JSONL to {out_path}")
    
    return annotated_samples, serialized_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert CubiCasa SVG annotations into polygon JSONL for training."
    )
    parser.add_argument(
        "--data-folder",
        type=str,
        required=True,
        help="Path to the CubiCasa5k root (contains the split txt files).",
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default="train.txt",
        help="Split filename (e.g., train.txt / val.txt / test.txt).",
    )
    parser.add_argument(
        "--break-num",
        type=int,
        default=None,
        help="How many samples to process (early stop for quick tests).",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default="test.jsonl",
        help="Output JSONL path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = parse_args()
        run_convert(
            data_folder=args.data_folder,
            data_file=args.data_file,
            break_num=args.break_num,
            out_path=args.out_path,
        )
    # Fall back to user input text file
    except Exception:
        datafile = input('Write a text data file: ')
        run_convert(
            data_folder='/home/ubuntu/cubicasa5k_extracted/cubicasa5k/',
            data_file=datafile,
            break_num=None,
            out_path='train.jsonl',
        )


"""
Convert CubiCasa5k SVG annotations into a JSONL of polygons for training.

Example in CLI for validation set:
    python main.py \
      --data-folder /home/ubuntu/cubicasa5k_extracted/cubicasa5k \
      --data-file val.txt \
      --out_path val.jsonl

Notes: 
  a. `--data-folder` should contain the split files (e.g., train.txt/val.txt/test.txt).
  b. `--out_path`    Output is one JSON object per line (JSONL). 
                     The function also returns (train_eles, records) for in-notebook usage.
"""



# 