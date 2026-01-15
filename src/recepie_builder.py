import json
import numpy as np
from tqdm import tqdm
# from simple_mixing import build_mixing_config
from token_counting import _count_tokens_for_file
import yaml
import random
from pathlib import Path

YAML_PATHS = [
    "/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/baselines/dclm.yaml",
    "/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/baselines/fineweb-edu.yaml",
    "/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/baselines/fineweb.yaml",
    "/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/baselines/nemotron-cc-hq.yaml",
    "/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/baselines/nemotron-cc-medium.yaml",
    "/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/baselines/ultra-fineweb.yaml",
    # "/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/baselines/olmo2.yaml",
    # "/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/baselines/nemotron-cc-hq-medium.yaml",
]
POOL_SIZES = [
    500_000_000_000,
    1_000_000_000_000,
    2_000_000_000_000,
    4_000_000_000_000,
    6_000_000_000_000,
    12_000_000_000_000,
]
TRAIN_TOKS_1B_5XC = 127_939_584_000  # 1B 5xC train toks

DOLMA2_YAML_PATH = "/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/baselines/dolma2.yaml"


def count_dolma2_baselines(s3_path):
    counts = _count_tokens_for_file(
        path=s3_path,
        npdtype=np.uint32,
    )
    
    # This takes a while, save progress
    with open("all_dressed_token_counts.json", "w") as f:
        json.dump(counts, f, indent=2)
    
    print(f"Saved token counts to all_dressed_token_counts.json")

    # Load vigintiles!
    with open("all_dressed_token_counts.json", "r") as f:
        vigintiles_data = json.load(f)
    
    # Create rolling sum of vigintiles!
    category_vigintile_counts = {}
    for path, token_count in vigintiles_data.items():
        # E.g. s3://ai2-llm/preprocessed/cc_all_dressed/all_dressed_v3/dclm_plus2_vigilantes/allenai/dolma2-tokenizer/CATEGORY/VIGINTILE/part-XXX-XXXXX.npy
        path_parts = path.split('/')
        category   = path_parts[-3]  # education_and_jobs
        vigintile  = path_parts[-2]  # vigintile_0017
        
        key = (category, vigintile)
        
        if key in category_vigintile_counts:
            category_vigintile_counts[key] += token_count
        else:
            category_vigintile_counts[key] = token_count
    
    print(category_vigintile_counts)

    return category_vigintile_counts



def load_baseline_config(yaml_path):
    # Load the YAML file
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)

    # Assert dataset.sources has length 1
    assert (
        len(config["dataset"]["sources"]) == 1
    ), f"Expected 1 source, got {len(config['dataset']['sources'])}"

    # Get the first source entry
    source = config["dataset"]["sources"][0]

    # Assert paths has length 1
    assert len(source["paths"]) == 1, f"Expected 1 path, got {len(source['paths'])}"

    # Get the path
    data_path = source["paths"][0]

    return config, data_path


def get_scaled_tokens(pool_size, total_size, actual_train_toks):
    ##### Get total desired tokens
    if pool_size < total_size:
        # We have enough tokens so we don't need to repeat!
        scaled_tokens = actual_train_toks
    else:
        # We need to simulate data-constrained training
        scaled_tokens = int((total_size / pool_size) * actual_train_toks)
    
    return scaled_tokens


def write_baseline_configs(
    yaml_path, token_counts, config, pool_size, actual_train_toks, total_size
):
    for POOL_SIZE in POOL_SIZES:
        scaled_tokens = get_scaled_tokens(pool_size, total_size, actual_train_toks)

        ##### Sample up to scaled_tokens
        # Convert to list of (file, count) tuples for sampling
        files_and_counts = list(token_counts.items())

        # Randomly sample files until we reach X tokens
        random.shuffle(files_and_counts)

        selected_files = []
        total_tokens = 0

        for file_path, file_tokens in files_and_counts:
            if total_tokens >= scaled_tokens:
                break
            selected_files.append(file_path)
            total_tokens += file_tokens

        ###### Save file
        # Create new config with sampled files
        new_config = config.copy()
        new_config["dataset"]["sources"][0]["paths"] = selected_files

        new_config["name"] = f"{config['name']}-1B-5xC-{POOL_SIZE//1000000000}B"
        new_config["description"] = f"{config['description']}, for 1B-5xC with {POOL_SIZE//1000000000}B target pool"

        # Create output directory and file
        output_dir = (
            Path(yaml_path).parent / "size=1B-5xC" / f"pool={POOL_SIZE//1000000000}B"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / Path(yaml_path).name

        # Add comment with actual token count
        with open(output_file, "w") as f:
            f.write(
                f"# Sampled {len(selected_files):,} files with {total_tokens:,} tokens (pool target: {POOL_SIZE:,}, scaled target: {scaled_tokens:,}, total size: {total_size:,})\n"
            )
            yaml.dump(new_config, f, default_flow_style=False)

        print(
            f"Created {output_file} with {len(selected_files)} files, {POOL_SIZE//1000000000}B tokens"
        )

        ######


def process_baselines():
    for yaml_path in YAML_PATHS:
        config, data_path = load_baseline_config(yaml_path)

        # Get token counts for that path
        print(f"Counting tokens for path: {data_path}")
        token_counts = _count_tokens_for_file(
            path=data_path,
            npdtype=np.uint32,
        )
        TOTAL_SIZE = sum(token_counts.values())

        print(
            f"Found {len(token_counts)} files with {TOTAL_SIZE//1000000000}B total tokens"
        )

        write_baseline_configs(
            yaml_path, token_counts, config, POOL_SIZES, TRAIN_TOKS_1B_5XC, TOTAL_SIZE
        )


def process_dolma2():
    # Load the base dolma2.yaml config
    with open(DOLMA2_YAML_PATH, "r") as f:
        dolma2_config = yaml.safe_load(ef)

    for POOL_SIZE in POOL_SIZES:
        mixing_config = build_mixing_config(POOL_SIZE)
        
        # Replace the dataset key with the mixing_config
        dolma2_config["dataset"] = mixing_config["dataset"]

        ###### Save file
        # Update the name and description
        dolma2_config["name"] = f"dolma2-1B-5xC-{POOL_SIZE//1000000000}B"
        dolma2_config["description"] = f"Dolma 2 mix, for 1B-5xC with {POOL_SIZE//1000000000}B target pool"
        
        output_dir = (
            Path(DOLMA2_YAML_PATH).parent / "size=1B-5xC" / f"pool={POOL_SIZE//1000000000}B"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "dolma2.yaml"
        
        with open(output_file, "w") as f:
            yaml.dump(dolma2_config, f, default_flow_style=False)
        
        print(f"Saved modified config to {output_file}")


if __name__ == "__main__":
    # Get Dolma 2 token counts
    # all_dressed_v3 = "s3://ai2-llm/preprocessed/cc_all_dressed/all_dressed_v3/dclm_plus2_vigilantes/allenai/dolma2-tokenizer/*"
    # token_counts = count_dolma2_baselines(all_dressed_v3)
    # print(token_counts)

    # process_baselines()

    process_dolma2()