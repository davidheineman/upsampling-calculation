from pathlib import Path
from typing import Dict, Union, Type, List
import numpy as np
import boto3
from botocore.exceptions import ClientError
import glob
import os
import pickle
import hashlib
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

PathOrStr = Union[str, Path]
NumpyUIntTypes = Type[np.unsignedinteger]


"""
Usage:

count = _count_tokens_for_file(
    path="s3://ai2-llm/preprocessed/Nemotron-CC/v0/allenai/dolma2-tokenizer/quality=high/kind=actual/kind2=actual/*",
    npdtype=np.uint32,
)
print(count)
"""


def get_file_size(path: PathOrStr) -> int:
    path_str = str(path)

    if path_str.startswith("s3://"):
        # Parse S3 URL
        parts = path_str[5:].split("/", 1)  # Remove 's3://' prefix
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""

        # Get object metadata from S3
        s3_client = boto3.client("s3")
        try:
            response = s3_client.head_object(Bucket=bucket, Key=key)
            return response["ContentLength"]
        except ClientError as e:
            raise FileNotFoundError(f"S3 object not found: {path_str}") from e
    else:
        # Local file path
        return Path(path).stat().st_size


def list_files(path: PathOrStr) -> List[str]:
    path_str = str(path)

    if path_str.startswith("s3://"):
        # Parse S3 URL
        parts = path_str[5:].split("/", 1)  # Remove 's3://' prefix
        bucket = parts[0]
        prefix = parts[1] if len(parts) > 1 else ""

        # Handle wildcards in S3 paths
        if "*" in prefix:
            # Remove wildcard and get the directory part
            prefix_parts = prefix.split("*")[0]
            if prefix_parts.endswith("/"):
                prefix_parts = prefix_parts[:-1]

            s3_client = boto3.client("s3")
            paginator = s3_client.get_paginator("list_objects_v2")

            files = []
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix_parts):
                if "Contents" in page:
                    for obj in page["Contents"]:
                        files.append(f"s3://{bucket}/{obj['Key']}")
            return files
        else:
            # Single file
            return [path_str]
    else:
        # Local file path with glob support
        if "*" in path_str or "?" in path_str:
            return glob.glob(path_str)
        else:
            return [path_str]


def _count_tokens_for_file(
    path: PathOrStr, npdtype: NumpyUIntTypes, quiet: bool = False
) -> Union[int, Dict[str, int]]:
    path_str = str(path)

    # Handle wildcards by expanding to multiple files
    if "*" in path_str or "?" in path_str:
        files = list_files(path_str)

        # Filter to only keep .npy files
        files = [f for f in files if f.endswith('.npy')]

        def count_single_file(file_path):
            return file_path, _bytes_to_tokens(
                get_file_size(file_path), npdtype=npdtype
            )

        with ThreadPoolExecutor() as executor:
            results = list(
                tqdm(
                    executor.map(count_single_file, files),
                    total=len(files),
                    desc="counting tokens",
                    disable=quiet,
                )
            )

        return dict(results)
    else:
        return _bytes_to_tokens(get_file_size(path), npdtype=npdtype)


def _bytes_to_tokens(num_bytes: int, npdtype: NumpyUIntTypes) -> int:
    return num_bytes // npdtype(int(0)).itemsize


def count_tokens_with_cache(source_path, ndtype, quiet=True):
    cache_dir = os.path.expanduser("~/.tmp/dolma2")
    os.makedirs(cache_dir, exist_ok=True)
    
    # Create cache key from source path
    cache_key = hashlib.md5(source_path.encode()).hexdigest()
    cache_file = os.path.join(cache_dir, f"{cache_key}.pkl")
    
    # Try to load from cache
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                token_counts = pickle.load(f)
        except:
            # If cache is corrupted, recalculate
            token_counts = _count_tokens_for_file(
                path=source_path,
                npdtype=ndtype,
                quiet=True
            )
            # Save to cache
            with open(cache_file, 'wb') as f:
                pickle.dump(token_counts, f)
    else:
        # Calculate and cache
        token_counts = _count_tokens_for_file(
            path=source_path,
            npdtype=ndtype,
            quiet=True
        )
        # Save to cache
        with open(cache_file, 'wb') as f:
            pickle.dump(token_counts, f)
    
    return token_counts
