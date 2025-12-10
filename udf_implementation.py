import fcntl
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from typing import Any
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline  # type: ignore[import-untyped]


####
#### CONFIG
####
ARCHIVE_FORMAT = "zip"
SAVE_DIR_NAME = "camembert_ner_assets"
MAX_BATCH_SIZE = 8

####
#### BUILDING BLOCKS
####


# Lock pattern adapted from "Unzipping a Staged File" official example.
# https://docs.snowflake.com/en/developer-guide/udf/python/udf-python-examples#unzipping-a-staged-file
# File lock lets us synchronize access to /tmp in parallelized execution.
class FileLock:
    def __enter__(self):
        self._lock = threading.Lock()
        self._lock.acquire()
        self._fd = open("/tmp/lockfile.LOCK", "w+")
        fcntl.lockf(self._fd, fcntl.LOCK_EX)

    def __exit__(self, _type, _value, _traceback):
        self._fd.close()
        self._lock.release()


def _load_assets(archive_path: Path):
    # Config.
    tmp = Path("/tmp")
    extracted_dir = tmp / SAVE_DIR_NAME
    tokenizer_dir = extracted_dir / "tokenizer"
    model_dir = extracted_dir / "model"

    # Extract and load, with a lock placed for concurrency sanity.
    with FileLock():
        assert archive_path.exists(), f"{archive_path} not found!"
        shutil.unpack_archive(archive_path, tmp)
        assert tokenizer_dir.exists(), "failed to extract tokenizer dir"
        assert model_dir.exists(), "failed to extract model dir"
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        model = AutoModelForTokenClassification.from_pretrained(
            model_dir, local_files_only=True
        )
    return tokenizer, model


####
#### LOADING STATE
####

if "snowflake_import_directory" in sys._xoptions:
    # In Snowflake, the input path will be given like this.
    sf_import_dir = Path(sys._xoptions["snowflake_import_directory"])
    sf_archive_path = (sf_import_dir / SAVE_DIR_NAME).with_suffix(f".{ARCHIVE_FORMAT}")
else:
    # Locally, we can mock it here.
    sf_archive_path = Path(SAVE_DIR_NAME).with_suffix(f".{ARCHIVE_FORMAT}")

tokenizer, model = _load_assets(sf_archive_path)

# Create the NER pipeline
nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")


####
#### DEFINING ACTUAL UDF
####
def extract_entities(df: pd.DataFrame) -> list:
    # Unpack and validate our inputs.
    inputs: list[str] = df[0].tolist()
    assert len(inputs) > 0, "expect one or more inputs"
    assert all(isinstance(input, str) for input in inputs), "expect string inputs"

    # Process texts through the NER pipeline in batch
    # The pipeline can handle a list of texts and returns a list of results
    all_results: list[list[dict[str, Any]]] = nlp(inputs)

    # The pipeline returns a list of lists when given multiple inputs:
    # [[entities for text1], [entities for text2], ...]
    # Each entity dict has: {'entity_group': 'PER', 'score': 0.99, 'word': 'John', 'start': 0, 'end': 4}

    # Convert numpy types to native Python types for Snowflake serialization
    serializable_results = []
    for entities in all_results:
        serializable_entities = []
        for entity in entities:
            # Convert all numpy types to native Python types
            serializable_entity = {
                "entity_group": str(entity["entity_group"]),
                "score": float(
                    np.float32(entity["score"]).item()
                ),  # Ensure conversion from numpy
                "word": str(entity["word"]),
                "start": int(
                    np.int64(entity["start"]).item()
                ),  # Ensure conversion from numpy
                "end": int(
                    np.int64(entity["end"]).item()
                ),  # Ensure conversion from numpy
            }
            serializable_entities.append(serializable_entity)
        serializable_results.append(serializable_entities)

    return serializable_results


# Make sure the UDF is vectorized.
# _sf_vectorized_input tells Snowflake to pass data as a DataFrame (multiple rows at once)
# _sf_max_batch_size sets the maximum number of rows per batch (balance between memory and performance)
extract_entities._sf_vectorized_input = pd.DataFrame  # type: ignore
extract_entities._sf_max_batch_size = 64  # type: ignore
