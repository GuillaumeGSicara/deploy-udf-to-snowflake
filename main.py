import os
import shutil
from pathlib import Path

import snowflake.connector
from snowflake.connector.cursor import SnowflakeCursor
from transformers import AutoTokenizer, AutoModelForTokenClassification  # type: ignore
from infra.snowflake_connector import (
    get_local_snowpark_session,
    get_connections_params,
)  # typeignore


PROFILE_NAME = "SNOWFLAKE_ML_REGISTRY"

# Configs.
ARCHIVE_FORMAT = "zip"
MODEL_NAME = "Jean-Baptiste/camembert-ner"
SAVE_DIR_NAME = "camembert_ner_assets"
SAVE_DIR = Path(SAVE_DIR_NAME)
ARCHIVE_FILE_NAME = f"{SAVE_DIR_NAME}.{ARCHIVE_FORMAT}"
TOKENIZER_DIR = SAVE_DIR / "tokenizer"
MODEL_DIR = SAVE_DIR / "model"
UDF_IMPLEMENTATION_FILE = "udf_implementation.py"


# Download the tokenizer and model and save copies to specific local directories.
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Avoids warnings later.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
tokenizer.save_pretrained(TOKENIZER_DIR)
model.save_pretrained(MODEL_DIR)

print("Saved tokenizer to:", TOKENIZER_DIR)
print("Saved model to:", MODEL_DIR)
# # Validate that our saved files work by loading from them.
# tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
# model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)


print("Successfully re-loaded tokenizer and model from saved files.")
# Pack up the assets into an archive for uploading to a Snowflake stage as a single file.
_ = shutil.make_archive(
    base_name=SAVE_DIR_NAME,
    format=ARCHIVE_FORMAT,
    root_dir=SAVE_DIR.parent,
    base_dir=SAVE_DIR,
    verbose=True,
)

# Edit these parameters.
connection_params = get_connections_params(profile_name=PROFILE_NAME)

# Establish and configure connection.
print("Connecting to Snowflake...")
connection = snowflake.connector.connect(**connection_params)

# print("Creating Snowflake objects...")
# First, let's create a new warehouse, DB, and schema to use for this quickstart.
connection.execute_string("create or replace warehouse TEXT_EMBEDDING_QUICKSTART_WH")
connection.execute_string("use warehouse TEXT_EMBEDDING_QUICKSTART_WH")
connection.execute_string("use database PUBLIC")
connection.execute_string("create or replace schema TEXT_EMBEDDING_QUICKSTART_SCHEMA")
connection.execute_string("use schema TEXT_EMBEDDING_QUICKSTART_SCHEMA")


# Next, we'll create a new stage and upload our model archive file to it.
# NOTE: Be patient, this upload can take several minutes over some internet connections.
print("\nUploading model assets to Snowflake stage...")
stage_name = "QUICKSTAGE"

print("\nCreating stage:", stage_name)
connection.execute_string(
    f"CREATE OR REPLACE STAGE PUBLIC.TEXT_EMBEDDING_QUICKSTART_SCHEMA.{stage_name}"
)

print("\nUploading archive file:", Path(ARCHIVE_FILE_NAME).absolute().as_posix())
session = get_local_snowpark_session(profile_name=PROFILE_NAME)
session.file.put(
    Path(ARCHIVE_FILE_NAME).absolute().as_posix(),
    f"@PUBLIC.TEXT_EMBEDDING_QUICKSTART_SCHEMA.{stage_name}/",
    overwrite=True,
    source_compression="AUTO_DETECT",
)

print(
    "\nUploading UDF implementation file:",
    Path(UDF_IMPLEMENTATION_FILE).absolute().as_posix(),
)
session = get_local_snowpark_session(profile_name=PROFILE_NAME)
session.file.put(
    Path(UDF_IMPLEMENTATION_FILE).absolute().as_posix(),
    f"@PUBLIC.TEXT_EMBEDDING_QUICKSTART_SCHEMA.{stage_name}/",
    overwrite=True,
    source_compression="AUTO_DETECT",
)

# Create the UDF.
create_sql = f"""
CREATE OR REPLACE FUNCTION ner_extract(s string)
returns ARRAY
language python
runtime_version = '3.11'
packages = ('numpy', 'pandas', 'pytorch==2.0.1', 'transformers==4.29.2', 'tokenizers<0.14', 'sentencepiece>=0.1.99')
handler = '{Path(UDF_IMPLEMENTATION_FILE).stem}.extract_entities'
imports = ('@PUBLIC.TEXT_EMBEDDING_QUICKSTART_SCHEMA.{stage_name}/{UDF_IMPLEMENTATION_FILE}', '@PUBLIC.TEXT_EMBEDDING_QUICKSTART_SCHEMA.{stage_name}/{ARCHIVE_FILE_NAME}')
"""

print(create_sql)
connection.execute_string(create_sql)

print("Created UDF: ner_extract")
# Use the UDF!

print("Using the function...")
query = (
    "SELECT NER_EXTRACT('Apple a été fondée par Steve Jobs à Los Altos') AS NER_ENTITES"
)
cursor: SnowflakeCursor = connection.cursor()
assert cursor is not None, "Failed to create cursor"
df_result = cursor.execute(query).fetch_pandas_all()  # type: ignore

print(df_result.head())
