# Named Entity Recognition UDF for Snowflake

[![Commitizen friendly](https://img.shields.io/badge/commitizen-friendly-brightgreen.svg)](http://commitizen.github.io/cz-cli/)

![Snowflake](https://a11ybadges.com/badge?logo=snowflake) ![Streamlit](https://a11ybadges.com/badge?logo=streamlit) ![Python](https://a11ybadges.com/badge?logo=python)

A production-ready Snowpark Python UDF that performs Named Entity Recognition (NER) on French text using the CamemBERT transformer model. This project demonstrates how to deploy large language models as vectorized UDFs in Snowflake for efficient batch processing.

## Features

- **Vectorized UDF**: Processes multiple rows in batches for optimal performance
- **CamemBERT NER Model**: Pre-trained French language model for entity recognition
- **Production-Ready**: Includes file locking, error handling, and memory optimization
- **Easy Deployment**: Automated deployment script with stage management
- **Configurable Batch Size**: Adjustable `_sf_max_batch_size` for different warehouse sizes
- **Entity Types**: Recognizes persons (PER), locations (LOC), organizations (ORG), and more

## Prerequisites

- Python 3.11+
- Snowflake account with permissions to:
  - Create warehouses, databases, and schemas
  - Create stages and upload files
  - Create UDFs with external packages
- `uv` package manager (or pip)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd text-embedding-as-snowpark-python-udf/assets
```

2. Install dependencies:
```bash
uv sync
```

3. Configure Snowflake connection:
   - Update `PROFILE_NAME` in `main.py` to match your Snowflake profile
   - Ensure your Snowflake credentials are configured (see `infra/snowflake.py`)

## Usage

### Deployment

Run the deployment script to:
1. Download and save the CamemBERT NER model
2. Package model assets into a zip archive
3. Create Snowflake warehouse and schema
4. Upload assets to Snowflake stage
5. Create the `ner_extract` UDF

```bash
uv run python main.py
```

### Using the UDF in Snowflake

```sql
-- Basic usage
SELECT ner_extract('Apple a été fondée par Steve Jobs à Los Altos') as entities;

-- Process a table
SELECT
    text_column,
    ner_extract(text_column) as entities
FROM your_table;

-- Extract specific entity types
SELECT
    text_column,
    entity.value:entity_group::STRING as entity_type,
    entity.value:word::STRING as entity_text,
    entity.value:score::FLOAT as confidence
FROM your_table,
LATERAL FLATTEN(input => ner_extract(text_column)) as entity
WHERE entity.value:entity_group::STRING = 'PER';
```

## Project Structure

```
.
├── main.py                   # Main deployment script
├── udf_implementation.py       # UDF implementation with vectorization
├── pyproject.toml             # Project dependencies
├── sql/
│   ├── create_warehouse.sql   # Warehouse setup SQL
│   └── create_samples.sql     # Sample data creation
├── infra/
│   └── snowflake.py          # Snowflake connection utilities
└── camembert_ner_assets/     # Model assets (generated)
    ├── tokenizer/            # Tokenizer files
    └── model/                # Model weights
```

## Configuration

### Batch Size Tuning

The UDF uses `_sf_max_batch_size` to control batch processing. Adjust based on warehouse size:

**File**: `udf_implementation.py:124`

```python
# Small/Medium warehouses (X-Small to Medium)
extract_entities._sf_max_batch_size = 8

# Large warehouses (Large to X-Large)
extract_entities._sf_max_batch_size = 32  # Current default

# Very large warehouses (2X-Large and above)
extract_entities._sf_max_batch_size = 64
```

### Model Configuration

**File**: `main.py`

```python
MODEL_NAME = "Jean-Baptiste/camembert-ner"  # Hugging Face model ID
ARCHIVE_FORMAT = "zip"                      # Archive format for assets
SAVE_DIR_NAME = "camembert_ner_assets"      # Assets directory name
```

### Snowflake Objects

**File**: `main.py:56-60`

```python
WAREHOUSE = "TEXT_EMBEDDING_QUICKSTART_WH"
DATABASE = "PUBLIC"
SCHEMA = "TEXT_EMBEDDING_QUICKSTART_SCHEMA"
STAGE = "QUICKSTAGE"
```

## Development

### Local Testing

The UDF implementation includes local testing support:

```python
# Mock Snowflake import directory for local testing
if "snowflake_import_directory" in sys._xoptions:
    sf_import_dir = Path(sys._xoptions["snowflake_import_directory"])
else:
    # Local path
    sf_archive_path = Path(SAVE_DIR_NAME).with_suffix(f".{ARCHIVE_FORMAT}")
```

### Package Dependencies

The UDF requires these packages in Snowflake:

- `numpy<2`
- `pandas>=2.0.3`
- `pytorch==2.0.1`
- `transformers==4.29.2`
- `tokenizers<0.14`
- `sentencepiece>=0.1.99`

These are automatically installed by Snowflake when creating the UDF.

## Performance Optimization

### Memory Management

The implementation uses file locking to prevent concurrent extraction issues:

```python
class FileLock:
    # Synchronizes access to /tmp in parallelized execution
    # Prevents race conditions during asset extraction
```

### Type Serialization

All numpy types are converted to native Python types for Snowflake compatibility:

```python
serializable_entity = {
    'entity_group': str(entity['entity_group']),
    'score': float(np.float32(entity['score']).item()),
    'word': str(entity['word']),
    'start': int(np.int64(entity['start']).item()),
    'end': int(np.int64(entity['end']).item())
}
```

## Troubleshooting

### Common Issues

1. **Out of Memory Errors**
   - Reduce `_sf_max_batch_size` in `udf_implementation.py:124`
   - Use a larger warehouse size

2. **Slow Upload Times**
   - The model archive (~400MB) can take several minutes to upload
   - Ensure stable internet connection
   - Consider using Snowflake's `PUT` command with compression

3. **Import Errors**
   - Verify all packages are listed in the UDF `CREATE` statement
   - Check Python runtime version matches (3.11)
   - Ensure package versions are compatible

4. **Entity Recognition Issues**
   - CamemBERT NER is optimized for French text
   - For other languages, consider different models
   - Check input text encoding (UTF-8)

## Architecture

```
┌─────────────────┐
│  Snowflake SQL  │
└────────┬────────┘
         │ Query with ner_extract()
         ▼
┌─────────────────────────┐
│   UDF: ner_extract      │
│   (Vectorized)          │
└────────┬────────────────┘
         │ Batches of text
         ▼
┌──────────────────────────┐
│  CamemBERT NER Pipeline  │
│  - Tokenizer             │
│  - Model                 │
│  - Aggregation           │
└────────┬─────────────────┘
         │ Entity arrays
         ▼
┌─────────────────────────┐
│  Result Serialization   │
│  (numpy → Python types) │
└────────┬────────────────┘
         │ JSON arrays
         ▼
┌─────────────────┐
│  Snowflake SQL  │
└─────────────────┘
```


## Resources

- [Snowflake UDF Documentation](https://docs.snowflake.com/en/developer-guide/udf/python/udf-python)
- [CamemBERT Model](https://huggingface.co/Jean-Baptiste/camembert-ner)
- [Transformers Library](https://huggingface.co/docs/transformers)
- [Snowpark Python](https://docs.snowflake.com/en/developer-guide/snowpark/python/index)
- [Snowflake Tutorials on deploying custom models with UDF](https://github.com/Snowflake-Labs/sfquickstarts/blob/master/site/sfguides/src/text-embedding-as-snowpark-python-udf/assets/notebook.ipynb)

## Support

For issues and questions:
- Open an issue in the GitHub repository
- Check Snowflake query profiles for performance insights
- Review UDF execution logs in Snowflake
