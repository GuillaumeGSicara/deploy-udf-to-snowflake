-- use the function a few rows (this took <1min)
USE DATABASE PUBLIC;
USE WAREHOUSE TEXT_EMBEDDING_WH;
CREATE OR REPLACE TEMP TABLE TEST_NER AS (
WITH items AS (
    SELECT
        'Apple a été fondée par Steve Jobs à Los Altos' || seq4() AS input_text
    FROM TABLE(GENERATOR(ROWCOUNT => 10_000))
)
SELECT
    input_text,
    PUBLIC.TEXT_EMBEDDING_QUICKSTART_SCHEMA.NER_EXTRACT(input_text) AS NER_TAGS
FROM items
);
