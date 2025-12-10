-- For NER inference at scale
-- NER is CPU-intensive deep learning inference requiring:
-- 1. More compute power per node for model inference
-- 2. Better parallelization across multiple texts
-- 3. More memory for model loading (CamemBERT ~440MB)

CREATE OR REPLACE WAREHOUSE TEXT_EMBEDDING_NER_WH
  WAREHOUSE_SIZE = 'XLARGE'  -- XLARGE recommended for production NER workloads
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  MIN_CLUSTER_COUNT = 1
  MAX_CLUSTER_COUNT = 5  -- Scale up for large batch processing
  SCALING_POLICY = 'STANDARD';

-- Sizing guidelines for NER workloads:
-- SMALL/MEDIUM: Not recommended (too slow for NER)
-- LARGE: Development/testing, datasets <50K rows (~2-4 texts/sec)
-- XLARGE: Production workloads, 50K-500K rows (~4-8 texts/sec)
-- 2XLARGE/3XLARGE: Large-scale production >500K rows (~8-16 texts/sec)
-- Multi-cluster (MAX_CLUSTER_COUNT > 1): For very large datasets with high parallelism

-- Cost vs Performance trade-off:
-- - LARGE costs ~$4/hour, processes ~10K texts/hour
-- - XLARGE costs ~$8/hour, processes ~20K-30K texts/hour
-- - 2XLARGE costs ~$16/hour, processes ~40K-60K texts/hour
