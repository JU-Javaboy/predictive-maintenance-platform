---
license: apache-2.0
configs:
  - config_name: cleaned
    default: true
    data_files:
      - split: full
        path: data/cleaned/*
  - config_name: anomaly-detection
    data_files:
      - split: train
        path: data/anomaly-detection/train.parquet
      - split: validation
        path: data/anomaly-detection/validation.parquet
      - split: test
        path: data/anomaly-detection/test.parquet
---
