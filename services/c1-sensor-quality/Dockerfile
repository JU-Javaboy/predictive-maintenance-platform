FROM python:3.12-slim

WORKDIR /app
COPY services/c1-sensor-quality/pyproject.toml ./pyproject.toml
COPY services/c1-sensor-quality/src ./src
COPY models/anomaly_detector_rf.pkl models/anomaly_detector_rf.json ./models/

RUN pip install --no-cache-dir uv \
    && uv pip install --system .

EXPOSE 8000
CMD ["uvicorn", "c1_sensor_quality.main:app", "--host", "0.0.0.0", "--port", "8000"]
