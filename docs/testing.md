# Testing

This repo has a variety of tests, including unit tests, integration tests, API tests.

## Unit tests

As of 2026-12-07 11:40, there are ![82 passing tests](img/test_count.png) 82 unit tests, all of which pass. We achieve a total of 97% of statement coverage. The tests are run on the CI pipeline as well. 

## Integration tests

When integrating changes ![alt text](img/integration_tests.png), all packages are synced and locked, `uv run ruff check .` checks linting, `uv run ruff format --check .` checks formatting, and `uv run pytest --cov --cov-report=term-missing` runs the unit tests. Then, smoke tests in the docker make sure that it responds. Only `/health` is checked as a smoke test.

## API tests

API tests are only partially integrated, via the `/health` smoke test. The API itself is tested within the unit tests.

## Model confidence

When the model predicts with low confidence (less than 0.5), fallback rules are used instead. 

## Data validation tests

The system guards against malformed batches by rejecting batches with over 10% of the value missing.

## Schemas

The system uses model schemas to enforce specific data format.


