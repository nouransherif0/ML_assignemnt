# CairoGo Risk & Decision API

## Requirements

- Python 3.13
- Install dependencies using: `pip install -r service/requirements.txt`

## Project Structure

Keep these files at the team submission root:

- `predict.py`
- `policy.py`
- `model/`
- `DECISION_RULES.json`
- `customer_history.csv`

The API files are inside the `service/` directory.

## Run the API

From the team submission root, run:

`uvicorn service.app:app --host 0.0.0.0 --port 8000`

The API will be available at `http://127.0.0.1:8000`.

## API Endpoints

### GET /health

Checks whether the service is running.

Response: `{"status": "ok"}`

### POST /predict

Accepts a batch of records and returns failure probabilities.

Request format: `{"records": [...]}`

Response format: `{"predictions": [{"trip_id": 130680, "p_fail": 0.08}]}`

Records must contain the input features required by `predict.py`.

### POST /decide

Runs prediction followed by the decision policy.

Accepts the same request format as `/predict`.

Returns decisions and a summary containing capacity, budget, number of actions, and estimated benefit.

Capacity is 15% of submitted records, and budget is 3 EGP per record.

## Test the Service

Start the API, then run from the team submission root:

`python service/test_request.py http://127.0.0.1:8000 pack_v11/CairoGo_pack_v11/holdout_inputs.csv`

This checks `/health` and sends the first five records to `/predict`.

## Docker

Build the image from the team submission root:

`docker build -f service/Dockerfile -t cairogo-team .`

Run the container:

`docker run -p 8000:8000 cairogo-team`

Public deployment is optional.
