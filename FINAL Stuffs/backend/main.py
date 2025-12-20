from fastapi import FastAPI, Body
import json
import os

app = FastAPI()

DATA_PATH = "unified.json"

@app.post("/upload-json")
async def upload_json(payload: dict = Body(...)):
    with open(DATA_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    return {"status": "saved", "records": len(payload.get("data", []))}

@app.get("/unified")
def get_unified_json():
    if not os.path.exists(DATA_PATH):
        return {"error": "No JSON uploaded yet"}
    with open(DATA_PATH, "r") as f:
        return json.load(f)

@app.get("/run-optimizer")
def run_optimizer():
    if not os.path.exists(DATA_PATH):
        return {"error": "No JSON available"}

    with open(DATA_PATH) as f:
        data = json.load(f)

    result = {
        "status": "Optimization complete",
        "records": len(data.get("data", [])),
        # Add your optimization logic here later
    }

    return result
