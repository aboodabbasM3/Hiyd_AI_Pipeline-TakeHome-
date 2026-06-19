from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import json
import tempfile
import os

import ingestion
import prediction
import causal
import optimization
import inference

app = FastAPI(title="Hyde AI Health Pipeline")

# Stores conversation history per session
# In production this would be a database, for now it's in memory
conversation_histories = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """
    Takes a HealthKit JSON file from the iOS app.
    Runs the full pipeline and returns the health plan.
    """
    try:
        # Save uploaded JSON to a temp file so ingestion can read it
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.json', delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Run the full pipeline in order
        ingestion.run(tmp_path)
        prediction.run()
        causal.run()
        result = optimization.run()

        # Clean up temp file
        os.unlink(tmp_path)

        opening = inference.get_opening_message()
        result["opening_message"] = opening

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Takes a user message and session ID.
    Returns the LLM reply grounded in the pipeline results.
    """
    try:
        # Get or create conversation history for this session
        if request.session_id not in conversation_histories:
            conversation_histories[request.session_id] = []

        history = conversation_histories[request.session_id]
        reply = inference.chat(request.message, history)

        return {"reply": reply}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    """Quick check that the server is running."""
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)