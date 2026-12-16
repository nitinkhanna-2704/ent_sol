from fastapi import FastAPI, HTTPException, Query, Body
import httpx

app = FastAPI()

OLLAMA_URL = "http://localhost:11434/api/chat"
# Reasonable timeout for LLMs; increase if your model takes longer.
OLLAMA_TIMEOUT = 520.0   # seconds


async def _call_ollama(message: str) -> dict:
    """Send the message to Ollama and return the reply dict."""
    async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
        try:
            resp = await client.post(
                OLLAMA_URL,
                json={
                    "model": "nemotron-3-nano:4b",          # default model – change if you need another
                    "messages": [{"role": "user", "content": message}],
                    "stream": False,
                },
            )
            resp.raise_for_status()
        except httpx.TimeoutException:
            raise HTTPException(status_code=504,
                detail="Ollama request timed out – the model may still be loading.")
        except httpx.HTTPStatusError as e:
            detail = e.response.text if e.response else "Unknown Ollama error"
            raise HTTPException(status_code=e.response.status_code if e.response else 502,
                detail=detail)
        except Exception as e:
            raise HTTPException(status_code=502,
                detail=f"Failed to reach Ollama: {e}")

        data = resp.json()
        # Defensive: pull the text out of the response.
        msg = data.get("message", {}) if isinstance(data.get("message"), dict) else {}
        content = msg.get("content") if isinstance(msg, dict) else None
        if not content:
            raise HTTPException(status_code=502,
                detail="The model returned an empty response. Try a different model or check Ollama logs.")
        return {"reply": content}


@app.get("/chat")
async def chat_get(message: str = Query(...)):
    """GET  /chat?message=Hello  → message comes from the query string."""
    return await _call_ollama(message)


@app.post("/chat")
async def chat_post(message: str = Body(...)):
    """POST /chat with JSON body: {"message":"Hello"}."""
    return await _call_ollama(message)