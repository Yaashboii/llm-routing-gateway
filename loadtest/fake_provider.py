"""A stand-in model server with a fixed delay, so a load test measures the gateway
and not a model. Usage: python -m loadtest.fake_provider PORT DELAY_SECONDS"""

import asyncio
import json
import sys

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

DELAY = float(sys.argv[2])
app = FastAPI()


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    number = int(body["messages"][-1]["content"].split()[-1])
    logprob = -1.0 if number % 10 < 3 else -0.05  # exactly 30% of questions look shaky

    async def lines():
        await asyncio.sleep(DELAY)
        for i in range(10):
            choice = {"delta": {"content": f"word{i} "}, "finish_reason": None}
            choice["logprobs"] = {"content": [{"token": "w", "logprob": logprob}]}
            yield f"data: {json.dumps({'choices': [choice]})}\n\n"
        end = {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        }
        yield f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n"

    return StreamingResponse(lines(), media_type="text/event-stream")


uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="error")
