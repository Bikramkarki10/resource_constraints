import asyncio
import os
import sys
from typing import Any, Dict
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.agent import ReActAgent
from src.budget import BudgetCalculator
from src.llm_clients import build_llm_client, LLMCallError

app = FastAPI(title="Agentic Planner Dashboard")


class ConfigResponse(BaseModel):
    gemini_configured: bool
    ollama_host: str
    default_max_calls: int
    default_max_cost: float


@app.get("/api/config", response_model=ConfigResponse)
def get_config():
    """Return whether providers are configured so the frontend can display warnings."""
    return ConfigResponse(
        gemini_configured=bool(os.environ.get("GEMINI_API_KEY")),
        ollama_host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        default_max_calls=int(os.environ.get("MAX_LLM_CALLS", "10")),
        default_max_cost=float(os.environ.get("MAX_COST_USD", "0.20")),
    )


@app.websocket("/ws/run")
async def websocket_run(websocket: WebSocket):
    await websocket.accept()
    try:
        # Receive configuration from client
        data = await websocket.receive_json()
        task = data.get("task", "").strip()
        provider = data.get("provider", "gemini").strip()
        max_calls = int(data.get("max_calls", 10))
        max_cost = float(data.get("max_cost", 0.20))

        if not task:
            await websocket.send_json({"type": "error", "data": {"reason": "Task prompt cannot be empty."}})
            await websocket.close()
            return

        # Validate configuration and API key
        if provider == "gemini" and not os.environ.get("GEMINI_API_KEY"):
            await websocket.send_json({
                "type": "error",
                "data": {"reason": "GEMINI_API_KEY is not configured in the environment (.env file)."}
            })
            await websocket.close()
            return

        # Initialize LLM client and agent
        try:
            llm_client = build_llm_client(provider)
        except Exception as e:
            await websocket.send_json({
                "type": "error",
                "data": {"reason": f"Failed to initialize client: {str(e)}"}
            })
            await websocket.close()
            return

        budget = BudgetCalculator(max_calls=max_calls, max_cost=max_cost)
        agent = ReActAgent(llm_client=llm_client, budget_enforcer=budget)

        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def sync_callback(event_type: str, event_data: Any):
            # Put the update in the async queue from the worker thread
            loop.call_soon_threadsafe(queue.put_nowait, {"type": event_type, "data": event_data})

        async def run_agent_in_thread():
            try:
                result = await loop.run_in_executor(None, agent.run, task, sync_callback)
                # Send the final result when complete
                loop.call_soon_threadsafe(queue.put_nowait, {
                    "type": "complete_result",
                    "data": result.model_dump()
                })
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, {
                    "type": "error",
                    "data": {"reason": f"Agent loop execution failed: {str(e)}"}
                })
            finally:
                # Put None as sentinel to signal completion
                loop.call_soon_threadsafe(queue.put_nowait, None)

        # Start agent execution in thread pool
        agent_task = asyncio.create_task(run_agent_in_thread())

        # Stream updates from the queue to the client
        while True:
            event = await queue.get()
            if event is None:
                break
            await websocket.send_json(event)

        await agent_task

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "data": {"reason": f"Unexpected websocket error: {str(e)}"}} )
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# Ensure static directory exists
os.makedirs("src/static", exist_ok=True)

# Mount the static files directory at the root
app.mount("/", StaticFiles(directory="src/static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    # Allow running directly: python -m src.web
    uvicorn.run("src.web:app", host="127.0.0.1", port=8000, reload=True)
