from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from env.environment import IntegrityOpsEnv
from env.grader import grade_episode
from env.models import ModerationAction, QueueObservation, StepResultModel, EnvironmentState
from typing import Optional


app = FastAPI(
    title="Meta IntegrityOps Env",
    description="A queue-based content moderation operations environment.",
    version="0.1.0",
)

ENV = IntegrityOpsEnv()


class ResetRequest(BaseModel):
    task_id: Optional[str] = Field(default="easy_obvious_violation")


class StateResponse(BaseModel):
    state: EnvironmentState
    grade: dict | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "env": "meta-integrityops-env"}


@app.get("/tasks")
def tasks() -> dict:
    return {"tasks": ENV.available_tasks}


@app.post("/reset", response_model=QueueObservation)
def reset(request: Optional[ResetRequest] = None) -> QueueObservation:
    try:
        task_id = "easy_obvious_violation"
        if request is not None and request.task_id:
            task_id = request.task_id
        return ENV.reset(task_id=task_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/step", response_model=StepResultModel)
def step(action: ModerationAction) -> StepResultModel:
    try:
        result = ENV.step(action)
        if result.done:
            final_grade = grade_episode(ENV.state())
            result.info["final_grade"] = final_grade
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/state", response_model=StateResponse)
def state() -> StateResponse:
    try:
        current_state = ENV.state()
        grade = grade_episode(current_state) if current_state.done else None
        return StateResponse(state=current_state, grade=grade)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    
import uvicorn


def main():
    uvicorn.run("server.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()