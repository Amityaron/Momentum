"""Dependency order and fail-fast execution, without feature calculations or I/O."""
from dataclasses import dataclass
from time import perf_counter
from typing import Callable


@dataclass(frozen=True)
class PipelineStep:
    name: str
    dependencies: tuple[str, ...] = ()


class PipelineFailure(RuntimeError):
    """A failed step with its completed predecessors retained for inspection."""

    def __init__(self, step: str, records: list[dict], cause: Exception):
        self.step = step
        self.records = records
        super().__init__(f"Pipeline step {step} failed: {type(cause).__name__}: {cause}")


def pipeline_plan(stage_source: str, offline_y: bool = False) -> tuple[PipelineStep, ...]:
    if stage_source not in {"computed", "reference"}:
        raise ValueError("Pipeline Stage source must be computed or reference")
    if type(offline_y) is not bool:
        raise ValueError("offline_y must be a boolean")
    steps = [PipelineStep("book-stage")] if stage_source == "computed" else []
    steps.append(PipelineStep("minute-features"))
    steps.append(PipelineStep("stage-matcher", ("book-stage", "minute-features") if stage_source == "computed" else ("minute-features",)))
    if offline_y:
        steps.append(PipelineStep("generate-y", ("stage-matcher",)))
    steps.append(PipelineStep("outliers", ("generate-y" if offline_y else "stage-matcher",)))
    return tuple(steps)


def execute_pipeline(steps: tuple[PipelineStep, ...], run_step: Callable, emit: Callable | None = None) -> tuple[dict, list[dict]]:
    """Validate the complete plan before executing any callback."""
    seen = set()
    for step in steps:
        if not step.name or step.name in seen or not set(step.dependencies) <= seen:
            raise ValueError(f"Invalid dependency order or duplicate step: {step.name}")
        seen.add(step.name)
    results, records = {}, []
    for step in steps:
        started = perf_counter()
        if emit:
            emit("Step started", step=step.name)
        try:
            result = run_step(step.name, results)
            if not isinstance(result, dict):
                raise ValueError("Stage adapter must return an artifact manifest")
            results[step.name] = result
            record = {"step": step.name, "status": "COMPLETED", "run_id": result.get("run_id"), "manifest_path": result.get("manifest_path"), "output_rows": result.get("output_rows"), "duration_seconds": perf_counter() - started}
            records.append(record)
            if emit:
                emit("Step completed", **record)
        except Exception as exc:
            records.append({"step": step.name, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}", "duration_seconds": perf_counter() - started})
            if emit:
                emit("Step failed", **records[-1])
            raise PipelineFailure(step.name, records, exc) from exc
    return results, records
