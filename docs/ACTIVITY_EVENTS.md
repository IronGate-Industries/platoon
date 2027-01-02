# Agent activity events

Platoon emits structured activity events from `run_agent(..., on_activity=callback)`.
The callback is optional. Observer failures are isolated and never interrupt the task.

Events describe observable execution, not private chain-of-thought. The feed may show
that inference started and finished, how long it took, which tool the model selected,
the tool arguments after display-safe filtering, the tool result, and the final task
status. It must not claim to display hidden model reasoning.

## Event envelope

Every event is a dictionary with:

- `event`: event type
- `time`: Unix timestamp in seconds
- `step`: agent step number when applicable

## Event types

| Event | Additional fields |
| --- | --- |
| `task_started` | `task`, `step_limit` |
| `model_started` | `step` |
| `model_finished` | `step`, `duration`, `response_kind`, optional `requested_tool` |
| `model_failed` | `step`, `duration`, `error` |
| `invalid_response` | `step`, `response` |
| `tool_started` | `step`, `tool`, sanitized `args` |
| `tool_finished` | `step`, `tool`, `duration`, `status`, `result` |
| `task_completed` | `step`, `summary`, `duration` |
| `task_failed` | `reason`, optional `step`, `duration` |
| `task_stopped` | `reason`, `step` |

## Display and privacy rules

- Never label an activity feed as raw thoughts or chain-of-thought.
- Show plans, concise decision summaries, model/tool boundaries, timings, results,
  errors, retries, and approval states when those events exist.
- Tool arguments are filtered: credentials are redacted, typed text and file bodies
  are represented by character counts, and long values are truncated.
- Do not persist raw screenshots, credential values, or full model prompts in the
  activity history.
- Activity is observational. It must never grant permissions or change tool behavior.
