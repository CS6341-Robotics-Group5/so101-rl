# Side experiment: LLM controller

An LLM drives the arm through tools after seeing one teleoperated demo. Not part of the class proposal. The idea:
[llm-control.md](llm-control.md). Code and results: `oneshot/` (`llm_control.py`, `session.py`, `results.csv`,
`runs/<time>_<model>/` with the log and a captioned video per attempt).

## Status (2026-11-12, new 12 V follower)

| Model (provider) | One tube | Two tubes | Cost |
|---|---|---|---|
| Claude Sonnet 5.5 (claude-on-aws) | 1 / 6 | 0 / 3 | $3.28 |
| Claude Haiku 5.5 (google-vertex/us) | 0 / 1 | 0 / 1 | $0.02 |
| Qwen 3.8 flash / max-prime | too slow (minutes per call) | | |

The tube tilted in the jaws on almost every lift. Cause: after a grasp, each later move re-commanded the jaw to its
measured (stalled) position, so the squeeze stopped. Fixed on 2026-11-12 (tools version 2, so later attempts form a
new comparison set via `setup_id`); not yet re-tested.

## Running a model on all 10 spots

```
cd oneshot
uv run python session.py --model anthropic/claude-sonnet-5.5 --provider claude-on-aws
```

Resumable; Ctrl-C stops an attempt and asks why (safety / stuck in a loop / my setup problem, which isn't counted).
