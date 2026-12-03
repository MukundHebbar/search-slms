# Debug only: log every chat.completions request and response to $OPENAI_DUMP (JSONL).
import json, os
try:
    from openai.resources.chat import completions as _c
    _orig = _c.Completions.create
    def _create(self, *a, **kw):
        resp = _orig(self, *a, **kw)
        try:
            m = resp.choices[0].message
            rec = {"request": {k: v for k, v in kw.items() if k != "timeout"},
                   "content": m.content, "reasoning": getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None),
                   "tool_calls": [tc.model_dump() for tc in (m.tool_calls or [])],
                   "finish": resp.choices[0].finish_reason, "stop_reason": getattr(resp.choices[0], "stop_reason", None)}
            with open(os.environ["OPENAI_DUMP"], "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception as e:
            print("[dumphook]", e)
        return resp
    _c.Completions.create = _create
except Exception as e:
    print("[dumphook] not installed:", e)
