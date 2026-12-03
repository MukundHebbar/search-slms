#!/usr/bin/env python
"""Scripted OpenAI-compatible chat server for the CPU-only runner preflight (no model).

Streams like vLLM 0.32 with --reasoning-parser qwen3: thinking arrives in `delta.reasoning`, the answer
or the <tool_call> in `delta.content`, then a usage chunk. What each call returns is scripted per
question by a scenario (--scenarios JSON: qid -> scenario), keyed by the MOCKQID marker in the question
or the `qid=` tag in the conversation's own earlier search queries:
  forever          always search (exercises the model-call cap and history truncation)
  answer@N         search on calls 1..N-1, answer on call N (reasoning and answer in one message)
  length@N         call N stops on max_tokens mid-reasoning (finish_reason=length)
  noanswer@N       call N ends with reasoning only (finish_reason=stop)
  ctx400@N         call N gets vLLM's context-length 400 error
  toolerr@N        call N searches for RAISE (the mock retriever raises), call N+1 answers
  hang@N           call N searches for HANG (the mock retriever never answers)
  badcall@N        call N emits a tool call without "name" (Qwen-Agent's parser raises)
When the last message is the runner's forced-answer instruction, the reply is the answer, except for the
scenarios forceignore (searches anyway) and forcelength (stops on max_tokens).
Every request is logged (--log, JSONL): the tools offered, whether the newest tool response echoes this
conversation's last query (routing), whether the full question is present, the prompt size in
tokens counting reasoning (as Qwen3.5's chat template renders it within the turn), whether the request is
a forced-answer request, the length of every tool response, and a short hash of every message (to check
that a request extends the previous one unchanged, which is what lets the server reuse its prefix cache).
"""
import argparse
import hashlib
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from qwen_agent.utils.tokenization_qwen import tokenizer

LOCK = threading.Lock()
FIRST_USER: dict = {}
FORCE_MARK = "You have now reached the maximum context length you can handle."
REASONING = ("Let me think about which search to run next and what the evidence so far implies. " * 14).strip()


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(x.get("text", "") for x in content if isinstance(x, dict))
    return ""


def analyse(body: dict, questions: dict) -> dict:  # noqa: ARG001  questions: kept for the log
    msgs = body.get("messages") or []
    texts = [text_of(m.get("content")) for m in msgs]
    system = texts[0] if msgs and msgs[0].get("role") == "system" else ""
    tools = re.findall(r'"name":\s*"([^"]+)"', system.split("<tools>")[-1].split("</tools>")[0]) if "<tools>" in system else []
    qid = None
    m = re.search(r"MOCKQID=(\S+?)\b", " ".join(t for mm, t in zip(msgs, texts) if mm.get("role") == "user"))
    if m:
        qid = m.group(1)
    steps = [(a, int(b)) for t, mm in zip(texts, msgs) if mm.get("role") == "assistant"
             for a, b in re.findall(r"qid=(\S+?) step=(\d+)", t)]
    if steps and qid is None:
        qid = steps[-1][0]
    step = max((b for a, b in steps if a == qid), default=0) + 1
    # routing: the newest tool response must echo the newest search query of this same conversation
    responses = [t for t in texts if "<tool_response>" in t]
    last_q = steps[-1] if steps else None
    routing_ok = None
    raised = bool(re.search(r'"query": "RAISE', " ".join(texts[-3:])))  # a failed search has no echo
    if last_q and responses and not raised:
        echo = re.findall(r"ECHO qid=(\S+?) step=(\d+)", responses[-1].split("<tool_response>")[-1])
        routing_ok = bool(echo) and all((a, int(b)) == last_q for a, b in echo)
    # the full first user message (question in the task template), as sent on this conversation's first call
    user_texts = [t for mm, t in zip(msgs, texts) if mm.get("role") == "user"]
    with LOCK:
        if step == 1 and qid is not None and user_texts:
            FIRST_USER.setdefault(qid, user_texts[0])
        full_q = FIRST_USER.get(qid)
    question_present = full_q is not None and any(full_q in t for t in user_texts)
    content_tokens = sum(tokenizer.count_tokens(t) for t in texts)
    reasoning_tokens = sum(tokenizer.count_tokens(m.get("reasoning_content") or "") for m in msgs)
    blocks = [b for t in texts for b in re.findall(r"<tool_response>\n?(.*?)\n?</tool_response>", t, re.S)]
    sig = [hashlib.sha1(json.dumps([m.get("role"), t, m.get("reasoning_content") or ""]).encode()).hexdigest()[:10]
           for m, t in zip(msgs, texts)]
    return {"qid": qid, "step": step, "n_messages": len(msgs), "tools_offered": tools,
            "n_tool_responses": len(responses), "routing_ok": routing_ok, "question_present": question_present,
            "content_tokens": content_tokens, "reasoning_tokens": reasoning_tokens,
            "prompt_tokens_est": content_tokens + reasoning_tokens,
            "forced": bool(msgs) and msgs[-1].get("role") == "user" and FORCE_MARK in texts[-1],
            "force_text_in_tool_response": any(FORCE_MARK in b for b in blocks),
            "tool_response_chars": [len(b) for b in blocks],
            "msg_sig": sig}


def plan(scenario: str, step: int, qid: str, forced: bool = False):
    """-> (kind, reasoning, content, finish_reason)"""
    name, _, n = scenario.partition("@")
    n = int(n or 0)
    search = lambda q: ("tool", REASONING, '<tool_call>\n{"name": "search-server-search", "arguments": {"query": "'
                        + q + f' qid={qid} step={step}"}}}}\n</tool_call>', "stop")
    answer = ("answer", REASONING + " I am confident now.",
              f"Explanation: The mock evidence says so [101].\nExact Answer: ANSWER-{qid}\nConfidence: 77%", "stop")
    if forced:
        if name == "forceignore":
            return search("ignoring the instruction")
        if name == "forcelength":
            return ("length", REASONING * 3, "", "length")
        return answer
    if name == "forever":
        return search("mock query")
    if name == "answer":
        return answer if step >= n else search("mock query")
    if name == "length" and step >= n:
        return ("length", REASONING * 3, "", "length")
    if name == "noanswer" and step >= n:
        return ("noanswer", REASONING, "", "stop")
    if name == "ctx400" and step >= n:
        return ("ctx400", "", "", None)
    if name == "toolerr":
        return search("RAISE") if step == n else answer if step > n else search("mock query")
    if name == "badcall" and step >= n:  # a tool call without "name": Qwen-Agent's parser raises KeyError
        return ("badcall", REASONING, '<tool_call>\n{"arguments": {"query": "no name qid=' + qid + f' step={step}"}}}}\n</tool_call>', "stop")
    if name == "hang" and step >= n:
        return search("HANG")
    return search("mock query")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._json(200, {})
        return self._json(200, {"object": "list", "data": [{"id": self.server.model, "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        info = analyse(body, self.server.questions)
        scenario = self.server.scenarios.get(info["qid"], "forever")
        kind, reasoning, content, finish = plan(scenario, info["step"], info["qid"], info["forced"])
        rec = {"t": time.time(), "port": self.server.server_port, "scenario": scenario, "kind": kind,
               "max_tokens": body.get("max_tokens"), "stream": bool(body.get("stream")), **info}
        with LOCK:
            self.server.log.write(json.dumps(rec) + "\n")
            self.server.log.flush()
        if kind == "ctx400":
            n = info["prompt_tokens_est"] + 121073
            return self._json(400, {"object": "error", "type": "BadRequestError", "param": None, "code": 400,
                                    "message": f"This model's maximum context length is 131072 tokens. However, you "
                                               f"requested 10000 output tokens and your prompt contains at least {n} "
                                               f"input tokens, for a total of at least {n + 10000} tokens."})
        time.sleep(self.server.delay)
        rid, created, model = f"chatcmpl-{uuid.uuid4().hex}", int(time.time()), body.get("model")
        usage = {"prompt_tokens": info["prompt_tokens_est"],
                 "completion_tokens": tokenizer.count_tokens(reasoning + content),
                 "total_tokens": info["prompt_tokens_est"] + tokenizer.count_tokens(reasoning + content),
                 "prompt_tokens_details": {"cached_tokens": 0}}
        if not body.get("stream"):
            return self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": model,
                                    "choices": [{"index": 0, "finish_reason": finish, "message": {
                                        "role": "assistant", "content": content, "reasoning": reasoning}}],
                                    "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(delta, fin=None, use=None):
            ch = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                  "choices": [] if use else [{"index": 0, "delta": delta, "finish_reason": fin}]}
            if use:
                ch["usage"] = use
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            self.wfile.flush()

        send({"role": "assistant", "content": ""})
        for i in range(0, len(reasoning), 400):
            send({"reasoning": reasoning[i:i + 400]})
        for i in range(0, len(content), 400):
            send({"content": content[i:i + 400]})
        send({}, fin=finish)
        send({}, use=usage)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ports", required=True, help="comma-separated, one server thread per port")
    ap.add_argument("--scenarios", required=True, help="JSON file: qid -> scenario")
    ap.add_argument("--queries", required=True, help="the TSV the driver reads (to check the question survives)")
    ap.add_argument("--log", required=True)
    ap.add_argument("--model", default="mock/model")
    ap.add_argument("--delay", type=float, default=0.02)
    args = ap.parse_args()
    scenarios = json.load(open(args.scenarios))
    questions = {}
    for line in open(args.queries, encoding="utf-8"):
        qid, q = line.rstrip("\n").split("\t", 1)
        questions[qid] = q.strip()
    log = open(args.log, "a", encoding="utf-8")
    servers = []
    for p in args.ports.split(","):
        s = ThreadingHTTPServer(("127.0.0.1", int(p)), Handler)
        s.daemon_threads = True
        s.scenarios, s.questions, s.log, s.model, s.delay = scenarios, questions, log, args.model, args.delay
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
    print(f"mock LLM on ports {args.ports}", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
