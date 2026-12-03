#!/usr/bin/env python
"""Concurrent BrowseComp-Plus answering driver around the upstream Qwen-Agent client.

The upstream search_agent/qwen_client.py answers one question at a time. This driver runs up to
--concurrency trajectories at once. Each trajectory keeps its own conversation state and stays on
one vLLM server, so prefix caching works across its turns. Agent behaviour is the upstream one
(init_qwen_agent, build_messages, Qwen-Agent 0.0.27 unmodified, including its 58,000-token input
truncation). The model-call cap is Qwen-Agent's own setting, QWEN_AGENT_MAX_LLM_CALL_PER_RUN (default 20),
set in the environment; --max-llm-calls only asserts that it took effect.
Optional token limit with a forced final answer (--force-answer-tokens N, run r8 on): the scheme of
BrowseComp-Plus's Tongyi client (search_agent/tongyi_utils/react_agent.py, 108K there). Qwen-Agent's input
trimming is switched off with its own setting, QWEN_AGENT_DEFAULT_MAX_INPUT_TOKENS=0 (the driver refuses to
start otherwise), so the conversation is never cut: the question, the answer-format instructions, every
search result and all reasoning stay as they were. After each completed search step the driver estimates
the next prompt (the last call's prompt + its output + the new results, in tokens); once that reaches N it
stops Qwen-Agent's loop and makes one more call the way the loop would have (the agent's own _call_llm, same
system prompt and tool list), except that, as in the Tongyi client, the newest search result is replaced by
its instruction (stop searching and answer, here in the task's format) as a user message. A tool call in
that reply is not executed. (r8 appended the instruction inside the newest search result, r9 added it as a
user message after that result; the 4B ignored it in 4 of 5 and 9 of 14 forced calls. From r10 the
procedure follows the Tongyi client: the instruction takes the newest result's place.)
Tools: the upstream query template decides them (--query-template). QUERY_TEMPLATE_NO_GET_DOCUMENT (default,
runs up to r10) offers search only; QUERY_TEMPLATE (r11) also offers upstream's get_document, which returns
a document's full text, uncut (the retriever must be started with --get-document). The driver refuses to start
unless the registered tools are exactly the template's. A get_document result counts toward the token limit
like a search result, so a long document can trigger the forced answer, and then it is the result withheld.
Additions:
  * Explicit sampling (spec): top_k=20, min_p=0, presence/frequency penalties 0, repetition 1.0.
  * Writer fix: the pinned _persist_response drops the answer of a message that carries both
    reasoning_content and content (it records the reasoning and skips the rest, yet marks the run
    completed). Messages are split into reasoning-only + content-only before it runs. With function
    calling on, Qwen-Agent already splits them, so this is normally a no-op; each record notes
    whether the unfixed writer would have produced a different record.
  * Two hooks, as in run r6: the OpenAI client's create (timing, usage, raw text, and what history each
    request carries; also maps vLLM 0.32's `reasoning` delta field to the `reasoning_content` that
    Qwen-Agent 0.0.27 reads) and Qwen-Agent's tool call (timing, docids, and a timeout for hung MCP requests).

Outputs in --out:
  trajectories/run_<qid>.json  upstream record format, one per question (what evaluate_run.py reads)
  raw/run_<qid>.a<N>.json.gz   per attempt: the exact message list given to the writer, and each call's
                               streamed reasoning and content text with its finish reason
  calls.jsonl       one line per LLM call: server, timing, usage, finish reason, history truncation
  tools.jsonl       one line per tool call: timing, query, result docids, errors
  questions.jsonl   one line per attempt: end_reason, timing, model, search and get_document call counts, tokens
  run_config.json   every setting that shapes the run
  summary.json      throughput, latency percentiles, token and call statistics, end reasons
Resumable: questions with an existing trajectories/run_<qid>.json are skipped.
"""
import argparse
import copy
import csv
import gzip
import json
import os
import platform
import queue
import re
import shutil
import signal
import statistics
import sys
import threading
import time
import traceback
from importlib import metadata
from pathlib import Path

REPO = Path(os.environ["BCP_REPO"])
sys.path.insert(0, str(REPO / "search_agent"))

import openai  # noqa: E402
import qwen_client  # noqa: E402  upstream: init_qwen_agent, build_messages, _persist_response
from openai.resources.chat.completions import Completions  # noqa: E402
from qwen_agent import settings as qa_settings  # noqa: E402
from qwen_agent.agents import fncall_agent as qa_fncall  # noqa: E402
from qwen_agent.agents.fncall_agent import FnCallAgent  # noqa: E402
from qwen_agent.llm import base as qa_base  # noqa: E402  the input-trimming limit Qwen-Agent's chat() uses
from qwen_agent.llm.schema import ASSISTANT, FUNCTION, SYSTEM, Message  # noqa: E402
from qwen_agent.utils.tokenization_qwen import tokenizer as qa_tokenizer  # noqa: E402
from qwen_agent.utils.utils import has_chinese_messages  # noqa: E402

TLS = threading.local()
WLOCK = threading.Lock()
CALL_TIMEOUT_S = 3600  # one LLM call; the openai default of 600 s would retry slow long generations
TOOL_TIMEOUT_S = float(os.environ.get("BCP_TOOL_TIMEOUT_S", 300))  # one search; normally < 3 s
SPEC_SAMPLING = {"presence_penalty": 0.0, "frequency_penalty": 0.0}
SPEC_EXTRA_BODY = {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}
# Tools each upstream query template tells the model to use (its text names them); exactly these must be registered
TEMPLATE_TOOLS = {"QUERY_TEMPLATE_NO_GET_DOCUMENT": {"search-server-search"},
                  "QUERY_TEMPLATE": {"search-server-search", "search-server-get_document"}}
CAP = qa_fncall.MAX_LLM_CALL_PER_RUN  # read by Qwen-Agent from QWEN_AGENT_MAX_LLM_CALL_PER_RUN at import
CTX_ERR = re.compile(r"maximum context length|maximum model length|max_model_len|context length is|"
                     r"longer than the maximum|is too large", re.I)
# Forced final answer: the Tongyi client's instruction, with the task's own answer format in place of its tags
FORCE_MARK = "You have now reached the maximum context length you can handle."
FORCE_LEAD = (FORCE_MARK + " You should stop making tool calls and, based on all the information above, think "
              "again and provide what you consider the most likely answer in the following format:")
FORMAT_SPLIT = "Your response should be in the following format:"


def tool_kind(name: str) -> str:
    """'search-server-get_document' -> 'get_document', the name the upstream writer records."""
    return re.sub(r"^search-server-", "", name or "")


def force_text(first_user_message: str) -> str:
    fmt = first_user_message.partition(FORMAT_SPLIT)[2].strip()
    return f"{FORCE_LEAD}\n{fmt}" if fmt else FORCE_LEAD.rsplit(" in the following format:", 1)[0] + "."


class Writers:
    def __init__(self, out: Path, suffix: str = ""):
        self.files = {n: open(out / f"{n}{suffix}.jsonl", "a", buffering=1, encoding="utf-8")
                      for n in ("calls", "tools", "questions")}

    def write(self, name: str, rec: dict) -> None:
        line = json.dumps(rec, default=str)
        with WLOCK:
            self.files[name].write(line + "\n")


W: Writers  # set in main


class Ctx:
    """Per-attempt state, reachable from the patched hooks through a thread-local."""

    def __init__(self, qid: str, attempt: int, server: str, question: str):
        self.qid, self.attempt, self.server, self.question = qid, attempt, server, question
        self.calls: list[dict] = []
        self.tools: list[dict] = []
        self.raw_calls: list[dict] = []
        self.inflight = None  # (rec, reasoning parts, content parts) of a call still streaming
        self.response: list = []  # the trajectory so far (kept here so an exception does not lose it)
        self.forced = None  # set when the token limit stopped the loop: at_call, est_prompt_tokens,
        # withheld_results/_tokens (the newest results, replaced by the instruction), outcome


# ---------------------------------------------------------------- instrumentation (no behaviour change)
_orig_create = Completions.create


def _usage(u):
    return u.model_dump() if u is not None else None


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join((x.get("text") or "") for x in content if isinstance(x, dict))
    return ""


TOOL_RESPONSE = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)


def _request_history(messages: list, ctx: Ctx) -> dict:
    """What Qwen-Agent actually sent, against what the trajectory produced so far. Its 58,000-token input
    limit (counted on message text, not reasoning) shortens or drops older tool results and can cut the
    question; this is read off the outgoing request, so the library itself is left untouched."""
    texts = [_text_of(m.get("content")) for m in messages]
    sent = [b for t in texts for b in TOOL_RESPONSE.findall(t)]
    produced = [t.get("out_chars") or 0 for t in ctx.tools]
    withheld = (ctx.forced or {}).get("withheld_results") or 0  # forced call: the newest results, replaced on purpose
    produced = produced[:len(produced) - withheld]
    cut = sum(1 for b, n in zip(reversed(sent), reversed(produced)) if len(b) < n)  # newest-aligned
    q_ok = any(ctx.question in t for m, t in zip(messages, texts) if m.get("role") == "user")
    return {"tool_responses_sent": len(sent), "tool_responses_produced": len(produced), "tool_responses_withheld": withheld,
            "tool_responses_cut": cut, "tool_chars_sent": sum(map(len, sent)), "tool_chars_produced": sum(produced),
            "reasoning_chars_sent": sum(len(m.get("reasoning_content") or "") for m in messages),
            "question_intact": q_ok,
            "truncated": cut > 0 or len(sent) < len(produced) or not q_ok}


def _create(self, *args, **kwargs):
    ctx = getattr(TLS, "ctx", None)
    rec = {"qid": ctx.qid if ctx else None, "attempt": ctx.attempt if ctx else None,
           "call": len(ctx.calls) + 1 if ctx else None, "server": str(self._client.base_url),
           "seed": kwargs.get("seed"), "max_tokens": kwargs.get("max_tokens"),
           "n_messages": len(kwargs.get("messages") or []), "t_start": time.time()}
    if ctx is not None:
        try:
            rec["hist"] = _request_history(kwargs.get("messages") or [], ctx)
        except Exception as e:  # noqa: BLE001  instrumentation must never change behaviour
            rec["hist"] = {"stats_error": repr(e)}
    kwargs["timeout"] = CALL_TIMEOUT_S
    stream = bool(kwargs.get("stream"))
    if stream:
        kwargs["stream_options"] = {"include_usage": True}
    try:
        resp = _orig_create(self, *args, **kwargs)
    except Exception as e:  # noqa: BLE001
        rec.update(t_end=time.time(), error=repr(e)[:2000])
        _emit_call(rec, ctx, None, None)
        raise
    if not stream:
        ch = resp.choices[0] if resp.choices else None
        rec.update(t_end=time.time(), finish_reason=getattr(ch, "finish_reason", None), usage=_usage(resp.usage))
        msg = getattr(ch, "message", None)
        _emit_call(rec, ctx, getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None),
                   getattr(msg, "content", None))
        return resp
    return _wrap_stream(resp, rec, ctx)


def _wrap_stream(stream, rec, ctx):
    first = finish = usage = None
    rtext, ctext = [], []
    if ctx is not None:
        ctx.inflight = (rec, rtext, ctext)
    try:
        for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = _usage(chunk.usage)
            if not chunk.choices:
                continue  # usage-only chunk; Qwen-Agent ignores these anyway
            ch = chunk.choices[0]
            d = ch.delta
            r = getattr(d, "reasoning_content", None)
            if not r:
                r = getattr(d, "reasoning", None)
                if r:
                    try:
                        d.reasoning_content = r
                    except Exception:  # noqa: BLE001
                        d.__dict__["reasoning_content"] = r
            if r:
                rtext.append(r)
            if d.content:
                ctext.append(d.content)
            if first is None and (r or d.content):
                first = time.time()
            if ch.finish_reason:
                finish = ch.finish_reason
            yield chunk
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[:2000]
        raise
    finally:
        r, c = "".join(rtext), "".join(ctext)
        if ctx is not None and ctx.inflight is not None and ctx.inflight[0] is rec:
            ctx.inflight = None
        rec.update(t_first=first, t_end=time.time(), finish_reason=finish, usage=usage,
                   reasoning_chars=len(r), content_chars=len(c), tool_call_in_content="<tool_call>" in c)
        _emit_call(rec, ctx, r, c)


def _emit_call(rec, ctx, reasoning, content):
    if ctx is not None:
        ctx.calls.append(rec)
        ctx.raw_calls.append({"call": rec["call"], "finish_reason": rec.get("finish_reason"),
                              "error": rec.get("error"), "reasoning": reasoning, "content": content})
    W.write("calls", rec)


Completions.create = _create

_orig_call_tool = FnCallAgent._call_tool


def _docids(out):
    try:
        parsed = json.loads(out) if isinstance(out, str) else out
        if isinstance(parsed, list):
            return [str(x["docid"]) for x in parsed if isinstance(x, dict) and "docid" in x]
        if isinstance(parsed, dict) and "docid" in parsed:  # get_document: one document
            return [str(parsed["docid"])]
    except Exception:  # noqa: BLE001
        pass
    return re.findall(r'"docid"\s*:\s*"?([^",}\s]+)', out if isinstance(out, str) else "")


class ToolTimeout(TimeoutError):
    """A tool call that never returned. Seen once in ~3,300 searches (2026-11-30): the MCP 1.9.4 SSE client
    logged 'Error in post_writer' and the request was never delivered, so Qwen-Agent waited forever."""


def _call_tool(self, tool_name, tool_args="{}", **kwargs):
    ctx = getattr(TLS, "ctx", None)
    rec = {"qid": ctx.qid if ctx else None, "attempt": ctx.attempt if ctx else None,
           "idx": len(ctx.tools) + 1 if ctx else None, "after_call": len(ctx.calls) if ctx else None,
           "tool": tool_name, "args": tool_args if isinstance(tool_args, str) else json.dumps(tool_args),
           "t_start": time.time()}
    out = None
    box = {}

    def target():
        try:
            box["out"] = _orig_call_tool(self, tool_name, tool_args, **kwargs)
        except BaseException as e:  # noqa: BLE001
            box["err"] = e

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(TOOL_TIMEOUT_S)
    try:
        if th.is_alive():  # raised outside Qwen-Agent's own error handling: an infrastructure error, retried
            raise ToolTimeout(f"{tool_name} did not return within {TOOL_TIMEOUT_S:.0f}s (MCP transport hang)")
        if "err" in box:
            raise box["err"]
        out = box["out"]
        return out
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)
        raise
    finally:
        rec["t_end"] = time.time()
        text = out if isinstance(out, str) else json.dumps(out, default=str) if out is not None else ""
        rec["out_chars"] = len(text)
        rec["docids"] = _docids(text)
        head = text[:200].lower()
        # Qwen-Agent turns tool exceptions and unknown tool names into text fed back to the model
        if (text.startswith("An error occurred when calling tool") or "does not exists" in head
                or "error executing tool" in head or "error calling tool" in head or "reconnect" in head):
            rec["tool_error_text"] = text[:500]
        if ctx is not None:
            ctx.tools.append(rec)
        W.write("tools", rec)


FnCallAgent._call_tool = _call_tool


# ---------------------------------------------------------------- writer (upstream, with the reasoning+answer fix)
def _split_reasoning(response: list) -> list:
    """Give the upstream writer reasoning and answer/tool call as separate messages, as Qwen-Agent does."""
    out = []
    for m in response:
        r = m.get("reasoning_content")
        has_rest = (isinstance(m.get("content"), str) and m["content"].strip()) or m.get("function_call")
        if m.get("role") == ASSISTANT and isinstance(r, str) and r.strip() and has_rest:
            out.append({**m, "content": "", "function_call": None, "reasoning_content": r})
            out.append({**m, "reasoning_content": ""})
        else:
            out.append(m)
    return out


def _upstream_record(response: list, request_config: dict, qid: str, tmp: Path) -> dict:
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    qwen_client._persist_response(str(tmp), request_config, response, query_id=qid)
    (src,) = list(tmp.glob("run_*.json"))
    rec = json.loads(src.read_text(encoding="utf-8"))
    shutil.rmtree(tmp, ignore_errors=True)
    return rec


def persist(traj_dir: Path, request_config: dict, response: list, qid: str, err) -> dict:
    """Upstream record builder on the split messages, written as run_<qid>.json (upstream names files
    by second, which collides). Also records whether the unfixed writer would have differed."""
    tmp = traj_dir.parent / ".tmp" / qid
    rec = _upstream_record(_split_reasoning(response), request_config, qid, tmp)
    unfixed = _upstream_record(response, request_config, qid, tmp)
    rec["metadata"]["output_dir"] = str(traj_dir)
    unfixed["metadata"]["output_dir"] = str(traj_dir)
    rec["metadata"]["writer"] = "upstream _persist_response on reasoning-split messages"
    rec["metadata"]["unfixed_writer_differs"] = rec["result"] != unfixed["result"] or rec["status"] != unfixed["status"]
    if err is not None:
        rec["status"] = "incomplete"
        rec["error"] = repr(err)[:2000]
    last = response[-1] if response else {}
    final_text = str(last.get("content") or "").strip() if last.get("role") == ASSISTANT else ""
    saved = rec["result"][-1]["output"] if rec["result"] and rec["result"][-1]["type"] == "output_text" else ""
    # the evaluator judges result[-1].output when it is output_text; it must be the model's final text
    rec["metadata"]["writer_check"] = ("ok" if rec["status"] != "completed" or saved == final_text
                                       else "MISMATCH")
    final = traj_dir / f"run_{qid}.json"
    part = traj_dir / f".run_{qid}.json.part"
    part.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    os.replace(part, final)
    return rec


def save_raw(raw_dir: Path, qid: str, attempt: int, response: list, ctx: Ctx, err) -> None:
    path = raw_dir / f"run_{qid}.a{attempt}.json.gz"
    calls = list(ctx.raw_calls)
    if ctx.inflight is not None:  # the stream was abandoned mid-call (e.g. Qwen-Agent's parser raised)
        rec, r, c = ctx.inflight
        calls.append({"call": rec["call"], "finish_reason": None, "partial": True,
                      "reasoning": "".join(r), "content": "".join(c)})
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump({"qid": qid, "attempt": attempt, "error": repr(err)[:2000] if err is not None else None,
                   "response": response, "calls": calls}, f, default=str)


# ---------------------------------------------------------------- driver
def is_infra_error(err: BaseException) -> bool:
    """Server or transport failures, retried. Agent-level failures (context, parsing) are not."""
    inner = getattr(err, "exception", None) or err.__cause__ or err
    infra = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError,
             ConnectionError, TimeoutError)
    return isinstance(err, infra) or isinstance(inner, infra)


def end_reason(err, rec, ctx: Ctx, cap: int) -> str:
    """Why this attempt ended. One of: final_answer, forced_answer, forced_no_answer (the token limit was
    reached; the forced call gave an answer / did not), call_cap, output_truncated, no_answer,
    server_context_error, client_context_error, tool_error, tool_call_parse_error, infra_error, agent_error."""
    if err is not None:
        inner = getattr(err, "exception", None)
        text = f"{err!r} {inner!r} {err.__cause__!r}"
        if isinstance(err, ToolTimeout) or isinstance(inner, ToolTimeout):
            return "tool_error"
        if any("fncall_prompt" in fr.filename for fr in traceback.extract_tb(err.__traceback__)):
            return "tool_call_parse_error"  # Qwen-Agent's parser raised on the model's (partial) tool call
        if CTX_ERR.search(text):
            return "client_context_error" if "after keeping only the system message" in text else "server_context_error"
        return "infra_error" if is_infra_error(err) else "agent_error"
    if ctx.forced is not None:
        ok = rec is not None and rec["status"] == "completed" and ctx.forced.get("outcome") == "answer"
        return "forced_answer" if ok else "forced_no_answer"
    if rec is not None and rec["status"] == "completed":
        return "final_answer"
    last = ctx.calls[-1] if ctx.calls else {}
    if last.get("finish_reason") == "length":
        return "output_truncated"   # the last call ran out of max_tokens before answering or calling a tool
    if len(ctx.calls) >= cap:
        return "call_cap"           # the last allowed call was a tool call
    return "no_answer"              # stopped without a tool call or answer text


def make_bot(args, server, mcp_url):
    bot = qwen_client.init_qwen_agent(model=args.model, model_server=server, mcp_url=mcp_url,
                                      max_tokens=args.max_tokens)
    cfg = bot.llm.generate_cfg
    cfg.update(SPEC_SAMPLING)
    cfg.setdefault("extra_body", {}).update(SPEC_EXTRA_BODY)
    return bot


# ---------------------------------------------------------------- token limit with a forced final answer
def _trailing_results(response: list) -> list:
    i = len(response)
    while i > 0 and response[i - 1].get("role") == FUNCTION:
        i -= 1
    return response[i:]


def _step_complete(response: list) -> bool:
    """True right after the last tool result of a model call is added, i.e. just before Qwen-Agent's
    loop would make its next model call."""
    results = _trailing_results(response)
    if not results:
        return False
    i, n_calls = len(response) - len(results), 0
    while i > 0 and response[i - 1].get("role") == ASSISTANT:
        n_calls += bool(response[i - 1].get("function_call"))
        i -= 1
    return n_calls == len(results)


def _next_prompt_tokens(ctx: Ctx, messages: list, response: list) -> int:
    """Size of the next prompt: the last call's prompt and output as the server counted them, plus the new
    search results (Qwen-Agent's tokenizer, 12 tokens for the <tool_response> wrapper each)."""
    new = sum(qa_tokenizer.count_tokens(_text_of(m.get("content"))) + 12 for m in _trailing_results(response))
    u = (ctx.calls[-1].get("usage") or {}) if ctx.calls else {}
    if u.get("prompt_tokens"):
        return u["prompt_tokens"] + (u.get("completion_tokens") or 0) + new
    return 1000 + sum(qa_tokenizer.count_tokens(_text_of(m.get("content")) + (m.get("reasoning_content") or ""))
                      for m in messages + response)  # no usage recorded: count the whole conversation


def _force_answer(bot, messages: list, response: list, ctx: Ctx, text: str) -> None:
    """The model call Qwen-Agent's loop would have made next (same system prompt, tool list and history),
    except that, as in the Tongyi client, the newest search result is replaced by `text`, a user message:
    the model sees its last search request followed by the instruction. Only that result is left out; the
    question and every earlier result are sent unchanged. As a user turn, the chat template drops earlier
    reasoning from this one prompt, so the server re-reads it once. The reply ends the trajectory; a tool
    call in it is not executed. The writer still gets the withheld result (the search ran and returned it,
    and the Tongyi client counts its docids too), followed by the instruction and the reply."""
    withheld = _trailing_results(response)
    sent = copy.deepcopy(response[:len(response) - len(withheld)]) + [{"role": "user", "content": text}]
    ctx.forced["withheld_results"] = len(withheld)
    ctx.forced["withheld_tokens"] = sum(qa_tokenizer.count_tokens(_text_of(m.get("content"))) + 12 for m in withheld)
    hist = copy.deepcopy(response) + [{"role": "user", "content": text}]
    lang = "zh" if has_chinese_messages([Message(**m) for m in messages]) else "en"  # as Agent.run decides
    msgs = [Message(**m) for m in messages + sent]
    if bot.system_message:  # as Agent.run does before handing the messages to the loop
        msgs.insert(0, Message(role=SYSTEM, content=bot.system_message))
    ctx.response = hist
    out = []
    for out in bot._call_llm(messages=msgs, functions=[f.function for f in bot.function_map.values()],
                             extra_generate_cfg={"lang": lang}):
        ctx.response = hist + [m.model_dump() for m in out]
    last = ctx.response[-1] if out else {}
    ctx.forced["outcome"] = ("tool_call" if any(m.function_call for m in out) else
                             "answer" if last.get("role") == ASSISTANT and str(last.get("content") or "").strip() else
                             "output_truncated" if (ctx.calls[-1] if ctx.calls else {}).get("finish_reason") == "length"
                             else "no_answer")


def run_agent(bot, messages: list, ctx: Ctx, limit: int, text: str) -> None:
    """Qwen-Agent's own loop (bot.run). With limit > 0: once a search step is complete and the next prompt
    would reach `limit` tokens, the loop is stopped before that call and _force_answer makes it instead."""
    gen = bot.run(messages=messages)
    try:
        for chunk in gen:
            ctx.response = chunk
            if limit and len(ctx.calls) < CAP and _step_complete(chunk):
                est = _next_prompt_tokens(ctx, messages, chunk)
                if est >= limit:
                    ctx.forced = {"at_call": len(ctx.calls) + 1, "est_prompt_tokens": est}
                    break
    finally:
        gen.close()
    if ctx.forced is not None:
        _force_answer(bot, messages, ctx.response, ctx, text)


def run_question(bot, server, mcp_url, qid, qtext, args, traj_dir, wid):
    """Returns the bot to use next (a fresh one after an infrastructure error, whose MCP session may be broken)."""
    for attempt in range(1, args.max_attempts + 1):
        if attempt > 1:
            bot = make_bot(args, server, mcp_url)
        messages = qwen_client.build_messages(query=qtext, system_prompt=None, query_template=args.query_template)
        ctx = Ctx(qid, attempt, server, messages[-1]["content"])
        TLS.ctx = ctx
        request_config = {"model": args.model, "model_server": server, "max_tokens": args.max_tokens,
                          "mcp_url": mcp_url, "messages": messages, "query_template": args.query_template}
        t0, err = time.time(), None
        try:
            run_agent(bot, messages, ctx, args.force_answer_tokens, force_text(messages[-1]["content"]))
        except Exception as e:  # noqa: BLE001
            err = e
            traceback.print_exc()
        response = ctx.response
        t1 = time.time()
        TLS.ctx = None
        retry = err is not None and is_infra_error(err) and attempt < args.max_attempts
        save_raw(traj_dir.parent / "raw", qid, attempt, copy.deepcopy(response), ctx, err)
        rec = None if retry else persist(traj_dir, request_config, response, qid, err)
        usage = [c.get("usage") or {} for c in ctx.calls]
        hist = [c["hist"] for c in ctx.calls if c.get("hist")]
        q = {
            "qid": qid, "attempt": attempt, "worker": wid, "server": server, "mcp_url": mcp_url,
            "t_start": t0, "t_end": t1, "latency_s": t1 - t0,
            "status": ("infra_error_retrying" if retry else
                       "infra_error" if err is not None and is_infra_error(err) else
                       "agent_error" if err is not None else rec["status"]),
            "end_reason": end_reason(err, rec, ctx, CAP),
            "error": repr(err)[:2000] if err is not None else None,
            "max_llm_calls": CAP,
            "n_llm_calls": len(ctx.calls), "n_tool_calls": len(ctx.tools),
            "n_search": sum(1 for t in ctx.tools if tool_kind(t["tool"]) == "search"),
            "n_get_document": sum(1 for t in ctx.tools if tool_kind(t["tool"]) == "get_document"),
            "n_tool_errors": sum(1 for t in ctx.tools if t.get("error") or t.get("tool_error_text")),
            "prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in usage),
            "completion_tokens": sum(u.get("completion_tokens") or 0 for u in usage),
            "cached_prompt_tokens": sum(((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                                        for u in usage),
            "max_prompt_tokens": max((u.get("prompt_tokens") or 0 for u in usage), default=0),
            "calls_hit_max_tokens": sum(1 for c in ctx.calls if c.get("finish_reason") == "length"),
            "calls_truncated_history": sum(1 for h in hist if h.get("truncated")),
            "first_truncated_call": next((c["call"] for c in ctx.calls if (c.get("hist") or {}).get("truncated")), None),
            "calls_without_full_question": sum(1 for h in hist if not h.get("question_intact", True)),
            "llm_s": sum((c["t_end"] - c["t_start"]) for c in ctx.calls if c.get("t_end")),
            "tool_s": sum((t["t_end"] - t["t_start"]) for t in ctx.tools if t.get("t_end")),
            "hit_call_limit": len(ctx.calls) >= CAP,
            "n_retrieved_docids": len(rec["retrieved_docids"]) if rec else None,
            "unfixed_writer_differs": rec["metadata"]["unfixed_writer_differs"] if rec else None,
            "writer_check": rec["metadata"]["writer_check"] if rec else None,
            "force_answer_tokens": args.force_answer_tokens,
            "forced_at_call": (ctx.forced or {}).get("at_call"),
            "forced_est_prompt_tokens": (ctx.forced or {}).get("est_prompt_tokens"),
            "forced_withheld_results": (ctx.forced or {}).get("withheld_results"),
            "forced_withheld_tokens": (ctx.forced or {}).get("withheld_tokens"),
            "forced_prompt_tokens": ((ctx.calls[-1].get("usage") or {}).get("prompt_tokens")
                                     if ctx.forced and ctx.calls and ctx.calls[-1]["call"] == ctx.forced["at_call"] else None),
            "forced_outcome": (ctx.forced or {}).get("outcome"),
        }
        W.write("questions", q)
        print(f"[{time.strftime('%H:%M:%S')}] q={qid} attempt={attempt} end={q['end_reason']} "
              f"{q['latency_s']:.0f}s calls={q['n_llm_calls']} searches={q['n_search']} docs={q['n_get_document']} "
              f"trunc={q['calls_truncated_history']} forced@{q['forced_at_call']} "
              f"tok_in={q['prompt_tokens']} tok_out={q['completion_tokens']}",
              flush=True)
        if not retry:
            return bot if err is None or not is_infra_error(err) else make_bot(args, server, mcp_url)
    return bot


def worker(wid, server, mcp_url, jobs, args, traj_dir):
    bot = make_bot(args, server, mcp_url)
    while True:
        try:
            qid, qtext = jobs.get_nowait()
        except queue.Empty:
            return
        bot = run_question(bot, server, mcp_url, qid, qtext, args, traj_dir, wid)


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def dist(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "mean": statistics.fmean(xs), "p50": pct(xs, 50), "p90": pct(xs, 90),
            "p95": pct(xs, 95), "max": max(xs), "min": min(xs), "sum": sum(xs)}


def summarize(out: Path, planned: list[str], t_run0: float, t_run1: float, args) -> dict:
    def load(name):  # one file per driver shard: calls.s0.jsonl, calls.s1.jsonl, ...
        return [json.loads(line) for p in sorted(out.glob(f"{name}*.jsonl")) for line in p.open(encoding="utf-8")]

    qs = [q for q in load("questions") if q["status"] != "infra_error_retrying"]
    final = {}
    for q in qs:  # last attempt per qid (resumed runs append)
        final[q["qid"]] = q
    fq = [final[q] for q in planned if q in final]
    keep = {(q["qid"], q["attempt"]) for q in fq}
    calls = [c for c in load("calls") if (c.get("qid"), c.get("attempt")) in keep]
    tools = [t for t in load("tools") if (t.get("qid"), t.get("attempt")) in keep]
    statuses, reasons = {}, {}
    for q in fq:
        statuses[q["status"]] = statuses.get(q["status"], 0) + 1
        reasons[q.get("end_reason")] = reasons.get(q.get("end_reason"), 0) + 1
    t_first = min((q["t_start"] for q in fq), default=None)
    t_last = max((q["t_end"] for q in fq), default=None)
    wall = (t_last - t_first) if fq else None
    u = [c.get("usage") or {} for c in calls]
    gen = [(c["usage"]["completion_tokens"] / (c["t_end"] - c["t_first"]))
           for c in calls if c.get("usage") and c.get("t_first") and c["t_end"] > c["t_first"]
           and c["usage"].get("completion_tokens")]
    finish = {}
    for c in calls:
        finish[str(c.get("finish_reason"))] = finish.get(str(c.get("finish_reason")), 0) + 1
    return {
        "model": args.model, "run_id": args.run_id, "max_llm_calls": CAP,
        "planned": len(planned), "finished": len(fq), "missing": [q for q in planned if q not in final],
        "status_counts": statuses, "end_reasons": reasons,
        "completion_rate": statuses.get("completed", 0) / len(planned) if planned else None,
        "infra_retries": sum(1 for q in load("questions") if q["status"] == "infra_error_retrying"),
        "driver_wall_s": t_run1 - t_run0,
        "answer_wall_s": wall,
        "questions_per_min": (len(fq) / wall * 60) if wall else None,
        "question_latency_s": dist([q["latency_s"] for q in fq]),
        "llm_calls_per_question": dist([q["n_llm_calls"] for q in fq]),
        "searches_per_question": dist([q["n_search"] for q in fq]),
        "get_documents_per_question": dist([q.get("n_get_document") or 0 for q in fq]),
        "prompt_tokens_per_question": dist([q["prompt_tokens"] for q in fq]),
        "completion_tokens_per_question": dist([q["completion_tokens"] for q in fq]),
        "cached_prompt_tokens_per_question": dist([q["cached_prompt_tokens"] for q in fq]),
        "max_prompt_tokens_per_question": dist([q["max_prompt_tokens"] for q in fq]),
        "questions_hitting_call_limit": sum(1 for q in fq if q["hit_call_limit"]),
        "questions_with_history_truncation": sum(1 for q in fq if q.get("calls_truncated_history")),
        "questions_losing_full_question": sum(1 for q in fq if q.get("calls_without_full_question")),
        "force_answer_tokens": args.force_answer_tokens,
        "questions_forced": sum(1 for q in fq if q.get("forced_at_call")),
        "forced_outcomes": {o: sum(1 for q in fq if q.get("forced_outcome") == o)
                            for o in sorted({q.get("forced_outcome") for q in fq if q.get("forced_outcome")})},
        "unfixed_writer_differs": sum(1 for q in fq if q.get("unfixed_writer_differs")),
        "writer_check_mismatch": sum(1 for q in fq if q.get("writer_check") == "MISMATCH"),
        "totals": {"llm_calls": len(calls), "tool_calls": len(tools),
                   "prompt_tokens": sum(x.get("prompt_tokens") or 0 for x in u),
                   "completion_tokens": sum(x.get("completion_tokens") or 0 for x in u),
                   "cached_prompt_tokens": sum(((x.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                                               for x in u)},
        "call_latency_s": dist([c["t_end"] - c["t_start"] for c in calls if c.get("t_end")]),
        "call_ttft_s": dist([c["t_first"] - c["t_start"] for c in calls if c.get("t_first")]),
        "call_decode_tok_per_s": dist(gen),
        "call_prompt_tokens": dist([x.get("prompt_tokens") for x in u]),
        "call_completion_tokens": dist([x.get("completion_tokens") for x in u]),
        "call_finish_reasons": finish,
        "call_errors": sum(1 for c in calls if c.get("error")),
        "tool_latency_s": dist([t["t_end"] - t["t_start"] for t in tools if t.get("t_end")]),
        "tool_errors": sum(1 for t in tools if t.get("error") or t.get("tool_error_text")),
        "completions_over_time_s": sorted(q["t_end"] - t_run0 for q in fq),
    }


def main():
    global W
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="served model name, e.g. Qwen/Qwen3.5-4B")
    ap.add_argument("--servers", required=True, help="comma-separated vLLM base URLs")
    ap.add_argument("--mcp-url", required=True, help="comma-separated retriever MCP URLs; worker i uses URL i mod n")
    ap.add_argument("--queries", required=True, help="headerless TSV: query_id<TAB>query, in manifest order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--concurrency", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (preflight)")
    ap.add_argument("--max-tokens", type=int, default=10000)
    ap.add_argument("--max-llm-calls", type=int, required=True,
                    help="expected Qwen-Agent model-call cap; the run refuses to start unless "
                         "QWEN_AGENT_MAX_LLM_CALL_PER_RUN gave Qwen-Agent this value")
    ap.add_argument("--max-attempts", type=int, default=2, help="attempts per question on infrastructure errors")
    ap.add_argument("--query-template", default="QUERY_TEMPLATE_NO_GET_DOCUMENT", choices=sorted(TEMPLATE_TOOLS),
                    help="upstream prompt template; QUERY_TEMPLATE adds get_document (retriever needs --get-document)")
    ap.add_argument("--shard", type=int, default=0, help="this process's shard index")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="driver processes sharing the run (one GIL each); shard s takes questions s, s+K, ...")
    ap.add_argument("--summarize-only", action="store_true", help="merge all shards' records into summary.json")
    ap.add_argument("--t0", type=float, default=None, help="driver start epoch, for --summarize-only")
    ap.add_argument("--t1", type=float, default=None, help="driver end epoch, for --summarize-only (default: now)")
    ap.add_argument("--only", default="", help="comma-separated query ids to run (recovery runs)")
    ap.add_argument("--force-answer-tokens", type=int, default=0,
                    help="token limit: once the next prompt would reach it, ask for the final answer instead "
                         "(0 = off). Requires QWEN_AGENT_DEFAULT_MAX_INPUT_TOKENS=0 (Qwen-Agent's trimming off)")
    args = ap.parse_args()

    if CAP != args.max_llm_calls:
        sys.exit(f"Qwen-Agent's call cap is {CAP} (QWEN_AGENT_MAX_LLM_CALL_PER_RUN="
                 f"{os.environ.get('QWEN_AGENT_MAX_LLM_CALL_PER_RUN')}), expected {args.max_llm_calls}")
    trimming = qa_base.DEFAULT_MAX_INPUT_TOKENS  # what Qwen-Agent's chat() uses unless generate_cfg overrides it
    if args.force_answer_tokens > 0 and trimming > 0:
        sys.exit(f"--force-answer-tokens needs Qwen-Agent's input trimming off, but it trims at {trimming} tokens "
                 f"(QWEN_AGENT_DEFAULT_MAX_INPUT_TOKENS={os.environ.get('QWEN_AGENT_DEFAULT_MAX_INPUT_TOKENS')}); set it to 0")

    out = Path(args.out)
    traj_dir = out / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)

    with open(args.queries, encoding="utf-8", newline="") as f:
        rows = [(r[0].strip(), r[1].strip()) for r in csv.reader(f, delimiter="\t")]
    if args.limit:
        rows = rows[: args.limit]
    if args.only:
        keep = {q.strip() for q in args.only.split(",")}
        rows = [r for r in rows if r[0] in keep]
    planned = [q for q, _ in rows]

    if args.summarize_only:
        summary = summarize(out, planned, args.t0 or time.time(), args.t1 or time.time(), args)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        brief = {k: summary[k] for k in ("finished", "planned", "end_reasons", "answer_wall_s", "questions_per_min")}
        print("SUMMARY", json.dumps(brief), flush=True)
        sys.exit(0 if not summary["missing"] else 3)

    K, S = args.num_shards, args.shard
    W = Writers(out, f".s{S}" if K > 1 else "")
    rows = rows[S::K]
    done = {p.stem[len("run_"):] for p in traj_dir.glob("run_*.json")}
    todo = [(q, t) for q, t in rows if q not in done]
    servers = [s.strip() for s in args.servers.split(",") if s.strip()]
    mcp_urls = [s.strip() for s in args.mcp_url.split(",") if s.strip()]

    probe = make_bot(args, servers[0], mcp_urls[0])  # initialises the MCPManager singleton on the main thread
    # Qwen-Agent's MCPManager installs SIGTERM/SIGINT handlers that clean up sessions instead of exiting, which
    # kept Slurm cancellations from reaching answer.sh's exit trap. Restore default behaviour.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    tools = sorted(probe.function_map)
    config = {
        "args": vars(args), "servers": servers, "mcp_urls": mcp_urls,
        "host": platform.node(), "python": platform.python_version(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "generate_cfg": probe.llm.generate_cfg,
        "qwen_agent_limits": {"MAX_LLM_CALL_PER_RUN": CAP,
                              "DEFAULT_MAX_INPUT_TOKENS": qa_settings.DEFAULT_MAX_INPUT_TOKENS,
                              "input_trimming_at": trimming if trimming > 0 else "off"},
        "force_answer": {"tokens": args.force_answer_tokens,
                         "text": force_text(qwen_client.build_messages(query="{Question}", system_prompt=None,
                                                                       query_template=args.query_template)[-1]["content"])}
        if args.force_answer_tokens > 0 else None,
        "writer": "upstream _persist_response on reasoning-split messages",
        "tools": tools,
        "call_timeout_s": CALL_TIMEOUT_S, "tool_timeout_s": TOOL_TIMEOUT_S,
        "packages": {p: metadata.version(p) for p in ("qwen-agent", "openai", "mcp", "fastmcp")},
        "planned": len(planned), "already_done": len(done), "todo": len(todo),
    }
    config["shard"] = {"index": S, "of": K}
    (out / (f"run_config.s{S}.json" if K > 1 else "run_config.json")).write_text(json.dumps(config, indent=2, default=str))
    expected = TEMPLATE_TOOLS[args.query_template]
    if set(tools) != expected:
        print(f"registered tools {tools} != {sorted(expected)} ({args.query_template}); refusing to run", flush=True)
        os._exit(4)
    if "max_input_tokens" in probe.llm.generate_cfg:  # would override the setting checked above
        print(f"generate_cfg sets max_input_tokens={probe.llm.generate_cfg['max_input_tokens']}; refusing to run", flush=True)
        os._exit(4)
    del probe
    # --concurrency is the total across shards; this shard runs global worker ids S, S+K, ... below it,
    # so workers spread evenly over vLLM servers and retrievers (id mod n).
    g = list(range(S, args.concurrency, K))[: len(todo)]
    n_workers = len(g)
    print(f"shard {S}/{K}: {len(todo)} to run ({len(done)} already done overall), {n_workers} in flight, "
          f"max {CAP} model calls, input trimming {config['qwen_agent_limits']['input_trimming_at']}, "
          f"forced answer at {args.force_answer_tokens or 'off'} tokens, servers {servers}, retrievers {mcp_urls}, "
          f"tools {tools}", flush=True)

    jobs: "queue.Queue[tuple[str, str]]" = queue.Queue()
    for item in todo:
        jobs.put(item)
    t_run0 = time.time()
    threads = [threading.Thread(target=worker, args=(g[i], servers[g[i] % len(servers)], mcp_urls[g[i] % len(mcp_urls)],
                                                     jobs, args, traj_dir),
                                name=f"w{g[i]}", daemon=True) for i in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    t_run1 = time.time()

    if K == 1:
        summary = summarize(out, planned, t_run0, t_run1, args)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        brief = {k: summary[k] for k in ("finished", "planned", "end_reasons", "answer_wall_s", "questions_per_min")}
        print("SUMMARY", json.dumps(brief), flush=True)
        missing = summary["missing"]
    else:
        missing = [q for q, _ in rows if not (traj_dir / f"run_{q}.json").exists()]
        print(f"shard {S}/{K} done in {t_run1 - t_run0:.0f}s, missing {len(missing)}", flush=True)
    sys.stdout.flush()
    os._exit(0 if not missing else 3)  # skip MCP atexit teardown of many SSE sessions


if __name__ == "__main__":
    main()
