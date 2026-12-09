"""Browser chat for the hosted Space.

An open-weight model answers questions in plain English by calling the same research
tools the MCP server exposes. The model runs on the Space's ZeroGPU hardware, so a
question costs the visitor a few seconds of their own free daily GPU time and needs
no API key.

The model only ever sees tool output produced during the conversation, and the GPU
is held only while the model writes: tools run in the web process between steps.

Settings:
  INVESTMENT_AGENT_CHAT_MODEL  model repo to load (default Qwen/Qwen3-8B)
  INVESTMENT_AGENT_CHAT        "1" to load the chat outside a Space (needs a CUDA GPU
                               plus `pip install spaces torch transformers`)
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from datetime import date
from typing import Any, Iterator

import spaces  # the Spaces runtime; it has to be imported before torch

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from .mcp_server import dispatch_tool, tool_descriptors

MODEL_ID = os.getenv("INVESTMENT_AGENT_CHAT_MODEL", "Qwen/Qwen3-8B").strip()

MAX_STEPS = 6              # model turns per question; each may call several tools
MAX_CALLS_PER_STEP = 6
MAX_NEW_TOKENS = 1600
PROMPT_BUDGET = 24_000     # tokens; Qwen3 reads 32k natively
TOOL_RESULT_CHARS = 9_000  # what the model reads of one tool result
PREVIEW_CHARS = 1_500      # what the visitor sees of it
HISTORY_MESSAGES = 6       # earlier messages carried into a new question

# Rebuilding the screening table is an operator task with its own passphrase.
_CHAT_HIDDEN = {"refresh_screening_data"}

TOOLS = [
    {"type": "function",
     "function": {"name": d.name, "description": d.description,
                  "parameters": d.inputSchema or {"type": "object", "properties": {}}}}
    for d in tool_descriptors() if d.name not in _CHAT_HIDDEN
]
_TOOL_NAMES = {t["function"]["name"] for t in TOOLS}

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
).to("cuda").eval()


def _last_closed_quarter(today: date) -> tuple[int, int]:
    q = (today.month - 1) // 3          # quarters already finished this year
    return (today.year, q) if q else (today.year - 1, 4)


def system_prompt() -> str:
    today = date.today()
    year, quarter = _last_closed_quarter(today)
    return f"""You are Investment Agent, a research assistant for US-listed stocks. Today is {today.isoformat()}.
You answer by calling tools that read SEC EDGAR filings and Yahoo Finance market data.

How to work:
- Get facts from tools. Never state a figure that did not come from a tool result in this conversation.
- When the user names a company, call resolve_company first unless you are certain of the ticker.
- financial_statements: revenue, earnings, margins, cash flow and balance sheet by fiscal year or quarter, in USD millions.
- valuation_summary: multiples, margins, leverage, 52-week range and analyst consensus.
- technicals_momentum, price_analytics, price_history: price behaviour and returns.
- insider_trades, executive_pay, company_documents, read_document: filings. Only open-market buys and sells (codes P and S) are insider decisions; grants and option exercises are compensation.
- insider_trades data is published after each calendar quarter ends. For "latest" use year={year}, quarter={quarter}; if that is not published yet, use the quarter before it. Never ask for a quarter that has not ended.
- screen_stocks: any question across many companies, in ONE call; never loop over companies.
- portfolio_risk for a set of holdings; index_data and macro_data for the market backdrop.
- Call independent tools together in the same turn.
- If no period is given, use the latest filed period and say which one it is.
- Free cash flow = operating cash flow minus capex, both from financial_statements(statement="cash_flow"). Work out derived figures (free cash flow, margins, growth) from the tool numbers and say how.
- Name the source of each number: for annual figures the 10-K and fiscal year end (for example "FY2025 10-K, year ended 2025-09-27"), for quarters the 10-Q, for market data its as-of date.
- If a tool fails, fix the arguments and call it again, or try another tool. Do not announce a next step without taking it.
- If data is still missing, say so plainly instead of guessing.

Limits:
- US-listed equities only.
- Research, not advice: no buy, sell or hold calls, no price targets of your own, no personalized advice. If asked "should I buy X?", say you provide analysis rather than advice, then give the relevant analysis. Analyst targets from valuation_summary are third-party consensus; present them that way.

Style: concise and structured. Lead with the answer, then the key numbers in a short list or a compact markdown table.
- A table has AT MOST 10 rows. If more items matched, show the first 10 and say how many more there are.
- Copy each number digit for digit from its own column, without regrouping digits. Columns ending in _usd_m are USD millions: write 4000000.0 as "$4.0T" and 346760.2 as "$346.8B"."""


# ------------------------------------------------------------------ model --
def _gpu_seconds(input_ids: list[int], max_new_tokens: int, *args, **kwargs) -> int:
    # Measured on the Space: about 33 tokens a second once the weights are on the
    # GPU, plus up to ~20 s to stream them in on a cold start. Asking for no more
    # than that keeps the visitor's quota check and queue priority honest.
    return int(min(120, 20 + len(input_ids) / 8000 + max_new_tokens / 30))


@spaces.GPU(duration=_gpu_seconds)
def _generate(input_ids: list[int], max_new_tokens: int) -> Iterator[str]:
    """Stream the model's next turn as text."""
    started = time.perf_counter()
    ids = torch.tensor([input_ids], device="cuda")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    worker = threading.Thread(
        target=model.generate, daemon=True,
        kwargs=dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                    streamer=streamer, max_new_tokens=max_new_tokens,
                    do_sample=True, temperature=0.7, top_p=0.8, top_k=20),
    )
    worker.start()
    produced = 0
    for piece in streamer:
        produced += 1
        yield piece
    worker.join()
    print(f"[chat] {len(input_ids)} prompt tokens, ~{produced} chunks, "
          f"{time.perf_counter() - started:.1f}s on GPU", flush=True)


def _encode(convo: list[dict], *, use_tools: bool, first_turn_index: int) -> list[int]:
    """Render the conversation, trimming it until it fits the prompt budget."""
    while True:
        text = tokenizer.apply_chat_template(
            convo, tools=TOOLS if use_tools else None, add_generation_prompt=True,
            tokenize=False, enable_thinking=False)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= PROMPT_BUDGET or not _shrink(convo, first_turn_index):
            return ids


def _shrink(convo: list[dict], first_turn_index: int) -> bool:
    # Earlier questions go first; after that the longest tool result is halved.
    if first_turn_index > 1:
        del convo[1]
        return True
    tool_msgs = [m for m in convo if m["role"] == "tool" and len(m["content"]) > 800]
    if not tool_msgs:
        return False
    longest = max(tool_msgs, key=lambda m: len(m["content"]))
    half = len(longest["content"]) // 2
    longest["content"] = longest["content"][:half] + "\n[... truncated to fit ...]"
    return True


# ------------------------------------------------------------- tool calls --
_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_OPEN_CALL = re.compile(r"<tool_call>\s*(\{.*\})\s*$", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _parse(text: str) -> tuple[list[dict], str]:
    """Split a model turn into its tool calls and its prose."""
    text = _THINK.sub("", text)
    raws = _CALL.findall(text)
    prose = _CALL.sub("", text)
    tail = _OPEN_CALL.search(prose)       # a call cut off before its closing tag
    if tail:
        raws.append(tail.group(1))
        prose = prose[:tail.start()]
    calls = []
    for raw in raws[:MAX_CALLS_PER_STEP]:
        try:
            obj = json.loads(raw)
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args or "{}")
            calls.append({"name": str(obj.get("name", "")), "arguments": args or {}})
        except (json.JSONDecodeError, AttributeError) as exc:
            calls.append({"name": "", "arguments": {}, "error": f"invalid tool call JSON ({exc})"})
    return calls, prose.strip()


def _visible(text: str) -> str:
    """The part of a streaming turn that is prose for the reader."""
    text = _THINK.sub("", text).split("<think>")[0]
    text = text.split("<tool_call>")[0]
    marker = "<tool_call>"
    for k in range(len(marker) - 1, 0, -1):   # hide a tag that is still arriving
        if text.endswith(marker[:k]):
            text = text[:-k]
            break
    return text.strip()


def _run_tool(name: str, arguments: dict) -> str:
    if name not in _TOOL_NAMES:
        return f"Error: unknown tool '{name}'. Available: {', '.join(sorted(_TOOL_NAMES))}."
    if not isinstance(arguments, dict):
        return "Error: tool arguments must be a JSON object."
    try:
        blocks = asyncio.run(dispatch_tool(name, arguments))
    except Exception as exc:
        return f"Error: {exc}"
    text = [b.text for b in blocks if getattr(b, "type", None) == "text"]
    if any(getattr(b, "type", None) == "image" for b in blocks):
        text.append("[A chart was produced; its numbers are above.]")
    return "\n\n".join(text) or "(no output)"


def _call_label(name: str, arguments: dict) -> str:
    args = ", ".join(f"{k}={json.dumps(v)}" for k, v in arguments.items())
    label = f"{name}({args})"
    return label if len(label) <= 90 else label[:87] + "..."


# ----------------------------------------------------------- the chat loop --
def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    if isinstance(content, (list, tuple)):
        return "\n".join(t for t in (_text_of(c) for c in content) if t)
    return ""


def _prior_turns(history: list) -> list[dict]:
    turns = []
    for item in history or []:
        msg = item if isinstance(item, dict) else getattr(item, "__dict__", {})
        metadata = msg.get("metadata") or {}
        if metadata.get("title"):            # a tool step, not part of the dialogue
            continue
        role, text = msg.get("role"), _text_of(msg.get("content")).strip()
        if role in ("user", "assistant") and text:
            turns.append({"role": role, "content": text[:3000]})
    turns = turns[-HISTORY_MESSAGES:]
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    return turns


def respond(message: Any, history: list) -> Iterator[list[gr.ChatMessage]]:
    """Answer one question, showing each tool call as it happens."""
    question = _text_of(message.get("text") if isinstance(message, dict) else message).strip()
    if not question:
        yield [gr.ChatMessage(role="assistant", content="Ask a question about a US-listed company, a stock screen or a portfolio.")]
        return

    prior = _prior_turns(history)
    convo = [{"role": "system", "content": system_prompt()}, *prior,
             {"role": "user", "content": question}]
    shown: list[gr.ChatMessage] = []

    for step in range(MAX_STEPS):
        last_step = step == MAX_STEPS - 1
        ids = _encode(convo, use_tools=not last_step,
                      first_turn_index=next(i for i in range(len(convo) - 1, -1, -1)
                                            if convo[i]["role"] == "user"))
        raw, bubble = "", None
        for piece in _generate(ids, MAX_NEW_TOKENS):
            raw += piece
            prose = _visible(raw)
            if prose:
                if bubble is None:
                    bubble = gr.ChatMessage(role="assistant", content="")
                    shown.append(bubble)
                bubble.content = prose
                yield shown

        calls, prose = _parse(raw)
        if bubble is not None:
            bubble.content = prose
        if not calls or last_step:
            if not prose:
                shown.append(gr.ChatMessage(
                    role="assistant",
                    content="I couldn't put an answer together for that. Try rephrasing, "
                            "or name the company and the figures you want."))
            yield shown
            return

        convo.append({"role": "assistant", "content": prose,
                      "tool_calls": [{"type": "function",
                                      "function": {"name": c["name"], "arguments": c["arguments"]}}
                                     for c in calls]})
        for call in calls:
            note = gr.ChatMessage(
                role="assistant", content="",
                metadata={"title": f"🔧 {_call_label(call['name'], call['arguments'])}",
                          "status": "pending"})
            shown.append(note)
            yield shown
            started = time.perf_counter()
            result = call.get("error") and f"Error: {call['error']}" \
                or _run_tool(call["name"], call["arguments"])
            preview = result if len(result) <= PREVIEW_CHARS else result[:PREVIEW_CHARS] + "\n..."
            note.content = f"```\n{preview}\n```"
            note.metadata = {**note.metadata, "status": "done",
                             "duration": round(time.perf_counter() - started, 1)}
            yield shown
            if len(result) > TOOL_RESULT_CHARS:
                result = result[:TOOL_RESULT_CHARS] + "\n[... output truncated ...]"
            convo.append({"role": "tool", "content": result})


EXAMPLES = [
    "What were Apple's revenue, net income and free cash flow over the last three fiscal years?",
    "Compare Microsoft and Alphabet on valuation multiples and profit margins.",
    "Have insiders at Nvidia made any open-market buys or sells in the latest quarter?",
    "Screen for US companies with revenue above $10B, net margin above 20% and low debt.",
    "How has Tesla's stock performed over the last six months, and what do its technicals show?",
    "What is the risk profile of a portfolio of 40% SPY, 30% AAPL and 30% JPM?",
]


def build_chat() -> gr.ChatInterface:
    return gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(height=560, label="Investment Agent"),
        textbox=gr.Textbox(placeholder="Ask about a US-listed company, a stock screen or a portfolio...",
                           submit_btn=True),
        examples=EXAMPLES,
        cache_examples=False,
        api_name="ask",
        api_visibility="undocumented",
        concurrency_limit=8,
        save_history=False,
    )
