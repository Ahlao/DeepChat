"""
Command-line chat with the PDF agent.

    python agent.py                                   # chat; the agent remembers the conversation
    python agent.py "how many records do I sample for a lot of 5000 at AQL 1.0%?"

Where things live:
    pdf_search_tool.py   the agent (PDFAgent), its search_documents tool and the model settings:
                         set AGENT_PROVIDER (openrouter | deepseek | groq) and optionally AGENT_MODEL in .env
    tools.py             every other tool the agent can call (TOOLS = [...])
    AQL_config.py        the AQL sampling table used by tools.get_sample_size
"""

import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

import pdf_search_tool as pst

load_dotenv()


def make_agent(search_tool: pst.PDFSearchTool, memory: bool = True) -> pst.PDFAgent:
    """The agent for an open PDFSearchTool. memory=True keeps the conversation (pass the same thread_id)."""
    ok, why = pst.agent_available()
    if not ok:
        raise pst.PDFSearchError(why)
    return pst.PDFAgent(search_tool, checkpointer=InMemorySaver() if memory else None)


def show(result: pst.AgentResult):
    print("\nTools used:", ", ".join(f"{name}({args})" for name, args in result.tool_calls) or "none")
    print("\n" + result.answer + "\n")
    for r in result.sources:
        print(f"  source: {r.chunk.file} | page {r.chunk.page}")
    print()


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    try:
        search_tool = pst.PDFSearchTool(pst.PDF_FOLDER)
        agent = make_agent(search_tool)
    except pst.PDFSearchError as exc:
        sys.exit(str(exc))

    thread = str(uuid.uuid4())                       # one conversation
    if len(sys.argv) > 1:
        show(agent.ask(" ".join(sys.argv[1:]), thread_id=thread))
        return

    print("\nPDF agent - type your question ('new' starts a new conversation, 'quit' exits)\n")
    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"quit", "exit", "q"}:
            break
        if question.lower() == "new":
            thread = str(uuid.uuid4())
            print("(new conversation)")
            continue
        if question:
            try:
                show(agent.ask(question, thread_id=thread))
            except Exception as exc:                 # API / network problem: keep the chat alive
                print(f"\nThe agent failed. {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
