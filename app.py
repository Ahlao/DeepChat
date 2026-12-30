"""
Streamlit front end for pdf_search_tool.py

    streamlit run app.py

The PDF chunks and their embeddings live in Qdrant (see pdf_search_tool.py), so
the app starts instantly after the first run: only new or changed PDFs are
read again. Keep both files in the same folder.
"""

import json
import logging
import re
from pathlib import Path

import streamlit as st

import pdf_search_tool as pst


# Streamlit's file watcher looks at every imported module. Once `transformers` is loaded (for the
# embedding model) that makes transformers import hundreds of lazy vision/video submodules, and each
# one that needs the unused `torchvision` package gets logged as "Examining the path of
# transformers.models... raised: No module named 'torchvision'". Harmless, so hide just those
# messages. (Starting with `--server.fileWatcherType none` avoids the scan altogether.)
class _QuietTransformersProbe(logging.Filter):
    tag = "quiet-transformers-probe"

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("Examining the path of transformers")


_watcher_log = logging.getLogger("streamlit.watcher.local_sources_watcher")
if not any(getattr(f, "tag", None) == _QuietTransformersProbe.tag for f in _watcher_log.filters):
    _watcher_log.addFilter(_QuietTransformersProbe())          # the script reruns often: add only once

st.set_page_config(page_title="PDF search", page_icon="🔎", layout="centered")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-!|~$&:])")


def md_escape(text: str) -> str:
    """PDF text is not markdown: '$' would start LaTeX, '*' / '_' would format, ':x:' would become an emoji."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def highlight_md(text: str, keywords: list[str], synonyms: bool = False) -> str:
    """Bold the words that match the question (same matching as the CLI's highlight())."""
    kw = set(pst.expand_terms(keywords)) if synonyms else set(keywords)
    out, last = [], 0
    for m in re.finditer(r"[A-Za-z0-9]+", text):
        out.append(md_escape(text[last:m.start()]))
        word = m.group(0)
        out.append(f"**{word}**" if kw and pst.stem(word.lower()) in kw else word)
        last = m.end()
    out.append(md_escape(text[last:]))
    return "".join(out)


@st.cache_resource(show_spinner=False)
def get_tool(folder: str, qdrant_url: str) -> pst.PDFSearchTool:
    """One tool (= one Qdrant connection, one set of loaded models) per server process.
    Embedded Qdrant allows only one connection per storage folder, so this must be cached."""
    return pst.PDFSearchTool(Path(folder), index=False, qdrant_url=qdrant_url or None)


@st.cache_resource(show_spinner=False)
def get_agent(folder: str, qdrant_url: str, _tool: pst.PDFSearchTool) -> pst.PDFAgent:
    """One agent per tool. The leading underscore keeps Streamlit from trying to hash the tool;
    folder + qdrant_url make a new agent when either changes."""
    return pst.PDFAgent(_tool)


def request_sync(kind: str):
    st.session_state["sync_request"] = kind


def run_with_log(label: str, action, done_label: str, hide_when_done: bool = False):
    """Run action(progress) inside a status box that shows a live log.
    Shows the error and stops the app run if it fails; otherwise returns the result.
    hide_when_done=True removes the box again once the work has succeeded (errors always stay visible)."""
    lines: list[str] = []
    error, result = None, None
    holder = st.empty()                                  # lets us take the box away again afterwards
    with holder.container(), st.status(label, expanded=True) as status:
        box = st.empty()

        def progress(message: str):
            lines.append(message)
            box.code("\n".join(lines[-10:]), language=None)

        try:
            result = action(progress)
        except pst.PDFSearchError as exc:
            error = str(exc)
        except Exception as exc:                       # e.g. Qdrant server not reachable
            error = f"{type(exc).__name__}: {exc}"
        if error:
            status.update(label="That did not work", state="error")
        else:
            status.update(label=done_label, state="complete", expanded=False)
    if error:
        st.error(error)
        st.stop()
    if hide_when_done:
        holder.empty()
    return result


def run_sync(tool: pst.PDFSearchTool, rebuild: bool = False):
    """Index new / changed PDFs found in the folder."""
    run_with_log("Reading PDFs…", lambda progress: tool.sync(rebuild=rebuild, progress=progress),
                 "Index ready", hide_when_done=True)


@st.cache_data(ttl=30, show_spinner=False)
def ocr_state() -> tuple[bool, str]:
    """Re-checked every 30 s, so installing Tesseract while the app runs is noticed."""
    return pst.ocr_status()


def names(files: list[str]) -> str:
    return ", ".join(md_escape(n) for n in files)


# --------------------------------------------------------------------------
# Sidebar: settings that decide which index is used
# --------------------------------------------------------------------------
sb = st.sidebar
upload_area = sb.container()      # filled in further down (it needs the index); shown first
#sb.divider()
sb.markdown("### Settings")
#folder = sb.text_input("PDF folder", value=str(pst.PDF_FOLDER))
folder = str(pst.PDF_FOLDER)
top_k = sb.slider("Results to show", 1, 10, pst.TOP_K)
answer_available = pst.llm_available()
want_answer = sb.toggle(
    "Write an answer", value=answer_available, disabled=not answer_available,
    help=None if answer_available else "Set ANTHROPIC_API_KEY in your .env file to turn this on.")
agent_ok, agent_msg = pst.agent_available()
use_agent = sb.toggle(
    "Use the agent", value=False, disabled=not agent_ok,
    help=agent_msg or "The agent can search the PDFs several times and use tools such as the AQL "
                      "sampling table. Slower than a plain search; it replaces the written answer.")
#with sb.expander("Qdrant server"):
    #qdrant_url = st.text_input(
        #"Server URL", value=pst.QDRANT_URL or "", placeholder="http://localhost:6333",
        #help="Leave empty to keep the index in a local folder next to the PDFs.")

qdrant_url = pst.QDRANT_URL or ""
try:
    tool = get_tool(folder, qdrant_url.strip())
except pst.PDFSearchError as exc:
    st.error(str(exc))
    st.stop()

# --------------------------------------------------------------------------
# Index: built once, then loaded from Qdrant
# --------------------------------------------------------------------------
request = st.session_state.pop("sync_request", None)
if request:
    st.session_state.pop("last", None)                 # earlier results may point at old chunks
if request or not tool.ready:
    run_sync(tool, rebuild=(request == "rebuild"))

info = tool.info()

# --------------------------------------------------------------------------
# Sidebar (top): upload PDFs. Drawn here because it needs the index, but it
# appears at the top of the sidebar because of the container reserved above.
# --------------------------------------------------------------------------
with upload_area:
    st.markdown("### Create/Add to the Knowledge Base")
    with st.form(f"upload_{st.session_state.get('upload_n', 0)}", border=True):
        st.write("Upload PDF files to the Knowledge Base, then ask question "
                 "about your PDF documents")
        ocr_ok, ocr_message = ocr_state()
        if ocr_ok:
            pass #st.caption(ocr_message)
        else:
            st.warning(ocr_message)
        uploads = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True,
                                   label_visibility="collapsed")
        add = st.form_submit_button("**Submit**")

    if add:
        if not uploads:
            st.warning("Choose at least one PDF first.")
        else:
            files = [(f.name, f.getvalue()) for f in uploads]
            report = run_with_log("Adding to the Knowledge Base…",
                                  lambda progress: tool.add_documents(files, progress=progress),
                                  "Knowledge Base updated")
            st.session_state["upload_report"] = report
            st.session_state["upload_n"] = st.session_state.get("upload_n", 0) + 1   # empties the uploader
            st.session_state.pop("last", None)                                       # old results may be outdated
            st.rerun()

    report = st.session_state.pop("upload_report", None)    # shown once, on the run after the upload
    if report:
        if report["new"]:
            st.success(f"Added: {names(report['new'])}")
        if report["replaced"]:
            st.success(f"Already existed, so the old version was overwritten and re-indexed: "
                       f"{names(report['replaced'])}")
        if report["unchanged"]:
            st.info(f"Already in the Knowledge Base with identical content, nothing to update: "
                    f"{names(report['unchanged'])}")
        if report["rejected"]:
            st.error(f"Not a valid PDF, ignored: {names(report['rejected'])}")
        if report["ocr"]:
            st.info(f"Scanned pages were read with OCR in: {names(report['ocr'])}")
        if report["unreadable"]:
            why = "\n".join(f"- **{md_escape(n)}**: {md_escape(report['reasons'].get(n, 'no text could be read'))}"
                            for n in report["unreadable"])
            st.warning("Saved, but no text could be read, so these are not searchable yet:\n\n" + why +
                       "\n\nOnce this is fixed, click **Check for new PDFs** to try again.")

# --------------------------------------------------------------------------
# Sidebar: index status and maintenance
# --------------------------------------------------------------------------
sb.divider()
c1, c2 = sb.columns(2)
#c1.metric("PDFs", info["files"])
#c2.metric("Passages", info["chunks"])
#sb.caption(f"Index saved to disk by Qdrant in {info['location']}" if info["mode"] == "embedded"
           #else f"Index stored on the Qdrant server {info['location']}")
#sb.button("Check for new PDFs", on_click=request_sync, args=("scan",),
          #help="Picks up PDFs added to, changed in, or removed from the folder.")

#with sb.expander("Indexed files"):
    #st.dataframe(tool.file_stats(), hide_index=True)

#with sb.expander("Rebuild from scratch"):
    #st.caption("Deletes the index and reads every PDF again, including OCR. This can take a long time.")
    #confirm = st.checkbox("Rebuild the whole index")
    #st.button("Rebuild", on_click=request_sync, args=("rebuild",), disabled=not confirm)

# --------------------------------------------------------------------------
# Main: ask a question
# --------------------------------------------------------------------------
st.title("PDF search")
st.write("Ask a question in plain words. Passages with your exact words in order come first, then "
         "keyword matches; if there are none, the search matches on meaning instead. "
         "Put words in \"quotes\" to search for that exact phrase.")
if use_agent:
    st.caption("Agent mode: the assistant decides when to search the PDFs and when to use its other tools, "
               "for example the AQL sampling table.")

st.markdown("""<style>
div[data-testid="stForm"] [data-testid="stTextInputRootElement"],
div[data-testid="stForm"] [data-testid="stTextInputRootElement"]:focus-within {
    border: 1.5pt solid #00008B !important;   /* dark blue */
    border-radius: 0.5rem;
}
</style>""", unsafe_allow_html=True)
#border=False
with st.form("ask", border=False):
    question = st.text_input(
        "Question", label_visibility="collapsed",
        placeholder="Which letter says reviewers can't modify data?")
    submitted = st.form_submit_button("Search", type="primary")

if submitted and question.strip():
    q = question.strip()
    try:
        if use_agent:
            with st.spinner("The agent is working…"):
                outcome = get_agent(folder, qdrant_url.strip(), tool).ask(q)
            st.session_state["last"] = {"question": q, "results": [], "answer": outcome.answer,
                                        "used": [], "cited": outcome.sources, "asked_for_answer": True,
                                        "agent": True, "tool_calls": outcome.tool_calls}
        else:
            with st.spinner("Searching…"):
                tool_outcome = pst.run_question_tools(q)       # e.g. a sample-size question -> table lookup
                results = tool.search(q, top_k)
                answer, used, cited = None, [], []
                if want_answer:
                    context = tool.llm_context(q)
                    answer = (pst.llm_answer(q, context, used_out=used, cited_out=cited)
                              if context else None)
            st.session_state["last"] = {"question": q, "results": results, "answer": answer,
                                        "used": used, "cited": cited, "asked_for_answer": want_answer,
                                        "tool_outcome": tool_outcome}
    except Exception as exc:
        st.session_state.pop("last", None)
        st.error(f"The search failed. {type(exc).__name__}: {exc}")

last = st.session_state.get("last")
if last:
    outcome = last.get("tool_outcome")
    if outcome:                         # a tool was called for this question (plain search mode)
        with st.container(border=True):
            st.markdown("**Sample size lookup**")
            st.markdown(md_escape(outcome.text))
            st.caption(f"Tool called: {outcome.tool}({json.dumps(outcome.arguments)})")
    if last["asked_for_answer"]:
        with st.container(border=True):
            st.markdown("**Answer**")
            if last["answer"]:
                st.markdown(last["answer"].replace("$", r"\$"))
            else:
                st.caption("No written answer was returned. The passages below are still the best matches.")
        if last.get("tool_calls"):
            with st.expander(f"How the agent got this answer ({len(last['tool_calls'])} tool "
                             f"call{'s' if len(last['tool_calls']) != 1 else ''})"):
                for name, args in last["tool_calls"]:
                    st.code(f"{name}({json.dumps(args, ensure_ascii=False)})", language="python")
        if last.get("used"):
            with st.expander(f"All passages sent to the model ({len(last['used'])})"):
                for u in last["used"]:
                    how = {"phrase": "exact phrase", "keyword": "keywords"}.get(u.method, "meaning")
                    st.markdown(f"- **{md_escape(u.chunk.file)}**, page {u.chunk.page}  ·  found by {how}")

    results = last["results"]
    cited = last.get("cited") or []
    if cited:                         # the passages the written answer says it is based on
        results = cited
    if not results:
        if not last.get("agent"):          # the agent may answer from a tool alone, without any passage
            st.info("No relevant answer found in the PDF documents. Try different words.")
    else:
        keywords = pst.extract_keywords(pst.clean_question(last["question"]))
        names_ = {"phrase": "exact phrase", "keyword": "keyword", "semantic": "meaning-based"}
        used_methods = " + ".join(dict.fromkeys(names_.get(r.method, r.method) for r in results))
        if cited:
            st.markdown(f"**{len(results)} passage{'s' if len(results) != 1 else ''}** the answer is based on")
        else:
            st.markdown(f"**{len(results)} passage{'s' if len(results) != 1 else ''}** found by "
                        f"{used_methods} search")
        for r in results:
            method = r.method
            with st.container(border=True):
                left, right = st.columns([4, 1])
                left.markdown(f"**{md_escape(r.chunk.file)}**, page {r.chunk.page}")
                score = f"{'Relevance' if method == 'semantic' else 'BM25 score'} {r.score:.2f}"
                right.caption(score)
                if method == "phrase":
                    st.caption("Contains the words of your question next to each other.")
                if r.chunk.ocr:
                    st.caption("Read with OCR, so some characters may be wrong.")
                synonyms = method == "semantic"
                if r.best_sentence:
                    st.markdown("Best match: " + highlight_md(r.best_sentence, keywords, synonyms))
                with st.expander("Full passage", expanded=not r.best_sentence):
                    st.markdown(highlight_md(r.chunk.text, keywords, synonyms))
