"""
PDF Search Tool  (v5.0 - OCR + hybrid search + TPU embeddings + LLM answer + Qdrant + Streamlit)
======================================================
Searches all PDF files in C:\\data\\PDFDocs.

Strategy
  0. Indexing   - text is read from every PDF page. If a page is an image, or
                  its text layer is unreadable/garbled, the page is rendered
                  and read with OCR (Tesseract). The chunks AND their embeddings
                  are stored persistently in Qdrant (no pickle cache). On the next
                  run only new / changed PDFs are re-read; deleted PDFs are removed.
                  Each page is chunked at several sizes (CHUNK_SIZES = [200, 300, 400]
                  words); all chunks live in the same collection, tagged "chunk_size".
  1. Keyword    - the question is reduced to keywords and matched against the
                  passages (BM25, stemmed, strict keyword coverage).
  2. Semantic   - used only when no keyword match is found. It works in three
                  steps so that the *right* passage comes out on top:
                     a) dense retrieval  (BGE embeddings)
                     b) hybrid fusion    (dense + BM25, Reciprocal Rank Fusion)
                     c) cross-encoder re-ranking, then the single best
                        sentence is picked out as the answer.
  3. Answer     - if ANTHROPIC_API_KEY is set, the best passages from BOTH
                  searches are sent to Claude, which reads them and writes the
                  answer with file/page citations. This is the most accurate
                  mode. Use --no-answer to turn it off.

Storage (Qdrant)
  * Default: embedded Qdrant that saves to disk in <PDF folder>/.qdrant
    (override with QDRANT_PATH). Only ONE process may open it at a time, so
    do not run the CLI and the Streamlit app together in this mode.
  * Qdrant server: set QDRANT_URL (and QDRANT_API_KEY for Qdrant Cloud), e.g.
        docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
        set QDRANT_URL=http://localhost:6333
    Recommended once you pass ~20,000 chunks, or to share one index between
    the CLI and the web app.

Hardware (embeddings)
  DEVICE = "auto" picks the best available device:
    * Cloud TPU (Google Colab TPU v5e-1)  -> Qwen/Qwen3-Embedding-4B via TorchTPU
    * anything else (CUDA GPU / CPU)      -> BAAI/bge-base-en-v1.5
  See the "Google Colab TPU" notes in the configuration section below.

Install
    winget install UB-Mannheim.TesseractOCR
    uv add -v pypdf pypdfium2 pytesseract pillow rank-bm25 sentence-transformers "transformers>=4.51" "qdrant-client>=1.10" streamlit
    pip install pypdf pypdfium2 pytesseract pillow rank-bm25 numpy sentence-transformers
    pip install "qdrant-client>=1.10" streamlit
    pip install "transformers>=4.51"   # needed for Qwen3-Embedding
    pip install anthropic            # optional, only for --answer

    Tesseract OCR program (needed for image PDFs), Windows installer:
    https://github.com/UB-Mannheim/tesseract/wiki
    (default location C:\\Program Files\\Tesseract-OCR\\tesseract.exe)
    Installed somewhere else? Put it on PATH or set the TESSERACT_CMD environment variable
    to the full path of tesseract.exe. Pages without readable text (scans, photos) are then
    read with OCR automatically, for PDFs in the folder and for uploads in the web app.

Usage
    streamlit run streamlit_app.py                     # web UI (recommended)
    python pdf_search_tool.py                          # interactive mode
    python pdf_search_tool.py "which letter says reviewers can't modify data?"
    python pdf_search_tool.py --rebuild                # drop the Qdrant index and re-index (re-runs OCR)
    python pdf_search_tool.py --qdrant-url http://localhost:6333 "question"
    python pdf_search_tool.py --no-answer "question"   # skip the Claude answer
    python pdf_search_tool.py --agent "how many records must I sample for a lot of 5000 at AQL 1.0%?"
                                                       # LangChain agent: searches the PDFs AND uses tools
"""

import os
import re
import sys
import math
import uuid
import atexit
import hashlib
import argparse
import time
import threading
from dataclasses import dataclass
from pathlib import Path
from getClient import get_client
from openai import OpenAI
from anthropic import Anthropic
#from google import genai
from langchain_groq import ChatGroq
from pathlib import Path
from dotenv import load_dotenv

try:                                   # optional: read ANTHROPIC_API_KEY etc. from .env
    #from dotenv import load_dotenv
    load_dotenv()
    Q_path = Path(__file__).resolve().parent / "data" / "questions.txt"
    msg_path = Path(__file__).resolve().parent / "data" / "msg.txt"
except ImportError:
    pass

import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
#_default_folder = r"C:\data\PDFDocs" if sys.platform.startswith("win") else "/content/PDFDocs"
_default_folder = r"C:\code\ChatPDFs\data\pdfs" if sys.platform.startswith("win") else "/content/PDFDocs"
PDF_FOLDER = Path(os.environ.get("PDF_FOLDER", _default_folder))   # Colab: /content/PDFDocs

# --- Qdrant (replaces the old .search_cache_v3.pkl file) ---
QDRANT_URL = os.environ.get("QDRANT_URL")               # e.g. http://localhost:6333 ; empty = embedded mode
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")       # only for Qdrant Cloud / secured servers
QDRANT_PATH = os.environ.get("QDRANT_PATH")             # embedded mode folder; default <PDF folder>/.qdrant
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "pdf_chunks")   # base name of the collection
INDEX_VERSION = 6           # bump when chunking / extraction logic changes -> PDFs are re-indexed
UPSERT_BATCH = 128          # points sent to Qdrant per request

# --- OCR ---
TESSERACT_CMD = os.environ.get("TESSERACT_CMD") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # ignored if missing; else PATH is used
OCR_LANG = "eng"
OCR_DPI = 300               # 200-300; higher = more accurate but slower
MIN_TEXT_CHARS = 40         # fewer chars than this on a page -> treat as image
MIN_COMMON_WORD_RATIO = 0.15  # real prose has ~35% common words; garbage ~0-5%

# --- chunking ---
# Every page is chunked once per size below and ALL chunks go into the same Qdrant collection
# (each one is tagged with its "chunk_size"). Sizes are in WORDS.
CHUNK_SIZES = [200, 300, 500]
CHUNK_WORDS = CHUNK_SIZES[0]    # kept only so older code that imports CHUNK_WORDS still works
CHUNK_OVERLAP_SENTENCES = 30    # upper limit on the sentences carried into the next chunk ...
CHUNK_OVERLAP_FRACTION = 0.15   # ... and on the words carried over, as a share of the chunk size.
                                # Without this word limit, 30 sentences (~600 words) of overlap made
                                # every chunk ~560 words long, whatever size was requested.

# --- keyword search ---
MIN_KEYWORD_COVERAGE = 0.8  # share of question keywords a chunk must contain (literal words only)

# --- semantic search ---
# --- hardware + embedding model -------------------------------------------
# Google Colab TPU notes
#   * Runtime > Change runtime type > TPU (v5e-1: ONE chip with 16 GB memory).
#   * Qwen3-Embedding-8B is the model Google supports/tests on TPU, but in
#     bfloat16 it needs ~16 GB for the weights alone, so it does NOT fit one
#     v5e-1 chip. Qwen3-Embedding-4B (~8 GB) does, and is the best fit here.
#     Use the 8B model only on a multi-chip TPU (e.g. v5e-4 / v6e-4).
#   * Colab's TPU image already includes TorchTPU (torch_tpu) - do NOT pip-install
#     torch or torch_xla there, it breaks the preinstalled stack.
#   * The first run can take a few minutes while the TPU compiles, then it is fast.
#   * Re-ranking and sentence scoring stay on the host CPU/GPU (TPUs do not like
#     the constantly changing input sizes those steps produce).
DEVICE = "auto"                          # "auto" | "tpu" | "cuda" | "cpu"
EMBEDDING_MODEL = None                   # None = choose automatically (below); or set a model name
EMBEDDING_MODEL_TPU = "Qwen/Qwen3-Embedding-4B"   # 0.6B = faster/smaller, 8B = most accurate (needs >16 GB)
EMBEDDING_MODEL_OTHER = "BAAI/bge-base-en-v1.5"   # used on CPU / GPU
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge models
QWEN_TASK = "Given a question, retrieve the document passages that answer it"  # Qwen3-Embedding
EMBED_MAX_TOKENS = 640      # TPU needs fixed input shapes: every passage is padded to this.
                            # 400-word chunks are ~550 tokens (bge-base itself stops at 512).
EMBED_BATCH = 16            # passages per TPU step (the last batch is padded to this size)
RERANK_MODEL = "BAAI/bge-reranker-base"             # much stronger than ms-marco-MiniLM
PER_FILE_CANDIDATES = 2 * len(CHUNK_SIZES)   # best passages kept per document before re-ranking, so
                            # boilerplate repeated in many letters cannot crowd out others.
                            # x len(CHUNK_SIZES): the same passage exists once per size
DENSE_CANDIDATES = 100      # passages taken from the embedding search
BM25_CANDIDATES = 100       # passages taken from BM25 (with synonyms) for the fusion
RERANK_CANDIDATES = 100     # passages the cross-encoder re-scores
SENTENCE_PASS_TOP = 30      # best passages are re-scored sentence by sentence
SENTENCE_WEIGHT = 0.4       # weight of the best-sentence score in the final score (was 0.6: short boilerplate
                            # sentences such as 'refer to the Warning Letter CMS #' scored too well)
MIN_RERANK_SCORE = -3.0     # below this = "no good answer" (raise to be stricter; was -6.0, which let weak
                            # matches through. Scores are raw cross-encoder logits, NOT 0-1 percentages)
MIN_PHRASE_WORDS = 2        # a phrase search needs at least this many content words (quoted text: any number)
MAX_QUESTION_VARIANTS = 4   # a question that uses an alias is also searched with the alias swapped (see SYNONYM_GROUPS)
MAX_PHRASE_WORDS = 12       # longer questions skip the phrase search
PHRASE_MIN_COVERAGE = 0.6   # the matched run must hold this share of the question's content words, so a
                            # natural-language question is not answered by two lucky adjacent words
MIN_CHUNK_WORDS = 12        # shorter chunks (page footers, 'More Warning Letters' buttons) are not stored
LLM_CONTEXT_CHUNKS = 15     # most passages (from different documents) that are CONSIDERED for the LLM

# Size of one LLM request. Groq's free tier allows 8,000 tokens per minute for this model, and a
# request counts as (prompt tokens + the reply it may write). Stay safely under that:
LLM_MAX_REQUEST_TOKENS = 7000   # prompt + reply together, estimated
LLM_MAX_ANSWER_TOKENS = 2000    # reserved for the reply (gpt-oss "thinks" first; thinking counts too)
CHARS_PER_TOKEN = 3.0           # deliberately pessimistic: English is ~4 chars/token, numbers/tables less
PROMPT_OVERHEAD_TOKENS = 60     # the fixed words around the passages and the question
MIN_PARTIAL_PASSAGE_TOKENS = 150   # a passage is cut to fit only if at least this much of it fits
LLM_MAX_ATTEMPTS = 3            # tries per question when Groq says "too large" or "slow down"
LLM_MAX_WAIT_SECONDS = 30       # longest pause accepted for "try again in ..."

TOP_K = 3
# --- agent (LangChain create_agent: the model decides when to search the PDFs and when to call other tools) ---
AGENT_PROVIDER = os.environ.get("AGENT_PROVIDER", "openrouter")      # "openrouter" | "deepseek" | "groq"
AGENT_MODELS = {                                                     # model name differs per provider
    "openrouter": "deepseek/deepseek-chat",
    "deepseek": "deepseek-chat",
    "groq": "openai/gpt-oss-120b",
}
AGENT_MODEL = os.environ.get("AGENT_MODEL")                          # overrides AGENT_MODELS[AGENT_PROVIDER]
AGENT_PASSAGES = 8              # most passages ONE search_documents call returns to the agent
AGENT_PASSAGE_TOKENS = 3500     # their combined size (estimated tokens); the agent may search several times
AGENT_MAX_STEPS = 12            # most model/tool steps for one question (stops endless tool loops)
LLM_MODEL1 = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
LLM_MODEL = "openai/gpt-oss-120b"

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can did do does doing down during each
few for from further had has have having he her here hers him his how i if in
into is it its itself just me more most my no nor not of off on once only or
other our out over own same she should so some such than that the their them
then there these they this those through to too under until up very was we
were what when where which while who whom why will with you your yours tell
please explain give describe stated state says say said mention mentioned
document documents pdf file files warning warnings letter letters
contain contains containing contained words word like phrase phrases term terms wording
include includes included including
""".split())

COMMON_WORDS = STOPWORDS | set("would could may must shall also".split())

LLM_SYSTEM_PROMPT = (
    "You answer questions about a collection of documents using ONLY "
    "the numbered passages provided. Several passages may look related; "
    "choose the one that matches the question most precisely (every part "
    "of it, not just the topic). State the file name and page, and quote "
    "the key sentence in under 50 words. If no passage actually answers "
    "the question, say so plainly instead of guessing. "
    "A block starting 'TOOL RESULT' comes from a lookup tool, not from the documents: use its numbers "
    "exactly as given and say they come from the sampling table. "
    "Finish with one last line in exactly this form, listing the numbers of the passages "
    "your answer is based on: SOURCES: 2, 5   (write SOURCES: none if no passage answers)."
)


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------
class PDFSearchError(RuntimeError):
    """Problems the user can fix (missing folder, Qdrant locked, nothing readable...).
    Raised instead of sys.exit() so the Streamlit app can show them."""


@dataclass
class Chunk:
    file: str
    page: int
    text: str
    ocr: bool = False
    chunk_no: int = 0           # position of the chunk inside its PDF (stable id + ordering)
    point_id: str = ""          # Qdrant point id (filled in when the chunk is stored / loaded)
    chunk_size: int = 0         # chunk size (in words) this chunk was cut with; 0 = unknown / old index


@dataclass
class Result:
    chunk: Chunk
    score: float
    method: str
    best_sentence: str = ""
    phrase_words: int = 0       # length of the matched run of question words (phrase hits only)
    coverage: float = 1.0       # share of the question's keywords found in the passage (keyword / phrase hits)


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------
def stem(word: str) -> str:
    """Very light stemmer: permission/permissions/privilege/privileges, review/reviewer/reviewed match."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "i"
    for suf in ("ization", "ations", "ation", "ments", "ment", "ings", "ing",
                "edly", "ers", "er", "ed", "es", "s", "e"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[:-len(suf)]
            break
    if word.endswith("y"):
        word = word[:-1] + "i"
    return word


# Words that mean (nearly) the same thing in this kind of document. Edit freely.
# These are LOOSE word-level synonyms: used for BM25 matching and highlighting inside the semantic search.
SYNONYM_GROUPS = [
    ["modify", "modified", "modification", "change", "edit", "alter", "overwrite"],
    ["delete", "deleted", "deletion", "remove", "erase"],
    ["privilege", "permission", "right", "access", "role", "authorization"],
    ["gmp", "cgmp"],
    ["data", "document", "record", "entry", "information", "log"],
    ["preclude", "prevent", "prohibit", "restrict", "block", "exclude", "should not"],
    ["password", "credential", "login"],
    ["user", "staff", "personnel", "employee"],
    ["administrator", "administrative","admin"],
    ["action item", "extension","PR"],
    ["SATR", "system audit trail review"],
    ["SATR review", "SATR frequency", "SATR requirement"],
    ["how often", "frequency","review requirement"],
    ["how many", "how many times","maximum", "limit"]
]

# Names that mean EXACTLY the same thing in your documents: abbreviations, product or document names,
# internal jargon. Entries can be one word or several, in any number. A question that uses one name is
# also searched with each of the other names (see question_variants), so it finds passages that only
# use another name. Add one group per concept; every entry of a group is an alias of the others.
ALIAS_GROUPS = [
    ["action item", "PR"],
    ["how many times","maximum"],
    ["how often", "requirement"],
    ["frequency", "requirement"],
    ["SATR", "system audit trail review"],
    ["SATR review", "SATR requirement"],
    ["sample size", "sampling plan"],
    ["sample size calculation", "sampling plan"],
    ["how many records", "sampling plan"],
    ["batch size", "Lot size"],
    ["X number of records", "Lot size"],
    ["sampled", "sampling plan"],
    ["5000", "3201-10,000"],
    ["20000", "10,001-35,000"],
    ["CAPA", "corrective and preventive action"],
    ["OOS", "out of specification"],
    ["SOP", "standard operating procedure"],
]
_SYN: dict[str, set] = {}                 # one word -> stems of the words that mean the same
_ALIASES: list[list[tuple[str, tuple]]] = []   # one list per alias group: [(entry as written, its stems), ...]
for _group in SYNONYM_GROUPS:
    _singles = [w for w in _group if len(w.split()) == 1]
    if len(_singles) > 1:
        _stems = {stem(w) for w in _singles}
        for _s in _stems:
            _SYN.setdefault(_s, set()).update(_stems)
for _group in ALIAS_GROUPS:
    _entries = [(w, tuple(stem(x) for x in re.findall(r"[a-z0-9]+", w.lower()))) for w in _group]
    _entries = [(w, st) for w, st in _entries if st and not all(x in STOPWORDS for x in st)]
    if len(_entries) > 1:
        _ALIASES.append(_entries)


def synonyms_of(stemmed: str) -> set:
    return _SYN.get(stemmed, {stemmed})


def expand_terms(stems_: list[str]) -> list[str]:
    """Keyword stems + their synonyms (single words and multi-word aliases such as action item = PR)."""
    out = []
    for s_ in stems_:
        out.extend(synonyms_of(s_))
    have = set(stems_)
    for group in _ALIASES:
        if any(alt and set(alt) <= have for _, alt in group):
            for _, alt in group:
                out.extend(alt)
    return list(dict.fromkeys(out))               # no duplicates: BM25 would count them twice


def _has_run(tokens: list[str], run: tuple) -> bool:
    n = len(run)
    return n > 0 and any(tuple(tokens[i:i + n]) == run for i in range(len(tokens) - n + 1))


def _alias_hits(question: str) -> list[tuple[list, str]]:
    """[(alias group, the entry of it that the question uses)] - e.g. 'action item' for a question about one."""
    toks = [stem(t) for t in re.findall(r"[a-z0-9]+", question.lower())]
    hits = []
    for group in _ALIASES:
        used = [w for w, alt in group if _has_run(toks, alt)]
        if len(used) == 1:                      # a question that already uses two names needs no swapping
            hits.append((group, used[0]))
    return hits


def _alias_regex(entry: str):
    words = re.findall(r"[A-Za-z0-9]+", entry)
    return re.compile(r"\b" + r"[\s\-]+".join(re.escape(w) for w in words) + r"s?\b", re.I)


def question_variants(question: str) -> list[str]:
    """The question, plus the same question with each alias it uses swapped for each of the other names in
    its ALIAS_GROUPS group. Searching all of these wordings means a passage that uses another name for the
    same thing is found too. Nothing here is specific to one alias: it works for every group in the table.
    Example with the group ["action item", "PR"]:
        'how many times can an action item be extended?'  ->  also '... can an PR be extended?'
    A question that already uses two names of a group is left alone."""
    out = [question]
    for group, used in _alias_hits(question):
        for other, _ in group:
            if other != used:
                variant = _alias_regex(used).sub(lambda m: other, question)
                if variant not in out:
                    out.append(variant)
    return out[:MAX_QUESTION_VARIANTS]


def alias_note(question: str) -> str:
    """One line for the LLM: which terms the documents use for the same thing."""
    pairs = []
    for group, used in _alias_hits(question):
        others = ", ".join(w for w, _ in group if w != used)
        pairs.append(f"\"{used}\" = {others}")
    return ("In these documents the same thing is also called: " + "; ".join(pairs) + ".\n\n") if pairs else ""


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def stem_tokens(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text)]


def extract_keywords(question: str) -> list[str]:
    """Question -> meaningful keywords (stop words removed, stemmed, unique)."""
    seen, out = set(), []
    for t in tokenize(question):
        if t in STOPWORDS or len(t) <= 1:
            continue
        s = stem(t)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


# "Which warning letter contain the words like <topic>" -> "<topic>". Only the lead-in at the START of the
# question is removed, and only when a document noun (letter, file, ...) is there to anchor it.
_LEAD_IN = re.compile(r"""^\s*
    (?:(?:which|what|who|where|find|show|list|tell\s+me|give\s+me|are\s+there|is\s+there|do|does|did|any|all)\s+)*
    (?:(?:the|a|an|any|all|of|these|those|that|this|me)\s+)*
    (?:(?:warning\s+)?(?:letters?|documents?|pdfs?|files?|passages?|paragraphs?)\s*)
    (?:(?:that|which|who)\s+)?
    (?:(?:do|does|did|can|could|will)\s+)?
    (?:(?:contains?|containing|includes?|including|mentions?|mentioned|mentioning|says?|saying|states?|stating
         |has|have|with|talks?\s+about|discuss(?:es)?|refers?\s+to|uses?|using)\s+)*
    (?:(?:the\s+)?(?:words?|phrases?|terms?|text|wording)\s+)?
    (?:(?:like|such\s+as|including|about|on|of)\s+)*
""", re.I | re.X)


def clean_question(question: str) -> str:
    """The topic of a question without its lead-in ('which letter contains the words like ...').
    The lead-in is the same for every question, so it only pulls the embedding towards
    boilerplate such as 'Your written notification should refer to the Warning Letter ...'.
    Returns the question unchanged when nothing meaningful would be left."""
    cleaned = _LEAD_IN.sub("", question, count=1).strip()
    return cleaned if len(extract_keywords(cleaned)) >= 1 and cleaned != question.strip() else question


def content_tokens(text: str) -> list[str]:
    """Stemmed words without stop words, in order (what phrase matching compares)."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


_QUOTED = re.compile(r'["\u201c]([^"\u201d]{2,})["\u201d]')


def split_sentences(text: str) -> list[str]:
    parts = re.split(r'(?<=[.!?;:])\s+(?=[A-Z0-9("\u201c])', text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, max_words: int, overlap: int,
               overlap_fraction: float = CHUNK_OVERLAP_FRACTION) -> list[str]:
    """Sentence-aware chunks (so an answer sentence is never cut in half).
    The next chunk starts with at most `overlap` sentences AND at most
    max_words * overlap_fraction words of the previous one."""
    overlap_words = int(max_words * overlap_fraction)
    sentences = []
    for s in split_sentences(text):
        words = s.split()
        if len(words) > max_words:           # run-on text (common after OCR)
            sentences += [" ".join(words[i:i + max_words])
                          for i in range(0, len(words), max_words)]
        else:
            sentences.append(s)

    chunks, cur, count = [], [], 0
    for s in sentences:
        w = len(s.split())
        if cur and count + w > max_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
            while cur and sum(len(x.split()) for x in cur) > overlap_words:
                cur = cur[1:]                # drop the oldest sentence until the overlap fits
            count = sum(len(x.split()) for x in cur)
        cur.append(s)
        count += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


_NOISE = [
    re.compile(r"\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}\s*[AP]M", re.I),  # print timestamp
    re.compile(r"https?://\S+"),                                              # URLs
    re.compile(r"\|\s*FDA\b"),                                                # browser footer
    re.compile(r"[\u25c0-\u25ff\u2190-\u21ff\u00a9\u00ab]?\s*More Warning Letters\s*(\([^)]*\))?", re.I),  # "More Warning Letters" button
    re.compile(r"\s\d{1,3}/\d{1,3}\s*$"),                                      # trailing "3/5"
]


_PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")


def fix_private_use(text: str) -> str:
    """Bullets typed in Word with Symbol/Wingdings fonts come out of PDFs as private-use
    characters such as U+F0A8, which no font can show. Turn them into a normal bullet."""
    if not _PRIVATE_USE.search(text):
        return text
    return re.sub(r"\s+", " ", _PRIVATE_USE.sub(" \u2022 ", text)).strip()


def clean_page_text(text: str) -> str:
    """Remove browser print headers/footers that would pollute passages."""
    for pat in _NOISE:
        text = pat.sub(" ", text)
    text = fix_private_use(text)
    return re.sub(r"\s+", " ", text).strip()


def doc_title(file_name: str) -> str:
    """'2018-Hanlim_Pharm_Co___Ltd.pdf' -> '2018 Hanlim Pharm Co Ltd'
    Added to each passage for the semantic models, because the company name
    is usually only on page 1 while the answer is on a later page."""
    return re.sub(r"[_\-\s]+", " ", Path(file_name).stem).strip()


def context_text(chunk: Chunk) -> str:
    return f"{doc_title(chunk.file)}. {chunk.text}"


# --------------------------------------------------------------------------
# OCR
# --------------------------------------------------------------------------
def looks_unreadable(text: str) -> bool:
    """True if a page's text layer is empty or garbled (-> use OCR)."""
    text = text.strip()
    if len(text) < MIN_TEXT_CHARS:
        return True
    bad = sum(1 for c in text if (ord(c) < 32 and c not in "\n\r\t") or c == "\ufffd")
    if bad / len(text) > 0.02:
        return True
    tokens = tokenize(text)
    if len(tokens) < 8:
        return True
    hits = sum(1 for t in tokens if t in COMMON_WORDS)
    return hits / len(tokens) < MIN_COMMON_WORD_RATIO


class OCREngine:
    """Renders PDF pages with pypdfium2 and reads them with Tesseract."""

    def __init__(self):
        self.ready = False
        self.error = ""
        self.kind = ""          # "package" | "binary" | "other" when not ready
        try:
            import pytesseract
            import pypdfium2  # noqa: F401
            if TESSERACT_CMD and Path(TESSERACT_CMD).exists():
                pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
            pytesseract.get_tesseract_version()
            self.pytesseract = pytesseract
            self.ready = True
        except Exception as exc:
            self.error = str(exc)
            if isinstance(exc, ImportError):
                self.kind = "package"
            elif type(exc).__name__ == "TesseractNotFoundError":
                self.kind = "binary"
            else:
                self.kind = "other"

    @property
    def hint(self) -> str:
        """Why OCR is unavailable and how to fix it (empty when OCR is ready)."""
        if self.ready:
            return ""
        if self.kind == "package":
            return "a Python package is missing. Run: pip install pytesseract pypdfium2"
        if self.kind == "binary":
            return ("the Tesseract program was not found. Install Tesseract and add it to PATH, "
                    "or set the TESSERACT_CMD environment variable to the full path of tesseract.exe")
        return self.error.splitlines()[0] if self.error else "unknown error"

    def open(self, pdf_path: Path):
        import pypdfium2 as pdfium
        return pdfium.PdfDocument(str(pdf_path))

    def read_page(self, pdf_doc, page_index: int) -> str:
        page = pdf_doc[page_index]
        image = page.render(scale=OCR_DPI / 72).to_pil()
        text = self.pytesseract.image_to_string(image, lang=OCR_LANG)
        return re.sub(r"\s+", " ", text).strip()


def ocr_status() -> tuple[bool, str]:
    """(ready, message) so the UI can show whether scanned PDFs can be read."""
    engine = OCREngine()
    if engine.ready:
        try:
            return True, f"OCR is ready (Tesseract {engine.pytesseract.get_tesseract_version()})."
        except Exception:
            return True, "OCR is ready."
    return False, f"OCR is not available: {engine.hint}"


# --------------------------------------------------------------------------
# PDF loading
# --------------------------------------------------------------------------
def pdf_list(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() == ".pdf")


def extract_pdf_chunks(pdf_path: Path, ocr: "OCREngine", progress=print,
                       warn_state: dict | None = None) -> list[Chunk]:
    """Read ONE pdf (text layer, OCR for image/garbled pages) and return its chunks."""
    warn_state = warn_state if warn_state is not None else {}
    try:
        reader = PdfReader(str(pdf_path))
        n_pages = len(reader.pages)
    except Exception as exc:
        progress(f"  [skip] {pdf_path.name}: {exc}")
        warn_state.setdefault("why_empty", {})[pdf_path.name] = f"it could not be opened as a PDF ({exc})"
        return []

    chunks: list[Chunk] = []
    pdfium_doc = None
    ocr_pages = 0
    needs_ocr = ocr_found_nothing = 0
    ocr_errors: list[str] = []
    for idx in range(n_pages):
        try:
            text = reader.pages[idx].extract_text() or ""
        except Exception:
            text = ""
        text = re.sub(r"\s+", " ", text).strip()
        used_ocr = False

        if looks_unreadable(text):
            needs_ocr += 1
            if ocr.ready:
                try:
                    if pdfium_doc is None:
                        pdfium_doc = ocr.open(pdf_path)
                    progress(f"  [ocr]  {pdf_path.name} page {idx + 1}/{n_pages}")
                    ocr_text = ocr.read_page(pdfium_doc, idx)
                    if ocr_text:
                        text, used_ocr = ocr_text, True
                        ocr_pages += 1
                    else:
                        ocr_found_nothing += 1
                except Exception as exc:
                    ocr_errors.append(str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
                    progress(f"  [ocr failed] {pdf_path.name} p{idx + 1}: {exc}")
            elif not warn_state.get("warned"):
                warn_state["warned"] = True
                reason = ocr.error.splitlines()[0] if ocr.error else "not installed"
                progress(f"  [warning] Some pages need OCR but Tesseract is unavailable ({reason}).\n"
                         "            Install Tesseract and: pip install pytesseract pypdfium2")

        text = clean_page_text(text)
        for size in CHUNK_SIZES:                     # same page, cut once per chunk size
            for piece in chunk_text(text, size, CHUNK_OVERLAP_SENTENCES):
                if len(piece.split()) < MIN_CHUNK_WORDS:
                    continue                         # footer / button / near-empty page
                # chunk_no stays unique inside the PDF across ALL sizes, so the point ids stay unique
                chunks.append(Chunk(pdf_path.name, idx + 1, piece, used_ocr,
                                    chunk_no=len(chunks), chunk_size=size))

    note = f", {ocr_pages} read with OCR" if ocr_pages else ""
    progress(f"  [ok]   {pdf_path.name} ({n_pages} pages{note})")
    if not chunks:                                   # tell the caller exactly why
        if not needs_ocr:
            why = "no text was found in the file"
        elif not ocr.ready:
            why = (f"{needs_ocr} page(s) have no readable text and need OCR, but OCR is unavailable: "
                   f"{ocr.hint}")
        elif ocr_errors:
            why = f"OCR failed: {ocr_errors[0]}"
        else:
            why = "OCR ran but found no text (blank page or a very poor-quality scan)"
        warn_state.setdefault("why_empty", {})[pdf_path.name] = why
    return chunks


# --------------------------------------------------------------------------
# Devices and embedding models
# --------------------------------------------------------------------------
_DEVICE_CACHE = None
_TPU_BACKEND = None          # "torchtpu" (native, preinstalled on Colab) or "xla" (torch_xla)


def pick_device():
    """Returns (torch device, kind) where kind is 'tpu', 'cuda' or 'cpu'."""
    global _DEVICE_CACHE, _TPU_BACKEND
    if _DEVICE_CACHE:
        return _DEVICE_CACHE
    want = DEVICE.lower()
    problems = []

    if want in ("auto", "tpu"):
        # 1) TorchTPU: Google's native PyTorch backend (device "tpu")
        try:
            import torch
            import torch_tpu  # type: ignore # noqa: F401  (registers the "tpu" device)
            dev = torch.device("tpu")
            torch.ones(1, device=dev).cpu()                 # real check: run something on it
            _TPU_BACKEND, _DEVICE_CACHE = "torchtpu", (dev, "tpu")
            return _DEVICE_CACHE
        except Exception as exc:
            problems.append(f"torch_tpu: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")

        # 2) PyTorch/XLA (older route)
        try:
            os.environ.setdefault("PJRT_DEVICE", "TPU")
            import torch_xla # type: ignore
            try:
                dev = torch_xla.device()
            except AttributeError:
                import torch_xla.core.xla_model as xm # type: ignore
                dev = xm.xla_device()
            try:
                import torch_xla.core.xla_model as xm # type: ignore
                if xm.xla_device_hw(dev) != "TPU":
                    raise RuntimeError("XLA device is not a TPU")
            except AttributeError:
                pass
            _TPU_BACKEND, _DEVICE_CACHE = "xla", (dev, "tpu")
            return _DEVICE_CACHE
        except Exception as exc:
            problems.append(f"torch_xla: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")

        if want == "tpu":
            print("[warning] TPU requested but not available -> falling back to CPU/GPU.\n  "
                  + "\n  ".join(problems))

    try:
        import torch
        if want in ("auto", "cuda") and torch.cuda.is_available():
            _DEVICE_CACHE = (torch.device("cuda"), "cuda")
        else:
            _DEVICE_CACHE = (torch.device("cpu"), "cpu")
    except Exception:
        _DEVICE_CACHE = ("cpu", "cpu")
    return _DEVICE_CACHE


def resolve_embedding_model() -> str:
    if EMBEDDING_MODEL:
        return EMBEDDING_MODEL
    _, kind = pick_device()
    return EMBEDDING_MODEL_TPU if kind == "tpu" else EMBEDDING_MODEL_OTHER


class STEmbedder:
    """sentence-transformers models (bge, e5, ...) on CPU or CUDA."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        _, kind = pick_device()
        print(f"Loading embedding model {model_name} on {kind.upper()} ...")
        self.model = SentenceTransformer(model_name, device="cuda" if kind == "cuda" else "cpu")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=32, show_progress_bar=True,
                                 normalize_embeddings=True)

    def embed_query(self, question: str) -> np.ndarray:
        return self.model.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]


class QwenEmbedder:
    """Qwen3-Embedding via transformers. Runs on a Cloud TPU through TorchTPU
    (or PyTorch/XLA), and also on CUDA / CPU. Last-token pooling, as the model requires."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device, self.kind = pick_device()
        print(f"Loading embedding model {model_name} on {self.kind.upper()} ...")
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        dtype = torch.bfloat16 if self.kind in ("tpu", "cuda") else torch.float32
        try:
            model = AutoModel.from_pretrained(model_name, dtype=dtype)
        except TypeError:                                   # older transformers
            model = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
        self.model = model.to(self.device).eval()

    def _encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        torch = self.torch
        tpu = self.kind == "tpu"
        out = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i:i + EMBED_BATCH]
            n = len(batch)
            if tpu and n < EMBED_BATCH:                     # keep shapes static -> no recompiling
                batch = batch + [batch[-1]] * (EMBED_BATCH - n)
            enc = self.tok(batch, padding="max_length" if tpu else True, truncation=True,
                           max_length=EMBED_MAX_TOKENS, return_tensors="pt").to(self.device)
            with torch.no_grad():
                hidden = self.model(**enc).last_hidden_state
                emb = torch.nn.functional.normalize(hidden[:, -1].float(), p=2, dim=1)
            if tpu and _TPU_BACKEND == "xla":
                import torch_xla.core.xla_model as xm # type: ignore
                xm.mark_step()
            out.append(emb.cpu().numpy()[:n])
            if show_progress and ((i // EMBED_BATCH) % 10 == 0 or i + EMBED_BATCH >= len(texts)):
                print(f"  embedded {min(i + EMBED_BATCH, len(texts))}/{len(texts)} passages")
        return np.vstack(out)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, show_progress=True)

    def embed_query(self, question: str) -> np.ndarray:
        return self._encode([f"Instruct: {QWEN_TASK}\nQuery:{question}"])[0]


def build_embedder(model_name: str):
    if "qwen3-embedding" in model_name.lower():
        return QwenEmbedder(model_name)
    return STEmbedder(model_name)


# --------------------------------------------------------------------------
# Search engine
# --------------------------------------------------------------------------
def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()


def _chunk_id(file: str, chunk_no: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chunk|{file}|{chunk_no}"))


def _manifest_id(file: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"manifest|{file}"))


def make_qdrant_client(folder: Path, url: str | None = None):
    """Returns (client, is_local, location). Qdrant server when a URL is set,
    otherwise embedded Qdrant that persists to disk."""
    try:
        from qdrant_client import QdrantClient
    except ImportError:
        raise PDFSearchError('Qdrant client is not installed:  pip install "qdrant-client>=1.10"')

    url = url or QDRANT_URL
    if url:
        return QdrantClient(url=url, api_key=QDRANT_API_KEY), False, url

    path = Path(QDRANT_PATH) if QDRANT_PATH else folder / ".qdrant"
    try:
        path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(path)), True, str(path)
    except RuntimeError as exc:                       # embedded mode = one process at a time
        if "already accessed" in str(exc):
            raise PDFSearchError(
                f"The Qdrant storage folder {path} is already open in another process "
                "(is the Streamlit app or another search window running?).\n"
                "Close it, or run a Qdrant server and set QDRANT_URL to share one index.") from exc
        raise


class PDFSearchTool:
    def __init__(self, folder: Path = PDF_FOLDER, rebuild: bool = False,
                 index: bool = True, qdrant_url: str | None = None, progress=print):
        self.folder = Path(folder)
        if not self.folder.is_dir():            # check first: embedded Qdrant would otherwise create it
            raise PDFSearchError(f"Folder not found: {self.folder}")
        self.chunks: list[Chunk] = []
        self.ready = False
        self._embedder = None
        self._reranker = None
        self._bm25 = None
        self._phrase_text: list[str] = []
        self._sem_cache: dict = {}
        self._id_to_idx: dict[str, int] = {}
        self._lock = threading.RLock()          # Streamlit serves each browser tab in its own thread

        self.client, self.local, self.location = make_qdrant_client(self.folder, qdrant_url)
        atexit.register(self.close)

        # One collection per (PDF folder, embedding model): vectors of different
        # models have different sizes and must never be mixed, and two folders
        # must not delete each other's files from a shared Qdrant server.
        self.embed_model = resolve_embedding_model()
        folder_tag = hashlib.md5(str(self.folder.resolve()).encode("utf-8")).hexdigest()[:8]
        self.collection = f"{QDRANT_COLLECTION}_{folder_tag}_{_slug(self.embed_model)}"
        self.manifest = f"{self.collection}__files"     # one point per indexed PDF (mtime, size, ...)

        if index:
            self.sync(rebuild=rebuild, progress=progress)

    def agent(self, llm=None, **kwargs) -> "PDFAgent":
        """A LangChain agent that can search these PDFs (and use the other tools). See PDFAgent."""
        return PDFAgent(self, llm=llm, **kwargs)

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass

    # ---- indexing (Qdrant) -----------------------------------------------
    @property
    def _sig(self) -> str:
        """Changes when chunking / OCR settings change -> affected PDFs are re-indexed."""
        sizes = ",".join(str(x) for x in CHUNK_SIZES)
        return f"v{INDEX_VERSION}|{sizes}|{CHUNK_OVERLAP_SENTENCES}|{CHUNK_OVERLAP_FRACTION}|{OCR_DPI}"

    def sync(self, rebuild: bool = False, progress=print) -> dict:
        """Bring Qdrant in line with the PDF folder: index new / changed PDFs,
        drop deleted ones, then load the chunks for keyword search.
        Nothing is re-read or re-embedded for PDFs that did not change."""
        with self._lock:
            if not self.folder.exists():
                raise PDFSearchError(f"Folder not found: {self.folder}")
            pdfs = pdf_list(self.folder)
            if not pdfs:
                raise PDFSearchError(f"No PDF files found in {self.folder}")

            if rebuild:
                progress("Dropping the existing Qdrant index ...")
                self._drop_collections()

            manifest = self._read_manifest()
            removed = sorted(set(manifest) - {p.name for p in pdfs})
            todo = []
            for p in pdfs:
                m, st = manifest.get(p.name), p.stat()
                if (not m or m.get("mtime_ns") != st.st_mtime_ns
                        or m.get("size") != st.st_size or m.get("sig") != self._sig):
                    todo.append(p)

            for name in removed:
                self._delete_file(name)
                progress(f"  [removed] {name} is no longer in the folder")

            if todo:
                progress(f"Indexing {len(todo)} new/changed PDF(s) out of {len(pdfs)} ...")
                ocr, warn_state = OCREngine(), {}
                for i, p in enumerate(todo, 1):
                    progress(f"[{i}/{len(todo)}] {p.name}")
                    self._index_file(p, ocr, progress, warn_state)

            self._load_chunks()
            if not self.chunks:
                raise PDFSearchError("No text could be extracted from the PDFs (is Tesseract installed?).")
            self._build_bm25()
            self._sem_cache.clear()
            self.ready = True

            n_ocr = sum(1 for c in self.chunks if c.ocr)
            progress(f"Index ready: {len(self.chunks)} chunks ({n_ocr} from OCR) from "
                     f"{len({c.file for c in self.chunks})} PDF(s), stored in Qdrant ({self.location}).")
            return {"indexed": len(todo), "removed": len(removed), "chunks": len(self.chunks)}

    def add_documents(self, files: list[tuple[str, bytes]], progress=print) -> dict:
        """Save uploaded PDFs into the PDF folder and add them to Qdrant.

        files = [(file name, file bytes), ...]. Only these files are read and
        embedded; the other PDFs are not touched. Returns, per outcome, the names:
        new saved and indexed replaced a PDF with that name already existed: it was overwritten and its
        old chunks in Qdrant were replaced by the chunks of the new file
        unchanged  same name AND identical bytes: nothing to overwrite or re-embed
        rejected not a PDF ocr (extra info) files in which at least one page was read with OCR
        unreadable saved, but no text could be read, even with OCR; the reason for each
        file is in report["reasons"][file name] Pages without a readable text layer (scans, photos) are read with OCR automatically.
        A PDF that could not be read is tried again on the next sync, e.g. after installing Tesseract.
        """
        with self._lock:
            if not self.ready:
                self.sync(progress=progress)
            report: dict = {k: [] for k in ("new", "replaced", "unchanged", "rejected", "unreadable", "ocr")}
            report["reasons"] = {}                          # unreadable file name -> why
            latest = {Path(name).name: data for name, data in files}   # same name twice: last one wins
            indexed = {c.file for c in self.chunks}
            todo: list[Path] = []

            for name, data in latest.items():
                if not name.lower().endswith(".pdf") or b"%PDF-" not in data[:1024]:
                    report["rejected"].append(name)
                    continue
                existing = self._find_pdf(name)
                if existing is not None:
                    if (existing.stat().st_size == len(data) and existing.read_bytes() == data):
                        if existing.name in indexed:
                            report["unchanged"].append(name)
                            continue
                        report["new"].append(name)            # identical file, but never made it into Qdrant
                        todo.append(existing)
                        continue
                    target = existing                          # overwrite the existing file
                    report["replaced"].append(name)
                else:
                    target = self.folder / name
                    report["new"].append(name)
                part = target.with_name(target.name + ".part")     # write fully, then swap in
                part.write_bytes(data)
                os.replace(part, target)
                todo.append(target)

            if todo:
                ocr, warn_state = OCREngine(), {}
                for i, path in enumerate(todo, 1):
                    progress(f"[{i}/{len(todo)}] {path.name}")
                    if self._index_file(path, ocr, progress, warn_state) == 0:
                        for key in ("new", "replaced"):            # saved, but not in Qdrant: not "added"
                            if path.name in report[key]:
                                report[key].remove(path.name)
                        report["unreadable"].append(path.name)
                        report["reasons"][path.name] = warn_state.get("why_empty", {}).get(
                            path.name, "no text could be read")
                self._load_chunks()
                self._build_bm25()
                self._sem_cache.clear()
                names = {path.name for path in todo}
                report["ocr"] = sorted({c.file for c in self.chunks if c.ocr and c.file in names})
                n_files = len({c.file for c in self.chunks})
                progress(f"Qdrant now holds {len(self.chunks)} chunks from {n_files} PDF(s).")
            return report

    def _find_pdf(self, name: str) -> Path | None:
        """The PDF in the folder with this name, or None. Windows names are case-insensitive:
        'Report.pdf' must replace 'report.pdf' instead of becoming a second document."""
        if os.name == "nt":
            for p in self.folder.iterdir():
                if p.name.lower() == name.lower():
                    return p
            return None
        target = self.folder / name
        return target if target.exists() else None

    def _index_file(self, pdf_path: Path, ocr: "OCREngine", progress, warn_state: dict) -> int:
        from qdrant_client import models
        name = pdf_path.name
        stat = pdf_path.stat()                       # read BEFORE extracting: a mid-run edit is re-indexed next time
        chunks = extract_pdf_chunks(pdf_path, ocr, progress, warn_state)
        if not chunks:
            self._delete_file(name)                  # nothing readable; retried on the next sync
            why = warn_state.get("why_empty", {}).get(name, "no text could be read")
            progress(f"  [empty] {name}: nothing stored, {why}")
            return 0

        progress(f"  [embed] {name}: {len(chunks)} chunks")
        vectors = self._get_embedder().embed_documents([context_text(c) for c in chunks])
        self._ensure_collections(int(vectors.shape[1]))
        self._delete_file(name)                      # drop stale points of an older version of this PDF

        points = [models.PointStruct(
                      id=_chunk_id(c.file, c.chunk_no), vector=vec.tolist(),
                      payload={"file": c.file, "page": c.page, "text": c.text,
                               "ocr": c.ocr, "chunk_no": c.chunk_no,
                               "chunk_size": c.chunk_size})
                  for c, vec in zip(chunks, vectors)]
        for i in range(0, len(points), UPSERT_BATCH):
            self.client.upsert(self.collection, points=points[i:i + UPSERT_BATCH], wait=True)

        # manifest entry is written LAST: if indexing is interrupted the PDF is simply redone
        self.client.upsert(self.manifest, wait=True, points=[models.PointStruct(
            id=_manifest_id(name), vector=[1.0],
            payload={"file": name, "mtime_ns": stat.st_mtime_ns, "size": stat.st_size,
                     "sig": self._sig, "chunks": len(chunks),
                     "ocr_chunks": sum(1 for c in chunks if c.ocr)})])
        return len(chunks)

    def _ensure_collections(self, dim: int):
        from qdrant_client import models
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
            if not self.local:                       # payload indexes only exist on a real server
                self.client.create_payload_index(
                    self.collection, "file", models.PayloadSchemaType.KEYWORD)
                self.client.create_payload_index(
                    self.collection, "chunk_size", models.PayloadSchemaType.INTEGER)
        if not self.client.collection_exists(self.manifest):
            self.client.create_collection(
                self.manifest,
                vectors_config=models.VectorParams(size=1, distance=models.Distance.DOT))

    def _drop_collections(self):
        for name in (self.collection, self.manifest):
            if self.client.collection_exists(name):
                self.client.delete_collection(name)

    def _delete_file(self, name: str):
        from qdrant_client import models
        if self.client.collection_exists(self.collection):
            self.client.delete(
                self.collection, wait=True,
                points_selector=models.FilterSelector(filter=models.Filter(must=[
                    models.FieldCondition(key="file", match=models.MatchValue(value=name))])))
        if self.client.collection_exists(self.manifest):
            self.client.delete(self.manifest, wait=True,
                               points_selector=models.PointIdsList(points=[_manifest_id(name)]))

    def _scroll_all(self, collection: str):
        """Every point's id + payload (no vectors)."""
        if not self.client.collection_exists(collection):
            return
        offset = None
        while True:
            points, offset = self.client.scroll(collection, limit=512, offset=offset,
                                                with_payload=True, with_vectors=False)
            yield from points
            if offset is None:
                break

    def _read_manifest(self) -> dict[str, dict]:
        return {p.payload["file"]: p.payload for p in self._scroll_all(self.manifest)}

    def _load_chunks(self):
        chunks = [Chunk(pl["file"], pl["page"], fix_private_use(pl["text"]), pl.get("ocr", False),
                        pl.get("chunk_no", 0), str(pt.id), pl.get("chunk_size", 0))
                  for pt in self._scroll_all(self.collection) for pl in (pt.payload,)]
        chunks.sort(key=lambda c: (c.file, c.chunk_no))
        self.chunks = chunks
        self._id_to_idx = {c.point_id: i for i, c in enumerate(chunks)}

    def _build_bm25(self):
        self._bm25 = BM25Okapi([stem_tokens(context_text(c)) for c in self.chunks])
        # for phrase search: each chunk as " word word word " (stemmed, stop words removed)
        self._phrase_text = [" " + " ".join(content_tokens(c.text)) + " " for c in self.chunks]

    # ---- info for the UI -------------------------------------------------
    def info(self) -> dict:
        return {"mode": "embedded" if self.local else "server",
                "location": self.location, "collection": self.collection,
                "model": self.embed_model, "chunks": len(self.chunks),
                "chunk_sizes": CHUNK_SIZES,
                "files": len({c.file for c in self.chunks})}

    def file_stats(self) -> list[dict]:
        rows: dict[str, dict] = {}
        for c in self.chunks:
            r = rows.setdefault(c.file, {"file": c.file, "chunks": 0, "ocr chunks": 0, "_pages": set()})
            r["chunks"] += 1
            r["ocr chunks"] += int(c.ocr)
            r["_pages"].add(c.page)
        return [{"file": r["file"], "pages with text": len(r["_pages"]),
                 "chunks": r["chunks"], "ocr chunks": r["ocr chunks"]}
                for r in rows.values()]

    # ---- 0. phrase search ------------------------------------------------
    def phrase_search(self, question: str, top_k: int = TOP_K,
                      per_file: int = 1) -> list[Result]:
        """Passages that contain the question's words next to each other, in the same order
        ("change method parameters"). Stemmed and without stop words, but NO synonyms.
        Text in "quotes" is searched as written. Otherwise the LONGEST run of the question's
        content words that occurs in the documents is used, so lead-in words such as
        "contain the words like" cannot spoil the match."""
        if not self._phrase_text:
            return []
        quoted = [content_tokens(m) for m in _QUOTED.findall(question)]
        quoted = [q for q in quoted if q]
        if quoted:
            candidates = [quoted]                                  # [[phrase tokens, ...]]
        else:
            words = content_tokens(clean_question(question))
            if not (MIN_PHRASE_WORDS <= len(words) <= MAX_PHRASE_WORDS):
                return []
            shortest = max(MIN_PHRASE_WORDS, math.ceil(len(words) * PHRASE_MIN_COVERAGE))
            candidates = [[words[i:i + n] for i in range(len(words) - n + 1)]
                          for n in range(len(words), shortest - 1, -1)]           # longest first

        for phrases in candidates:                                 # all phrases of one length
            needles = [" " + " ".join(ph) + " " for ph in phrases]
            hits = [i for i, text in enumerate(self._phrase_text)
                    if any(nd in text for nd in needles)]
            if not hits:
                continue
            terms = list(dict.fromkeys(w for ph in phrases for w in ph))
            scores = self._bm25.get_scores(terms)
            results, per = [], {}
            for idx in sorted(hits, key=lambda i: scores[i], reverse=True):
                chunk = self.chunks[idx]
                if per.get(chunk.file, 0) >= per_file:
                    continue
                per[chunk.file] = per.get(chunk.file, 0) + 1
                results.append(Result(chunk, float(scores[idx]), "phrase", phrase_words=len(phrases[0])))
                if len(results) >= top_k:
                    break
            return results
        return []

    # ---- 1. keyword search ----------------------------------------------
    def keyword_search(self, question: str, top_k: int = TOP_K,
                       per_file: int = 1) -> list[Result]:
        keywords = extract_keywords(clean_question(question))
        if not keywords:
            return []

        # Keyword stage is LITERAL on purpose (no synonyms): a loose match here
        # would block the semantic stage. Synonyms are used only in semantic search.
        scores = self._bm25.get_scores(keywords)
        needed = max(1, math.ceil(len(keywords) * MIN_KEYWORD_COVERAGE))

        results, per = [], {}
        for idx in np.argsort(scores)[::-1]:
            if scores[idx] <= 0:
                break
            chunk = self.chunks[idx]
            if per.get(chunk.file, 0) >= per_file:
                continue
            chunk_stems = set(stem_tokens(chunk.text))
            covered = sum(1 for k in keywords if k in chunk_stems)
            if covered < needed:
                continue
            per[chunk.file] = per.get(chunk.file, 0) + 1
            results.append(Result(chunk, float(scores[idx]), "keyword"))
            if len(results) >= top_k:
                break
        return results

    # ---- 2. semantic search ---------------------------------------------
    def _get_embedder(self):
        if self._embedder is None:
            self._embedder = build_embedder(resolve_embedding_model())
        return self._embedder

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            _, kind = pick_device()
            print(f"Loading re-ranking model {RERANK_MODEL} ...")
            self._reranker = CrossEncoder(RERANK_MODEL, device="cuda" if kind == "cuda" else "cpu")
        return self._reranker

    def _dense_candidates(self, q_vec: np.ndarray) -> list[int]:
        """Dense retrieval in Qdrant. At most PER_FILE_CANDIDATES passages per
        document, best first, DENSE_CANDIDATES passages in total (chunk indexes)."""
        res = self.client.query_points_groups(
            self.collection, query=q_vec.tolist(), group_by="file",
            limit=DENSE_CANDIDATES, group_size=PER_FILE_CANDIDATES,
            with_payload=False, with_vectors=False)
        hits = sorted((h for g in res.groups for h in g.hits),
                      key=lambda h: h.score, reverse=True)
        out = []
        for h in hits[:DENSE_CANDIDATES]:
            idx = self._id_to_idx.get(str(h.id))
            if idx is not None:
                out.append(idx)
        return out

    def _diverse_top(self, order, limit: int, per_file: int) -> list[int]:
        out, per = [], {}
        for idx in order:
            f = self.chunks[int(idx)].file
            if per.get(f, 0) >= per_file:
                continue
            per[f] = per.get(f, 0) + 1
            out.append(int(idx))
            if len(out) >= limit:
                break
        return out

    def _rank_semantic(self, question: str) -> list[tuple[int, float, str]]:
        """Returns [(chunk index, final score, best sentence)], best first. A question that uses an alias
        (for examples: "action item" = PR, "SATR requirement" = "SATR review frequency",
        "how many" = maximum, "how often" = frequency, ...)
         is ranked in each of its wordings; a passage keeps its best score.
        """
        if question in self._sem_cache:
            return self._sem_cache[question]
        variants = question_variants(question)
        if len(variants) == 1:
            final = self._rank_one(question)
        else:
            best: dict[int, tuple[float, str]] = {}
            for v in variants:
                for idx, value, sent in self._rank_one(v):
                    if idx not in best or value > best[idx][0]:
                        best[idx] = (value, sent)
            final = sorted(((i, v, s_) for i, (v, s_) in best.items()), key=lambda x: x[1], reverse=True)
        self._sem_cache[question] = final
        return final

    def _rank_one(self, question: str) -> list[tuple[int, float, str]]:
        embedder, reranker = self._get_embedder(), self._get_reranker()
        question = clean_question(question)      # topic only: no "which letter contains the words like"

        with open(Q_path, "w", encoding="utf-8") as f:
            f.write(f"User question: {question}")

        # a) dense retrieval in Qdrant, at most PER_FILE_CANDIDATES passages per document
        dense_lists = [self._dense_candidates(embedder.embed_query(question))]

        # b) BM25 retrieval (with synonyms and aliases), same per-document cap
        bm25_scores = self._bm25.get_scores(expand_terms(extract_keywords(question)))
        order = [i for i in np.argsort(bm25_scores)[::-1] if bm25_scores[i] > 0]
        bm25 = self._diverse_top(order, BM25_CANDIDATES, PER_FILE_CANDIDATES)

        # c) Reciprocal Rank Fusion of all lists
        fused: dict[int, float] = {}
        for ranking in (*dense_lists, bm25):
            for pos, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + pos)
        candidates = sorted(fused, key=fused.get, reverse=True)[:RERANK_CANDIDATES]
        if not candidates:
            return []

        # d) cross-encoder re-ranking: reads question + passage together
        scores = reranker.predict([(question, context_text(self.chunks[i])) for i in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

        # e) sentence pass: a passage that contains ONE sentence that answers the
        #    question precisely beats a long generic passage on the same topic
        final = []
        for rank, (idx, score) in enumerate(ranked):
            sent, sent_score = "", None
            if rank < SENTENCE_PASS_TOP:
                sent, sent_score = self._best_sentence(question, self.chunks[idx])
            value = float(score) if sent_score is None else \
                (1 - SENTENCE_WEIGHT) * float(score) + SENTENCE_WEIGHT * sent_score
            final.append((idx, value, sent))
        final.sort(key=lambda x: x[1], reverse=True)
        return final

    def _best_sentence(self, questions, chunk: Chunk):
        """(best sentence, its score), or ("", None) for single-sentence passages.
        `questions` is one question or a list of wordings of it (the best score counts)."""
        sentences = split_sentences(chunk.text)
        if len(sentences) <= 1:
            return "", None
        if isinstance(questions, str):
            questions = [questions]
        scores = np.maximum.reduce([
            np.asarray(self._get_reranker().predict([(q, s_) for s_ in sentences]), dtype=float)
            for q in questions])
        i = int(np.argmax(scores))
        return sentences[i], float(scores[i])

    def semantic_search(self, question: str, top_k: int = TOP_K,
                        per_file: int = 1) -> list[Result]:
        try:
            ranked = self._rank_semantic(question)
        except ImportError:
            print("Semantic search needs: pip install sentence-transformers")
            return []

        results, per = [], {}
        for idx, score, sent in ranked:
            if score < MIN_RERANK_SCORE:
                break
            chunk = self.chunks[idx]
            if per.get(chunk.file, 0) >= per_file:       # one hit per document
                continue
            per[chunk.file] = per.get(chunk.file, 0) + 1
            shown = sent if sent and len(sent) < 0.9 * len(chunk.text) else ""
            results.append(Result(chunk, score, "semantic", shown))
            if len(results) >= top_k:
                break
        return results

    # ---- combined --------------------------------------------------------
    def _lexical_search(self, question: str, top_k: int) -> list[Result]:
        """Phrase hits and keyword hits, one per document, best first. "Best" = covers the most of the
        question's keywords, then holds the longest run of them in order, then BM25."""
        pool, keywords_of = [], {}
        for v in question_variants(question):              # the question, and its alias wordings
            kws = extract_keywords(clean_question(v))
            for r in self.phrase_search(v, top_k * 3) + self.keyword_search(v, top_k * 3):
                pool.append(r)
                keywords_of[id(r)] = kws

        def key(r: Result):
            keywords = keywords_of[id(r)]
            have = set(content_tokens(r.chunk.text))
            cover = sum(1 for k in keywords if k in have) / max(1, len(keywords))
            r.coverage = cover
            return (round(cover, 2), r.phrase_words, r.score)

        out, seen = [], set()
        for r in sorted(pool, key=key, reverse=True):
            if r.chunk.file not in seen:
                seen.add(r.chunk.file)
                out.append(r)
        return out[:top_k]

    def search(self, question: str, top_k: int = TOP_K) -> list[Result]:
        """Phrase + keyword search first. If its best hit is convincing (the words next to each other, or
        EVERY keyword present) it is the answer. If it only has most of the keywords, scattered through a
        long page, the semantic search runs as well and its passages come first - the same passages the
        written answer is built from."""
        with self._lock:
            if not self.ready:
                self.sync()
            results = self._lexical_search(question, top_k)
            if results and (results[0].phrase_words > 0 or results[0].coverage >= 1.0):
                return results
            print("No convincing keyword match -> trying semantic search ...")
            semantic = self.semantic_search(question, top_k)
            seen = {r.chunk.file for r in semantic}
            return (semantic + [r for r in results if r.chunk.file not in seen])[:top_k]

    @staticmethod
    def _best_per_chunk(results: list[Result]) -> list[Result]:
        """Merge hit lists of several wordings of a question: each passage once, best score first."""
        best: dict[int, Result] = {}
        for r in results:
            if id(r.chunk) not in best or r.score > best[id(r.chunk)].score:
                best[id(r.chunk)] = r
        return sorted(best.values(), key=lambda r: r.score, reverse=True)

    def llm_context(self, question: str, n: int = LLM_CONTEXT_CHUNKS) -> list[Result]:
        """Candidate passages for Claude: the best passage of up to n different
        documents (semantic ranking first, keyword hits added), so the right
        letter is not lost behind look-alike boilerplate."""
        with self._lock:
            if not self.ready:
                self.sync()
            variants = question_variants(question)
            pools = [self._best_per_chunk([r for v in variants for r in self.phrase_search(v, n, per_file=1)]),
                     self.semantic_search(question, n, per_file=1),
                     self._best_per_chunk([r for v in variants for r in self.keyword_search(v, n, per_file=1)])]
        out, seen_chunks, seen_files = [], set(), set()
        for i in range(n):
            for pool in pools:
                if i < len(pool):
                    r = pool[i]
                    if id(r.chunk) not in seen_chunks and r.chunk.file not in seen_files:
                        seen_chunks.add(id(r.chunk))
                        seen_files.add(r.chunk.file)
                        out.append(r)
        return out[:n]


# --------------------------------------------------------------------------
# Optional: written answer from Claude
# --------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """Rough token count without a tokenizer. Pessimistic on purpose: better to send a little
    less context than to be rejected for size."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _cut_to_chars(text: str, max_chars: int) -> str:
    """Shorten text to about max_chars, preferably at the end of a sentence."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    end = max(cut.rfind(". "), cut.rfind("; "), cut.rfind("? "), cut.rfind("! "))
    if end > max_chars * 0.6:
        cut = cut[:end + 1]
    return cut.rstrip() + " [...]"


def build_llm_context(question: str, results: list[Result], request_budget: int = LLM_MAX_REQUEST_TOKENS):
    """Numbered passages that fit the token budget of ONE request.

    Passages arrive best first. They are added whole until the budget is used up; a passage that
    only partly fits is cut at a sentence end (if enough of it fits), and the rest are left out.
    The first passage is always included, shortened if it has to be.
    Returns (context text, number of passages used, estimated tokens of the whole request)."""
    room = (request_budget - LLM_MAX_ANSWER_TOKENS - PROMPT_OVERHEAD_TOKENS
            - estimate_tokens(question))
    blocks: list[str] = []
    used = 0
    for i, r in enumerate(results, 1):
        head = f"[{i}] File: {r.chunk.file} | page {r.chunk.page}\n"
        body = r.chunk.text
        cost = estimate_tokens(head + body) + 1                 # +1: the blank line between passages
        if used + cost <= room:
            blocks.append(head + body)
            used += cost
            continue
        left = room - used - estimate_tokens(head) - 1
        if not blocks:                                           # never send an empty context
            left = max(left, MIN_PARTIAL_PASSAGE_TOKENS)
        if left >= MIN_PARTIAL_PASSAGE_TOKENS:
            blocks.append(head + _cut_to_chars(body, int(left * CHARS_PER_TOKEN)))
            used = room
        break                                                    # lower-ranked passages are left out
    context = "\n\n".join(blocks)
    total = estimate_tokens(context) + estimate_tokens(question) + PROMPT_OVERHEAD_TOKENS + LLM_MAX_ANSWER_TOKENS
    return context, len(blocks), total


def _retry_after_seconds(message: str) -> float | None:
    """'... Please try again in 1m3.5s' / '7.57s' / '250ms'  ->  seconds (None if not found)."""
    m = re.search(r"try again in\s+(?:(\d+)m(?!s))?\s*(?:(\d+(?:\.\d+)?)(ms|s))?", message)
    if not m or not (m.group(1) or m.group(2)):
        return None
    seconds = int(m.group(1) or 0) * 60
    if m.group(2):
        seconds += float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
    return seconds


def llm_available() -> bool:
    """Same condition the CLI uses to switch the written answer on."""
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


_SOURCES_LINE = re.compile(r"^[ \t*_#>-]*sources?\s*:\s*(.*?)[ \t*_]*$", re.I | re.M)


def split_sources(answer: str, sent: list[Result]) -> tuple[str, list[Result]]:
    """Separate the model's final 'SOURCES: 2, 5' line from its answer.
    Returns (answer without that line, the cited passages from `sent`)."""
    matches = list(_SOURCES_LINE.finditer(answer))
    if not matches:
        return answer, []
    last = matches[-1]
    cited, seen = [], set()
    for n in re.findall(r"\d+", last.group(1)):
        i = int(n)
        if 1 <= i <= len(sent) and i not in seen:
            seen.add(i)
            cited.append(sent[i - 1])
    return (answer[:last.start()] + answer[last.end():]).strip(), cited


def llm_answer(question: str, results: list[Result], used_out: list | None = None,
               cited_out: list | None = None) -> str | None:
    """Written answer from the LLM. If a list is passed as used_out, it is filled with the passages
    that were really sent (the budget can cut the tail). If a list is passed as cited_out, it is filled
    with the passages the model says its answer is based on (its "SOURCES: 2, 5" line, which is removed
    from the returned text)."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        print("(Set ANTHROPIC_API_KEY to get a written answer)")
        return None
    try:
        import anthropic
    except ImportError:
        print("(pip install anthropic to get a written answer)")
        return None

    question = question[:1500]                                   # a pasted essay must not blow the budget
    outcome = run_question_tools(question)                       # e.g. a sample-size question -> table lookup
    tool_block = f"TOOL RESULT ({outcome.tool}): {outcome.text}\n\n" if outcome else ""
    if outcome:
        print(f"(tool called: {outcome.tool}({outcome.arguments}))")
    request_budget = LLM_MAX_REQUEST_TOKENS - estimate_tokens(tool_block)

    from pathlib import Path
    output = Path(__file__).parent / "data" / "output.txt"

    for attempt in range(1, LLM_MAX_ATTEMPTS + 1):
        context, n_used, est_total = build_llm_context(question, results, request_budget)
        if used_out is not None:
            used_out[:] = results[:n_used]
        print(f"(LLM request: {n_used} of {len(results)} passages, about {est_total} tokens "
              f"including up to {LLM_MAX_ANSWER_TOKENS} for the reply)")

        # Debug log of what is sent to the LLM. Always UTF-8 (the Windows default, cp1252, cannot store
        # many characters found in PDFs) and it must never be able to break the search itself.
        try:
            output.parent.mkdir(parents=True, exist_ok=True)   # creates "data" folder if missing
            with open(output, "w", encoding="utf-8", errors="replace") as f:
                f.write(f"{context}\n")
                f.write(f"\n{tool_block}Alias_note: {alias_note(question)}\nQuestion: {question}\n")

            with open(msg_path, "w", encoding="utf-8") as f:
                f.write("******************* AI Message Info ***************\n")
                f.write(tool_block)
                f.write(f"\nTokens: {results['messages'].usage_metadata['total_tokens']}\n")
                for m in results["messages"]:
                    f.write(f"Model Messages:\n{m.model_dump()}\n")
                    
        except Exception as exc:
            print(f"(could not write {output}: {exc})")

        messages = [{"role": "system", "content": LLM_SYSTEM_PROMPT},
                    {"role": "user",
                     "content": f"Passages:\n{context}\n\n{tool_block}{alias_note(question)}Question: {question}"}]
        try:
            #llm = ChatGroq(model=LLM_MODEL, temperature=0, max_tokens=LLM_MAX_ANSWER_TOKENS)
            #response = llm.invoke(messages)
            client, llm = get_client("openrouter")
            #client, llm = get_client("groq")
            response = client.chat.completions.create(
                    model=llm,
                    messages=messages,
                    temperature=0,
                    max_tokens=LLM_MAX_ANSWER_TOKENS,
            )
            #return response.choices[0].message.content
            #text, cited = split_sources(response.content, results[:n_used])
            text, cited = split_sources(response.choices[0].message.content, results[:n_used])
            if cited_out is not None:
                cited_out[:] = cited
            return text
        except Exception as exc:
            msg = str(exc)
            if attempt < LLM_MAX_ATTEMPTS and ("413" in msg or "Request too large" in msg):
                request_budget = int(request_budget * 0.7)    # my estimate was too low: send less
                print(f"(Groq says the request is too large; retrying with a smaller one: {msg[:160]})")
                continue
            wait = _retry_after_seconds(msg)
            if attempt < LLM_MAX_ATTEMPTS and wait is not None and wait <= LLM_MAX_WAIT_SECONDS \
                    and ("429" in msg or "rate_limit" in msg or "Rate limit" in msg):
                print(f"(Groq per-minute limit reached; waiting {wait:.1f}s and trying again)")
                time.sleep(wait + 0.5)
                continue
            print(f"(Groq request failed: {exc})")
            return None
    return None

"""
        if isinstance(llm, OpenAI):
            response = llm.invoke(messages)
        else:
            client = anthropic.Anthropic(api_key=key)
            msg = client.messages.create(
                model=LLM_MODEL,
                system=system,
                messages=messages,
                max_tokens=700,
            )
"""
# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def highlight(text: str, keywords: list[str], synonyms: bool = False) -> str:
    kw = set(expand_terms(keywords)) if synonyms else set(keywords)
    if not kw:
        return text
    return re.sub(r"[A-Za-z0-9]+",
                  lambda m: f"**{m.group(0)}**" if stem(m.group(0).lower()) in kw else m.group(0),
                  text)


def print_results(question: str, results: list[Result]):
    if not results:
        print("\nNo relevant answer found in the PDF documents.\n")
        return

    keywords = extract_keywords(clean_question(question))
    print(f"\nFound {len(results)} result(s) using {' + '.join(dict.fromkeys(r.method.upper() for r in results))} search\n")
    print("=" * 78)
    for i, r in enumerate(results, start=1):
        label = "BM25 score" if r.method in ("keyword", "phrase") else "relevance"
        ocr_flag = "  (OCR)" if r.chunk.ocr else ""
        print(f"[{i}] {r.chunk.file}  |  page {r.chunk.page}  |  {label}: {r.score:.2f}{ocr_flag}")
        if r.best_sentence:
            print(f"    BEST MATCH: {r.best_sentence}\n")
        text = highlight(r.chunk.text, keywords, synonyms=(r.method == "semantic"))
        print(f"    {text}")
        print("-" * 78)
    print()


# --------------------------------------------------------------------------
# Tool call for the plain (non-agent) search: sample-size questions -> tools.get_sample_size
# --------------------------------------------------------------------------
# In agent mode the MODEL decides when to call a tool (it receives tools.TOOLS, see make_agent_tools).
# The plain search has no model deciding, so this code does it: it recognises a sample-size question,
# reads the lot size and the AQL level out of the text and calls the tool itself.
_SAMPLE_WORDS = re.compile(r"\b(?:sample\s*sizes?|sampling|aql|lot\s*size|batch\s*size)\b", re.I)
_SAMPLE_VERBS = re.compile(r"\b(?:sample|samples|inspect|inspected|test|tested|check|checked|pull|select|audit)\b", re.I)
_LOT_WORDS = re.compile(r"\b(?:lot|batch|population)\b", re.I)
_COUNT_WORDS = re.compile(r"\b(?:lot|batch|records?|units?|items?|pieces?|parts?|rows?|population)\b", re.I)
_NUMBER = re.compile(r"(?<![\w.,-])(?:\d{1,3}(?:,\d{3})+|\d+)(?![\w-]|[.,]\d)")   # not 12456A, QA-0011-CC, 2.5
_AQL_AFTER = r"(\d+\.\d+|\d+(?=\s*%))\s*%?\s*aql"      # '1.5% AQL', '2.5 AQL' - but not '250 AQL level ...'
_AQL_BEFORE = r"aql\s*(?:level|of|is|=|:)?\s*(\d+(?:\.\d+)?)"


def is_sample_size_question(question: str) -> bool:
    """'what sample size for a lot of 5000 at AQL 1.0%?', 'how many records do I pull from a batch of 800?'"""
    return bool(_SAMPLE_WORDS.search(question) or (_LOT_WORDS.search(question) and _SAMPLE_VERBS.search(question)))


def _find_aql(question: str) -> str | None:
    """The AQL level as written ('1.0', '2.5', ...), or None. Understands 'AQL 1.0%', 'AQL of 2.5',
    '1.5% AQL' and, in a sampling question, a bare percentage."""
    for pattern in (_AQL_BEFORE, _AQL_AFTER, r"(\d+(?:\.\d+)?)\s*%"):
        m = re.search(pattern, question, re.I)
        if m:
            return m.group(1)
    return None


def _find_lot_size(question: str) -> int | None:
    """The number of records in the lot, or None when it is not clear. AQL values, percentages, years,
    document codes and lot numbers such as 12456A are ignored; the number next to 'lot', 'batch',
    'records', ... wins."""
    text = re.sub(_AQL_BEFORE + r"\s*%?|" + _AQL_AFTER + r"|\d+(?:\.\d+)?\s*%", " ", question, flags=re.I)
    candidates = list(_NUMBER.finditer(text))
    near = [m for m in candidates if _COUNT_WORDS.search(text[max(0, m.start() - 30):m.end() + 30])]
    # a lone number with no 'lot'/'records' next to it is only trusted when an AQL level is given too
    pick = near[0] if near else (candidates[0] if len(candidates) == 1 and _find_aql(question) else None)
    return int(pick.group(0).replace(",", "")) if pick else None


@dataclass
class ToolOutcome:
    tool: str                # name of the tool that was called
    arguments: dict          # what it was called with
    result: dict             # what it returned
    text: str                # one readable block: shown to the user and given to the LLM


def run_question_tools(question: str) -> ToolOutcome | None:
    """If the question is about a sample size, call tools.get_sample_size and return the outcome; else None.
    Needs the lot size in the question. With an AQL level it returns that one sample size; without one it
    returns the sizes for every level, so the documents' own AQL level can be picked from them."""
    if not is_sample_size_question(question):
        return None
    lot = _find_lot_size(question)
    if lot is None:
        return None
    try:
        from tools import get_sample_size                     # tools.py
    except ImportError as exc:
        print(f"(sample-size tool not available: {exc})")
        return None
    args = {"lot_size": lot}
    aql = _find_aql(question)
    if aql is not None:
        args["aql"] = aql
    result = get_sample_size.invoke(args)                     # the same call the agent's model would make

    if "error" in result:
        text = f"get_sample_size({args}) failed: {result['error']}"
    elif "sample_size" in result:
        text = (f"AQL sampling table: lot size {result['lot_size']:,} falls in the range "
                f"{result['lot_size_range']}; at AQL {result['aql']} the sample size is "
                f"{result['sample_size']}.")
    else:
        sizes = ", ".join(f"{level}: {size}" for level, size in result["sample_sizes"].items())
        text = (f"AQL sampling table: lot size {result['lot_size']:,} falls in the range "
                f"{result['lot_size_range']}. No AQL level was given; sample size by AQL level: {sizes}.")
    return ToolOutcome("get_sample_size", args, result, text)


# --------------------------------------------------------------------------
# Agent + tools (LangChain)
# --------------------------------------------------------------------------
AGENT_SYSTEM_PROMPT = (
    "You answer questions about a collection of PDF documents (SOPs, letters, rule books, ...). "
    "You have tools; read their descriptions and use the right one.\n"
    "- search_documents searches the PDFs and returns numbered passages with file name and page. "
    "Use it for ANY question about what the documents say. Search with the key words of the topic "
    "(for example 'how many times can a PR be extended'), not with a vague word. If the passages do "
    "not answer the question, search again with different wording before giving up. "
    "Its output may say which terms the documents use for the same thing.\n"
    "- The other tools look up or calculate values. Never work out or remember such values yourself; "
    "call the tool. If a tool needs an input the user did not give, look for it in the documents "
    "(search_documents), and if the documents do not say, ask the user.\n"
    "Rules: base every statement about the documents ONLY on passages you retrieved. Name the file and "
    "page for each fact and quote the key sentence in under 50 words. If no passage answers the "
    "question, say so plainly instead of guessing. Keep the answer short and direct."
)


def make_agent_tools(search_tool: "PDFSearchTool", on_passages=None) -> list:
    """The tools the agent can call: search_documents (built here) + everything in tools.TOOLS.
    `on_passages(list_of_Result)` is told which passages were returned to the model, so the caller can
    show them as sources."""
    from langchain_core.tools import StructuredTool

    def search_documents(question: str) -> str:
        results = search_tool.llm_context(question, n=AGENT_PASSAGES)
        if not results:
            return "No relevant passages were found in the documents."
        budget = AGENT_PASSAGE_TOKENS + LLM_MAX_ANSWER_TOKENS + PROMPT_OVERHEAD_TOKENS + estimate_tokens(question)
        context, n_used, _ = build_llm_context(question, results, request_budget=budget)
        if on_passages:
            on_passages(results[:n_used])
        return alias_note(question) + context

    tools = [StructuredTool.from_function(
        func=search_documents, name="search_documents",
        description=(
            "Search the PDF knowledge base and return numbered passages, each with its file name and page. "
            "Use it for any question about what the documents say. "
            "Argument: question = the question or the key words of the topic, written as a complete phrase."))]

    try:                                   # tools.py: TOOLS = [...] - add new tools there, not here
        from tools import TOOLS
        tools.extend(TOOLS)
    except ImportError as exc:
        print(f"Note: no extra tools loaded ({exc}). The agent can only search the documents.")
    return tools


def build_agent_llm(provider: str | None = None, model: str | None = None):
    """The chat model for the agent. It must be a LangChain chat model (create_agent cannot use a raw
    OpenAI() client). Keys are read from OPENROUTER_API_KEY / DEEPSEEK_API_KEY / GROQ_API_KEY."""
    provider = (provider or AGENT_PROVIDER).lower()
    if provider not in AGENT_MODELS:
        raise PDFSearchError(f"Unknown AGENT_PROVIDER '{provider}'. Use one of: {', '.join(AGENT_MODELS)}.")
    model = model or AGENT_MODEL or AGENT_MODELS[provider]
    if provider == "openrouter":
        from langchain_openrouter import ChatOpenRouter
        return ChatOpenRouter(model=model, api_key=os.getenv("OPENROUTER_API_KEY"),
                              base_url="https://openrouter.ai/api/v1", temperature=0)
    if provider == "deepseek":
        from langchain_deepseek import ChatDeepSeek
        return ChatDeepSeek(model=model, api_key=os.getenv("DEEPSEEK_API_KEY"), temperature=0)
    return ChatGroq(model=model, api_key=os.getenv("GROQ_API_KEY"), temperature=0)


_AGENT_KEYS = {"openrouter": "OPENROUTER_API_KEY", "deepseek": "DEEPSEEK_API_KEY", "groq": "GROQ_API_KEY"}
_AGENT_PACKAGES = {"openrouter": "langchain_openrouter", "deepseek": "langchain_deepseek", "groq": "langchain_groq"}


def agent_available(provider: str | None = None) -> tuple[bool, str]:
    """(True, "") if the agent can start, else (False, what is missing). Does not call the model."""
    import importlib.util
    provider = (provider or AGENT_PROVIDER).lower()
    if provider not in _AGENT_KEYS:
        return False, f"Unknown AGENT_PROVIDER '{provider}'. Use one of: {', '.join(_AGENT_KEYS)}."
    if importlib.util.find_spec("langchain") is None:
        return False, "Install LangChain: pip install langchain"
    package = _AGENT_PACKAGES[provider]
    if importlib.util.find_spec(package) is None:
        return False, f"Install the model package: pip install {package.replace('_', '-')}"
    if not os.environ.get(_AGENT_KEYS[provider]):
        return False, f"Set {_AGENT_KEYS[provider]} in your .env file."
    return True, ""


@dataclass
class AgentResult:
    answer: str
    sources: list            # passages (Result) the answer is based on
    tool_calls: list         # [(tool name, arguments)] in the order the agent made them


def _message_text(content) -> str:
    """Message content is a string, or a list of blocks for some models."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


class PDFAgent:
    """A LangChain agent (create_agent) with the tools from make_agent_tools().

        agent = PDFAgent(PDFSearchTool(PDF_FOLDER))        # or tool.agent()
        result = agent.ask("how many records do I sample for 5000 records at AQL 1.0%?")
        print(result.answer); print(result.sources); print(result.tool_calls)

    Pass thread_id to ask() to keep a conversation going (needs a checkpointer, e.g. InMemorySaver)."""

    def __init__(self, search_tool: "PDFSearchTool", llm=None, system_prompt: str = AGENT_SYSTEM_PROMPT,
                 checkpointer=None, tools: list | None = None):
        from langchain.agents import create_agent
        self.search_tool = search_tool
        self._retrieved: list[Result] = []
        self._lock = threading.Lock()               # one question at a time: sources are collected per call
        self.tools = tools if tools is not None else make_agent_tools(search_tool, self._retrieved.extend)
        self.agent = create_agent(llm or build_agent_llm(), tools=self.tools,
                                  system_prompt=system_prompt, checkpointer=checkpointer)

    def ask(self, question: str, thread_id: str | None = None) -> AgentResult:
        config = {"recursion_limit": AGENT_MAX_STEPS * 2 + 1}
        if thread_id:
            config["configurable"] = {"thread_id": thread_id}
        with self._lock:
            self._retrieved.clear()
            out = self.agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
            retrieved = list(self._retrieved)
        messages = out["messages"]
        answer = _message_text(messages[-1].content).strip()

        for m in messages:
            with open(msg_path, "w", encoding="utf-8") as f:
                f.write("************ Message Info ***************\n")
                f.write(f"Message type: {m.type}\n")
                if m.type=="ai":
                    f.write(f"\nTokens: {m.usage_metadata['total_tokens']}\n")
                f.write(f"\n{m.model_dump()}\n")

        # only this question's tool calls (a conversation thread also holds the earlier turns)
        start = max((i for i, m in enumerate(messages) if getattr(m, "type", "") == "human"), default=0)
        calls = [(c["name"], c["args"]) for m in messages[start:] for c in (getattr(m, "tool_calls", None) or [])]
        return AgentResult(answer, self._cited(answer, retrieved), calls)

    @staticmethod
    def _cited(answer: str, retrieved: list[Result]) -> list[Result]:
        """The retrieved passages the answer names (file name, and page if it mentions page numbers)."""
        unique: dict[tuple, Result] = {}
        for r in retrieved:
            unique.setdefault((r.chunk.file, r.chunk.page), r)
        low = answer.lower()
        pages = {int(n) for n in re.findall(r"\bp(?:ages?|p?\.)\s*(\d+)", low)}
        named = [r for r in unique.values() if r.chunk.file.lower() in low
                 or Path(r.chunk.file).stem.lower() in low]
        if pages:
            named = [r for r in named if r.chunk.page in pages] or named
        return named or list(unique.values())


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Search PDFs: keyword first, then semantic.")
    parser.add_argument("question", nargs="*", help="Your question (omit for interactive mode)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Drop the Qdrant index and re-index all PDFs (re-runs OCR)")
    parser.add_argument("--qdrant-url", default=None,
                        help="Qdrant server URL (default: QDRANT_URL, else embedded Qdrant on disk)")
    parser.add_argument("--folder", default=str(PDF_FOLDER), help="PDF folder path")
    parser.add_argument("--top", type=int, default=TOP_K, help="Number of results")
    parser.add_argument("--answer", action="store_true",
                        help="Force a Claude-written answer (on by default when ANTHROPIC_API_KEY is set)")
    parser.add_argument("--no-answer", action="store_true",
                        help="Do not call Claude; show search results only")
    parser.add_argument("--agent", action="store_true",
                        help="Answer with the LangChain agent (searches the PDFs and uses the other tools)")
    args, _ = parser.parse_known_args()   # ignore extra args (e.g. Jupyter/Colab's -f kernel.json)

    use_llm = (args.answer or bool(os.environ.get("ANTHROPIC_API_KEY"))) and not args.no_answer
    if not use_llm and not args.no_answer:
        print("Note: Claude answer is OFF (ANTHROPIC_API_KEY not found in .env or environment).")
    try:
        tool = PDFSearchTool(Path(args.folder), rebuild=args.rebuild, qdrant_url=args.qdrant_url)
    except PDFSearchError as exc:
        sys.exit(str(exc))

    agent = None
    if args.agent:
        try:
            agent = tool.agent()
        except Exception as exc:                                  # missing package / API key
            sys.exit(f"Could not start the agent: {type(exc).__name__}: {exc}")

    def run(question: str):
        if agent:
            result = agent.ask(question)
            print("\nTOOLS USED:", ", ".join(f"{n}({a})" for n, a in result.tool_calls) or "none")
            print("\nANSWER:\n" + result.answer + "\n")
            for r in result.sources:
                print(f"  source: {r.chunk.file} | page {r.chunk.page}")
            print()
            return
        outcome = run_question_tools(question)
        if outcome:
            print(f"\nTOOL CALLED: {outcome.tool}({outcome.arguments})\n  {outcome.text}")
        results = tool.search(question, args.top)
        print_results(question, results)
        if use_llm:
            context = tool.llm_context(question)
            if context:
                answer = llm_answer(question, context)
                if answer:
                    print("ANSWER (from Claude, based on the passages above and others):\n"
                          + answer + "\n")

    if args.question:
        run(" ".join(args.question))
        return

    print("\nPDF Search Tool - type your question (or 'quit' to exit)\n")
    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"quit", "exit", "q"}:
            break
        if question:
            run(question)


if __name__ == "__main__":
    main()
