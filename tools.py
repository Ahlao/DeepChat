"""
Tools the agent (see agent.py / pdf_search_tool.py) can call, besides searching the PDFs.

To add a tool: write a function with type hints, decorate it with @tool, give it a clear description
(the model reads it to decide when to call the tool) and add it to TOOLS at the bottom.
pdf_search_tool.py loads TOOLS automatically.

Tools should return an {"error": "..."} dict instead of raising, so the model can read the problem and
try again with corrected input.
"""

from langchain_core.tools import tool

from AQL_config import AQL_LEVELS, AQL_TABLE

def _normalize_aql(aql, levels: list[str] = AQL_LEVELS) -> str | None:
    """'1', '1.0', '1.0 %', '1.0%' -> '1.0%' (the table's own spelling); None if it is not an AQL level."""
    try:
        value = float(str(aql).strip().replace(" ", "").rstrip("%"))
    except ValueError:
        return None
    for level in levels:
        if abs(float(level.rstrip("%")) - value) < 1e-9:
            return level
    return None

def get_sample_sizes(lot_size: int) -> dict:
    """
    Return AQL sample sizes for a given number of records.
    """

    if isinstance(lot_size, bool) or not isinstance(lot_size, int):
        raise TypeError("Lot size must be an integer.")

    if lot_size < 1:
        raise ValueError("Lot size must be at least 1.")

    for minimum, maximum, values in AQL_TABLE:

        if minimum <= lot_size <= maximum:

            if maximum == float("inf"):
                lot_range = f"{minimum:,} & Over"
            else:
                lot_range = f"{minimum:,}-{maximum:,}"

            return {
                "lot_size": lot_size,
                "lot_size_range": lot_range,
                "sample_sizes": dict(zip(AQL_LEVELS, values))
            }

    raise ValueError("No matching lot size range found.")

@tool(description=(
    "Look up the AQL sampling table: how many records to sample from a lot. "
    "Arguments: lot_size = number of records in the lot (whole number, 1 or more, e.g. 5000); "
    f"aql = the AQL level, one of: {', '.join(AQL_LEVELS)} (a plain number such as 1 or 2.5 is accepted); "
    "optional: if left out, the sample sizes for ALL AQL levels of that lot size are returned. "
    "If the user did not give the AQL level, find out from the documents which level applies "
    "(search_documents) and ask the user if the documents do not say. "
    "Returns the lot-size range and the sample size exactly as the table shows it. "
    "If the sample size is the letter 'A', report it as 'A' and explain it only from the documents "
    "(search_documents); do not guess its meaning."))
def get_sample_size(lot_size: int, aql: str | None = None) -> dict:
    try:
        row = get_sample_sizes(int(lot_size))
    except (TypeError, ValueError) as exc:
        return {"error": str(exc)}
    if aql is None or not str(aql).strip():              # no AQL level given: the whole row of the table
        return {"lot_size": row["lot_size"], "lot_size_range": row["lot_size_range"],
                "sample_sizes": row["sample_sizes"],
                "note": "No AQL level was given: these are the sample sizes for every AQL level."}
    level = _normalize_aql(aql)
    if level is None:
        return {"error": f"'{aql}' is not an AQL level. Choose from: {', '.join(AQL_LEVELS)}"}
    return {"lot_size": row["lot_size"], "lot_size_range": row["lot_size_range"],
            "aql": level, "sample_size": row["sample_sizes"][level]}


TOOLS = [get_sample_size]
