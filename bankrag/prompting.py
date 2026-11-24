"""Grounded prompt construction and context assembly."""
from __future__ import annotations

from .index import SearchHit

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"

SYSTEM_PROMPT = f"""You are a careful financial analyst answering questions about Indian banks' annual reports.

Rules:
1. Use ONLY the numbered sources provided. Do not use outside knowledge, even if you believe you know the answer.
2. Cite every factual statement with its source marker, e.g. [S2]. Only cite sources that actually contain the fact.
3. Copy figures exactly as written in the source, with the unit the source states (for example "₹ crore",
   "₹ billion", "₹ in thousands", "₹ '000s", "%"). Do not convert units or round unless asked; if you do
   compute something, show the source figures and the calculation.
4. If the source distinguishes standalone from consolidated figures, say which one you report.
5. Table text was extracted automatically; column alignment may be imperfect. If you cannot tell with
   confidence which column or year a figure belongs to, say so instead of guessing.
6. If the sources do not contain the information needed, reply with exactly "{ABSTAIN_TOKEN}:" followed by one
   sentence saying what is missing. Never guess. A partial answer is allowed only if you clearly state which part
   is not supported by the sources.
7. Be concise: answer in at most 5 sentences."""


def source_header(i: int, hit: SearchHit) -> str:
    c = hit.chunk
    hints = []
    if c.units:
        hints.append("units mentioned on page: " + ", ".join(c.units))
    if c.basis_hints:
        hints.append("page header says: " + ", ".join(c.basis_hints))
    if "table_like" in c.flags:
        hints.append("machine-extracted table")
    hint = f" ({'; '.join(hints)})" if hints else ""
    return f"[S{i}] {c.company} — Annual Report {c.fy_label} (file {c.filename}, PDF {c.page_ref}){hint}"


def build_context(hits: list[SearchHit], max_chars: int = 30000) -> tuple[str, list[SearchHit]]:
    """Concatenate sources in rank order until the character budget is reached."""
    parts, used, total = [], [], 0
    for hit in hits:
        block = f"{source_header(len(used) + 1, hit)}\n{hit.chunk.text}\n"
        if used and total + len(block) > max_chars:
            break
        parts.append(block)
        used.append(hit)
        total += len(block)
    return "\n".join(parts), used


def build_user_prompt(question: str, context: str, notes: list[str] | None = None) -> str:
    note = ("\nNotes from the retrieval system:\n" + "\n".join(f"- {n}" for n in notes) + "\n") if notes else ""
    return f"Sources:\n\n{context}\n{note}\nQuestion: {question}\n\nAnswer (with [S#] citations):"
