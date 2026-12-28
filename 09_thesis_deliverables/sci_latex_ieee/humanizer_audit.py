"""
Automated De-AI Academic Humanizer Audit (aligned with AIScientists-Dev/academic-humanizer & blader/humanizer).
Scans main.tex for classic LLM writing tells, marketing inflation, em-dash overuse, and structural tropes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

AI_BANNED_LEXICON = [
    r"\bdelve\b", r"\bunderscore[sd]?\b", r"\bpivotal\b", r"\bintricate\b",
    r"\btapestry\b", r"\blandscape\b", r"\bfoster(?:s|ing|ed)?\b", r"\bleverage[sd]?\b",
    r"\bseamless(?:ly)?\b", r"\bholistic\b", r"\bgroundbreaking\b", r"\bparadigm\b",
    r"\btransformative\b", r"\brevolutioniz(?:e|ing|ed)\b", r"\bcrucial(?:ly)?\b",
    r"\bparamount\b", r"\bmultifaceted\b", r"\bsynergy\b", r"\bmeticulous(?:ly)?\b",
    r"\bcutting-edge\b", r"\bunprecedented\b", r"\bgame-chang\w*\b", r"\brobustness\s+and\s+efficiency\b",
    r"\bnot\s+only\b.{1,80}\bbut\s+also\b", r"\bit\s+is\s+worth\s+noting\b",
    r"\bin\s+the\s+realm\s+of\b", r"\bpaves?\s+the\s+way\b", r"\bsheds?\s+light\s+on\b",
]


def audit_tex(tex_path: Path) -> None:
    text = tex_path.read_text(encoding="utf-8")
    # Strip comments
    body = "\n".join(ln.split("%")[0] for ln in text.splitlines())
    hits = []
    for pat in AI_BANNED_LEXICON:
        for m in re.finditer(pat, body, flags=re.IGNORECASE):
            hits.append((pat, m.group(0)))

    em_dashes = len(re.findall(r"---|—", body))
    moreover_cnt = len(re.findall(r"\b(moreover|furthermore|additionally)\b", body, flags=re.IGNORECASE))
    words = len(re.findall(r"\b[A-Za-z]+\b", body))

    print(f"[HUMANIZER AUDIT] File: {tex_path.name}")
    print(f"  Word count (approx): {words}")
    print(f"  AI banned lexicon hits: {len(hits)} -> {hits}")
    print(f"  Em-dash count (---): {em_dashes} (target <= 2)")
    print(f"  Moreover/Furthermore/Additionally count: {moreover_cnt} (target <= 3)")
    assert len(hits) == 0, f"AI writing tells detected: {hits}"
    assert em_dashes <= 2, f"Too many em-dashes: {em_dashes}"
    assert moreover_cnt <= 3, f"Excessive robotic transitions: {moreover_cnt}"
    print("[HUMANIZER AUDIT] PASS - ZERO AI writing tells detected!")


if __name__ == "__main__":
    audit_tex(Path(__file__).resolve().parent / "main.tex")
