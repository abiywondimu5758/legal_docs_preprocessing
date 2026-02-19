#!/usr/bin/env python3
"""
Utility to convert extracted Cassation Bench decision text into structured cases.

Usage:
    python process_volume_cases.py --input Dataset/Cassation\ Bench\ Decision\ Volumes/volume_4_extracted.json \
        --output Dataset/extracted/volume_4_cleaned.json

The script expects the extracted JSON to contain a "cases" array where each element
has the raw text for an individual case. It produces a cleaned JSON file containing
structured metadata for every case, covering preprocessing steps 2-4 as described in
the preprocessing guide (structure recognition, segmentation, metadata extraction).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass
class ParsedCase:
    case_number: str
    date: str
    judges: List[str]
    petitioners: List[str]
    respondents: List[str]
    case_type: str
    case: str
    decision: str
    verdict: str
    final_decision: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "case_number": self.case_number,
            "date": self.date,
            "judges": self.judges,
            "Petitioners": self.petitioners,
            "Respondents": self.respondents,
            "case_type": self.case_type,
            "case": self.case,
            "decision": self.decision,
            "verdict": self.verdict,
            "final decision": self.final_decision,
        }


def _clean_line(line: str) -> str:
    """Trim whitespace while preserving inner spacing."""
    return line.strip()


def _normalize_label(label: str) -> str:
    """Create a comparable key for headings."""
    return re.sub(r"[፡:.\-\s/]", "", label)


def _split_heading_content(line: str) -> str:
    """Extract text that follows a colon-like delimiter in a heading line."""
    for delimiter in ("፡", ":"):
        if delimiter in line:
            _, tail = line.split(delimiter, 1)
            return tail.lstrip(" -፡።").rstrip()
    return ""


CLOSING_PHRASE = "መዝገቡ ተዘግቷል፡፡ ወደ መ/ቤት ይመለስ፡፡"


def _is_page_marker(line: str) -> bool:
    """Identify page number artefacts that should be discarded."""
    stripped = line.strip()
    return bool(stripped) and stripped.isdigit()


def _clean_text_lines(lines: Iterable[str]) -> str:
    """Join text lines while discarding blanks and page markers."""
    cleaned: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or _is_page_marker(stripped):
            continue
        cleaned.append(stripped)
    return "\n".join(cleaned).strip()


def _contains_closing_phrase(text: str) -> bool:
    return "መዝገቡ ተዘግቷል" in text


def _is_case_header_candidate(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _is_page_marker(stripped):
        return False
    if "መ/ቁ" not in stripped:
        return False
    return bool(re.search(r"\d", stripped))


def _find_case_header_index(lines: List[str]) -> Optional[int]:
    for idx, line in enumerate(lines):
        if "ዳኞች" in line:
            search_start = max(0, idx - 10)
            for back in range(idx - 1, search_start - 1, -1):
                if _is_case_header_candidate(lines[back]):
                    return back
    return None


def _is_probable_date(line: str) -> bool:
    stripped = line.strip()
    if not stripped or _is_page_marker(stripped):
        return False
    if re.search(r"\d+\s*/\s*\d+", stripped):
        return True
    return bool(re.search(r"\d", stripped)) and any(
        token in stripped for token in ("ቀን", "ሚያ", "ጥር", "ነሐ", "/")
    )


def _collect_value_lines(
    lines: List[str],
    start_idx: int,
    stop_idx: int,
    case_header: Optional[str],
) -> (List[str], int):
    """Collect value lines for a labelled section."""
    line = lines[start_idx]
    value = _split_heading_content(line)
    collected = [value] if value else []
    next_idx = start_idx + 1

    while next_idx < stop_idx:
        candidate = lines[next_idx]
        if not candidate:
            break
        if case_header and candidate == case_header:
            break
        if _contains_closing_phrase(candidate):
            break
        if any(ch in candidate for ch in ("፡", ":")):
            break
        # Stop if next line appears to begin an unlabelled section (case type).
        if " - " in candidate and not re.match(r"^\d+[\./]", candidate):
            break
        collected.append(candidate)
        next_idx += 1

    return collected, next_idx


def _expand_list(value_lines: List[str]) -> List[str]:
    """Convert captured lines into a flat list, removing numbering and empty entries."""
    results: List[str] = []
    for line in value_lines:
        parts = re.split(r"[፣,]\s*", line)
        for part in parts:
            cleaned = re.sub(r"^\d+[\./፡-]*\s*", "", part).strip()
            if cleaned:
                results.append(cleaned)
    return results


def _extract_case_blocks(raw_entries: List[Dict[str, object]]) -> List[str]:
    """Segment the raw extraction into complete case blocks."""
    ordered_entries = sorted(
        (entry for entry in raw_entries if isinstance(entry, dict)),
        key=lambda item: item.get("case_index", 0),
    )

    lines: List[str] = []
    for entry in ordered_entries:
        text = entry.get("text")
        if isinstance(text, str):
            lines.extend(text.splitlines())

    blocks: List[str] = []
    current: List[str] = []
    idx = 0
    total = len(lines)

    while idx < total:
        stripped = lines[idx].rstrip()
        if stripped or current:
            current.append(stripped)

        if _contains_closing_phrase(stripped):
            merged = stripped
            lookahead = idx
            while "ይመለስ" not in merged and lookahead + 1 < total:
                lookahead += 1
                follower = lines[lookahead].rstrip()
                current.append(follower)
                merged += " " + follower.strip()
                if follower.strip() and "ይመለስ" in follower:
                    break
            idx = lookahead

            # drop leading blanks
            while current and not current[0].strip():
                current.pop(0)

            block_lines = list(current)
            block = "\n".join(block_lines).strip()
            has_substantive_content = any(
                line.strip() and not _contains_closing_phrase(line)
                for line in block_lines
            )
            if block and has_substantive_content:
                blocks.append(block)
            current = []

        idx += 1

    return blocks


def parse_case_text(raw_text: str) -> ParsedCase:
    """Parse a single case block into structured metadata."""
    # Preserve line order but drop leading/trailing whitespace per line.
    lines = [_clean_line(line) for line in raw_text.splitlines()]
    # Remove leading empty or page marker lines.
    while lines and (not lines[0] or _is_page_marker(lines[0])):
        lines.pop(0)

    if not lines:
        raise ValueError("Encountered empty case text.")

    header_idx = _find_case_header_index(lines)
    if header_idx is None:
        raise ValueError("Unable to identify case header.")
    if header_idx > 0:
        lines = lines[header_idx:]

    # Case number and decision date.
    case_number = lines[0]
    date_line_idx = 1
    while date_line_idx < len(lines) and (
        not lines[date_line_idx] or _is_page_marker(lines[date_line_idx])
    ):
        date_line_idx += 1
    while date_line_idx < len(lines) and not _is_probable_date(lines[date_line_idx]):
        date_line_idx += 1
    if date_line_idx >= len(lines):
        raise ValueError(f"Missing date for case {case_number}")
    decision_date = lines[date_line_idx]

    # Identify major section indices.
    decision_idx: Optional[int] = None
    final_decision_idx: Optional[int] = None
    verdict_idx: Optional[int] = None
    closing_idx: Optional[int] = None

    for idx, line in enumerate(lines):
        normalized = _normalize_label(line)
        if decision_idx is None and normalized.startswith("ውሣኔ") and any(
            ch in line for ch in ("፡", ":")
        ):
            decision_idx = idx
        elif normalized == "ውሣኔ":
            final_decision_idx = idx
        elif normalized == "ፍርድ":
            verdict_idx = idx
        elif _contains_closing_phrase(line):
            closing_idx = idx

    if decision_idx is None:
        raise ValueError(f"Unable to locate decision section for case {case_number}")

    if final_decision_idx is None:
        # If no explicit heading, treat content after decision as final decision later.
        final_decision_idx = closing_idx or len(lines)

    if verdict_idx is None:
        verdict_idx = final_decision_idx

    if closing_idx is None:
        closing_idx = len(lines)

    # Parse labelled sections between the date line and the first unlabelled section.
    line_idx = date_line_idx + 1
    judges: List[str] = []
    petitioners: List[str] = []
    respondents: List[str] = []

    while line_idx < decision_idx:
        line = lines[line_idx]
        if not line:
            line_idx += 1
            continue

        normalized_label = _normalize_label(line.split("፡", 1)[0].split(":", 1)[0])

        target_field: Optional[str] = None
        if "ዳኞች" in normalized_label:
            target_field = "judges"
        elif "መልካች" in normalized_label:
            target_field = "petitioners"
        elif (
            "ተጠሪ" in normalized_label
            or "መልስሰጭ" in normalized_label
            or "መልስሰጪ" in normalized_label
            or "መልስሰጮ" in normalized_label
            or "መልስሰጭዎች" in normalized_label
            or "መ/ሰጭ" in normalized_label
        ):
            target_field = "respondents"

        if target_field is None:
            # Likely reached the case type description.
            if " - " in line:
                break
            line_idx += 1
            continue

        values, line_idx = _collect_value_lines(
            lines, line_idx, decision_idx, case_number
        )
        expanded = _expand_list(values)

        if target_field == "judges":
            judges.extend(expanded)
        elif target_field == "petitioners":
            petitioners.extend(expanded)
        elif target_field == "respondents":
            respondents.extend(expanded)

    # Ensure pointer at case description line (case type).
    while line_idx < decision_idx and not lines[line_idx]:
        line_idx += 1

    case_type = ""
    case_description_lines: List[str] = []
    if line_idx < decision_idx:
        case_line = lines[line_idx]
        if " - " in case_line:
            case_type_part, case_desc_part = case_line.split(" - ", 1)
            case_type = case_type_part.strip()
            case_description_lines.append(case_desc_part.strip())
        else:
            case_description_lines.append(case_line.strip())
        line_idx += 1

    # Collect remaining lines of the case description until decision section.
    while line_idx < decision_idx:
        case_description_lines.append(lines[line_idx])
        line_idx += 1

    case_description = _clean_text_lines(case_description_lines)

    # Decision text.
    decision_lines: List[str] = []
    decision_heading = lines[decision_idx]
    first_decision_line = _split_heading_content(decision_heading)
    if first_decision_line:
        decision_lines.append(first_decision_line)
    idx = decision_idx + 1
    while idx < verdict_idx:
        candidate = lines[idx]
        if candidate == case_number or _contains_closing_phrase(candidate):
            break
        decision_lines.append(candidate)
        idx += 1
    decision_text = _clean_text_lines(decision_lines)

    # Verdict text.
    verdict_lines: List[str] = []
    idx = verdict_idx + 1 if verdict_idx is not None else decision_idx + 1
    while idx < final_decision_idx:
        candidate = lines[idx]
        if candidate == case_number or _contains_closing_phrase(candidate):
            break
        verdict_lines.append(candidate)
        idx += 1
    verdict_text = _clean_text_lines(verdict_lines)

    # Final decision text.
    final_lines: List[str] = []
    idx = final_decision_idx + 1 if final_decision_idx < len(lines) else len(lines)
    while idx < closing_idx:
        candidate = lines[idx]
        if candidate == case_number or _contains_closing_phrase(candidate):
            break
        final_lines.append(candidate)
        idx += 1
    final_decision_text = _clean_text_lines(final_lines)

    return ParsedCase(
        case_number=case_number,
        date=decision_date,
        judges=judges,
        petitioners=petitioners,
        respondents=respondents,
        case_type=case_type,
        case=case_description,
        decision=decision_text,
        verdict=verdict_text,
        final_decision=final_decision_text,
    )


def load_extracted_cases(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_cleaned_cases(
    cases: List[ParsedCase],
    source_meta: Dict[str, object],
    output_path: Path,
) -> None:
    output = {
        "source_file": source_meta.get("source_file"),
        "total_pages": source_meta.get("total_pages"),
        "cases": [case.to_dict() for case in cases],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)


def process_file(input_path: Path, output_path: Path) -> None:
    data = load_extracted_cases(input_path)
    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("Input JSON is missing the 'cases' array.")

    case_blocks = _extract_case_blocks(raw_cases)
    parsed_cases: List[ParsedCase] = []
    skipped = 0
    for block in case_blocks:
        try:
            parsed_cases.append(parse_case_text(block))
        except ValueError:
            skipped += 1
            continue

    dump_cleaned_cases(parsed_cases, data, output_path)
    print(f"Processed {len(parsed_cases)} cases (skipped {skipped}) → {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Cassation Bench decision cases.")
    parser.add_argument("--input", required=True, type=Path, help="Path to extracted JSON file.")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination path for cleaned JSON output.",
    )
    args = parser.parse_args()
    process_file(args.input, args.output)


if __name__ == "__main__":
    main()
