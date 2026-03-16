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


# Pre–case-number prefix: የሰ/መ/ቁ/, የሰበር መ/ቁ., የሠ/ መ/ ቁ., etc.
CASE_NUMBER_PREFIX_PATTERN = re.compile(
    r"የ?"  # optional የ
    r"(?:\s*(?:ሰበር|ሠበር)\s*)?"  # optional ሰበር or ሠበር
    r"(?:መ/ቁ|ሰ/\s*መ/\s*ቁ|ሠ/\s*መ/\s*ቁ)"  # core: መ/ቁ or ሰ/መ/ቁ or ሠ/መ/ቁ (spaces allowed)
    r"[.\s/]*",  # optional trailing . / space
    re.UNICODE,
)


def _normalize_case_number(header_line: str) -> str:
    """Strip common Amharic prefixes so only the case number remains."""
    tail = CASE_NUMBER_PREFIX_PATTERN.sub("", header_line)
    # Trim any leading delimiters and whitespace that might remain.
    tail = re.sub(r"^[፡:.\s/]+", "", tail)
    return tail.strip()


# End-of-case: (1) record closed/return OR (2) unreadable N judges' signature.
# Matches variants: መዝገቡ ተዘግቷል...ይመለስ, መዝገብ ይመለስ, የማይነበብ የ(አንድ|ሁለት|...) ዳኞች ፊርማ አለበት, etc.
CLOSING_PATTERN = re.compile(
    r"(?:"
    r"(?:"
    r"መዝገቡ?\s*(?:ተዘግቷል|ያለቀለት\s*ስለሆነ|ስለተወሰነ\s*ከከፍተኛ[\s\S]*?)?"
    r"(?:\s*ወደ\s*(?:መ/ቤት|መዝገብ\s*ቤት))?\s*ይመለስ"
    r"|መዝገብ\s*ይመለስ"
    r"|መዝገቡ\s*ተዘግቷል"
    r")[\s፡።]*"
    r"|"
    r"የማ(?:ይ|ን)ነበብ\s*የ(?:አንድ|ሁለት|ሶስት|ሦሥት|ሦስት|ሶሥት|አራት|አምስት|ስድስት|ሰባት|ስምንት|ዘጠኝ|አስር)\s*ዳኞች\s*ፊርማ\s*አለበት"
    r")",
    re.UNICODE,
)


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
    return CLOSING_PATTERN.search(text) is not None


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
            # Stop when we have a complete closing: "ይመለስ" (family 1) or "ፊርማ አለበት" (family 2)
            while "ይመለስ" not in merged and "ፊርማ አለበት" not in merged and lookahead + 1 < total:
                lookahead += 1
                follower = lines[lookahead].rstrip()
                current.append(follower)
                merged += " " + follower.strip()
                if follower.strip() and ("ይመለስ" in follower or "ፊርማ አለበት" in follower):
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
    raw_header = lines[0]
    case_number = _normalize_case_number(raw_header)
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
            lines, line_idx, decision_idx, raw_header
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
        if candidate == raw_header or _contains_closing_phrase(candidate):
            break
        decision_lines.append(candidate)
        idx += 1
    decision_text = _clean_text_lines(decision_lines)

    # Verdict text.
    verdict_lines: List[str] = []
    idx = verdict_idx + 1 if verdict_idx is not None else decision_idx + 1
    while idx < final_decision_idx:
        candidate = lines[idx]
        if candidate == raw_header or _contains_closing_phrase(candidate):
            break
        verdict_lines.append(candidate)
        idx += 1
    verdict_text = _clean_text_lines(verdict_lines)

    # Final decision text.
    final_lines: List[str] = []
    idx = final_decision_idx + 1 if final_decision_idx < len(lines) else len(lines)
    while idx < closing_idx:
        candidate = lines[idx]
        if candidate == raw_header or _contains_closing_phrase(candidate):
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


def _merge_cases(existing: ParsedCase, new: ParsedCase) -> ParsedCase:
    """
    Merge two ParsedCase objects that share the same normalized case_number.

    Semantics:
    - If the existing case has no verdict but the new one has ፍርድ (verdict),
      we treat the new case as the final, more complete version:
        * Overwrite date, judges, petitioners, respondents, case_type with the new ones.
        * Move the existing final_decision into decision.
        * Take the new case's final_decision (or decision) as the new final_decision.
        * Set verdict from the new case.
        * Keep the existing case text unless the new one is non-empty and the existing is empty.
    - Otherwise, keep the existing case unchanged.
    """
    # Only apply the upgrade logic when we go from "no verdict" to "has verdict".
    if not existing.verdict and new.verdict:
        # Metadata: latest wins.
        date = new.date or existing.date
        judges = new.judges or existing.judges
        petitioners = new.petitioners or existing.petitioners
        respondents = new.respondents or existing.respondents
        case_type = new.case_type or existing.case_type

        # Case description: prefer existing if present, otherwise use new.
        case_text = existing.case or new.case

        # Move the first final_decision down into decision.
        # If existing.final_decision is empty, fall back to existing.decision.
        decision_text = existing.final_decision or existing.decision

        # New final decision prefers the new final_decision, then new decision,
        # and finally falls back to the previous final_decision if everything else is empty.
        new_final = new.final_decision or new.decision or existing.final_decision

        return ParsedCase(
            case_number=existing.case_number,
            date=date,
            judges=judges,
            petitioners=petitioners,
            respondents=respondents,
            case_type=case_type,
            case=case_text,
            decision=decision_text or "",
            verdict=new.verdict,
            final_decision=new_final or "",
        )

    # Default: keep the first-seen case unchanged.
    return existing


def process_file(input_path: Path, output_path: Path) -> None:
    data = load_extracted_cases(input_path)
    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("Input JSON is missing the 'cases' array.")

    case_blocks = _extract_case_blocks(raw_cases)

    cases_by_number: Dict[str, ParsedCase] = {}
    skipped = 0

    for block in case_blocks:
        try:
            parsed = parse_case_text(block)
        except ValueError:
            skipped += 1
            continue

        key = parsed.case_number
        if key in cases_by_number:
            cases_by_number[key] = _merge_cases(cases_by_number[key], parsed)
        else:
            cases_by_number[key] = parsed

    parsed_cases = list(cases_by_number.values())

    dump_cleaned_cases(parsed_cases, data, output_path)
    print(
        f"Processed {len(parsed_cases)} unique case numbers (skipped {skipped}) → {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clean Cassation Bench decision cases.\n\n"
            "If no arguments are provided, this script will:\n"
            "  1) Look under the 'extracted' folder for JSON files\n"
            "     (produced by step1_pdf_extraction.py).\n"
            "  2) Aggregate all cases into a single cleaned JSON written into the\n"
            "     'volume_cases' folder under Dataset.\n"
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Path to a single extracted JSON file (overrides batch mode).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination path for cleaned JSON output (required if --input is used).",
    )
    args = parser.parse_args()

    # If an explicit input is provided, behave as before for single-file processing.
    if args.input is not None:
        if args.output is None:
            parser.error("--output is required when --input is provided.")
        process_file(args.input, args.output)
        return

    # Batch mode: automatically process all extracted JSON files in Dataset/extracted.
    base_dir = Path(__file__).resolve().parent
    extracted_dir = base_dir / "extracted"
    output_dir = base_dir / "volume_cases"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not extracted_dir.exists():
        raise SystemExit(f"Extracted directory not found: {extracted_dir}")

    extracted_files = sorted(extracted_dir.glob("*.json"))
    if not extracted_files:
        raise SystemExit(f"No extracted JSON files found in {extracted_dir}")

    # Aggregate all cases across all extracted JSONs into a single output file.
    all_cases_by_number: Dict[str, ParsedCase] = {}
    total_skipped = 0
    first_meta: Dict[str, object] = {}

    for input_path in extracted_files:
        data = load_extracted_cases(input_path)
        raw_cases = data.get("cases")
        if not isinstance(raw_cases, list):
            print(f"Skipping {input_path} because it has no 'cases' array.")
            continue

        if not first_meta:
            first_meta = data

        case_blocks = _extract_case_blocks(raw_cases)

        for block in case_blocks:
            try:
                parsed = parse_case_text(block)
            except ValueError:
                total_skipped += 1
                continue

            key = parsed.case_number
            if key in all_cases_by_number:
                all_cases_by_number[key] = _merge_cases(all_cases_by_number[key], parsed)
            else:
                all_cases_by_number[key] = parsed

    aggregated_cases = list(all_cases_by_number.values())

    output_path = output_dir / "all_cases_cleaned.json"
    dump_cleaned_cases(aggregated_cases, first_meta or {}, output_path)

    print(
        f"Processed {len(aggregated_cases)} unique case numbers "
        f"(skipped {total_skipped}) → {output_path}"
    )


if __name__ == "__main__":
    main()
