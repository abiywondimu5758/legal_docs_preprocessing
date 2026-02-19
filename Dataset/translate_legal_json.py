"""
Translate Legal JSON: Convert legacy Ethiopic encodings to Unicode.

Processes JSON files from PDF extraction, detecting font systems (PowerGeez,
VisualGeez, Geez1, etc.) and translating legacy encodings to Unicode Ethiopic.
Uses mapping files from Dataset/tables/ directory.

When PyICU is installed (pip install PyICU), uses ICU Transliterator with the
same rules and REVERSE direction as Java geez-lib for identical behavior.
Otherwise uses a custom byte-level parser. Table paths for ICU match the Java
library (e.g. PowerGeez uses bidirectional/PowerGeez.txt).

Extraction note: Correct translation assumes the PDF extractor outputs legacy
font bytes as Latin-1 code points (e.g. byte 0x90 → U+0090). If the extractor
uses a different mapping (e.g. WinAnsi for Identity-H fonts), bytes may differ
and translation can be wrong. Font-aware extraction (per-run font + encoding)
would allow using the exact table per span.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Ethiopic Unicode range
ETHIOPIC_FIRST, ETHIOPIC_LAST = 0x1200, 0x137F

# Threshold: if more than this ratio is already Ethiopic Unicode, skip translation
ETHIOPIC_UNICODE_THRESHOLD = 0.1  # 10%

# Path to mapping tables
TABLES_DIR = Path(__file__).parent / "tables"

# Java geez-lib uses these table paths with Transliterator.REVERSE (legacy → Unicode).
# Using the same paths ensures we get identical behavior when PyICU is available.
FONT_SYSTEM_RULES_FILES = {
    'powergeez': 'bidirectional/PowerGeez.txt',
    'geez1': 'bidirectional/PowerGeez.txt',
    'geez2': 'bidirectional/PowerGeez.txt',
    'visualgeez': 'monodirectional/VisualGeez.txt',
    'visualgeez2000': 'monodirectional/VisualGeez2000.txt',
    'geeztype': 'monodirectional/GeezType.txt',
    'geeztypenet': 'monodirectional/GeezTypeNet.txt',
    'geezfont': 'monodirectional/GeezFont.txt',
    'feedelgeez': 'monodirectional/FeedelGeez.txt',
    'feedelgeezii': 'monodirectional/FeedelGeez.txt',
    'feedelgeezigna': 'monodirectional/FeedelGeezigna.txt',
    'feedelgeeznewab': 'monodirectional/FeedelGeezNewA.txt',
    'ncic': 'monodirectional/NCICAgafari.txt',
    'samawerfa': 'monodirectional/Samawerfa.txt',
    'brana': 'bidirectional/BranaI.txt',
}

# PyICU: use real ICU engine (same as Java) when available
try:
    import icu
    _ICU_AVAILABLE = True
except ImportError:
    icu = None
    _ICU_AVAILABLE = False


def parse_hex_code(hex_str: str) -> bytes:
    """
    Parse hex code like \\x47 or \\u201a into bytes.
    Note: \\u codes in legacy encoding files represent byte values, not Unicode characters.
    For values > 255, we take the low byte (legacy encodings use extended ASCII).
    """
    hex_str = hex_str.strip()
    if hex_str.startswith('\\x'):
        # Single byte hex: \x47
        hex_val = int(hex_str[2:], 16)
        if hex_val > 0xFF:
            hex_val = hex_val & 0xFF
        return bytes([hex_val])
    elif hex_str.startswith('\\u'):
        # Unicode code point notation (4 hex digits): \u201a
        # In legacy encoding context, these represent byte values
        # Values > 255 are treated as extended ASCII (take low byte)
        unicode_val = int(hex_str[2:], 16)
        byte_val = unicode_val & 0xFF
        return bytes([byte_val])
    else:
        # Try to parse as hex directly
        try:
            hex_val = int(hex_str, 16)
            if hex_val > 0xFF:
                hex_val = hex_val & 0xFF
            return bytes([hex_val])
        except ValueError:
            pass
    return b''


def parse_icu_mapping_file(file_path: Path) -> Dict[bytes, str]:
    """
    Parse ICU transform rule file (monodirectional format).
    Returns dictionary mapping legacy byte sequences to Unicode characters.
    """
    if not file_path.exists():
        logger.warning(f"Mapping file not found: {file_path}")
        return {}
    
    variables: Dict[str, List[bytes]] = {}
    mapping: Dict[bytes, str] = {}
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Remove BOM if present
        content = content.replace('\ufeff', ' ')
        
        lines = content.split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue
            
            # Parse variable definitions: $kaib = [ \x3c ] ; or $kaib = \x3c ;
            var_match = re.match(r'\$(\w+)\s*=\s*\[?\s*(.+?)\s*\]?\s*;', line)
            if var_match:
                var_name = var_match.group(1)
                var_value = var_match.group(2).strip()
                
                # Parse variable value (can be single value or list)
                var_bytes = []
                
                # Check if it's a list format: [ value1 value2 ... ]
                if var_value.startswith('[') and var_value.endswith(']'):
                    # Extract everything inside brackets
                    inner = var_value[1:-1].strip()
                    # Split by whitespace and parse each item
                    items = re.split(r'\s+', inner)
                    for item in items:
                        item = item.strip()
                        if not item:
                            continue
                        # Check if it's a hex code
                        hex_match = re.search(r'\\[xu][0-9a-fA-F]+', item)
                        if hex_match:
                            var_bytes.append(parse_hex_code(hex_match.group()))
                        elif len(item) == 1:
                            # Single character literal
                            var_bytes.append(item.encode('latin-1'))
                else:
                    # Single value (with or without brackets in the match)
                    hex_code = re.search(r'\\[xu][0-9a-fA-F]+', var_value)
                    if hex_code:
                        var_bytes.append(parse_hex_code(hex_code.group()))
                    elif len(var_value) == 1:
                        # Single character literal
                        var_bytes.append(var_value.encode('latin-1'))
                
                if var_bytes:
                    variables[var_name] = var_bytes
                continue
            
            # Parse mapping rules: ሁ ← \x47 $kaib ;  (monodirectional)
            # Or: ሁ ↔ \x47 ;  (bidirectional - we use Unicode → legacy direction)
            rule_match = re.match(r'([^\s←↔]+)\s*(?:←|↔)\s*(.+?)\s*;', line)
            if rule_match:
                unicode_char = rule_match.group(1).strip()
                legacy_part = rule_match.group(2).strip()
                
                # Skip if unicode_char is empty (diacritic stripping rule)
                if not unicode_char or unicode_char == '':
                    continue
                
                # Parse legacy encoding part
                # Can contain: hex codes, variables, or literal characters
                # Need to handle variable expansion properly
                
                # Split into parts: variables, hex codes, literals
                parts = []
                remaining = legacy_part
                
                # Find all variables, hex codes, and literals
                pattern = r'(\$[a-zA-Z_]+|\\[xu][0-9a-fA-F]+|\'[^\']+\'|[^\s\$\\\']+)'
                matches = re.finditer(pattern, legacy_part)
                
                part_list = []
                for match in matches:
                    part = match.group(0).strip()
                    if part:
                        part_list.append(part)
                
                # Expand variables and create byte sequences
                # Handle format like: ፀ ← [\x5d \x7b] ; which means ፀ can be EITHER \x5d OR \x7b
                def expand_parts(parts_list, var_dict):
                    """Recursively expand variables to create all byte sequence combinations."""
                    if not parts_list:
                        return [b'']
                    
                    first = parts_list[0]
                    rest_expanded = expand_parts(parts_list[1:], var_dict)
                    
                    first_bytes_list = []
                    
                    if first.startswith('$'):
                        # Variable reference - expand to all possible values
                        var_name = first[1:]
                        if var_name in var_dict:
                            first_bytes_list = var_dict[var_name]
                        else:
                            first_bytes_list = [b'']  # Unknown variable, skip
                    elif first.startswith('\\x') or first.startswith('\\u'):
                        # Hex code
                        hex_bytes = parse_hex_code(first)
                        if hex_bytes:
                            first_bytes_list = [hex_bytes]
                    elif first.startswith("'") and first.endswith("'"):
                        # Literal character
                        char = first[1:-1]
                        first_bytes_list = [char.encode('latin-1')]
                    else:
                        # Try as literal character
                        try:
                            first_bytes_list = [first.encode('latin-1')]
                        except:
                            first_bytes_list = [b'']
                    
                    # Combine first bytes with rest
                    result = []
                    for first_bytes in first_bytes_list:
                        for rest_bytes in rest_expanded:
                            result.append(first_bytes + rest_bytes)
                    return result
                
                # Check if the rule has a list format like: [\x5d \x7b] or [i \x5d]
                # This means the Unicode char can be produced by ANY of the values in the list
                list_match = re.match(r'\[(.+?)\]', legacy_part)
                if list_match:
                    # This is a list format - create separate mappings for each option
                    list_content = list_match.group(1)
                    # Split by whitespace
                    items = re.split(r'\s+', list_content.strip())
                    for item in items:
                        item = item.strip()
                        if not item:
                            continue
                        # Parse this item
                        if item.startswith('\\x') or item.startswith('\\u'):
                            hex_bytes = parse_hex_code(item)
                            if hex_bytes:
                                mapping[hex_bytes] = unicode_char
                        elif len(item) == 1:
                            # Single character
                            mapping[item.encode('latin-1')] = unicode_char
                else:
                    # Normal format - expand variables
                    byte_sequences = expand_parts(part_list, variables)
                    # Add all byte sequences to mapping
                    for legacy_bytes in byte_sequences:
                        if legacy_bytes:
                            mapping[legacy_bytes] = unicode_char
        
        logger.info(f"Loaded {len(mapping)} mappings from {file_path.name}")
        return mapping
        
    except Exception as e:
        logger.error(f"Error parsing mapping file {file_path}: {e}")
        return {}


def build_icu_transliterators(tables_dir: Path) -> Dict[str, "icu.Transliterator"]:
    """
    Build ICU Transliterator instances from rules files (same engine as Java geez-lib).
    Uses REVERSE direction so legacy bytes (as Latin-1 string) → Unicode.
    Returns {} if PyICU is not available.
    """
    if not _ICU_AVAILABLE or icu is None:
        return {}
    result = {}
    for font_system, rel_path in FONT_SYSTEM_RULES_FILES.items():
        path = tables_dir / rel_path
        if not path.exists():
            continue
        try:
            with open(path, 'r', encoding='utf-8') as f:
                rules_text = f.read().replace('\ufeff', ' ')
            # Java uses Transliterator.REVERSE: legacy (right side) → Unicode (left side)
            trans = icu.Transliterator.createFromRules(
                f"GeezLib-{font_system}",
                rules_text,
                icu.UTransDirection.REVERSE,
            )
            result[font_system] = trans
        except Exception as e:
            logger.warning(f"PyICU: could not create transliterator for {font_system} from {path}: {e}")
    if result:
        logger.info(f"PyICU: loaded {len(result)} transliterators (legacy→Unicode)")
    return result


def load_font_mappings(tables_dir: Path) -> Dict[str, Dict[bytes, str]]:
    """
    Load all mapping files from tables directory.
    Returns dictionary: {font_system_name: {legacy_bytes: unicode_char}}
    """
    mappings = {}
    
    # Map font system names to their mapping files (custom parser fallback)
    font_system_files = {
        'powergeez': tables_dir / 'monodirectional' / 'PowerGeez.txt',
        'visualgeez': tables_dir / 'monodirectional' / 'VisualGeez.txt',
        'visualgeez2000': tables_dir / 'monodirectional' / 'VisualGeez2000.txt',
        'geez1': tables_dir / 'monodirectional' / 'PowerGeez.txt',  # Geez1 uses PowerGeez encoding
        'geez2': tables_dir / 'monodirectional' / 'PowerGeez.txt',  # Geez2 uses PowerGeez encoding
        'geeztype': tables_dir / 'monodirectional' / 'GeezType.txt',
        'geeztypenet': tables_dir / 'monodirectional' / 'GeezTypeNet.txt',
        'geezfont': tables_dir / 'monodirectional' / 'GeezFont.txt',
        'feedelgeez': tables_dir / 'monodirectional' / 'FeedelGeez.txt',
        'feedelgeezii': tables_dir / 'monodirectional' / 'FeedelGeez.txt',
        'feedelgeezigna': tables_dir / 'monodirectional' / 'FeedelGeezigna.txt',
        'feedelgeeznewab': tables_dir / 'monodirectional' / 'FeedelGeezNewA.txt',
        'ncic': tables_dir / 'monodirectional' / 'NCICAgafari.txt',
        'samawerfa': tables_dir / 'monodirectional' / 'Samawerfa.txt',
        'brana': tables_dir / 'bidirectional' / 'BranaI.txt',  # Uses bidirectional
    }
    
    for font_system, file_path in font_system_files.items():
        if file_path.exists():
            mappings[font_system] = parse_icu_mapping_file(file_path)
        else:
            logger.warning(f"Mapping file not found for {font_system}: {file_path}")
    
    return mappings


def detect_font_system_from_font_name(font_name: str, available_fonts: List[Dict]) -> Optional[str]:
    """
    Detect font system from font name and available fonts list.
    Returns font system name or None.
    """
    font_name_lower = font_name.lower()
    
    # Check against available fonts in JSON
    for font_info in available_fonts:
        font_info_name = font_info.get('font_name', '').lower()
        if font_name_lower in font_info_name or font_info_name in font_name_lower:
            # Extract font system from font name
            if 'powergeez' in font_info_name or 'geez-1' in font_info_name or 'geez-2' in font_info_name or 'geez-3' in font_info_name:
                return 'powergeez'
            elif 'geez1normal' in font_info_name or 'geez1' in font_info_name:
                return 'geez1'
            elif 'geez2normal' in font_info_name or 'geez2' in font_info_name:
                return 'geez2'
            elif 'visualgeez' in font_info_name or 'vg2' in font_info_name:
                if '2000' in font_info_name:
                    return 'visualgeez2000'
                return 'visualgeez'
            elif 'geeztype' in font_info_name:
                if 'net' in font_info_name:
                    return 'geeztypenet'
                return 'geeztype'
            elif 'geezfont' in font_info_name:
                return 'geezfont'
            elif 'feedel' in font_info_name or 'geezii' in font_info_name:
                if 'geezigna' in font_info_name:
                    return 'feedelgeezigna'
                elif 'geezii' in font_info_name:
                    return 'feedelgeezii'
                elif 'new' in font_info_name:
                    return 'feedelgeeznewab'
                return 'feedelgeez'
            elif 'ncic' in font_info_name or 'agafari' in font_info_name or 'agf' in font_info_name:
                return 'ncic'
            elif 'samawerfa' in font_info_name or 'addis98' in font_info_name:
                return 'samawerfa'
            elif 'brana' in font_info_name:
                return 'brana'
    
    # Fallback: check font_name directly
    if 'powergeez' in font_name_lower or 'geez-1' in font_name_lower or 'geez-2' in font_name_lower or 'geez-3' in font_name_lower:
        return 'powergeez'
    elif 'geez1normal' in font_name_lower or 'geez1' in font_name_lower:
        return 'geez1'
    elif 'geez2normal' in font_name_lower or 'geez2' in font_name_lower:
        return 'geez2'
    elif 'visualgeez' in font_name_lower or 'vg2' in font_name_lower:
        if '2000' in font_name_lower:
            return 'visualgeez2000'
        return 'visualgeez'
    
    return None


def detect_font_system_from_text(text: str, available_fonts: List[Dict], font_mappings: Dict[str, Dict[bytes, str]]) -> Optional[str]:
    """
    Detect which font system to use for a text segment by trying mappings.
    Returns the font system that produces the most Ethiopic Unicode characters.
    """
    if not text:
        return None
    
    # Convert text to bytes for matching
    try:
        text_bytes = text.encode('latin-1', errors='ignore')
    except:
        text_bytes = text.encode('utf-8', errors='ignore')
    
    best_font_system = None
    best_score = 0
    
    # Try each font system mapping
    for font_system, mapping in font_mappings.items():
        if not mapping:
            continue
        
        # Count how many mappings would match
        matches = 0
        total_checked = 0
        
        # Check first 100 bytes for quick detection
        sample_bytes = text_bytes[:100]
        for legacy_bytes, unicode_char in mapping.items():
            if len(legacy_bytes) > len(sample_bytes):
                continue
            if legacy_bytes in sample_bytes:
                matches += 1
            total_checked += 1
        
        # Score based on match ratio
        if total_checked > 0:
            score = matches / total_checked
            if score > best_score:
                best_score = score
                best_font_system = font_system
    
    # If no good match found, try to detect from available fonts
    if best_score < 0.01 and available_fonts:
        # Check most common fonts first
        sorted_fonts = sorted(available_fonts, key=lambda x: x.get('occurrences', 0), reverse=True)
        for font_info in sorted_fonts[:5]:  # Check top 5 fonts
            font_name = font_info.get('font_name', '')
            detected = detect_font_system_from_font_name(font_name, available_fonts)
            if detected and detected in font_mappings:
                return detected
    
    return best_font_system if best_score > 0.01 else None


def dump_segment_bytes(segment: str) -> str:
    """
    Diagnostic: return hex dump of the bytes that would be passed to the
    legacy→Unicode mapper (segment encoded as Latin-1). Use to verify what
    the extractor produced vs what a given table expects.
    """
    try:
        b = segment.encode("latin-1", errors="replace")
    except Exception:
        b = bytes(ord(c) & 0xFF for c in segment)
    hex_str = " ".join(f"{x:02x}" for x in b)
    return f"bytes ({len(b)}): {hex_str}"


def get_ethiopic_unicode_ratio(text: str) -> float:
    """Calculate ratio of Ethiopic Unicode characters in text."""
    if not text:
        return 0.0
    total = len(text)
    ethiopic_count = sum(1 for c in text if ETHIOPIC_FIRST <= ord(c) <= ETHIOPIC_LAST)
    return ethiopic_count / total if total > 0 else 0.0


def is_ethiopic_unicode_char(char: str) -> bool:
    """Check if a character is Ethiopic Unicode."""
    if not char:
        return False
    return ETHIOPIC_FIRST <= ord(char) <= ETHIOPIC_LAST


def looks_like_legacy_encoding(text: str) -> bool:
    """
    Heuristic to determine if a text segment looks like legacy encoding.
    Returns True if the segment might be legacy-encoded Ge'ez.
    """
    if not text:
        return False
    
    # Skip if already mostly Ethiopic Unicode
    ethiopic_count = sum(1 for c in text if ETHIOPIC_FIRST <= ord(c) <= ETHIOPIC_LAST)
    if ethiopic_count / len(text) > 0.5:
        return False
    
    # Common legacy encoding markers/patterns
    legacy_markers = [
        '¡', '„', '…', '‰', 'Š', '‹', 'Œ', 'Ž', '•', '—', '™', 'š', '›', 'œ', 'ž', 'Ÿ',
        '¨', '©', 'ª', '«', '¬', '®', '¯', '°', '±', '²', '³', '´', 'µ', '¶', '·', '¸',
        '¹', 'º', '»', '¼', '½', '¾', '¿', 'À', 'Á', 'Â', 'Ã', 'Ä', 'Å', 'Æ', 'Ç', 'È',
        'É', 'Ê', 'Ë', 'Ì', 'Í', 'Î', 'Ï', 'Ð', 'Ñ', 'Ò', 'Ó', 'Ô', 'Õ', 'Ö', '×', 'Ø',
        'Ù', 'Ú', 'Û', 'Ü', 'Ý', 'Þ', 'ß', 'à', 'á', 'â', 'ã', 'ä', 'å', 'æ', 'ç', 'è',
        'é', 'ê', 'ë', 'ì', 'í', 'î', 'ï', 'ð', 'ñ', 'ò', 'ó', 'ô', 'õ', 'ö', '÷', 'ø',
        'ù', 'ú', 'û', 'ü', 'ý', 'þ', 'ÿ'
    ]
    
    # Check for legacy markers
    has_legacy_markers = any(c in legacy_markers for c in text)
    
    # Check for common legacy patterns
    has_special_chars = any(c in '\\[]{}|^~`§–—' for c in text)
    
    # Check for mixed case (legacy often mixes case)
    has_mixed_case = any(c.islower() for c in text) and any(c.isupper() for c in text)
    
    # Check for patterns like: M}iUÍH¦, „\\¶¬, ¡dUi, etc.
    # These patterns have: letters + special chars + extended ASCII
    has_legacy_pattern = bool(re.search(r'[A-Za-z][^\w\s\u1200-\u137F]', text))
    
    # If it looks like plain English (all lowercase/uppercase words with spaces), probably not legacy
    if re.match(r'^[A-Za-z\s.,!?;:]+$', text.strip()) and not has_special_chars:
        return False
    
    # If it has legacy markers, special chars, mixed case, or legacy patterns, treat as legacy
    if has_legacy_markers or has_special_chars or has_legacy_pattern:
        return True
    
    # If it's short and has mixed case, might be legacy
    if len(text) < 30 and has_mixed_case:
        return True
    
    # Check if it has extended ASCII (128-255) which is common in legacy encodings
    extended_ascii_count = sum(1 for c in text if 128 <= ord(c) < 256)
    if extended_ascii_count > 0 and extended_ascii_count / len(text) > 0.1:
        return True
    
    return False


def translate_segment(
    text: str,
    mapping: Dict[bytes, str],
    all_mappings: Dict[str, Dict[bytes, str]] = None,
    font_system: Optional[str] = None,
    icu_transliterators: Optional[Dict] = None,
) -> str:
    """
    Translate only the non-Unicode segments of a string.
    When PyICU is available and font_system/icu_transliterators are provided,
    uses ICU Transliterator (same engine as Java geez-lib) for legacy segments.
    Otherwise uses byte-level mapping with longest-match.
    """
    if not text or not mapping:
        return text

    # Prefer ICU when available (identical behavior to Java geez-lib)
    use_icu = (
        _ICU_AVAILABLE
        and font_system
        and icu_transliterators
        and font_system in icu_transliterators
    )
    
    # Split text into segments: Ethiopic Unicode blocks vs everything else
    ethiopic_pattern = f'[{chr(ETHIOPIC_FIRST)}-{chr(ETHIOPIC_LAST)}]+'
    segments = re.split(f'({ethiopic_pattern})', text)
    
    translated_parts = []
    
    # Sort mappings by length (descending) for longest-match-first (fallback)
    sorted_mappings = sorted(mapping.items(), key=lambda x: len(x[0]), reverse=True)
    
    for seg in segments:
        if not seg:
            continue
            
        # If segment is already Unicode Ethiopic, keep it as is
        if re.match(f'^{ethiopic_pattern}$', seg):
            translated_parts.append(seg)
        else:
            # Only translate if it looks like legacy encoding
            if looks_like_legacy_encoding(seg):
                try:
                    seg_bytes = seg.encode('latin-1', errors='ignore')
                except Exception:
                    seg_bytes = bytes(ord(c) & 0xFF for c in seg)

                if use_icu:
                    # Legacy bytes as Latin-1 string → ICU (REVERSE rules) → Unicode
                    try:
                        input_str = seg_bytes.decode('latin-1')
                        out = icu_transliterators[font_system].transliterate(input_str)
                        translated_parts.append(out)
                        continue  # skip byte-mapping below
                    except Exception as e:
                        logger.debug(f"ICU transliteration failed for segment, falling back to byte mapping: {e}")

                # Byte-level mapping (custom parser fallback)
                result_chars = []
                i = 0
                replacements_made = 0
                
                while i < len(seg_bytes):
                    matched = False
                    
                    # Try each mapping (longest first)
                    for legacy_bytes, unicode_char in sorted_mappings:
                        if i + len(legacy_bytes) <= len(seg_bytes):
                            if seg_bytes[i:i+len(legacy_bytes)] == legacy_bytes:
                                result_chars.append(unicode_char)
                                i += len(legacy_bytes)
                                matched = True
                                replacements_made += 1
                                break
                    
                    if not matched:
                        # No mapping found, preserve original character
                        char_code = seg_bytes[i]
                        char = chr(char_code) if char_code < 256 else '?'
                        result_chars.append(char)
                        i += 1
                
                translated_seg = ''.join(result_chars)
                
                # If no replacements were made and we have other mappings, try them
                if replacements_made == 0 and all_mappings and len(seg_bytes) > 0:
                    # Try other font systems
                    best_result = translated_seg
                    best_ethiopic_count = sum(1 for c in translated_seg if ETHIOPIC_FIRST <= ord(c) <= ETHIOPIC_LAST)
                    
                    for other_system, other_mapping in all_mappings.items():
                        if other_mapping == mapping:  # Skip the one we already tried
                            continue
                        
                        # Try translating with this mapping
                        other_sorted = sorted(other_mapping.items(), key=lambda x: len(x[0]), reverse=True)
                        other_result_chars = []
                        other_i = 0
                        other_replacements = 0
                        
                        while other_i < len(seg_bytes):
                            matched = False
                            for legacy_bytes, unicode_char in other_sorted:
                                if other_i + len(legacy_bytes) <= len(seg_bytes):
                                    if seg_bytes[other_i:other_i+len(legacy_bytes)] == legacy_bytes:
                                        other_result_chars.append(unicode_char)
                                        other_i += len(legacy_bytes)
                                        matched = True
                                        other_replacements += 1
                                        break
                            
                            if not matched:
                                char_code = seg_bytes[other_i]
                                char = chr(char_code) if char_code < 256 else '?'
                                other_result_chars.append(char)
                                other_i += 1
                        
                        other_result = ''.join(other_result_chars)
                        other_ethiopic_count = sum(1 for c in other_result if ETHIOPIC_FIRST <= ord(c) <= ETHIOPIC_LAST)
                        
                        # Use this result if it produced more Ethiopic characters
                        if other_ethiopic_count > best_ethiopic_count and other_replacements > 0:
                            best_result = other_result
                            best_ethiopic_count = other_ethiopic_count
                    
                    translated_seg = best_result
                
                translated_parts.append(translated_seg)
            else:
                # Doesn't look like legacy encoding, preserve as-is
                translated_parts.append(seg)
    
    return ''.join(translated_parts)


def post_process_cleanup(text: str) -> str:
    """
    Post-processing cleanup to replace common legacy punctuation remnants
    and fix context-based issues.
    """
    if not text:
        return text
    
    # Common patterns that might be remnants:
    # - Single 'i' in the middle of Ethiopic text might be a remnant
    # - Brackets that didn't map correctly
    # - Other single-character ASCII that appears between Ethiopic
    
    # For now, keep the text as-is since aggressive cleanup might remove valid content
    # This can be enhanced later with more specific patterns
    
    return text


def auto_detect_and_translate(
    text: str,
    all_mappings: Dict[str, Dict[bytes, str]],
    available_fonts: List[Dict] = None,
    icu_transliterators: Optional[Dict] = None,
) -> Tuple[str, str]:
    """
    Try multiple font systems and pick the one that produces the most Ethiopic Unicode.
    Returns (translated_text, font_system_name).
    """
    if not text:
        return text, None
    
    results = {}
    icu_transliterators = icu_transliterators or {}
    
    # Priority order: try common systems first
    priority_systems = ['powergeez', 'visualgeez', 'geez1', 'geez2', 'ncic', 'brana']
    other_systems = [k for k in all_mappings.keys() if k not in priority_systems]
    systems_to_try = priority_systems + other_systems
    
    for system_name in systems_to_try:
        if system_name not in all_mappings or not all_mappings[system_name]:
            continue
        
        mapping = all_mappings[system_name]
        translated = translate_segment(
            text, mapping,
            font_system=system_name,
            icu_transliterators=icu_transliterators,
        )
        
        # Score based on how many Unicode Ethiopic characters are in the result
        unicode_count = len(re.findall(f'[{chr(ETHIOPIC_FIRST)}-{chr(ETHIOPIC_LAST)}]', translated))
        total_chars = len(translated) if translated else 1
        unicode_ratio = unicode_count / total_chars if total_chars > 0 else 0
        
        results[system_name] = {
            'translated': translated,
            'unicode_count': unicode_count,
            'unicode_ratio': unicode_ratio
        }
    
    # Pick the system that produced the most Ethiopic Unicode characters
    if not results:
        return text, None
    
    # Prefer systems with higher Unicode ratio and count
    best_system = max(results.keys(), 
                     key=lambda k: (results[k]['unicode_ratio'], results[k]['unicode_count']))
    
    # Only use result if it has reasonable Unicode content
    if results[best_system]['unicode_ratio'] > 0.05 or results[best_system]['unicode_count'] > 10:
        return results[best_system]['translated'], best_system
    
    return text, None


def translate_text_with_mapping(text: str, mapping: Dict[bytes, str]) -> str:
    """
    Translate text using byte-level mapping dictionary.
    Uses longest-match-first strategy.
    Handles mixed Unicode/legacy content by preserving already-Unicode Ethiopic.
    """
    if not text or not mapping:
        return text
    
    # Check if text is already mostly Unicode Ethiopic
    ethiopic_ratio = get_ethiopic_unicode_ratio(text)
    if ethiopic_ratio > 0.5:  # More than 50% already Unicode
        # Text is likely already converted, skip translation
        return text
    
    # Convert text to bytes using latin-1 (preserves byte values 0-255)
    try:
        text_bytes = text.encode('latin-1', errors='ignore')
    except:
        # Fallback: try to preserve byte values
        text_bytes = bytes(ord(c) & 0xFF for c in text)
    
    # Sort mappings by length (descending) for longest-match-first
    sorted_mappings = sorted(mapping.items(), key=lambda x: len(x[0]), reverse=True)
    
    result_chars = []
    i = 0
    replacements_made = 0
    
    while i < len(text_bytes):
        matched = False
        
        # Try each mapping (longest first)
        for legacy_bytes, unicode_char in sorted_mappings:
            if i + len(legacy_bytes) <= len(text_bytes):
                if text_bytes[i:i+len(legacy_bytes)] == legacy_bytes:
                    result_chars.append(unicode_char)
                    i += len(legacy_bytes)
                    replacements_made += 1
                    matched = True
                    break
        
        if not matched:
            # No mapping found, check if it's already Unicode Ethiopic
            char_code = text_bytes[i]
            char = chr(char_code) if char_code < 256 else '?'
            
            # If it's already Ethiopic Unicode, preserve it
            if ETHIOPIC_FIRST <= ord(char) <= ETHIOPIC_LAST:
                result_chars.append(char)
            else:
                # Try to decode as latin-1 character
                try:
                    result_chars.append(chr(char_code))
                except:
                    result_chars.append('?')
            i += 1
    
    result = ''.join(result_chars)
    
    if replacements_made > 0:
        logger.debug(f"Made {replacements_made} replacements")
    
    return result


def translate_legal_json(
    input_json_path: str,
    output_json_path: Optional[str] = None,
    font_system: Optional[str] = None,
) -> Dict:
    """
    Translate legacy encoding in JSON pages to Unicode Ethiopic.
    
    Args:
        input_json_path: Path to input JSON file
        output_json_path: Optional output path (default: unicode_bench_decisions.json)
        font_system: Optional font system override (if None, auto-detects per segment)
        
    Returns:
        Translated data dictionary
    """
    input_path = Path(input_json_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSON not found: {input_json_path}")
    
    logger.info(f"Loading JSON from: {input_path}")
    
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Load all font mappings
    logger.info("Loading font mappings from tables directory...")
    font_mappings = load_font_mappings(TABLES_DIR)
    
    if not font_mappings:
        raise ValueError("No font mappings loaded! Check Dataset/tables/ directory.")

    # Build ICU transliterators when PyICU is available (same engine as Java geez-lib)
    icu_transliterators = build_icu_transliterators(TABLES_DIR)
    if not icu_transliterators and _ICU_AVAILABLE:
        logger.warning("PyICU is available but no transliterators were built; check table paths.")
    
    logger.info(f"Loaded mappings for {len(font_mappings)} font systems")
    
    # Get available fonts from JSON
    available_fonts = []
    if "extraction_metadata" in data and "fonts_and_encodings" in data["extraction_metadata"]:
        fonts_info = data["extraction_metadata"]["fonts_and_encodings"]
        if fonts_info.get("found") and "fonts" in fonts_info:
            available_fonts = fonts_info["fonts"]
            logger.info(f"Found {len(available_fonts)} fonts in PDF metadata")
    
    # Process pages
    pages = data.get("pages", [])
    translated_count = 0
    skipped_count = 0
    font_systems_used = {}
    
    for page in pages:
        original_text = page.get("text", "")
        if not original_text:
            continue
        
        # Check if text is already fully Unicode (high threshold to skip)
        # But even if mostly Unicode, we should still process to catch any legacy segments
        ethiopic_ratio = get_ethiopic_unicode_ratio(original_text)
        
        # Only skip if it's almost entirely Unicode AND has no legacy markers
        has_legacy_markers = any(ord(c) >= 128 and ord(c) < 256 for c in original_text if 0x1200 <= ord(c) <= 0x137F or ord(c) < 128)
        if ethiopic_ratio > 0.95 and not has_legacy_markers:  # More than 95% Unicode and no legacy markers
            logger.debug(
                f"Page {page.get('page_number', '?')}: Skipping (already {ethiopic_ratio:.1%} Ethiopic Unicode, no legacy markers)"
            )
            skipped_count += 1
            continue
        
        # Detect font system for this text segment
        if font_system:
            detected_font_system = font_system.lower()
            mapping = font_mappings.get(detected_font_system)
            if not mapping:
                logger.warning(f"Page {page.get('page_number', '?')}: No mapping found for font system '{detected_font_system}'")
                skipped_count += 1
                continue
            
            # Translate using specified font system (ICU when available, else byte mapping)
            translated_text = translate_segment(
                original_text, mapping, font_mappings,
                font_system=detected_font_system, icu_transliterators=icu_transliterators
            )
        else:
            # Auto-detect and translate using multi-pass scoring
            translated_text, detected_font_system = auto_detect_and_translate(
                original_text, font_mappings, available_fonts, icu_transliterators=icu_transliterators
            )
            
            # If auto-detection failed, try fallback detection
            if not detected_font_system:
                detected_font_system = detect_font_system_from_text(
                    original_text, available_fonts, font_mappings
                )
                
                if not detected_font_system and available_fonts:
                    # Try to detect from available fonts
                    sorted_fonts = sorted(available_fonts, key=lambda x: x.get('occurrences', 0), reverse=True)
                    for font_info in sorted_fonts[:3]:
                        font_name = font_info.get('font_name', '')
                        detected = detect_font_system_from_font_name(font_name, available_fonts)
                        if detected and detected in font_mappings:
                            detected_font_system = detected
                            break
                
                # Final fallback: try PowerGeez
                if not detected_font_system:
                    detected_font_system = 'powergeez'
                    logger.warning(f"Page {page.get('page_number', '?')}: Could not detect font system, trying PowerGeez")
                
                # Translate with detected/fallback system (ICU when available)
                mapping = font_mappings.get(detected_font_system)
                if mapping:
                    translated_text = translate_segment(
                        original_text, mapping, font_mappings,
                        font_system=detected_font_system, icu_transliterators=icu_transliterators
                    )
                else:
                    logger.warning(f"Page {page.get('page_number', '?')}: No mapping available, skipping")
                    skipped_count += 1
                    continue
        
        # Track font systems used
        if detected_font_system:
            font_systems_used[detected_font_system] = font_systems_used.get(detected_font_system, 0) + 1
        
        # Post-process cleanup
        translated_text = post_process_cleanup(translated_text)
        
        # Update page text
        page["text"] = translated_text
        page["char_count"] = len(translated_text)
        
        if translated_text != original_text:
            translated_count += 1
    
    logger.info(
        f"Translation complete: {translated_count} pages translated, "
        f"{skipped_count} pages skipped (already Unicode)"
    )
    logger.info(f"Font systems used: {font_systems_used}")
    
    # Update metadata
    if "extraction_metadata" not in data:
        data["extraction_metadata"] = {}
    data["extraction_metadata"]["font_systems_used"] = font_systems_used
    data["extraction_metadata"]["translation_applied"] = True
    data["extraction_metadata"]["pages_translated"] = translated_count
    data["extraction_metadata"]["pages_skipped"] = skipped_count
    
    # Save output
    if output_json_path is None:
        output_path = input_path.parent / "unicode_bench_decisions.json"
    else:
        output_path = Path(output_json_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Translated JSON saved to: {output_path}")
    
    return data


if __name__ == "__main__":
    import sys
    
    # Diagnostic: dump bytes for a segment to verify extraction vs table expectations
    if "--diagnose" in sys.argv:
        idx = sys.argv.index("--diagnose")
        if idx + 1 < len(sys.argv):
            seg = sys.argv[idx + 1]
            print(dump_segment_bytes(seg))
            print("(Use this to compare with table mappings; e.g. VisualGeez2000 ፀ ← 0x7b or 0x5d)")
        else:
            print("Usage: python translate_legal_json.py --diagnose \"<segment text>\"")
        sys.exit(0)
    
    if len(sys.argv) < 2:
        print("Usage: python translate_legal_json.py <input_json> [output_json] [--font-system powergeez|visualgeez|geez1|...]")
        print("       python translate_legal_json.py --diagnose \"<text>\"  # dump hex bytes for segment")
        print("\nExample:")
        print("  python translate_legal_json.py extracted/volume_4_extracted.json")
        print("  python translate_legal_json.py extracted/volume_4_extracted.json output.json --font-system powergeez")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None
    
    font_override = None
    if "--font-system" in sys.argv:
        idx = sys.argv.index("--font-system")
        if idx + 1 < len(sys.argv):
            font_override = sys.argv[idx + 1].lower()
    
    try:
        result = translate_legal_json(input_file, output_file, font_system=font_override)
        print("\nTranslation successful!")
        print(f"Font systems used: {result['extraction_metadata'].get('font_systems_used', {})}")
        print(f"Pages translated: {result['extraction_metadata'].get('pages_translated', 0)}")
        print(f"Pages skipped: {result['extraction_metadata'].get('pages_skipped', 0)}")
    except Exception as e:
        logger.error(f"Translation failed: {e}", exc_info=True)
        sys.exit(1)
