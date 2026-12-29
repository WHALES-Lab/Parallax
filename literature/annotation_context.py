"""Read local, same-page PDF context anchored to a user's quoted annotation."""
from functools import lru_cache
from pathlib import Path
import unicodedata


def _normalized(text):
    chars, offsets = [], []
    for index, char in enumerate(text):
        for value in unicodedata.normalize('NFKC', char).casefold():
            if value.isalnum():
                chars.append(value)
                offsets.append(index)
    return ''.join(chars), offsets


@lru_cache(maxsize=12)
def _pdf_pages(path, mtime_ns, size):
    from pypdf import PdfReader
    reader = PdfReader(path)
    return tuple(page.extract_text() or '' for page in reader.pages)


def read_annotation_context(path, quote, annotation_page=''):
    """Only return context after locating the quote, never trust printed page as an index."""
    source = Path(str(path or '')).expanduser()
    base = {'status': 'unavailable', 'annotation_page': str(annotation_page)}
    if not source.is_file() or source.suffix.lower() != '.pdf':
        return {**base, 'reason': 'local_pdf_unavailable'}
    base['source_path'] = str(source.resolve())
    needle, _ = _normalized(str(quote or ''))
    if len(needle) < 40:
        return {**base, 'reason': 'quote_too_short_to_locate_reliably'}
    try:
        stat = source.stat()
        pages = _pdf_pages(str(source.resolve()), stat.st_mtime_ns, stat.st_size)
    except Exception as exc:
        return {**base, 'reason': 'pdf_text_unavailable', 'error_type': type(exc).__name__}
    matches = []
    for index, text in enumerate(pages):
        normalized, offsets = _normalized(text)
        position = normalized.find(needle)
        if position < 0:
            continue
        # Repeated matches are ambiguous even within a single PDF page.
        if normalized.find(needle, position + 1) >= 0:
            return {**base, 'reason': 'quote_location_ambiguous'}
        start = offsets[position]
        end = offsets[position + len(needle) - 1] + 1
        matches.append((index, text, start, end))
    if len(matches) != 1:
        return {**base, 'reason': 'quote_location_ambiguous' if matches else 'quote_not_located'}
    index, text, start, end = matches[0]
    # Context stays on the matched page, preserving the citation's source scope.
    left, right = max(0, start - 1600), min(len(text), end + 2200)
    while left > 0 and left < start and not text[left - 1].isspace():
        left += 1
    while right < len(text) and right > end and not text[right].isspace():
        right -= 1
    return {
        **base, 'status': 'available', 'pdf_page': index + 1,
        'match_method': 'normalized_quote', 'text': text[left:right].strip(),
        'scope': 'Same-page context of the quoted annotation; not a new selected paper or highlight.',
    }


def enrich_annotation_context(packet, papers):
    """Enrich existing evidence IDs; never create unrelated evidence or change citations."""
    by_id = {str(p.get('id') or ''): p for p in papers}
    counts = {'available': 0, 'unavailable': 0}
    for evidence in packet.get('evidence', []):
        paper = by_id.get(str(evidence.get('paper_id') or ''), {})
        context = read_annotation_context(
            paper.get('local_pdf_path'), evidence.get('text'), evidence.get('page'))
        evidence['source_context'] = context
        counts[context['status']] += 1
    payload = packet.get('case_payload')
    if isinstance(payload, dict):
        payload['evidence'] = packet.get('evidence', [])
        payload['annotations'] = packet.get('evidence', [])
        payload['source_context_summary'] = counts
    packet['source_context_summary'] = counts
    return counts
