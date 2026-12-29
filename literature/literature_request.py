"""Publication filters and scope cleanup shared by literature routing and search.

Keep the original request for provenance. These helpers operate on its search
interpretation, without drawing keywords or dates from an existing review.
"""
from __future__ import annotations

import re

YEAR = r"(?:19|20)\d{2}"
RANGE = rf"\b(?:between\s+|from\s+)?({YEAR})\s*(?:[-–—]|to|through|and)\s*({YEAR})\b"
SINCE = rf"\b(since|after|from)\s+({YEAR})(?:\s+(?:onwards?|on))?\b"
SINGLE = rf"\b(?:within|in|during|for|from|published(?:\s+in)?|year\s*[:=]?)\s+(?:the\s+year\s+)?({YEAR})\b"
TRAILING_ONLY = rf"\b({YEAR})\s+only\b"
DATED_PAPERS = rf"\b({YEAR})\s+(?:papers?|articles?|publications?|studies)\b"
RELATIVE = r"\b(?:in\s+|from\s+|within\s+)?(?:the\s+)?(?:last|past)\s+(\d{1,2})\s+years?\b"
CONTROL_WORDS = set("""i we my our the a an and to on in of for that which are were
is was want need would like plan intend only just exclusively please focus focusing
limit limiting restrict restricting include including consider considering papers
paper publications publication articles article studies study work research search
review results published released appearing ranging dated date dates year years
range between within during from now present onwards onward since after""".split())

# Match a requested discovery step, not research concepts containing 'search'
# or 'relevance'. The object must be generic literature; its topical suffix is
# retained below (e.g. 'find papers about explainability').
DISCOVERY_ACTION = (
    r"(?:(?:begin|beginning|start|starting)\s+(?:by\s+|with\s+)?|first\s+)?"
    r"(?:search(?:ing)?\s+for|look(?:ing)?\s+for|find(?:ing)?|"
    r"identify|identifying|collect(?:ing)?|"
    r"(?:a\s+)?(?:literature\s+)?search\s+for)"
)
DISCOVERY_STEP = (
    rf"^(?:please\s+)?{DISCOVERY_ACTION}\s+"
    r"(?:(?:some|the|relevant|related|academic|scholarly|research)\s+)*"
    r"(?:papers?|articles?|publications?|studies|literature)\b\s*"
)


def _clean_discovery_step(part: str) -> str:
    match = re.match(DISCOVERY_STEP, part, re.I)
    if not match:
        return part
    remainder = part[match.end():].strip()
    # Date expressions have already been extracted. Remove only their wrapper.
    if not remainder or (
        re.fullmatch(r"[\w\s:'’=-]*", remainder)
        and not re.search(r"[\u4e00-\u9fff]", remainder)
        and set(re.findall(r"[a-z]+", remainder.lower())) <= CONTROL_WORDS
    ):
        return ""
    return re.sub(r"^(?:about|on|regarding|related\s+to)\s+", "", remainder, flags=re.I)


def normalize_research_spelling(text: str) -> str:
    # Deliberately bounded corrections: never fuzzy-rewrite an unfamiliar
    # scientific term, acronym, author name, or quoted research title.
    aliases = {
        "litearture": "literature", "litrature": "literature", "litterature": "literature",
        "reivew": "review", "huamn": "human", "collabortoin": "collaboration",
        "collabortion": "collaboration", "collabroation": "collaboration",
        "collaboartion": "collaboration", "collboration": "collaboration",
        "collabration": "collaboration", "colloboration": "collaboration",
        "interaciton": "interaction", "interation": "interaction",
    }
    def replace(match: re.Match) -> str:
        word = match.group()
        result = aliases[word.lower()]
        return result.capitalize() if word[0].isupper() else result
    # Preserve quoted literal terms.
    return "".join(
        part if index % 2 else re.sub(r"\b(?:" + "|".join(aliases) + r")\b", replace, part, flags=re.I)
        for index, part in enumerate(re.split(r'("[^"]*"|“[^”]*”|`[^`]*`)', text))
    )


def publication_year_range(text: str, current_year: int) -> dict[str, int] | None:
    """Interpret an exact year, inclusive interval, lower bound, or recent window."""
    interval = re.search(RANGE, text, re.I)
    if interval:
        start, end = map(int, interval.groups())
        if start > end:
            raise ValueError(f"Publication year range is reversed: {start}–{end}.")
        return {"start": start, "end": end}
    lower = re.search(SINCE, text, re.I)
    if lower and (lower[1].lower() != "from" or re.search(rf"\b{lower[2]}\s+(?:onwards?|on)\b", text, re.I)):
        start = int(lower[2]) + (lower[1].lower() == "after")
        return {"start": start, "end": current_year}
    exact = re.search(SINGLE, text, re.I) or re.search(TRAILING_ONLY, text, re.I) or re.search(DATED_PAPERS, text, re.I)
    if exact:
        return {"start": int(exact[1]), "end": int(exact[1])}
    recent = re.search(RELATIVE, text, re.I)
    if recent and int(recent[1]) > 0:
        return {"start": current_year - int(recent[1]) + 1, "end": current_year}
    return None


def clean_literature_scope(text: str) -> str:
    """Remove search-control clauses while retaining substantive scope refinements."""
    text = normalize_research_spelling(text)
    # A conjunction only starts a new clause when followed by request framing;
    # ordinary topics such as 'interaction history and provenance' stay together.
    parts = re.split(
        r"[,;.!。；，]\s*|\s+and\s+(?=(?:i|we|only|just|please|focus|limit|restrict|"
        rf"include|papers?|publications?|articles?|studies)\b|{DISCOVERY_ACTION}\s+)", text, flags=re.I,
    )
    cleaned = []
    for part in parts:
        original = part
        for pattern in (RANGE, SINCE, SINGLE, TRAILING_ONLY, DATED_PAPERS, RELATIVE):
            part = re.sub(pattern, "", part, flags=re.I)
        had_dates = part != original
        if had_dates and re.fullmatch(r"[\w\s:'’=-]*", part) and set(re.findall(r"[a-z]+", part.lower())) <= CONTROL_WORDS and not re.search(r"[\u4e00-\u9fff]", part):
            continue
        part = re.sub(r"^(?:and\s+)?(?:please\s+)?(?:i|we)(?:\s+(?:(?:only|just)\s+)?(?:would\s+like|want|need|plan|intend)(?:\s+to)?|'d\s+like(?:\s+to)?)\s+", "", part, flags=re.I)
        part = re.sub(r"^(?:(?:only|just|exclusively)\s+)?(?:focus(?:ing)?\s+(?:only\s+)?on|limit(?:ing)?\s+(?:(?:the|my|our)\s+)?(?:search|review|results)\s+to|restrict(?:ing)?\s+(?:(?:the|my|our)\s+)?(?:search|review|results)\s+to|include\s+only|only\s+include)\s+", "", part, flags=re.I)
        part = _clean_discovery_step(part.strip())
        # Once a time expression is removed, discard its grammatical wrapper,
        # not the topical words in a phrase like 'papers about explainability'.
        if had_dates:
            part = re.sub(r"\b(?:papers?|publications?|articles?|studies|work|research)\s+(?:(?:that|which)\s+)?(?:(?:are|were|was|is)\s+)?(?:published|released|appearing|ranging|dated)?\s*$", "", part, flags=re.I)
            part = re.sub(r"\b(?:publication\s+(?:date|year)s?|date\s+range|years?|published|ranging|between|only|just|exclusively|to\s+(?:date|present|now)|and)\s*[:=]?\s*$", "", part, flags=re.I)
            part = re.sub(r"^(?:only|just|exclusively)\s*$", "", part, flags=re.I)
        part = part.strip(" ,.;:")
        words = set(re.findall(r"[a-z]+", part.lower()))
        if part and not (words and words <= CONTROL_WORDS and not re.search(r"[\u4e00-\u9fff]", part)):
            cleaned.append(part)
    return ", ".join(cleaned)
