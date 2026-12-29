"""Shared semantic task framing, routing, and retrieval helpers.

The prototype intentionally keeps a deterministic standard-library fallback so
task routing and evidence selection remain inspectable when no local model is
available. The semantic layer combines concept aliases, phrase extraction,
state-based capability gaps, and lightweight similarity scoring.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import Any

from literature.literature_request import clean_literature_scope, normalize_research_spelling


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


STOPWORDS = {
    "a",
    "about",
    "again",
    "all",
    "also",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "based",
    "be",
    "been",
    "but",
    "by",
    "can",
    "could",
    "do",
    "for",
    "from",
    "have",
    "help",
    "how",
    "i",
    "in",
    "into",
    "is",
    "it",
    "me",
    "more",
    "my",
    "need",
    "of",
    "on",
    "only",
    "or",
    "please",
    "related",
    "should",
    "some",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "this",
    "to",
    "use",
    "using",
    "want",
    "we",
    "what",
    "whether",
    "which",
    "with",
    "work",
    "write",
}


CONCEPT_ALIASES: dict[str, tuple[str, ...]] = {
    "research planning": (
        "planning to do something related to",
        "planning to do sth related to",
        "planning a research project",
        "starting a research project",
        "starting a new project",
        "research topic",
        "want to study",
        "want to research",
        "计划研究",
        "准备研究",
        "开始一个新项目",
        "研究主题",
    ),
    "literature review": (
        "literature review",
        "lit review",
        "related work",
        "review papers",
        "文献综述",
        "相关工作",
    ),
    "paper discovery": (
        "find papers",
        "search papers",
        "paper search",
        "related papers",
        "citation expansion",
        "find more evidence",
        "找论文",
        "搜索论文",
        "论文检索",
    ),
    "close reading": (
        "close reading",
        "read paper",
        "read papers",
        "annotate",
        "annotation",
        "highlight",
        "page-level evidence",
        "读论文",
        "阅读",
        "标注",
        "高亮",
    ),
    "synthesis": (
        "synthesis",
        "synthesize",
        "write related work",
        "draft related work",
        "compare papers",
        "生成综述",
        "写相关工作",
        "综合",
    ),
    "readback": (
        "readback",
        "read-back",
        "summarize progress",
        "summarize my highlights",
        "summarize the highlights",
        "summarize annotations",
        "what my highlights say",
        "what the highlights say",
        "what changed",
        "what did i do",
        "next step",
        "总结进度",
        "下一步",
        "回读",
    ),
    "evidence gap": (
        "evidence gap",
        "missing evidence",
        "insufficient evidence",
        "coverage gap",
        "need more evidence",
        "证据不足",
        "缺少证据",
        "覆盖缺口",
    ),
    "workflow provenance": (
        "workflow provenance",
        "interaction provenance",
        "activity provenance",
        "workflow trace",
        "provenance",
        "工作流溯源",
    ),
    "interaction history": (
        "interaction history",
        "interaction trace",
        "interaction trajectory",
        "interaction trajectories",
        "activity history",
        "event history",
        "interaction memory",
        "workflow trajectory",
        "workflow trajectories",
        "human-ai workflow over time",
        "human ai workflow over time",
        "human-ai systems over time",
        "human ai systems over time",
        "multi-round interaction",
        "longitudinal interaction",
        "交互历史",
        "交互记录",
    ),
    "human-AI collaboration": (
        "human-ai collaboration",
        "human ai collaboration",
        "human-agent collaboration",
        "mixed-initiative",
        "human ai teaming",
        "co-creation",
        "shared decision-making",
        "continuous exchange of feedback",
        "symbiotic partnership",
        "人机协作",
    ),
    "CLI/chat interfaces": (
        "cli",
        "command line interface",
        "command-line interface",
        "chat interface",
        "conversational interface",
        "terminal interface",
        "命令行界面",
        "对话界面",
    ),
    "LLM interfaces": (
        "llm interface",
        "large language model interface",
        "chatgpt interface",
        "language model interaction",
        "大语言模型界面",
    ),
    "GUI agents": (
        "gui agent",
        "browser agent",
        "web agent",
        "computer use agent",
        "graphical interface agent",
        "界面智能体",
    ),
    "generative UI": (
        "genui",
        "generative ui",
        "generated ui",
        "dynamic interface generation",
        "生成式界面",
        "生成式ui",
    ),
    "sensemaking": (
        "sensemaking",
        "information foraging",
        "exploratory search",
        "research exploration",
        "意义建构",
        "信息觅食",
    ),
    "existing app handoff": (
        "external app",
        "external tool",
        "existing application",
        "app handoff",
        "shared workspace",
        "外部应用",
        "外部工具",
    ),
    "software engineering agents": (
        "programming agent",
        "programming-only",
        "coding agent",
        "developer agent",
        "software engineering agent",
        "编程智能体",
        "代码智能体",
    ),
    "graph analysis": (
        "graph analysis",
        "network analysis",
        "analyze network",
        "analyse network",
        "topology",
        "网络分析",
        "图分析",
    ),
    "graph visualization": (
        "graph visualization",
        "network visualization",
        "visualize network",
        "visualise network",
        "generate visualization",
        "网络可视化",
        "关系网络",
    ),
    "community structure": (
        "community",
        "communities",
        "cluster",
        "clusters",
        "modularity",
        "group structure",
        "社区",
        "群组",
        "聚类",
    ),
    "bridge structure": (
        "bridge node",
        "bridge nodes",
        "broker",
        "boundary spanner",
        "betweenness",
        "connects two clusters",
        "桥接节点",
        "中介节点",
    ),
    "subgraph selection": (
        "selected nodes",
        "selected subset",
        "selection",
        "brush",
        "focused nodes",
        "subgraph",
        "选中",
        "框选",
        "子图",
    ),
    "graph filtering": (
        "filter graph",
        "filtered graph",
        "visible graph",
        "filter nodes",
        "筛选",
        "过滤",
    ),
    "graph layout": (
        "graph layout",
        "run layout",
        "same layout",
        "layout settings",
        "reuse layout",
        "spatial arrangement",
        "forceatlas",
        "布局",
    ),
    "graph statistics": (
        "graph statistics",
        "network statistics",
        "run statistics",
        "compute statistics",
        "pagerank",
        "page rank",
        "clustering coefficient",
        "graph distance",
        "network diameter",
        "统计",
        "中心性",
        "聚类系数",
        "网络直径",
    ),
    "comparison": (
        "compare",
        "comparison",
        "contrast",
        "difference between",
        "比较",
        "对比",
    ),
    "method evidence": (
        "method",
        "methodology",
        "evaluation",
        "user study",
        "experiment",
        "方法",
        "评估",
        "实验",
    ),
    "problem framing": (
        "research gap",
        "problem statement",
        "motivation",
        "limitation",
        "challenge",
        "unmet need",
        "研究缺口",
        "问题定义",
        "局限",
        "挑战",
    ),
}


APP_CAPABILITIES: dict[str, dict[str, Any]] = {
    "literature_search": {
        "operations": {
            "discover_sources",
            "citation_expansion",
            "coverage_search",
        },
        "evidence": {"paper_candidates", "search_provenance", "coverage_candidates"},
    },
    "zotero_or_pdf": {
        "operations": {
            "close_reading",
            "annotate_evidence",
            "judge_papers",
        },
        "evidence": {"page_annotations", "reading_status", "paper_judgments"},
    },
    "gephi": {
        "operations": {
            "graph_visualization",
            "community_analysis",
            "community_inspection",
            "filter_graph",
            "select_subgraph",
            "run_layout",
            "run_statistics",
            "inspect_topology",
        },
        "evidence": {
            "graph_snapshot",
            "selection_state",
            "filter_state",
            "layout_state",
            "topology_metrics",
            "community_assignments",
            "statistics_results",
        },
    },
    "internal": {
        "operations": {
            "summarize_grounding",
            "synthesize_evidence",
            "compare_grounded_evidence",
            "explain_captured_graph",
        },
        "evidence": set(),
    },
}


@dataclass
class TaskFrame:
    request: str
    domain: str
    intent: str
    stage: str
    desired_output: str
    scope_facets: list[str] = field(default_factory=list)
    positive_constraints: list[str] = field(default_factory=list)
    negative_constraints: list[str] = field(default_factory=list)
    required_operations: list[str] = field(default_factory=list)
    required_evidence: list[str] = field(default_factory=list)
    research_gap_targets: list[str] = field(default_factory=list)
    explicit_apps: list[str] = field(default_factory=list)
    confidence: float = 0.0
    rationale: list[str] = field(default_factory=list)
    analysis_source: str = "deterministic_semantic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@lru_cache(maxsize=4096)
def normalize_text(value: str) -> str:
    text = str(value or "").lower().replace("–", "-").replace("—", "-")
    text = re.sub(r"[_/]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _stem_token(token: str) -> str:
    if not token.isascii() or len(token) <= 4:
        return token
    for suffix in ("ization", "ation", "ments", "ment", "ingly", "ing", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


@lru_cache(maxsize=4096)
def _semantic_tokens_cached(value: str) -> tuple[str, ...]:
    text = normalize_text(value)
    raw = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{1,}", text)
    tokens = []
    for token in raw:
        if token in STOPWORDS or len(token) == 1 and token.isascii():
            continue
        stemmed = _stem_token(token)
        if stemmed not in tokens:
            tokens.append(stemmed)
    return tuple(tokens)


def semantic_tokens(value: str) -> list[str]:
    return list(_semantic_tokens_cached(str(value or "")))


def semantic_alias_present(alias: str, value: str) -> bool:
    """Match normalized aliases without treating short terms as substrings."""
    if not alias or not value:
        return False
    if re.fullmatch(r"[a-z0-9 ]+", alias):
        return bool(
            re.search(
                rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
                value,
            )
        )
    return alias in value


@lru_cache(maxsize=4096)
def _extract_concepts_cached(value: str) -> tuple[str, ...]:
    normalized = normalize_text(value)
    tokens = set(semantic_tokens(normalized))
    concepts = []
    for concept, aliases in CONCEPT_ALIASES.items():
        matched = False
        for alias in aliases:
            normalized_alias = normalize_text(alias)
            alias_tokens = set(semantic_tokens(normalized_alias))
            if semantic_alias_present(normalized_alias, normalized):
                matched = True
                break
            if len(alias_tokens) >= 2 and len(alias_tokens & tokens) / len(alias_tokens) >= 0.8:
                matched = True
                break
        if matched:
            concepts.append(concept)
    return tuple(concepts)


def extract_concepts(value: str) -> list[str]:
    return list(_extract_concepts_cached(str(value or "")))


@lru_cache(maxsize=8192)
def semantic_similarity(left: str, right: str) -> float:
    left_normalized = normalize_text(left)
    right_normalized = normalize_text(right)
    if not left_normalized or not right_normalized:
        return 0.0
    if left_normalized == right_normalized:
        return 1.0
    left_numbers = set(re.findall(r"\b\d+\b", left_normalized))
    right_numbers = set(re.findall(r"\b\d+\b", right_normalized))
    if left_numbers and right_numbers and left_numbers != right_numbers:
        return 0.0
    left_tokens = set(semantic_tokens(left_normalized))
    right_tokens = set(semantic_tokens(right_normalized))
    token_union = left_tokens | right_tokens
    token_score = len(left_tokens & right_tokens) / len(token_union) if token_union else 0.0
    left_concepts = set(extract_concepts(left_normalized))
    right_concepts = set(extract_concepts(right_normalized))
    concept_union = left_concepts | right_concepts
    concept_score = len(left_concepts & right_concepts) / len(concept_union) if concept_union else 0.0
    containment = 1.0 if left_normalized in right_normalized or right_normalized in left_normalized else 0.0
    return round(min(1.0, token_score * 0.45 + concept_score * 0.45 + containment * 0.1), 4)


def _quoted_phrases(value: str) -> list[str]:
    phrases = []
    for match in re.finditer(r'"([^"]+)"|“([^”]+)”|\'([^\']+)\'', value):
        phrase = next((group for group in match.groups() if group), "")
        if phrase:
            phrases.append(" ".join(phrase.split()))
    return phrases


def _scope_segment(value: str) -> str:
    literature_scope = bool(
        is_literature_discovery_kickoff(value)
        or re.search(r"\b(?:literature|papers?|publications?|articles?)\b", value, re.I)
    )
    patterns = [
        r"(?i)\b(?:about|on|regarding|focused on|focus on|scope to)\s+(.+)",
        r"(?i)\brelated\s+to\s+(.+)",
        r"(?i)\b(?:understand|study|investigate|explore)\s+(.+)",
        r"(?:关于|聚焦于|关注|围绕)\s*(.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, value)
        if not match:
            continue
        scope_text = clean_literature_scope(match.group(1)) if literature_scope else match.group(1)
        segment = re.split(
            r"(?i)\b(?:exclude|excluding|avoid|avoiding|without|include|including|using)\b|"
            r"\bbased\s+on\s+(?:my|the|saved|current)\s+"
            r"(?:highlights?|annotations?|notes?|review|collection)\b|"
            r"(?:排除|避免|不包括|包括)|[;；]",
            scope_text,
            maxsplit=1,
        )[0]
        # Search constraints often start in a new sentence after the research
        # scope. They should affect years/venues, not become quoted keywords.
        segment = re.split(
            r"(?i)[,.!。！？]\s*(?:and\s+)?(?:i|we)\s+(?:want|would like|plan)\s+to\s+"
            r"(?:focus|limit|prioritize|consider|only include)\b|"
            r"[.!。！？]\s*(?:focus|limit|prioritize|consider|only include)\b|"
            r"\b(?:focus|limit)\s+on\s+(?:work|papers|studies|research)\b",
            segment,
            maxsplit=1,
        )[0]
        segment = re.split(
            r"(?i)[,.，。!?！？]\s*(?:can|could|would|will)\s+you\b|"
            r"[,.，。!?！？]\s*please\b|[?？]",
            segment,
            maxsplit=1,
        )[0]
        segment = re.sub(r"(?i)^(?:how|whether)\s+", "", segment.strip())
        segment = re.sub(r"(?i)[,\s]+(?:and|but)\s*$", "", segment)
        return segment.strip(" ,，。;；:")
    return ""


def _decompose_scope_phrase(
    phrase: str,
    *,
    split_context: bool = False,
) -> list[str]:
    """Split relational prose into concepts suitable for scholarly search."""
    phrase = " ".join(str(phrase or "").split()).strip(" ,.;:")
    phrase = re.sub(r"(?i)^(?:how|whether)\s+", "", phrase).strip()
    if not phrase:
        return []
    relation = re.match(
        r"(?i)^(.+?)\s+(?:support|supports|supporting|enable|enables|enabling|"
        r"facilitate|facilitates|facilitating|shape|shapes|shaping|affect|affects|"
        r"affecting|improve|improves|improving)\s+(.+)$",
        phrase,
    )
    if relation:
        return [
            part.strip(" ,.;:")
            for part in relation.groups()
            if part.strip(" ,.;:")
        ]
    scoped_context = re.match(
        r"(?i)^(.+?)\s+(?:in|within|among|across|for)\s+(.+)$",
        phrase,
    )
    if scoped_context:
        return [
            part.strip(" ,.;:")
            for part in scoped_context.groups()
            if part.strip(" ,.;:")
        ]
    return [phrase]


def _candidate_keyphrases(value: str, limit: int = 8) -> list[str]:
    phrases = _quoted_phrases(value)
    scope = _scope_segment(value)
    if scope:
        relational_scope = bool(
            re.search(
                r"(?i)\b(?:support|supports|supporting|enable|enables|enabling|"
                r"facilitate|facilitates|shape|shapes|affect|affects|improve|improves)\b",
                scope,
            )
        )
        parts = re.split(r"(?i)\s+(?:and|versus|vs\.?)\s+|[,，、]|(?:和|与|以及)", scope)
        for part in parts:
            phrases.extend(
                _decompose_scope_phrase(part, split_context=relational_scope)
            )
    if not scope and not phrases:
        contextual_parts = _decompose_scope_phrase(value)
        if len(contextual_parts) > 1:
            phrases.extend(contextual_parts)
        else:
            tokens = semantic_tokens(value)
            for size in (3, 2):
                for index in range(max(0, len(tokens) - size + 1)):
                    phrase = " ".join(tokens[index : index + size])
                    if phrase and phrase not in phrases:
                        phrases.append(phrase)
                    if len(phrases) >= limit:
                        break
                if len(phrases) >= limit:
                    break
    cleaned = []
    generic = {
        "literature review",
        "paper discovery",
        "close reading",
        "synthesis",
        "readback",
        "graph analysis",
        "graph visualization",
        "comparison",
        "and",
        "or",
    }
    for phrase in phrases:
        normalized = normalize_text(phrase).strip(" ,.;:")
        if not normalized or normalized in generic or len(normalized) < 3:
            continue
        if normalized not in cleaned:
            cleaned.append(normalized)
    return cleaned[:limit]


def extract_negative_constraints(value: str) -> list[str]:
    constraints = []
    patterns = [
        r"(?i)\b(?:exclude|excluding|avoid|avoiding|without|do not include|don't include|not including)\s+(.+?)(?=,|;|\.|\band\s+(?:exclude|excluding|avoid|avoiding|without)\b|\bbut\b|\bwhile\b|$)",
        r"(?:排除|避免|不要包括|不包括|不要)\s*([^。；]+)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, value):
            candidate = " ".join(match.group(1).strip(" ,，:").split())
            candidate = re.sub(r"(?i)\bP\d+\b", "", candidate).strip(" ,，")
            if candidate and candidate not in constraints:
                constraints.append(candidate)
    return constraints[:8]


def extract_positive_constraints(value: str) -> list[str]:
    constraints = []
    scope = _scope_segment(value)
    if scope:
        constraints.append(" ".join(scope.split()))
    for phrase in _quoted_phrases(value):
        if phrase not in constraints:
            constraints.append(phrase)
    return constraints[:8]


def _explicit_apps(value: str) -> list[str]:
    lower = normalize_text(value)
    apps = []
    if (
        "gephi" in lower
        and any(
            marker in lower
            for marker in (
                "open",
                "observe",
                "monitor",
                "launch",
                "work in",
                "use gephi",
            )
        )
    ) or any(
        marker in lower
        for marker in (
            "visualize network",
            "visualise network",
            "network visualization",
            "graph visualization",
            "run graph layout",
        )
    ) or any(marker in value for marker in ("网络可视化", "生成关系网络")):
        apps.append("gephi")
    if "zotero" in lower:
        apps.append("zotero_or_pdf")
    if re.search(r"\bpdf\b", lower) and any(
        marker in lower for marker in ("open", "read", "annotat", "highlight", "observe", "monitor")
    ):
        apps.append("zotero_or_pdf")
    if any(
        marker in lower
        for marker in (
            "read paper",
            "read papers",
            "open paper",
            "annotate paper",
            "highlight paper",
        )
    ) or (
        bool(re.search(r"\bp\d+\b", lower))
        and any(marker in lower for marker in ("read", "open", "annotat", "highlight"))
    ) or any(marker in value for marker in ("读论文", "打开论文", "标注论文")):
        apps.append("zotero_or_pdf")
    if any(
        marker in lower
        for marker in (
            "find papers",
            "search papers",
            "paper search",
            "find more papers",
            "search literature",
            "citation expansion",
        )
    ) or any(marker in value for marker in ("找论文", "搜索论文", "论文检索")):
        apps.append("literature_search")
    return list(dict.fromkeys(apps))


def normalize_literature_request(request: str) -> str:
    """Normalize common review-phrase typos without changing research terms."""
    return re.sub(
        r"\b(?:literature|litearture|litterature|litrature)\s+(?:review|reivew)\b",
        "literature review",
        normalize_text(normalize_research_spelling(request)).replace("’", "'"),
    )


def is_literature_discovery_kickoff(request: str) -> bool:
    """Identify requests that begin source discovery rather than synthesis."""
    lower = normalize_literature_request(request)
    english = bool(
        re.search(
            r"^(?:please\s+)?(?:start|begin)\s+(?:some\s+|a\s+|an\s+)?"
            r"(?:new\s+)?(?:literature\s+review|lit\s+review|paper\s+search)\b",
            lower,
        )
        or re.search(
            r"\b(?:i|we)(?:\s+(?:(?:am|are)\s+)?|'(?:m|re)\s+)(?:now\s+|currently\s+)?"
            r"(?:start(?:ing)?|begin(?:ning)?|conduct(?:ing)?|do(?:ing)?)\s+"
            r"(?:some\s+|a\s+|an\s+)?(?:new\s+)?"
            r"(?:literature\s+re(?:vi|iv)ew|lit\s+review|paper\s+search)\b",
            lower,
        )
        or re.search(
            r"\b(?:i|we)\s+(?:want|plan|intend)\s+to\s+"
            r"(?:do|start|conduct|begin)\s+(?:some\s+|a\s+)?"
            r"(?:new\s+)?(?:literature\s+re(?:vi|iv)ew|lit\s+review|paper\s+search)\b",
            lower,
        )
        or re.search(
            r"\b(?:help\s+me|can\s+you\s+help\s+me)\s+(?:to\s+)?"
            r"(?:do|start|conduct|begin)\s+(?:some\s+|a\s+)?"
            r"(?:new\s+)?(?:literature\s+re(?:vi|iv)ew|lit\s+review|paper\s+search)\b",
            lower,
        )
    )
    chinese = any(
        marker in request
        for marker in (
            "开始文献综述",
            "做一个文献综述",
            "进行文献综述",
            "开始找论文",
            "开始搜索文献",
        )
    )
    return english or chinese


def build_task_frame(request: str, domain_hint: str = "") -> dict[str, Any]:
    original_request = request
    if domain_hint == "literature_review" or is_literature_discovery_kickoff(request):
        request = normalize_research_spelling(request)
    lower = normalize_text(request)
    concepts = extract_concepts(request)
    explicit_apps = _explicit_apps(request)
    natural_literature_kickoff = is_literature_discovery_kickoff(request)
    literature_score = sum(
        concept in concepts
        for concept in {
            "literature review",
            "paper discovery",
            "close reading",
            "synthesis",
            "readback",
            "evidence gap",
        }
    )
    graph_score = sum(
        concept in concepts
        for concept in {
            "graph analysis",
            "graph visualization",
            "community structure",
            "bridge structure",
            "subgraph selection",
            "graph filtering",
            "graph layout",
        }
    )
    if "literature_search" in explicit_apps or "zotero_or_pdf" in explicit_apps:
        literature_score += 2
    if natural_literature_kickoff:
        literature_score += 2
    if "gephi" in explicit_apps:
        graph_score += 2
    research_planning = "research planning" in concepts
    if research_planning and not graph_score:
        # In the two-case prototype, a newly framed research topic begins with
        # source discovery unless the request explicitly concerns graph work.
        literature_score += 1
    if domain_hint:
        domain = domain_hint
    elif graph_score > literature_score and graph_score:
        domain = "gephi"
    elif literature_score:
        domain = "literature_review"
    else:
        domain = "general"

    intent = "accomplish"
    stage = "unspecified"
    desired_output = "task outcome"
    operations: list[str] = []
    evidence: list[str] = []
    rationale = []
    if domain == "literature_review":
        discovery_language = bool(
            re.search(
                r"\b(?:find|search(?:ing)?(?:\s+for)?|look(?:ing)?\s+for)\b",
                lower,
            )
            and re.search(
                r"\b(?:paper|papers|literature|work|research|study|studies)\b",
                lower,
            )
        ) or any(marker in request for marker in ("找论文", "找文献", "搜索论文", "最新研究"))
        if (
            "paper discovery" in concepts
            or "evidence gap" in concepts
            or research_planning
            or discovery_language
            or natural_literature_kickoff
        ):
            intent, stage, desired_output = "discover", "search", "paper candidates"
            operations = ["discover_sources", "coverage_search"]
            evidence = ["paper_candidates", "search_provenance"]
        elif "readback" in concepts:
            intent, stage, desired_output = "summarize", "readback", "semantic review readback"
            operations = ["summarize_grounding"]
            evidence = ["page_annotations", "paper_judgments"]
        elif "close reading" in concepts:
            intent, stage, desired_output = "read", "close_reading", "page-level evidence"
            operations = ["close_reading", "annotate_evidence", "judge_papers"]
            evidence = ["page_annotations", "reading_status", "paper_judgments"]
        elif "synthesis" in concepts or "comparison" in concepts:
            intent, stage, desired_output = "synthesize", "synthesis", "grounded literature synthesis"
            operations = ["synthesize_evidence", "compare_grounded_evidence"]
            evidence = ["page_annotations", "paper_judgments"]
        else:
            intent, stage = "review", "review_state"
            operations = ["summarize_grounding"]
    elif domain == "gephi":
        comparison_request = bool(
            "comparison" in concepts
            or re.search(
                r"\b(?:compare|comparison|contrast|difference|differences|versus|vs\.?)(?:\b|\s)",
                lower,
            )
        )
        cross_dataset_comparison = bool(
            comparison_request
            and re.search(
                r"\b(?:harvard|stanford|university|universities|dataset|datasets|"
                r"two\s+(?:graphs|networks)|reference\s+(?:graph|network|session))\b",
                lower,
            )
        )
        if comparison_request:
            intent, stage, desired_output = (
                "compare",
                "graph_analysis",
                "grounded cross-dataset comparison",
            )
        elif "graph visualization" in concepts or "graph layout" in concepts:
            intent, stage, desired_output = "visualize", "graph_exploration", "network visualization"
        else:
            intent, stage, desired_output = "analyze", "graph_analysis", "grounded network analysis"
        operations = ["inspect_topology"] if comparison_request else []
        if cross_dataset_comparison:
            operations.insert(0, "compare_datasets")
        if "graph visualization" in concepts and not comparison_request:
            operations.append("graph_visualization")
        selection_language = bool(
            "subgraph selection" in concepts
            or re.search(
                r"\b(?:selected|selection|clicked|focused|brushed|lassoed|"
                r"this\s+(?:node|cluster|subset)|that\s+(?:node|cluster|subset))\b",
                lower,
            )
            or any(
                marker in request
                for marker in ("选中的", "刚选择", "刚刚点", "框选", "圈选", "这个节点", "这个区域")
            )
        )
        if "community structure" in concepts:
            operations.append(
                "community_inspection" if selection_language else "community_analysis"
            )
        if "bridge structure" in concepts:
            operations.append("inspect_topology")
        if "subgraph selection" in concepts:
            operations.append("select_subgraph")
        if "graph filtering" in concepts:
            operations.append("filter_graph")
        if "graph statistics" in concepts:
            operations.append("run_statistics")
        layout_action_requested = bool(
            re.search(
                r"\b(?:apply|run|execute|change|adjust|set|use)\b.{0,40}\b(?:layout|forceatlas)",
                lower,
            )
        )
        if "graph layout" in concepts and (
            not comparison_request or layout_action_requested
        ):
            operations.append("run_layout")
        if not operations:
            operations.append("inspect_topology")
        evidence_map = {
            "graph_visualization": "graph_snapshot",
            "community_analysis": "community_assignments",
            "community_inspection": "selection_state",
            "inspect_topology": "topology_metrics",
            "select_subgraph": "selection_state",
            "filter_graph": "filter_state",
            "run_layout": "layout_state",
            "run_statistics": "statistics_results",
            "compare_datasets": "cross_session_evidence",
        }
        evidence = list(dict.fromkeys(evidence_map[operation] for operation in operations))

    if explicit_apps:
        rationale.append("The request explicitly names an external app or external-app operation.")
    if concepts:
        rationale.append("Detected semantic concepts: " + ", ".join(concepts[:8]) + ".")
    negative_constraints = extract_negative_constraints(request)
    negative_concepts = set(extract_concepts(" ".join(negative_constraints)))
    scope_facets = _candidate_keyphrases(request)
    generic_concepts = {
        "research planning",
        "literature review",
        "paper discovery",
        "close reading",
        "synthesis",
        "readback",
        "evidence gap",
        "graph analysis",
        "graph visualization",
        "comparison",
    }
    semantic_facets = [
        concept
        for concept in concepts
        if concept not in generic_concepts
        and concept not in negative_concepts
    ]
    canonical_facets = []
    for facet in scope_facets:
        facet_concepts = [
            concept
            for concept in extract_concepts(facet)
            if concept not in generic_concepts
            and concept not in negative_concepts
        ]
        # Scope and search queries should retain the user's terminology. Use a
        # canonical label only when the phrase itself is already that label;
        # aliases such as "mixed-initiative interaction" remain explicit.
        if domain == "literature_review":
            comparable_facet = re.sub(
                r"(?i)^(?:the|a|an)\s+",
                "",
                facet,
            ).strip()
            exact_concept = next(
                (
                    concept
                    for concept in facet_concepts
                    if normalize_text(concept) == normalize_text(comparable_facet)
                ),
                "",
            )
            values = [exact_concept or comparable_facet]
        else:
            values = facet_concepts or [facet]
        for value in values:
            if value not in canonical_facets:
                canonical_facets.append(value)
    scope_facets = canonical_facets
    if domain != "literature_review" and not _scope_segment(request) and semantic_facets:
        scope_facets = list(semantic_facets)
    for concept in concepts:
        if (
            concept not in generic_concepts
            and concept not in negative_concepts
            and concept not in scope_facets
            and not any(concept in extract_concepts(facet) for facet in scope_facets)
        ):
            scope_facets.append(concept)
    signal_count = bool(domain != "general") + bool(concepts) + bool(scope_facets) + bool(explicit_apps)
    confidence = min(0.98, 0.42 + 0.13 * int(signal_count) + 0.04 * min(len(concepts), 3))
    frame = TaskFrame(
        request=original_request,
        domain=domain,
        intent=intent,
        stage=stage,
        desired_output=desired_output,
        scope_facets=scope_facets[:8],
        positive_constraints=extract_positive_constraints(request),
        negative_constraints=negative_constraints,
        required_operations=operations,
        required_evidence=evidence,
        explicit_apps=explicit_apps,
        confidence=round(confidence, 2),
        rationale=rationale,
    )
    return frame.to_dict()


def evolve_task_state(
    previous: dict[str, Any] | None,
    task_frame: dict[str, Any],
    *,
    case_id: str,
) -> dict[str, Any]:
    """Version one case-local task interpretation without carrying evidence across cases."""
    previous = previous if isinstance(previous, dict) else {}
    if previous.get("case_id") and str(previous.get("case_id")) != str(case_id):
        previous = {}
    request = str(task_frame.get("request") or "")
    normalized = normalize_text(request)
    replace_markers = (
        "instead",
        "focus only",
        "only about",
        "scope to",
        "rather than",
        "改成",
        "只关注",
        "只分析",
        "只写",
    )
    extend_markers = (
        "also",
        "additionally",
        "in addition",
        "as well as",
        "同时",
        "也",
        "另外",
        "以及",
    )
    update_mode = (
        "replace"
        if any(marker in normalized or marker in request for marker in replace_markers)
        else "extend"
        if any(marker in normalized or marker in request for marker in extend_markers)
        else "refine"
    )
    previous_frame = previous.get("current_frame") if isinstance(previous.get("current_frame"), dict) else {}
    active_frame = dict(task_frame)

    def merged_values(field: str) -> list[str]:
        current_values = [str(value) for value in task_frame.get(field, []) or [] if str(value)]
        prior_values = [str(value) for value in previous_frame.get(field, []) or [] if str(value)]
        if update_mode == "replace":
            return list(dict.fromkeys(current_values))
        if update_mode == "extend":
            return list(dict.fromkeys([*prior_values, *current_values]))
        return list(dict.fromkeys(current_values or prior_values))

    for field in (
        "scope_facets",
        "positive_constraints",
        "negative_constraints",
        "required_operations",
        "required_evidence",
        "research_gap_targets",
    ):
        active_frame[field] = merged_values(field)
    negative = {normalize_text(value) for value in active_frame.get("negative_constraints", [])}
    active_frame["scope_facets"] = [
        value
        for value in active_frame.get("scope_facets", [])
        if normalize_text(value) not in negative
    ]
    active_frame["positive_constraints"] = [
        value
        for value in active_frame.get("positive_constraints", [])
        if normalize_text(value) not in negative
    ]
    previous_version_id = str(previous.get("active_version_id") or "")
    match = re.fullmatch(r"TV-(\d+)", previous_version_id)
    version_number = int(match.group(1)) + 1 if match else 1
    version = {
        "version_id": f"TV-{version_number:04d}",
        "created_at": now(),
        "case_id": case_id,
        "request": request,
        "update_mode": update_mode,
        "previous_version_id": previous_version_id,
        "input_frame": dict(task_frame),
        "resolved_frame": dict(active_frame),
        "change_reason": (
            "The request explicitly replaces the previous task scope."
            if update_mode == "replace"
            else "The request extends the previous task scope."
            if update_mode == "extend"
            else "The request refines the current task while retaining omitted scope fields."
        ),
    }
    versions = [
        item
        for item in previous.get("versions", []) or []
        if isinstance(item, dict) and str(item.get("case_id") or case_id) == case_id
    ]
    versions.append(version)
    return {
        "case_id": case_id,
        "active_version_id": version["version_id"],
        "current_frame": active_frame,
        "active_facets": list(active_frame.get("scope_facets", []) or []),
        "resolved_requirements": list(previous.get("resolved_requirements", []) or []),
        "unresolved_requirements": list(active_frame.get("required_evidence", []) or []),
        "versions": versions[-100:],
        "updated_at": now(),
    }


def classify_semantic_relation(
    target: str,
    evidence_text: str,
    *,
    paper_prior: float = 0.0,
    method_only: bool = False,
) -> dict[str, Any]:
    similarity = semantic_similarity(target, evidence_text)
    target_concepts = set(extract_concepts(target))
    evidence_concepts = set(extract_concepts(evidence_text))
    shared_concepts = sorted(target_concepts & evidence_concepts)
    target_tokens = set(semantic_tokens(target))
    evidence_tokens = set(semantic_tokens(evidence_text))
    token_coverage = len(target_tokens & evidence_tokens) / len(target_tokens) if target_tokens else 0.0
    normalized_evidence = normalize_text(evidence_text)
    explicit_contradiction = bool(
        re.search(
            r"(?i)\b(?:contradict(?:s|ed|ory)?|opposite|refut(?:e|es|ed)|evidence against)\b|(?:矛盾|反驳|相反)",
            evidence_text,
        )
    )
    targeted_negative = False
    semantic_target_tokens = {
        token
        for token in target_tokens
        if len(token) >= 4
    }
    evidence_words = normalized_evidence.split()
    for index, word in enumerate(evidence_words):
        if word not in {"not", "no", "cannot", "without", "fails", "failed"}:
            continue
        window = set(evidence_words[max(0, index - 3) : index + 9])
        if semantic_target_tokens & window:
            targeted_negative = True
            break
    negative = explicit_contradiction or targeted_negative
    if negative and (similarity >= 0.28 or shared_concepts):
        relation = "direct"
        stance = "contradicts"
        confidence = max(0.58, similarity)
    elif similarity >= 0.5 or token_coverage >= 0.66 or len(shared_concepts) >= 2:
        relation = "direct"
        stance = "neutral"
        confidence = max(similarity, token_coverage, 0.62)
    elif method_only and similarity < 0.35:
        relation = "contextual"
        stance = "neutral"
        confidence = 0.62
    elif similarity >= 0.2 or shared_concepts or paper_prior >= 0.48 and similarity >= 0.1:
        relation = "contextual"
        stance = "neutral"
        confidence = max(0.52, similarity, min(paper_prior, 0.75))
    else:
        relation = "unrelated"
        stance = "neutral"
        confidence = max(0.55, 1.0 - max(similarity, paper_prior * 0.35))
    return {
        "relation": relation,
        "stance": stance,
        "evidence_role": "method_background" if method_only and relation == "contextual" else "task_evidence",
        "confidence": round(min(confidence, 0.98), 2),
        "semantic_similarity": similarity,
        "token_coverage": round(token_coverage, 3),
        "shared_concepts": shared_concepts,
        "reason": (
            "task-related evidence with a contradicting stance"
            if stance == "contradicts"
            else "direct task-facet overlap"
            if relation == "direct"
            else "paper prior plus partial semantic overlap"
            if relation == "contextual"
            else "method/background evidence without task-level support"
            if relation == "method_background"
            else "insufficient semantic relation to the task"
        ),
    }


def _literature_state(
    review: dict[str, Any],
    task_target: str = "",
) -> dict[str, int]:
    papers = list(review.get("papers", []) or [])
    state = {
        "paper_count": len(papers),
        "search_count": len(review.get("search_sessions", []) or []),
        "cite_count": sum(paper.get("status") == "cite" for paper in papers),
        "annotated_count": sum(bool(paper.get("annotations")) for paper in papers),
        "cite_annotated_count": sum(
            paper.get("status") == "cite" and bool(paper.get("annotations"))
            for paper in papers
        ),
        "unread_count": sum(
            str(paper.get("reading_status") or paper.get("status") or "unread") == "unread"
            for paper in papers
        ),
    }
    relevant_papers = 0
    relevant_annotated = 0
    relevant_cite_annotated = 0
    for paper in papers:
        paper_text = " ".join(
            [
                str(paper.get("title") or ""),
                str(paper.get("abstract") or ""),
                " ".join(str(tag) for tag in paper.get("tags", []) or []),
                " ".join(
                    str(item.get("query") or "")
                    for item in paper.get("provenance", []) or []
                    if isinstance(item, dict)
                ),
            ]
        )
        paper_relation = classify_semantic_relation(task_target, paper_text)
        annotation_relations = [
            classify_semantic_relation(
                task_target,
                " ".join(
                    [
                        str(annotation.get("text") or ""),
                        str(annotation.get("comment") or ""),
                        str(
                            (annotation.get("interpretation") or {}).get("summary")
                            if isinstance(annotation.get("interpretation"), dict)
                            else ""
                        ),
                    ]
                ),
                paper_prior=semantic_similarity(task_target, paper_text),
            )
            for annotation in paper.get("annotations", []) or []
            if isinstance(annotation, dict)
        ]
        paper_matches = not task_target or paper_relation["relation"] in {
            "direct",
            "contextual",
        }
        annotations_match = any(
            relation["relation"] in {"direct", "contextual"}
            for relation in annotation_relations
        )
        if paper_matches or annotations_match:
            relevant_papers += 1
        if annotations_match:
            relevant_annotated += 1
            if paper.get("status") == "cite":
                relevant_cite_annotated += 1
    state.update(
        {
            "relevant_paper_count": relevant_papers,
            "relevant_annotated_count": relevant_annotated,
            "relevant_cite_annotated_count": relevant_cite_annotated,
        }
    )
    return state


def _gephi_available_evidence(session: dict[str, Any]) -> set[str]:
    if not session:
        return set()
    available = set()
    snapshot = session.get("workspace_snapshot") or session.get("after") or {}
    if isinstance(snapshot, dict):
        graph_state_keys = {"nodes", "edges", "node_count", "edge_count"}
        if graph_state_keys & set(snapshot):
            available.add("graph_snapshot")
        if {"nodes", "edges"} & set(snapshot) or {
            "node_count",
            "edge_count",
        } & set(snapshot):
            available.add("topology_metrics")
        raw_nodes = snapshot.get("nodes") or []
        node_values = raw_nodes.values() if isinstance(raw_nodes, dict) else raw_nodes
        community_keys = {
            "community",
            "cluster",
            "modularity_class",
            "modularity class",
            "modularityclass",
        }
        if any(
            any(
                str(key).casefold() in community_keys
                for key in ((node or {}).get("attributes") or {})
            )
            for node in node_values
            if isinstance(node, dict)
        ):
            available.add("community_assignments")
    statistics_runs = [
        item
        for item in session.get("statistics_runs", []) or []
        if isinstance(item, dict)
    ]
    if any(
        str((item.get("verification") or {}).get("status") or "")
        in {"verified", "partial"}
        for item in statistics_runs
    ):
        available.add("statistics_results")
    if any(
        (item.get("generated_attributes") or {}).get("community_partition")
        for item in statistics_runs
    ):
        available.add("community_assignments")
    for observation in session.get("semantic_observations", []) or []:
        if not isinstance(observation, dict):
            continue
        observation_type = str(observation.get("observation_type") or "")
        if observation_type == "selection" or observation.get("node_ids"):
            available.add("selection_state")
        if observation_type == "filter":
            available.add("filter_state")
        if observation_type == "layout":
            available.add("layout_state")
        metrics = observation.get("metrics") or {}
        if isinstance(metrics, dict) and any(
            key in metrics
            for key in (
                "node_count",
                "edge_count",
                "selected_node_count",
                "internal_edge_count",
                "boundary_edge_count",
                "density",
                "average_degree",
            )
        ):
            available.add("topology_metrics")
    return available


def _common_ground_available_evidence(
    common_ground: dict[str, Any],
    *,
    case_id: str,
) -> set[str]:
    available: set[str] = set()
    artifact_states = [
        item
        for item in common_ground.get("current_artifact_states") or []
        if isinstance(item, dict)
    ]
    if case_id == "literature_review":
        paper_states = [
            item for item in artifact_states if item.get("state_type") == "paper_review_state"
        ]
        if paper_states:
            available.add("paper_candidates")
        if any(int(item.get("annotation_count") or 0) > 0 for item in paper_states):
            available.add("page_annotations")
        if any(
            str(item.get("judgment") or "") in {"cite", "maybe", "reject"}
            for item in paper_states
        ):
            available.add("paper_judgments")
        if any(str(item.get("reading_status") or "") == "read" for item in paper_states):
            available.add("reading_status")
    elif case_id == "gephi":
        for item in artifact_states:
            state_type = str(item.get("state_type") or "")
            if state_type in {"workspace_state", "dataset_state"} and (
                item.get("node_count") is not None or item.get("edge_count") is not None
            ):
                available.update({"graph_snapshot", "topology_metrics"})
            if state_type == "workspace_state" and item.get("selected_node_ids"):
                available.add("selection_state")
            if state_type == "visualization_configuration":
                if item.get("layout_edits"):
                    available.add("layout_state")
                if item.get("appearance_edits"):
                    available.add("appearance_state")
    return available


def _latest_pipeline_sufficiency(
    state: dict[str, Any],
    task_frame: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    request = str(task_frame.get("request") or "")
    target = " ".join(
        str(value)
        for value in (
            task_frame.get("scope_facets")
            or task_frame.get("positive_constraints")
            or [request]
        )
        if value
    )
    for run in reversed(state.get("grounding_pipeline_runs") or []):
        if not isinstance(run, dict):
            continue
        prior_request = str(run.get("request") or "")
        alignment = semantic_similarity(target or request, prior_request)
        if target and prior_request and alignment < 0.22:
            continue
        stage = next(
            (
                item
                for item in run.get("stages") or []
                if isinstance(item, dict)
                and item.get("stage") == "sufficiency_and_evidence_package"
            ),
            {},
        )
        report = (stage.get("output") or {}).get("sufficiency") or {}
        if report:
            return report, {
                "source": "grounding_pipeline",
                "pipeline_id": str(run.get("pipeline_id") or ""),
                "selection_id": str(run.get("selection_id") or ""),
                "request_alignment": round(alignment, 3),
            }
    selections = state.get("grounding_selections") or []
    for selection in reversed(selections):
        if not isinstance(selection, dict):
            continue
        prior_request = str(selection.get("request") or selection.get("scope") or "")
        alignment = semantic_similarity(target or request, prior_request)
        if target and prior_request and alignment < 0.22:
            continue
        report = selection.get("evidence_sufficiency") or {}
        if report:
            return report, {
                "source": "grounding_selection",
                "selection_id": str(selection.get("id") or selection.get("selection_id") or ""),
                "request_alignment": round(alignment, 3),
            }
    return {}, {"source": "none", "request_alignment": 0.0}


def _routing_ground_context(
    task_frame: dict[str, Any],
    *,
    literature_review: dict[str, Any] | None,
    gephi_session: dict[str, Any] | None,
    common_ground: dict[str, Any] | None,
    sufficiency: dict[str, Any] | None,
    app_lifecycle: dict[str, Any] | None,
) -> dict[str, Any]:
    domain = str(task_frame.get("domain") or "general")
    state = (
        literature_review or {}
        if domain == "literature_review"
        else gephi_session or {}
    )
    expected_case = domain if domain in {"literature_review", "gephi"} else ""
    expected_session = str(
        (
            state.get("review_id")
            if domain == "literature_review"
            else state.get("session_id")
        )
        or ""
    )
    ground = common_ground if isinstance(common_ground, dict) else state.get("common_ground_state") or {}
    case_matches = not ground or str(ground.get("case_id") or "") == expected_case
    session_matches = not ground or not expected_session or str(ground.get("session_id") or "") == expected_session
    current_task_version = str((state.get("task_state") or {}).get("active_version_id") or "")
    ground_task_version = str(ground.get("task_state_version") or "")
    task_version_matches = (
        not ground
        or not current_task_version
        or not ground_task_version
        or current_task_version == ground_task_version
    )
    dataset_matches = True
    if domain == "gephi" and ground:
        current_dataset_id = str((state.get("dataset") or {}).get("dataset_id") or "")
        ground_dataset_ids = {
            str(item.get("entity_id") or "")
            for item in ground.get("current_artifact_states") or []
            if isinstance(item, dict) and item.get("state_type") == "dataset_state"
        }
        if current_dataset_id and ground_dataset_ids:
            dataset_matches = current_dataset_id in ground_dataset_ids
    fresh = bool(ground) and case_matches and session_matches and task_version_matches and dataset_matches
    report, report_source = _latest_pipeline_sufficiency(state, task_frame)
    if isinstance(sufficiency, dict) and sufficiency:
        report = sufficiency
        report_source = {"source": "explicit_router_input", "request_alignment": 1.0}
    sufficiency_applicable = bool(report) and (
        fresh or report_source.get("source") == "explicit_router_input"
    )
    lifecycle = dict(app_lifecycle or {})
    if not lifecycle:
        if domain == "gephi":
            lifecycle = {
                "app": "gephi",
                "status": str(state.get("capture_status") or state.get("status") or "unknown"),
                "dataset_id": str((state.get("dataset") or {}).get("dataset_id") or ""),
            }
        elif domain == "literature_review":
            active_episode_kinds = [
                str(item.get("kind") or "")
                for item in state.get("episodes") or []
                if isinstance(item, dict)
                and str(item.get("status") or "") in {"active", "inactive", "finalizing"}
            ]
            lifecycle = {
                "app": "literature_workflow",
                "status": "live" if active_episode_kinds else "idle",
                "active_episode_kinds": active_episode_kinds,
            }
    available = set()
    if fresh:
        available.update(_common_ground_available_evidence(ground, case_id=expected_case))
    return {
        "common_ground_id": str(ground.get("common_ground_id") or ""),
        "common_ground_fresh": fresh,
        "freshness_checks": {
            "case_matches": case_matches,
            "session_matches": session_matches,
            "task_version_matches": task_version_matches,
            "dataset_matches": dataset_matches,
        },
        "common_ground_available_evidence": sorted(available),
        "sufficiency": report,
        "sufficiency_applicable": sufficiency_applicable,
        "sufficiency_source": report_source,
        "app_lifecycle": lifecycle,
    }


def route_external_app_need(
    task_frame: dict[str, Any],
    *,
    literature_review: dict[str, Any] | None = None,
    gephi_session: dict[str, Any] | None = None,
    common_ground: dict[str, Any] | None = None,
    sufficiency: dict[str, Any] | None = None,
    app_lifecycle: dict[str, Any] | None = None,
    route_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    explicit_apps = list(task_frame.get("explicit_apps", []) or [])
    domain = str(task_frame.get("domain") or "general")
    intent = str(task_frame.get("intent") or "")
    required_evidence = set(task_frame.get("required_evidence", []) or [])
    ground_context = _routing_ground_context(
        task_frame,
        literature_review=literature_review,
        gephi_session=gephi_session,
        common_ground=common_ground,
        sufficiency=sufficiency,
        app_lifecycle=app_lifecycle,
    )
    sufficiency_report = (
        ground_context.get("sufficiency") or {}
        if ground_context.get("sufficiency_applicable")
        else {}
    )
    sufficiency_status = str(sufficiency_report.get("status") or "")
    sufficiency_missing = set(sufficiency_report.get("missing_requirements") or [])
    candidates: list[dict[str, Any]] = []

    def add_candidate(
        app: str,
        score: float,
        need: str,
        reason: str,
        missing_evidence: list[str] | None = None,
        explicit: bool = False,
    ) -> None:
        candidates.append(
            {
                "app": app,
                "score": round(min(max(score, 0.0), 1.0), 2),
                "need": need,
                "reason": reason,
                "missing_evidence": missing_evidence or [],
                "explicit": explicit,
                "expected_readback": sorted(APP_CAPABILITIES.get(app, {}).get("evidence", set())),
            }
        )

    for app in explicit_apps:
        add_candidate(
            app,
            0.99,
            "required",
            "The user explicitly requested this app or its primary operation.",
            explicit=True,
        )

    if domain == "literature_review":
        review = literature_review or {}
        task_target = " ".join(
            task_frame.get("scope_facets", [])
            or task_frame.get("positive_constraints", [])
        )
        state = _literature_state(review, task_target)
        common_available = set(ground_context.get("common_ground_available_evidence") or [])
        if intent == "discover":
            add_candidate(
                "literature_search",
                0.92,
                "required",
                "The task requires discovering sources that are not present in review state.",
                ["paper_candidates", "search_provenance"],
            )
        elif intent == "read":
            add_candidate(
                "zotero_or_pdf",
                0.91,
                "required",
                "The task requires close reading or page-level annotation evidence.",
                ["page_annotations", "reading_status"],
            )
        elif intent == "synthesize":
            if sufficiency_status == "sufficient" and ground_context.get("common_ground_fresh"):
                add_candidate(
                    "internal",
                    0.96,
                    "not_needed",
                    "The latest task-aligned sufficiency report and Common Ground support synthesis in the CLI.",
                )
            elif sufficiency_status in {"partial", "insufficient"} and sufficiency_missing & {
                "page_annotations",
                "paper_judgments",
                "reading_status",
                "comparative_evidence",
            }:
                add_candidate(
                    "zotero_or_pdf",
                    0.93,
                    "required",
                    "The latest sufficiency report identifies missing close-reading or judgment evidence.",
                    sorted(sufficiency_missing),
                )
            elif sufficiency_status in {"partial", "insufficient"} and sufficiency_missing & {
                "paper_candidates",
                "search_provenance",
            }:
                add_candidate(
                    "literature_search",
                    0.93,
                    "required",
                    "The latest sufficiency report identifies a paper-discovery evidence gap.",
                    sorted(sufficiency_missing),
                )
            elif state["relevant_cite_annotated_count"] >= 2 or {
                "page_annotations",
                "paper_judgments",
            }.issubset(common_available):
                add_candidate(
                    "internal",
                    0.9,
                    "not_needed",
                    "At least two cite papers have task-relevant annotation evidence for internal grounding.",
                )
            elif state["relevant_paper_count"] >= 2:
                add_candidate(
                    "zotero_or_pdf",
                    0.86,
                    "required",
                    "Task-relevant candidate papers exist, but relevant cite/page-level evidence is insufficient for synthesis.",
                    ["page_annotations", "paper_judgments"],
                )
            else:
                add_candidate(
                    "literature_search",
                    0.87,
                    "required",
                    "The collection has too few task-relevant papers to support the requested synthesis.",
                    ["paper_candidates"],
                )
        elif intent in {"summarize", "review"} and review:
            add_candidate(
                "internal",
                0.84,
                "not_needed",
                "Existing review state can support the requested readback.",
            )
        elif required_evidence:
            missing = sorted(required_evidence)
            add_candidate(
                "zotero_or_pdf",
                0.7,
                "helpful",
                "The requested evidence is not clearly available in current review state.",
                missing,
            )

    if domain == "gephi":
        session = gephi_session or {}
        available = _gephi_available_evidence(session) | set(
            ground_context.get("common_ground_available_evidence") or []
        )
        missing = sorted(required_evidence - available)
        if (
            sufficiency_status == "sufficient"
            and ground_context.get("common_ground_fresh")
        ):
            add_candidate(
                "internal",
                0.96,
                "not_needed",
                "The latest task-aligned sufficiency report and Common Ground contain the required graph evidence.",
            )
        elif sufficiency_status in {"partial", "insufficient"} and sufficiency_missing:
            add_candidate(
                "gephi",
                0.94,
                "required",
                "The latest sufficiency report identifies missing graph evidence.",
                sorted(sufficiency_missing),
            )
        elif missing:
            add_candidate(
                "gephi",
                0.89 if not session else 0.82,
                "required",
                "The requested graph operation needs uncaptured interactive or structural evidence.",
                missing,
            )
        elif session:
            add_candidate(
                "internal",
                0.88,
                "not_needed",
                "The current Gephi session already contains the requested graph evidence.",
            )
        else:
            add_candidate(
                "gephi",
                0.86,
                "required",
                "No captured graph session is available for the requested analysis.",
                sorted(required_evidence or {"graph_snapshot"}),
            )

    if not candidates:
        add_candidate(
            "internal",
            0.6,
            "not_needed",
            "No external-app capability gap was identified.",
        )
    candidates.sort(
        key=lambda item: (
            bool(item.get("explicit")),
            float(item.get("score") or 0),
            item.get("need") == "required",
        ),
        reverse=True,
    )
    selected = candidates[0]
    explicit = bool(selected.get("explicit"))
    route_signature = {
        "route": selected["app"],
        "missing_evidence": sorted(selected.get("missing_evidence") or []),
        "common_ground_id": ground_context.get("common_ground_id") or "",
    }
    repeat_count = 0
    for prior in reversed(route_history or []):
        if not isinstance(prior, dict):
            continue
        prior_signature = (prior.get("routing_context") or {}).get("route_signature") or {
            "route": prior.get("route"),
            "missing_evidence": sorted(prior.get("missing_evidence") or []),
            "common_ground_id": (prior.get("routing_context") or {}).get("common_ground_id") or "",
        }
        if prior_signature != route_signature:
            break
        repeat_count += 1
    action = (
        "continue"
        if explicit
        else "confirm"
        if selected.get("app") != "internal" and float(selected.get("score") or 0) >= 0.68
        else "internal"
    )
    return {
        "decision_id": f"ROUTE-{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
        "created_at": now(),
        "task_frame": task_frame,
        "route": selected["app"],
        "need": selected["need"],
        "confidence": selected["score"],
        "reason": selected["reason"],
        "missing_evidence": selected.get("missing_evidence", []),
        "expected_readback": selected.get("expected_readback", []),
        "explicit": explicit,
        "action": action,
        "candidates": candidates,
        "routing_context": {
            **ground_context,
            "route_signature": route_signature,
            "loop_guard": {
                "triggered": repeat_count >= 2,
                "repeat_count": repeat_count,
                "policy": "External routes still require confirmation when no new grounding evidence has resolved the repeated gap.",
            },
        },
    }


def _query_term(value: str) -> str:
    cleaned = " ".join(str(value or "").replace('"', " ").split()).strip(" ,.;:-")
    if not cleaned:
        return ""
    return f'"{cleaned}"' if " " in cleaned else cleaned


def _human_ai_search_anchor(prompt_text: str) -> str:
    """Preserve the user's most specific human-AI compound concept."""
    normalized = normalize_text(prompt_text)
    anchors = (
        (r"\bhuman[\s-]*ai\s+collaboration\b", "human AI collaboration"),
        (r"\bhuman[\s-]*ai\s+communication\b", "human AI communication"),
        (r"\bhuman[\s-]*ai\s+interaction\b", "human AI interaction"),
        (r"\bhuman[\s-]*ai\s+teaming\b", "human AI teaming"),
    )
    for pattern, anchor in anchors:
        if re.search(pattern, normalized):
            return anchor
    return "human AI" if re.search(r"\bhuman[\s-]*ai\b", normalized) else ""


def _negative_query_suffix(constraints: list[str]) -> str:
    tokens = []
    for constraint in constraints:
        normalized = normalize_text(constraint)
        if any(marker in normalized for marker in ("programming", "coding", "developer", "software")):
            for marker in ("programming", "coding"):
                if marker not in tokens:
                    tokens.append(marker)
        for marker in ("programming", "coding", "developer", "software"):
            if marker in normalized and marker not in tokens:
                tokens.append(marker)
        for token in semantic_tokens(constraint):
            if token in {"program", "programm", "programming", "cod", "coding", "developer", "software"}:
                token = {"programm": "programming", "cod": "coding"}.get(token, token)
            if token in {"program", "programming", "coding", "developer", "software"} and token not in tokens:
                tokens.append(token)
    return "".join(f" -{token}" for token in tokens[:3])


def _query_facet_is_distinct(primary: str, facet: str) -> bool:
    primary_normalized = normalize_text(primary)
    facet_normalized = normalize_text(facet)
    if not primary_normalized or not facet_normalized:
        return False
    if primary_normalized in facet_normalized or facet_normalized in primary_normalized:
        return False
    return semantic_similarity(primary_normalized, facet_normalized) < 0.82


def _prompt_query_components(
    task_frame: dict[str, Any],
    primary: str,
    secondary: list[str],
) -> list[str]:
    """Translate the user's scope into search terms without quoting a full sentence."""
    prompt_text = " ".join(
        [
            str(task_frame.get("request") or ""),
            " ".join(str(value) for value in task_frame.get("positive_constraints", []) or []),
        ]
    )
    normalized_prompt = normalize_text(prompt_text)
    components = [_query_term(primary)] if primary else []
    # One secondary facet plus an optional domain anchor keeps the first query
    # faithful without turning a relational research sentence into an exact,
    # over-constrained conjunction of every stated outcome.
    for facet in secondary[:1]:
        if _query_facet_is_distinct(primary, facet):
            components.append(_query_term(facet))
    normalized_components = normalize_text(" ".join(components)).replace("-", " ")
    human_ai_anchor = _human_ai_search_anchor(prompt_text)
    if human_ai_anchor:
        human_ai = _query_term(human_ai_anchor)
        if human_ai not in components and "human ai" not in normalized_components:
            components.append(human_ai)
    if "workflow" in normalized_prompt and "workflow" not in normalize_text(" ".join(components)):
        components.append("workflow")
    return [component for component in components if component]


def rank_query_portfolio(
    task_frame: dict[str, Any],
    *,
    positive_texts: list[str] | None = None,
    negative_texts: list[str] | None = None,
    unresolved_facets: list[str] | None = None,
    previous_queries: list[str] | None = None,
    max_queries: int = 6,
) -> list[dict[str, Any]]:
    positive_texts = [text for text in positive_texts or [] if str(text).strip()]
    negative_texts = [text for text in negative_texts or [] if str(text).strip()]
    unresolved_facets = [facet for facet in unresolved_facets or [] if str(facet).strip()]
    previous_queries = [query for query in previous_queries or [] if str(query).strip()]
    scope_facets = [
        facet
        for facet in task_frame.get("scope_facets", []) or []
        if facet not in {"literature review", "paper discovery", "synthesis", "close reading"}
    ]
    if not scope_facets:
        scope_facets = _candidate_keyphrases(str(task_frame.get("request") or ""), limit=4)
    primary = scope_facets[0] if scope_facets else str(task_frame.get("request") or "")
    secondary = scope_facets[1:4]
    positive_concepts = []
    for text in positive_texts:
        for concept in extract_concepts(text):
            if concept not in positive_concepts and concept not in scope_facets:
                positive_concepts.append(concept)
    domain_anchor = next(
        (
            concept
            for concept in scope_facets + positive_concepts
            if concept
            in {
                "human-AI collaboration",
                "CLI/chat interfaces",
                "LLM interfaces",
                "GUI agents",
                "generative UI",
            }
        ),
        "",
    )
    domain_anchor_term = _query_term(domain_anchor) if domain_anchor else ""
    negative_constraints = list(task_frame.get("negative_constraints", []) or [])
    negative_suffix = _negative_query_suffix(negative_constraints)
    candidates: list[dict[str, Any]] = []

    def add(
        query: str,
        strategy: str,
        facets: list[str],
        *,
        prompt_priority: int = 0,
    ) -> None:
        query = " ".join(query.split())
        if not query or any(item["query"] == query for item in candidates):
            return
        candidates.append(
            {
                "query": query,
                "strategy": strategy,
                "facets": list(dict.fromkeys(facets)),
                "prompt_priority": prompt_priority,
            }
        )

    primary_term = _query_term(primary)
    prompt_components = _prompt_query_components(task_frame, primary, secondary)
    add(
        f"{' '.join(prompt_components)}{negative_suffix}",
        "prompt_fidelity",
        [primary, *secondary[:1]],
        prompt_priority=3,
    )
    prompt_text = normalize_text(
        " ".join(
            [
                str(task_frame.get("request") or ""),
                " ".join(str(value) for value in task_frame.get("positive_constraints", []) or []),
            ]
        )
    )
    recall_terms = [primary, *secondary[:1]]
    human_ai_anchor = _human_ai_search_anchor(prompt_text)
    if human_ai_anchor:
        recall_terms.append(human_ai_anchor)
    add(
        f"{' '.join(term for term in recall_terms if term)}{negative_suffix}",
        "prompt_recall",
        [primary, *secondary[:1]],
        prompt_priority=2,
    )
    broadening_terms = [primary_term]
    if "workflow" in prompt_text and "workflow" not in normalize_text(primary):
        broadening_terms.append("workflow")
    elif re.search(r"\bhuman[\s-]*ai\b", prompt_text):
        broadening_terms.append(_query_term("human AI interaction"))
    add(
        f"{' '.join(term for term in broadening_terms if term)}{negative_suffix}",
        "prompt_broadening",
        [primary],
        prompt_priority=2,
    )
    if secondary:
        if _query_facet_is_distinct(primary, secondary[0]):
            add(
                f"{primary_term} {_query_term(secondary[0])}{negative_suffix}",
                "high_precision",
                [primary, secondary[0]],
                prompt_priority=2,
            )
    add(
        f"{primary_term} {_query_term('human AI interaction')}{negative_suffix}",
        "domain_bridge",
        [primary, "human-AI collaboration"],
    )
    for facet in unresolved_facets[:2]:
        if _query_facet_is_distinct(primary, facet):
            add(
                f"{primary_term} {_query_term(facet)}{negative_suffix}",
                "coverage_gap",
                [primary, facet],
            )
    for concept in positive_concepts[:3]:
        add(
            f"{primary_term} {_query_term(concept)}{negative_suffix}",
            "evidence_expansion",
            [primary, concept],
        )
    for facet in secondary[1:]:
        add(
            f"{primary_term} {_query_term(facet)}{negative_suffix}",
            "scope_expansion",
            [primary, facet],
        )
    add(
        f"{primary_term} {_query_term('workflow')}{negative_suffix}",
        "broad_recall",
        [primary],
    )
    add(
        f"{primary_term} {domain_anchor_term} {_query_term('survey')}{negative_suffix}",
        "survey",
        [primary] + ([domain_anchor] if domain_anchor else []),
    )

    target = " ".join(
        [
            str(task_frame.get("request") or ""),
            " ".join(scope_facets),
            " ".join(unresolved_facets),
        ]
    )
    for item in candidates:
        query = item["query"]
        relevance = semantic_similarity(target, query)
        gap_coverage = max(
            (semantic_similarity(facet, query) for facet in unresolved_facets),
            default=0.0,
        )
        positive_similarity = max(
            (semantic_similarity(text, query) for text in positive_texts),
            default=0.0,
        )
        negative_similarity = max(
            (semantic_similarity(text, query) for text in negative_texts),
            default=0.0,
        )
        previous_similarity = max(
            (semantic_similarity(previous, query) for previous in previous_queries),
            default=0.0,
        )
        prompt_priority = int(item.get("prompt_priority") or 0)
        score = (
            0.56 * relevance
            + 0.14 * gap_coverage
            + 0.12 * positive_similarity
            + 0.04 * (1.0 - previous_similarity)
            + 0.04 * prompt_priority
            - 0.2 * negative_similarity
        )
        item.update(
            {
                "score": round(score, 3),
                "relevance": relevance,
                "gap_coverage": gap_coverage,
                "positive_similarity": positive_similarity,
                "negative_similarity": negative_similarity,
                "novelty": round(1.0 - previous_similarity, 3),
                "reason": (
                    f"{item['strategy']} query; prompt_priority={prompt_priority}, "
                    f"relevance={relevance:.2f}, gap={gap_coverage:.2f}, "
                    f"novelty={1.0 - previous_similarity:.2f}"
                ),
            }
        )

    selected: list[dict[str, Any]] = []
    prompt_candidates = sorted(
        (item for item in candidates if int(item.get("prompt_priority") or 0) > 0),
        key=lambda item: (-int(item.get("prompt_priority") or 0), -float(item["score"])),
    )
    for item in prompt_candidates[: min(2, max_queries)]:
        item["diversified_score"] = item["score"]
        selected.append(item)
    remaining = sorted(
        (item for item in candidates if item not in selected),
        key=lambda item: item["score"],
        reverse=True,
    )
    while remaining and len(selected) < max_queries:
        for item in remaining:
            redundancy = max(
                (semantic_similarity(item["query"], chosen["query"]) for chosen in selected),
                default=0.0,
            )
            item["diversified_score"] = round(item["score"] - 0.2 * redundancy, 3)
        best = max(remaining, key=lambda item: item["diversified_score"])
        selected.append(best)
        remaining.remove(best)
    return validate_query_portfolio(task_frame, selected)


def validate_query_portfolio(
    task_frame: dict[str, Any],
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reject queries contaminated by prompt prose or missing the primary facet."""
    scope_facets = [
        str(facet).strip()
        for facet in task_frame.get("scope_facets", []) or []
        if str(facet).strip()
    ]
    primary = scope_facets[0] if scope_facets else ""
    primary_tokens = set(semantic_tokens(primary))
    required_negative_suffix = _negative_query_suffix(
        list(task_frame.get("negative_constraints", []) or [])
    )
    narrative_pattern = re.compile(
        r"(?i)(?:^|[\s\"])(?:how|whether)\s+|"
        r"\b(?:can you|could you|help me|focus on work|published since|relevant papers)\b"
    )
    validated = []
    for item in items:
        query = " ".join(str(item.get("query") or "").split())
        query_tokens = set(semantic_tokens(query))
        issues = []
        if narrative_pattern.search(query):
            issues.append("prompt_narration_leaked_into_query")
        if primary_tokens and not primary_tokens.issubset(query_tokens):
            issues.append("primary_scope_facet_missing")
        if required_negative_suffix:
            required_negatives = set(re.findall(r"-([a-z0-9]+)", required_negative_suffix))
            actual_negatives = set(re.findall(r"-([a-z0-9]+)", query.lower()))
            if not required_negatives.issubset(actual_negatives):
                issues.append("explicit_exclusion_missing")
        item["sanity_passed"] = not issues
        item["sanity_issues"] = issues
        if not issues:
            validated.append(item)
    if validated or not primary:
        return validated

    prompt_text = normalize_text(str(task_frame.get("request") or ""))
    fallback_terms = [_query_term(facet) for facet in scope_facets[:2] if facet]
    human_ai_anchor = _human_ai_search_anchor(prompt_text)
    if human_ai_anchor:
        normalized_terms = normalize_text(" ".join(fallback_terms))
        if "human ai" not in normalized_terms:
            fallback_terms.append(_query_term(human_ai_anchor))
    query = " ".join(fallback_terms) + required_negative_suffix
    return [
        {
            "query": " ".join(query.split()),
            "strategy": "validated_fallback",
            "facets": scope_facets[:2],
            "prompt_priority": 3,
            "score": 0.0,
            "diversified_score": 0.0,
            "sanity_passed": True,
            "sanity_issues": [],
            "reason": "Deterministic fallback after query sanity validation.",
        }
    ]


def query_portfolio_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "queries": [item.get("query", "") for item in items if item.get("query")],
        "query_reasoning": items,
        "strategies": list(
            dict.fromkeys(str(item.get("strategy") or "") for item in items if item.get("strategy"))
        ),
    }
