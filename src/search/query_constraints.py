"""Literal bilingual catalog conditions and local negation, not an LLM parser.

Only unambiguous known fields become filters. Unknown words remain in the
semantic query. Multiple positive values in one field disable strict filtering.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .query_text import CATEGORIES, COLORS, PATTERNS, _WORDS, normalize_query_text


@dataclass(frozen=True)
class QueryConditions:
    positive: dict[str, str]
    negative: dict[str, frozenset[str]]
    semantic_text: str
    ambiguous_fields: tuple[str, ...]

    @property
    def filterable(self) -> bool:
        return not self.ambiguous_fields and bool(self.positive or self.negative)


class QueryConditionParser:
    def __init__(self) -> None:
        aliases = {}
        for field, vocabulary in (("category_small", CATEGORIES), ("color", COLORS), ("pattern", PATTERNS)):
            canonical = {}
            for value, (ko, en) in vocabulary.items():
                for alias in (value, ko, en):
                    aliases[alias.casefold()] = (field, value)
                    canonical[en.casefold()] = value
            for ko, en in _WORDS.items():
                if en.casefold() in canonical:
                    aliases[ko.casefold()] = (field, canonical[en.casefold()])
        for alias in ("무늬 없는", "무늬없는", "무늬가 없는", "무늬가없는"):
            aliases[alias] = ("pattern", "Solid")
        aliases["gray"] = ("color", "Grey")
        self.aliases = aliases
        parts = []
        for word in sorted(aliases, key=lambda s: (-len(s), s)):
            escaped = re.escape(word)
            parts.append(r"(?<![a-z0-9_])" + escaped + r"(?![a-z0-9_])" if word.isascii() else escaped)
        self.pattern = re.compile("|".join(parts), re.IGNORECASE)
        self.before = re.compile(r"\b(?:not|without|except|excluding|no)\s*$", re.IGNORECASE)
        self.after = re.compile(r"^\s*(?:은|는|을|를|이|가)?\s*(?:제외(?:하고)?|빼고|빼줘|말고|아닌|아니고)")

    def parse(self, text: str) -> QueryConditions:
        positives, negatives = {}, {}
        replacements = []
        for match in self.pattern.finditer(text):
            field, value = self.aliases[match.group().casefold()]
            prefix = self.before.search(text[:match.start()])
            suffix = self.after.search(text[match.end():])
            if prefix or suffix:
                negatives.setdefault(field, set()).add(value)
                replacements.append((prefix.start() if prefix else match.start(),
                                     match.end()+suffix.end() if suffix else match.end(), " "))
            else:
                positives.setdefault(field, set()).add(value)
                replacements.append((match.start(), match.end(), " " + value + " "))
        ambiguous = tuple(sorted(field for field, values in positives.items()
                                 if len(values) != 1 or values & negatives.get(field, set())))
        positive = {field: next(iter(values)) for field, values in positives.items() if len(values) == 1}
        semantic = text
        for start, end, value in reversed(replacements):
            semantic = semantic[:start] + value + semantic[end:]
        semantic = " ".join(normalize_query_text(semantic).split())
        return QueryConditions(positive, {f: frozenset(v) for f, v in negatives.items()}, semantic, ambiguous)


class MetadataConditions:
    def __init__(self, products: dict[str, dict]) -> None:
        self.ids = set(products)
        self.fields = {field: {} for field in ("category_small", "color", "pattern")}
        for pid, row in products.items():
            for field, values in self.fields.items():
                values.setdefault(str(row.get(field, "")).casefold(), set()).add(pid)

    def matching(self, plan: QueryConditions) -> set[str]:
        if not plan.filterable:
            return self.ids.copy()
        postings = [self.fields[field].get(value.casefold(), set())
                    for field, value in plan.positive.items()]
        postings.sort(key=len)
        result = postings[0].copy() if postings else self.ids.copy()
        for ids in postings[1:]:
            result.intersection_update(ids)
        for field, values in plan.negative.items():
            for value in values:
                result -= self.fields[field].get(value.casefold(), set())
        return result
