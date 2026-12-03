from bisect import bisect_left
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
import re
from typing import Literal
import unicodedata

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


NUMBER = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,3})*)[.)]\s+(?=\D)")
QUANTITY = r"(?<!\w)[+\-−]?\d+(?:[.,]\d+)*"
UNIT = (r"%|‰|₽|\$|€|мм|см|км|м[²³23]?|мг|мкг|г|кг|л|мл|гб|мб|гц|квт|вт|ppm|"
        r"руб\w*|коп\w*|т\b|сут\w*|дн\w*|ден\w*|час\w*|минут\w*|секунд\w*|"
        r"недел\w*|месяц\w*|лет|год\w*|шт\b|mg|kg|ml|mm|cm|km|days?|hours?|minutes?|weeks?|months?|years?")
UNIT_ALIASES = {"день": "дни", "дней": "дни", "дня": "дни", "рублей": "руб", "рубля": "руб",
                "рубль": "руб", "₽": "руб", "часов": "час", "часа": "час", "days": "day", "hours": "hour"}
QUANTITIES = re.compile(QUANTITY)
UNITS = re.compile(QUANTITY + rf"\s*(?:рабоч\w*\s+|календарн\w*\s+|business\s+|calendar\s+)?({UNIT})(?!\w)", re.I)
NEGATION = re.compile(r"(?<!\w)(?:не|ни|нет|нельзя|без|кроме|за исключением|запрещ\w*|not|no|without|never)(?!\w)", re.I)
WORDS = re.compile(r"\w+")

Topic = Literal["deadline", "amount", "owner", "obligation", "exception", "other"]


@dataclass(frozen=True)
class Block:
    id: str
    page: int
    text: str
    section: str = ""
    ocr: bool = False
    label: str = ""

    @property
    def number(self) -> str:
        prefix = NUMBER.match(self.text)
        return prefix[1] if prefix else ""

    @property
    def body(self) -> str:
        text = unicodedata.normalize("NFC", self.text)
        if self.number:
            text = NUMBER.sub("", text, count=1)
        return " ".join(text.split())


@dataclass(frozen=True)
class Edge:
    left: Block
    right: Block
    score: float

    @property
    def id(self) -> str:
        return f"{self.left.id}:{self.right.id}"


class ModelVote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    kind: Literal["changed", "rephrased", "unrelated", "uncertain"]
    topics: list[Topic]
    explanation: str = Field(max_length=520)


class ModelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: list[ModelVote]


@dataclass(frozen=True)
class Finding:
    kind: str
    left: Block | None = None
    right: Block | None = None
    explanation: str = ""
    topics: list[Topic] = field(default_factory=list)
    moved: bool = False
    checks: tuple[str, ...] = ()
    related_left: tuple[Block, ...] = ()
    related_right: tuple[Block, ...] = ()


def exact_matches(left: list[Block], right: list[Block]) -> list[Finding]:
    anchors = []
    for blocks in (left, right):
        index = defaultdict(list)
        for block in blocks:
            if block.section and block.number:
                index[block.section, block.number].append(block)
        anchors.append(index)
    left_anchors, right_anchors = anchors
    reserved = set()
    for key in left_anchors.keys() & right_anchors.keys():
        first, second = left_anchors[key], right_anchors[key]
        if len(first) == len(second) == 1 and first[0].body != second[0].body:
            reserved.update((first[0].id, second[0].id))

    by_body = defaultdict(list)
    for index, block in enumerate(right):
        by_body[block.body].append((index, block))
    result = []
    used = set()
    for index, block in enumerate(left):
        candidates = (pair for pair in by_body[block.body] if pair[1].id not in used
                      and (block.section == pair[1].section
                           or block.id not in reserved and pair[1].id not in reserved))
        best = min(candidates, key=lambda pair: (
            pair[1].section != block.section,
            pair[1].number != block.number,
            abs(index / len(left) - pair[0] / len(right)),
        ), default=None)
        if best is None:
            continue
        other = best[1]
        used.add(other.id)
        renumbered = block.number != other.number
        result.append(Finding("rephrased" if renumbered else "same", block, other,
                              "Изменилась нумерация пункта." if renumbered else ""))
    return result


def semantic_edges(left: list[Block], right: list[Block], embed: Callable) -> list[Edge]:
    vectors = embed([block.text for block in left + right])
    left_vectors = vectors[:len(left)]
    right_vectors = vectors[len(left):]
    edges = {}
    for reverse in (False, True):
        origins, targets = (right, left) if reverse else (left, right)
        origin_vectors, target_vectors = ((right_vectors, left_vectors) if reverse
                                          else (left_vectors, right_vectors))
        by_number = defaultdict(list)
        for index, target in enumerate(targets):
            if target.number:
                by_number[target.number].append(index)
        limit = min(3, len(targets))
        for start in range(0, len(origins), 128):
            similarities = origin_vectors[start:start + 128] @ target_vectors.T
            for offset, scores in enumerate(similarities):
                item = origins[start + offset]
                top = np.argpartition(-scores, limit - 1)[:limit]
                candidates = {int(index) for index in top if scores[index] >= .70}
                numbered = by_number.get(item.number, [])
                if numbered:
                    best = max(numbered, key=lambda index: (item.section == targets[index].section,
                                                           scores[index], -index))
                    candidates.add(best)
                for index in sorted(candidates):
                    other = targets[index]
                    first, second = (other, item) if reverse else (item, other)
                    score = float(scores[index])
                    if first.section and first.section == second.section:
                        score += .03
                    if first.number and first.number == second.number:
                        score += .03
                    edge = Edge(first, second, score)
                    edges[edge.id] = edge
    return list(edges.values())


def credible_finding(edge: Edge, vote: ModelVote) -> Finding:
    explanation = vote.explanation.strip()
    kind = vote.kind
    if kind in ("changed", "rephrased") and not explanation:
        kind = "uncertain"
    first, second = edge.left.body.lower(), edge.right.body.lower()
    checks = []
    if [n.replace(",", ".").replace("−", "-") for n in QUANTITIES.findall(first)] != [
        n.replace(",", ".").replace("−", "-") for n in QUANTITIES.findall(second)
    ]:
        checks.append("Числа")
    if [UNIT_ALIASES.get(unit, unit) for unit in UNITS.findall(first)] != [
        UNIT_ALIASES.get(unit, unit) for unit in UNITS.findall(second)
    ]:
        checks.append("Единицы измерения")
    if NEGATION.findall(first) != NEGATION.findall(second):
        checks.append("Отрицания и исключения")
    if kind == "rephrased" and checks:
        kind = "uncertain"
        explanation = "Проверьте расхождения в формулировках по источникам."
    return Finding(kind, edge.left, edge.right, explanation or "Соответствие требует проверки.",
                   list(dict.fromkeys(vote.topics)), checks=tuple(checks))


def split_matches(left: list[Block], right: list[Block], used_left: set[str], used_right: set[str]):
    for reverse in (False, True):
        singles, grouped, used_single, used_group = ((right, left, used_right, used_left) if reverse
                                                     else (left, right, used_left, used_right))
        index = defaultdict(list)
        for first, second in zip(grouped, grouped[1:]):
            if first.id in used_group or second.id in used_group or first.section != second.section:
                continue
            if first.label or second.label:
                continue
            first_words, second_words = (WORDS.findall(block.body.lower()) for block in (first, second))
            if min(len(first_words), len(second_words)) < 3:
                continue
            words = first_words + second_words
            index[tuple(words[:3])].append((words, first, second))
        for block in singles:
            words = WORDS.findall(block.body.lower())
            if block.id in used_single or block.label or len(words) < 6:
                continue
            candidates = []
            for combined, first, second in index.get(tuple(words[:3]), ()):
                if first.id in used_group or second.id in used_group:
                    continue
                if block.section and first.section and block.section != first.section:
                    continue
                if abs(len(words) - len(combined)) > 3:
                    continue
                score = SequenceMatcher(None, words, combined, autojunk=False).ratio()
                if score >= .88:
                    candidates.append((score, first, second))
            candidates.sort(key=lambda candidate: candidate[0], reverse=True)
            if not candidates or len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
                continue
            _, first, second = candidates[0]
            used_single.add(block.id)
            used_group.update((first.id, second.id))
            note = "Возможно, соседние пункты объединены." if reverse else "Возможно, пункт разбит на соседние пункты."
            if reverse:
                yield Finding("uncertain", first, block, note, related_left=(second,))
            else:
                yield Finding("uncertain", block, first, note, related_right=(second,))


def mark_moves(findings: list[Finding], left_order: dict[str, int], right_order: dict[str, int]) -> list[Finding]:
    pairs = sorted((item for item in findings if item.left and item.right and item.kind != "uncertain"),
                   key=lambda item: left_order[item.left.id])
    tails, tail_indices = [], []
    previous = []
    for index, item in enumerate(pairs):
        position = right_order[item.right.id]
        slot = bisect_left(tails, position)
        previous.append(tail_indices[slot - 1] if slot else -1)
        if slot == len(tails):
            tails.append(position)
            tail_indices.append(index)
        else:
            tails[slot] = position
            tail_indices[slot] = index
    ordered = set()
    index = tail_indices[-1] if tail_indices else -1
    while index >= 0:
        ordered.add(pairs[index].left.id)
        index = previous[index]
    moved = {item.left.id for item in pairs} - ordered
    return [replace(item, kind="moved" if item.kind == "same" else item.kind, moved=True)
            if item.left and item.left.id in moved else item for item in findings]


def max_pairs(items: list[Finding]) -> list[Finding]:
    by_left = defaultdict(list)
    for item in items:
        by_left[item.left.id].append(item)
    from_left, from_right = {}, {}
    for start in by_left:
        queue = deque([start])
        seen_left, path = {start}, {}
        while queue:
            current = queue.popleft()
            for item in by_left[current]:
                right_id = item.right.id
                if right_id in path:
                    continue
                path[right_id] = item
                existing = from_right.get(right_id)
                if existing is None:
                    # Reassign the alternating path to cover one more clause.
                    while right_id is not None:
                        selected = path[right_id]
                        previous = from_left.get(selected.left.id)
                        from_left[selected.left.id] = from_right[right_id] = selected
                        right_id = previous.right.id if previous else None
                    queue.clear()
                    break
                if existing.left.id not in seen_left:
                    seen_left.add(existing.left.id)
                    queue.append(existing.left.id)
    return list(from_left.values())


def compare(left: list[Block], right: list[Block], embed: Callable, judge: Callable, *,
            left_incomplete: bool = False, right_incomplete: bool = False) -> list[Finding]:
    findings = exact_matches(left, right)
    used_left = {item.left.id for item in findings}
    used_right = {item.right.id for item in findings}
    findings.extend(split_matches(left, right, used_left, used_right))
    left_open = [item for item in left if item.id not in used_left]
    right_open = [item for item in right if item.id not in used_right]
    ambiguous_left, ambiguous_right = set(), set()
    if left_open and right_open:
        edges = semantic_edges(left_open, right_open, embed)
        if edges:
            votes = judge(edges)
            by_id = {vote.id: vote for vote in votes}
            if len(by_id) != len(votes) or set(by_id) != {edge.id for edge in edges}:
                raise ValueError("Invalid comparison identifiers")
            proposals = [(edge, credible_finding(edge, by_id[edge.id])) for edge in edges
                         if by_id[edge.id].kind != "unrelated"]
            proposals.sort(key=lambda proposal: (-proposal[0].score, proposal[0].id))

            def take(item: Finding) -> None:
                findings.append(item)
                used_left.add(item.left.id)
                used_right.add(item.right.id)

            def available(item: Finding) -> bool:
                return item.left.id not in used_left and item.right.id not in used_right

            for edge, item in proposals:
                if (item.kind != "uncertain" and available(item)
                    and edge.left.section and edge.left.section == edge.right.section
                    and edge.left.number and edge.left.number == edge.right.number):
                    take(item)

            for kind in (False, True):
                candidates = [item for _, item in proposals if (item.kind == "uncertain") == kind and available(item)]
                for item in max_pairs(candidates):
                    take(item)

            ambiguous_left = {edge.left.id for edge, _ in proposals}
            ambiguous_right = {edge.right.id for edge, _ in proposals}
    coverage_note = "В другом документе есть страницы с неполным извлечением текста."
    for direction, remaining, used, ambiguous, incomplete in (
        ("left", left_open, used_left, ambiguous_left, right_incomplete),
        ("right", right_open, used_right, ambiguous_right, left_incomplete),
    ):
        for item in remaining:
            if item.id in used:
                continue
            reason = coverage_note if incomplete else (
                "Возможное соответствие связано с другим пунктом. Проверьте контекст." if item.id in ambiguous else "")
            findings.append(Finding("uncertain" if reason else direction + "_only",
                                    explanation=reason, **{direction: item}))
    left_order = {block.id: index for index, block in enumerate(left)}
    right_order = {block.id: index for index, block in enumerate(right)}
    findings = mark_moves(findings, left_order, right_order)
    return sorted(findings, key=lambda item: (0, left_order[item.left.id]) if item.left
                  else (1, right_order[item.right.id]))
