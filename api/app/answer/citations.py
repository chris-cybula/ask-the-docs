# Citations
# Checks the [n] markers in Claude's answer against the sources that were actually sent. Markers are found outside code only, so
# code like args[1] or `items[0]` is never read as a citation, and a markdown link [1](…) isn't one either. A grouped marker
# like [1, 3] is split into [1][3]. A number that wasn't sent (the model invented [6] when 5 sources went out) is removed from
# the text and reported. The numbers that remain are the sources the answer used; each source's link is its docs.umbraco.com
# section URL, which already ends in the section's #anchor. An answer with no valid marker left uses no source, which the
# answer pipeline turns into "I don't know".

import re

from pydantic import BaseModel

CODE = re.compile(r"```.*?(?:```|$)|`[^`\n]*`", re.DOTALL)

MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\](?!\()")


class Marker(BaseModel):
    start: int

    end: int

    numbers: list[int]


class Citations(BaseModel):
    text: str

    used: list[int]

    removed: list[int]


def code_spans(answer: str) -> list[tuple[int, int]]:
    return [match.span() for match in CODE.finditer(answer)]


def inside(position: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in spans)


def find_markers(answer: str) -> list[Marker]:
    spans = code_spans(answer)
    return [
        Marker(
            start=match.start(),
            end=match.end(),
            numbers=[int(number) for number in re.split(r"\s*,\s*", match.group(1))],
        )
        for match in MARKER.finditer(answer)
        if not inside(match.start(), spans)
    ]


def render(numbers: list[int]) -> str:
    return "".join(f"[{number}]" for number in numbers)


def check_citations(answer: str, source_count: int) -> Citations:
    pieces: list[str] = []
    used: set[int] = set()
    removed: set[int] = set()
    position = 0
    for marker in find_markers(answer):
        valid = [number for number in marker.numbers if 1 <= number <= source_count]
        removed.update(number for number in marker.numbers if number not in valid)
        used.update(valid)
        before = answer[position : marker.start]
        pieces.append(before + render(valid) if valid else before.rstrip(" "))
        position = marker.end
    pieces.append(answer[position:])
    return Citations(
        text="".join(pieces),
        used=sorted(used),
        removed=sorted(removed),
    )
