"""Visual structure example: classes arranged for clear, readable composition.

This module demonstrates visual layout, naming, and simple composition
for readable object-oriented code.
"""

from typing import List


class Section:
    """A simple container for report elements."""

    def __init__(self, title: str, elements: List[str] | None = None):
        self.title = title
        self.elements = elements or []

    def add(self, element: str) -> None:
        self.elements.append(element)

    def render(self) -> str:
        lines = [f"Section: {self.title}"]
        for e in self.elements:
            lines.append(f"  - {e}")
        return "\n".join(lines)


class VisualReport:
    """Top-level report that composes multiple sections."""

    def __init__(self, title: str):
        self.title = title
        self.sections: List[Section] = []

    def add_section(self, section: Section) -> None:
        self.sections.append(section)

    def render(self) -> str:
        parts = [f"Report: {self.title}"]
        for s in self.sections:
            parts.append(s.render())
        return "\n\n".join(parts)


if __name__ == "__main__":
    r = VisualReport("Demo Report")
    s1 = Section("Summary", ["Point A", "Point B"])
    s2 = Section("Details")
    s2.add("Detail 1")
    r.add_section(s1)
    r.add_section(s2)
    print(r.render())
