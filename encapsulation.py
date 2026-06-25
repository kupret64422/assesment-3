"""Encapsulation example: protect internal state with controlled accessors.

This module demonstrates keeping internal state private, validating inputs,
and exposing safe read-only views where appropriate.
"""

from typing import Dict, Optional


class StudentRecord:
    """Represents a student's marks with encapsulated storage."""

    def __init__(self, name: str, grades: Optional[Dict[str, int]] = None):
        self.name = name
        self._grades: Dict[str, int] = {}
        if grades:
            for subj, mark in grades.items():
                self.set_grade(subj, mark)

    def set_grade(self, subject: str, mark: int) -> None:
        """Validate and set a grade (0-100)."""
        if not isinstance(mark, (int, float)):
            raise TypeError("mark must be numeric")
        if not (0 <= mark <= 100):
            raise ValueError("mark must be between 0 and 100")
        self._grades[subject] = int(mark)

    def get_grade(self, subject: str) -> Optional[int]:
        """Return a single grade or None if missing."""
        return self._grades.get(subject)

    @property
    def grades(self) -> Dict[str, int]:
        """Provide a shallow copy to prevent external mutation of internal state."""
        return dict(self._grades)

    def average(self) -> Optional[float]:
        """Compute the average grade or return None if no grades present."""
        if not self._grades:
            return None
        return sum(self._grades.values()) / len(self._grades)

    def __repr__(self) -> str:  # readable summary while still hiding internals
        return f"StudentRecord(name={self.name!r}, grades_count={len(self._grades)})"


if __name__ == "__main__":
    s = StudentRecord("Liam", {"Maths_Advanced": 98})
    s.set_grade("Physics", 95)
    print(s)
    print("Grades view:", s.grades)
    print("Average:", s.average())
