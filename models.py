"""Small typed structures shared by the extraction and decision layers."""
from dataclasses import dataclass


@dataclass
class Preferences:
    priority: str = "Balance equivalence and Erasmus convenience"
    assessment: str = "No preference"
    attendance: str = "No preference"
    workload: str = "Moderate workload"
    language: str = "No preference"
    semester: str = "No preference"
    min_ects: float = 0
    preferred_ects: float = 0
    hard_min_ects: bool = False
