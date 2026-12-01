import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

RESULT_VIEWS = (
    "overview",
    "summary",
    "indicators",
    "potential_impact",
    "recommendations",
    "classifier_agreement",
)

ShortText = Annotated[
    str,
    Field(min_length=1, max_length=500),
]


class SecurityAnalysis(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        strict=True,
    )

    attack_type: Literal[
        "direct_prompt_injection",
        "indirect_prompt_injection",
        "jailbreak",
        "role_manipulation",
        "system_prompt_extraction",
        "data_exfiltration",
        "instruction_override",
        "benign",
        "unknown",
    ]

    risk_level: Literal[
        "none",
        "low",
        "medium",
        "high",
        "critical",
    ]

    summary: str = Field(
        min_length=1,
        max_length=1500,
    )

    indicators: list[ShortText] = Field(
        max_length=10,
    )

    potential_impact: list[ShortText] = Field(
        max_length=10,
    )

    recommendations: list[ShortText] = Field(
        min_length=1,
        max_length=10,
    )

    classifier_agreement: Literal[
        "agree",
        "disagree",
        "uncertain",
    ]


def parse_analysis(response: str) -> SecurityAnalysis:
    response = response.strip()

    if response.startswith("```") and response.endswith("```"):
        response = "\n".join(response.splitlines()[1:-1])

    if len(response) > 20000:
        raise ValueError("Analysis response is too large")

    data = json.loads(response)

    return SecurityAnalysis.model_validate(data)
