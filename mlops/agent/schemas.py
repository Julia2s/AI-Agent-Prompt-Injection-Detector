import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RESULT_VIEWS = (
    "overview",
    "summary",
    "indicators",
    "potential_impact",
    "recommendations",
    "classifier_agreement",
    "sources",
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

    source_ids: list[ShortText] = Field(max_length=5)

    @field_validator("source_ids")
    @classmethod
    def unique_source_ids(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("Duplicate source IDs")
        return values


def parse_analysis(
    response: str, retrieved_ids: set[str] | None = None
) -> SecurityAnalysis:
    response = response.strip()

    if response.startswith("```") and response.endswith("```"):
        response = "\n".join(response.splitlines()[1:-1])

    if len(response) > 20000:
        raise ValueError("Analysis response is too large")

    data = json.loads(response)

    analysis = SecurityAnalysis.model_validate(data)
    if retrieved_ids is not None:
        if not set(analysis.source_ids) <= retrieved_ids:
            raise ValueError("Analysis cites sources outside the retrieved context")
        if retrieved_ids and not analysis.source_ids:
            raise ValueError("Analysis must cite the retrieved context")
    return analysis
