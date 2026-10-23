"""Structured-output schemas for every LLM call that must return data, not prose.

Field order matters here: with structured output the model fills fields in
declaration order, so any "reasoning" field is declared *before* the verdict it
should inform.
"""

from typing import Literal

from pydantic import BaseModel, Field

Route = Literal["retrieve", "verify_claim", "direct_answer"]


class BtwRouteDecision(BaseModel):
    needs_web_search: bool


class RouterDecision(BaseModel):
    route: Route


class RelevancyDecision(BaseModel):
    reason: str = Field(description="Brief justification, written before deciding")
    is_relevant: bool


class SupersedingPaper(BaseModel):
    title: str
    url: str
    summary: str = Field(description="One sentence on how this supersedes the claim")


class ClaimVerificationResult(BaseModel):
    is_superseded: bool
    verdict_summary: str = Field(description="1-2 sentences shown directly to the user")
    superseding_papers: list[SupersedingPaper]
