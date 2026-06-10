"""
Pydantic schemas for structured LLM outputs.
Used with langchain's .with_structured_output() to replace manual JSON parsing.
"""
from typing import Optional

from pydantic import BaseModel, Field


class SourceClassification(BaseModel):
    category: str = Field(description="Source category: academic, news, blog, official, other")
    relevance: str = Field(description="Relevance level: high, medium, low")
    relevance_score: float = Field(description="Relevance score from 0.0 to 1.0")
    classification_reason: str = Field(description="Brief reason for this classification")


class ClassificationResult(BaseModel):
    sources: list[SourceClassification] = Field(description="Classification for each source")


class NamedEntity(BaseModel):
    text: str = Field(description="The entity text")
    label: str = Field(description="Entity type: PERSON, ORG, TECH, DATASET, METRIC, OTHER")
    frequency: int = Field(description="How many times this entity appears", default=1)
    confidence: float = Field(description="Confidence score 0.0 to 1.0", default=0.8)


class NERResult(BaseModel):
    entities: list[NamedEntity] = Field(description="All extracted named entities")


class ResearchTheme(BaseModel):
    theme: str = Field(description="Theme title")
    findings: list[str] = Field(description="Key findings for this theme")
    supporting_sources: list[str] = Field(description="URLs of supporting sources")
    limitations_or_gaps: Optional[str] = Field(description="Known gaps or limitations", default=None)


class AnalyzerResult(BaseModel):
    themes: list[ResearchTheme] = Field(description="Organized research themes")


class CriticReview(BaseModel):
    score: float = Field(description="Report quality score from 0.0 to 10.0")
    feedback: str = Field(description="Detailed feedback on the report")
    approved: bool = Field(description="True if the report is approved, False if revision needed")
    revision_instructions: Optional[str] = Field(
        description="Specific instructions for revision if not approved", default=None
    )
