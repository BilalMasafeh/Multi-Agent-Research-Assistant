from tools.schemas import (
    SourceClassification, ClassificationResult,
    NamedEntity, NERResult,
    ResearchTheme, AnalyzerResult,
    CriticReview,
)


def test_source_classification_valid():
    sc = SourceClassification(
        category="academic",
        relevance="high",
        relevance_score=0.9,
        classification_reason="Peer-reviewed paper on topic",
    )
    assert sc.category == "academic"
    assert 0.0 <= sc.relevance_score <= 1.0


def test_ner_result_empty_entities():
    result = NERResult(entities=[])
    assert result.entities == []


def test_critic_review_approved():
    review = CriticReview(score=8.5, feedback="Good report", approved=True)
    assert review.approved is True
    assert review.revision_instructions is None


def test_critic_review_needs_revision():
    review = CriticReview(
        score=5.0,
        feedback="Needs more sources",
        approved=False,
        revision_instructions="Add at least 3 more academic sources",
    )
    assert review.approved is False
    assert review.revision_instructions is not None


def test_analyzer_result_themes():
    result = AnalyzerResult(themes=[
        ResearchTheme(
            theme="MoE Architecture",
            findings=["Mixtral uses 8 experts", "Only 2 experts active per token"],
            supporting_sources=["https://arxiv.org/abs/2101.03961"],
        )
    ])
    assert len(result.themes) == 1
    assert len(result.themes[0].findings) == 2
