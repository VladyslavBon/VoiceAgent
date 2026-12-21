import pytest

from voiceagent.rag.bench import Question, _auc, relevant, score


def test_relevance_by_evidence_survives_formatting() -> None:
    q = Question(
        "q", "table", "?", evidence=[["deep conditioning mask", "$10"], ["mask costs ten"]]
    )
    assert relevant("|Deep **conditioning** mask|$10|", q)  # markdown table row
    assert not relevant("Deep conditioning mask is great", q)  # every string of a group


def test_auc_and_scores() -> None:
    assert _auc([0.1, 0.2], [0.5, 0.6]) == 1.0 and _auc([0.5], [0.5]) == 0.5
    qs = [
        Question("a", "lexical", "?", evidence=[["visa"]], poison=["free parking"]),
        Question("u", "unanswerable", "?", evidence=[]),
    ]
    results = {
        "a": [(1, "free parking for vip", 0.4), (2, "We accept Visa", 0.5)],
        "u": [(3, "unrelated", 0.7)],
    }
    hit, mrr, _, auc, misses, poison, _ = score(results, qs)
    assert hit[1] == 0 and hit[3] == 1 and mrr == pytest.approx(0.5)
    assert auc == 1.0 and misses == [] and poison == 1.0
