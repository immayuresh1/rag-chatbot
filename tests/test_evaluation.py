from rag.config import load_settings
from rag.evaluation.dataset import load_cases, load_pairs
from rag.evaluation.runner import retrieval_scores
from rag.ingestion.loader import load_corpus
from rag.types import Chunk, Hit

S = load_settings({})


def hit(text):
    return Hit(Chunk("i", "d", "D", "", text, 0, 1, text))


def test_recall_and_mrr():
    hits = [hit("nothing"), hit("the  Cat\nsat"), hit("other")]
    assert retrieval_scores(["cat sat", "missing"], hits) == (0.5, 0.5)
    assert retrieval_scores(["missing"], hits) == (0.0, 0.0)


def test_golden_evidence_exists_in_the_corpus():
    corpus = " ".join(d.text for d in load_corpus(S.path(S.corpus.path))).replace("\n", " ")
    cases = load_cases(S.path(S.evaluation.golden_path))
    for case in cases:
        for phrase in case.evidence:
            assert phrase in corpus, f"{case.id}: {phrase}"
    assert len({c.id for c in cases}) == len(cases)
    assert load_pairs(S.path(S.evaluation.cache_pairs_path))
