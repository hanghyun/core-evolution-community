from core_evolution_community.memory_relevance import relevance, is_browse, with_concept_aliases

def test_korean_particles_and_lexical_abstention():
    assert relevance("\ub178\ud2b8\ubd81\uc774 \uace0\uc7a5\ub0ac\uc5b4", "\ub178\ud2b8\ubd81\uc740 GPU\uac00 \uc57d\ud558\ub2e4") > 0
    assert relevance("\uc624\ub298 \ub0a0\uc528", "\ub178\ud2b8\ubd81\uc740 GPU\uac00 \uc57d\ud558\ub2e4") == 0
    assert relevance("\ub178\ud2b8\ubd81", "\ub178\ud2b8\ud544\uae30") == 0

def test_ignored_name_is_not_a_topic():
    assert relevance("Alpha weather today", "Alpha remembers blue flowers", ignore=("alpha",)) == 0
    assert relevance("Alpha flowers", "Alpha remembers blue flowers", ignore=("alpha",)) > 0

def test_browse_and_aliases():
    assert is_browse("") and is_browse("?!") and not is_browse("garden")
    assert with_concept_aliases("flower", {"flower": ["plant"], "plant": ["tree"]}) == "flower\nplant"
    assert with_concept_aliases("Alpha", {"Alpha": ["flower"]}, ignore=("alpha",)) == "Alpha"
