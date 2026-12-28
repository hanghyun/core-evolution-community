"""CPU contract checks; no downloaded model or semantic quality claim."""
from dataclasses import FrozenInstanceError, replace
from importlib import import_module, util

import pytest


MODULE = "core_evolution_community.memory_components"


def api():
    assert util.find_spec(MODULE) is not None, "memory component implementation is not installed"
    return import_module(MODULE)


def request(m, **changes):
    values = dict(character_id="agent_alpha", principal_id="owner", allowed_scopes=("agent_alpha_private",),
                  query_text="노트북", at_time="2026-10-26T09:00:00+00:00", browsing=False,
                  ignored_names=("알파", "agent_alpha"), limit=20)
    values.update(changes)
    return m.RecallRequest(**values)


def evidence(m, memory_id="one", **changes):
    values = dict(memory_id=memory_id, content="노트북을 바꿨어", character_id="agent_alpha",
                  scope="agent_alpha_private", source_ref="event:one", event_time=None,
                  valid_from=None, valid_until=None, conflict_key=None, source_score=0.5)
    values.update(changes)
    return m.EvidenceView(**values)


def recipe(m, **changes):
    values = dict(name="test", version="1", filter=m.default_filter,
                  rank=m.default_rank, pack=m.default_pack)
    values.update(changes)
    return m.MemoryRecipe(**values)


def binding(m, root, factory, **changes):
    values = dict(root=root, character_id="agent_alpha", principal_id="owner",
                  allowed_scopes=("agent_alpha_private",), factory=factory)
    values.update(changes)
    return m.use_memory_recipe(**values)


def test_default_abstains_without_relevance_and_names_are_not_evidence(tmp_path):
    m = api()
    req = request(m, query_text="알파 오늘 날씨")
    rows = (evidence(m, content="알파는 노트북을 구입했어"),)
    assert m.execute_memory_recipe(m.resolve_memory_recipe(tmp_path, req), req, rows) == ()


def test_default_preserves_upstream_order_and_limit_is_only_a_budget(tmp_path):
    m = api()
    req = request(m, limit=1)
    rows = (evidence(m, "first", source_score=0.1), evidence(m, "later", source_score=0.9))
    assert m.execute_memory_recipe(m.resolve_memory_recipe(tmp_path, req), req, rows) == ("first",)


def test_browse_can_return_unrelated_authorized_rows():
    m = api()
    req = request(m, query_text="", browsing=True)
    assert m.execute_memory_recipe(recipe(m), req, (evidence(m, content="좋아하는 바다"),)) == ("one",)


@pytest.mark.parametrize("scope_change", ["root", "character", "principal", "scopes"])
def test_override_never_crosses_exact_context_key(tmp_path, scope_change):
    m = api()
    req = request(m)
    root = tmp_path
    values = {}
    if scope_change == "root":
        root = tmp_path / "elsewhere"
    elif scope_change == "character":
        values = dict(character_id="agent_beta", allowed_scopes=("agent_beta_private",))
    elif scope_change == "principal":
        values = dict(principal_id="another_owner")
    else:
        values = dict(allowed_scopes=("agent_alpha_private", "public_dialogue"))
    req = replace(req, **values)
    with binding(m, tmp_path, lambda: recipe(m, name="private_override")):
        resolved = m.resolve_memory_recipe(root, req)
        assert resolved.name != "private_override"


def test_allowed_scope_order_is_part_of_exact_binding_key(tmp_path):
    m = api()
    scopes = ("agent_alpha_private", "public_dialogue")
    with binding(m, tmp_path, lambda: recipe(m, name="ordered"), allowed_scopes=scopes):
        assert m.resolve_memory_recipe(tmp_path, request(m, allowed_scopes=tuple(reversed(scopes)))).name != "ordered"


def test_factory_runs_on_each_resolution_and_default_is_fresh(tmp_path):
    m = api()
    req = request(m)
    made = []
    def factory():
        result = recipe(m, name=f"factory_{len(made)}")
        made.append(result)
        return result
    with binding(m, tmp_path, factory):
        first = m.resolve_memory_recipe(tmp_path, req)
        second = m.resolve_memory_recipe(tmp_path, req)
    assert len(made) == 2 and first is not second
    assert m.resolve_memory_recipe(tmp_path, req) is not m.resolve_memory_recipe(tmp_path, req)


def test_nested_binding_restores_and_exception_cleans_up(tmp_path):
    m = api()
    req = request(m)
    default_name = m.resolve_memory_recipe(tmp_path, req).name
    with binding(m, tmp_path, lambda: recipe(m, name="outer")):
        assert m.resolve_memory_recipe(tmp_path, req).name == "outer"
        with pytest.raises(RuntimeError):
            with binding(m, tmp_path, lambda: recipe(m, name="inner")):
                assert m.resolve_memory_recipe(tmp_path, req).name == "inner"
                raise RuntimeError("caller interruption")
        assert m.resolve_memory_recipe(tmp_path, req).name == "outer"
    assert m.resolve_memory_recipe(tmp_path, req).name == default_name


def test_factory_exception_has_fixed_message_without_visible_chain(tmp_path):
    m = api()
    def broken():
        raise ValueError("PRIVATE MEMORY TEXT")
    with binding(m, tmp_path, broken):
        with pytest.raises(m.MemoryComponentError) as failure:
            m.resolve_memory_recipe(tmp_path, request(m))
    assert "PRIVATE" not in str(failure.value)
    assert failure.value.__suppress_context__ is True


@pytest.mark.parametrize("stage", ["filter", "rank", "pack"])
@pytest.mark.parametrize("returned", [("unknown",), ("one", "one"), ["one"], (1,)])
def test_each_stage_rejects_unknown_duplicate_or_invalid_ids(stage, returned):
    m = api()
    chosen = recipe(m, **{stage: lambda req, rows: returned})
    with pytest.raises(m.MemoryComponentError):
        m.execute_memory_recipe(chosen, request(m), (evidence(m),))


@pytest.mark.parametrize("revival_stage", ["rank", "pack"])
def test_later_stage_cannot_revive_previously_rejected_memory(revival_stage):
    m = api()
    callbacks = {"filter": lambda req, rows: ("one",), revival_stage: lambda req, rows: ("two",)}
    with pytest.raises(m.MemoryComponentError):
        m.execute_memory_recipe(recipe(m, **callbacks), request(m), (evidence(m), evidence(m, "two")))


def test_callbacks_receive_only_preceding_stage_subset_in_selected_order():
    m = api()
    seen = []
    def rank(req, rows):
        seen.append(tuple(row.memory_id for row in rows))
        return tuple(row.memory_id for row in reversed(rows))
    def pack(req, rows):
        seen.append(tuple(row.memory_id for row in rows))
        return tuple(row.memory_id for row in rows)
    chosen = recipe(m, filter=lambda req, rows: ("three", "one"), rank=rank, pack=pack)
    result = m.execute_memory_recipe(chosen, request(m), tuple(evidence(m, mid) for mid in ("one", "two", "three")))
    assert result == ("one", "three")
    assert seen == [("three", "one"), ("one", "three")]


def test_request_evidence_and_recipe_are_frozen():
    m = api()
    objects = [(request(m), "character_id", "agent_beta"), (evidence(m), "content", "changed"),
               (recipe(m), "name", "changed")]
    for obj, attribute, value in objects:
        with pytest.raises((FrozenInstanceError, AttributeError)):
            setattr(obj, attribute, value)


def test_mutable_payload_containers_are_rejected():
    m = api()
    with pytest.raises(m.MemoryComponentError):
        request(m, allowed_scopes=["agent_alpha_private"])
    with pytest.raises(m.MemoryComponentError):
        request(m, ignored_names=["알파"])
    with pytest.raises(m.MemoryComponentError):
        evidence(m, content={"text": "secret"})


@pytest.mark.parametrize("changes", [dict(character_id="agent_beta"), dict(scope="agent_beta_private")])
def test_input_isolation_failure_happens_before_callbacks(changes):
    m = api()
    calls = []
    chosen = recipe(m, filter=lambda req, rows: calls.append(rows) or ())
    with pytest.raises(m.MemoryComponentError):
        m.execute_memory_recipe(chosen, request(m), (evidence(m, **changes),))
    assert calls == []


def test_duplicate_candidate_identity_is_rejected_before_callbacks():
    m = api()
    with pytest.raises(m.MemoryComponentError):
        m.execute_memory_recipe(recipe(m), request(m), (evidence(m), evidence(m, content="different")))


@pytest.mark.parametrize("source_score", [float("nan"), float("inf"), -float("inf"), True])
def test_nonfinite_or_boolean_source_score_is_rejected(source_score):
    m = api()
    with pytest.raises(m.MemoryComponentError):
        evidence(m, source_score=source_score)


def test_half_open_validity_is_preserved_and_future_event_is_not_automatically_false():
    m = api()
    req = request(m)
    rows = (evidence(m, "expired", valid_until=req.at_time),
            evidence(m, "future_validity", valid_from="2026-10-27T00:00:00+00:00"),
            evidence(m, "current", valid_from=req.at_time, event_time="2026-11-01T00:00:00+00:00"))
    assert m.execute_memory_recipe(recipe(m), req, rows) == ("current",)


def test_conflicting_claims_are_not_auto_resolved_by_source_score():
    m = api()
    rows = (evidence(m, "one", content="노트북은 파랑", conflict_key="laptop-color", source_score=0.1),
            evidence(m, "two", content="노트북은 빨강", conflict_key="laptop-color", source_score=0.9))
    assert m.execute_memory_recipe(recipe(m), request(m), rows) == ("one", "two")


def test_source_diverse_pack_only_deduplicates_exact_content_and_source():
    m = api()
    rows = (evidence(m, "one"), evidence(m, "duplicate"), evidence(m, "other_source", source_ref="event:two"),
            evidence(m, "other_content", content="노트북은 달라"))
    chosen = recipe(m, pack=m.source_diverse_pack)
    assert m.execute_memory_recipe(chosen, request(m), rows) == ("one", "other_source", "other_content")


def test_custom_semantic_filter_can_replace_lexical_filter_without_new_ids():
    m = api()
    rows = (evidence(m, "one", content="휴대용 컴퓨터를 구입했어"),)
    req = request(m, query_text="노트북")
    assert m.execute_memory_recipe(recipe(m), req, rows) == ()
    custom = recipe(m, name="test_semantic_contract", filter=lambda req, candidates: ("one",))
    assert m.execute_memory_recipe(custom, req, rows) == ("one",)


@pytest.mark.parametrize("stage", ["filter", "rank", "pack"])
def test_component_exceptions_are_sanitized(stage):
    m = api()
    def broken(req, rows):
        raise RuntimeError("PRIVATE MEMORY TEXT")
    with pytest.raises(m.MemoryComponentError) as failure:
        m.execute_memory_recipe(recipe(m, **{stage: broken}), request(m), (evidence(m),))
    assert "PRIVATE" not in str(failure.value)
    assert failure.value.__suppress_context__ is True


def test_custom_pack_cannot_exceed_request_budget():
    m = api()
    chosen = recipe(m, pack=lambda req, rows: tuple(row.memory_id for row in rows))
    with pytest.raises(m.MemoryComponentError):
        m.execute_memory_recipe(chosen, request(m, limit=1), (evidence(m), evidence(m, "two")))


def test_overrides_do_not_leak_between_independent_contexts(tmp_path):
    from contextvars import Context
    m = api()
    req = request(m)
    with binding(m, tmp_path, lambda: recipe(m, name="private_override")):
        assert m.resolve_memory_recipe(tmp_path, req).name == "private_override"
        other = Context().run(m.resolve_memory_recipe, tmp_path, req)
        assert other.name != "private_override"


def test_character_recipes_can_change_without_affecting_each_other(tmp_path):
    m = api()
    agent_alpha = request(m)
    agent_beta = request(m, character_id="agent_beta", allowed_scopes=("agent_beta_private",))
    with binding(m, tmp_path, lambda: recipe(m, name="agent_alpha_v1")):
        with binding(m, tmp_path, lambda: recipe(m, name="agent_beta_v2"), character_id="agent_beta", allowed_scopes=agent_beta.allowed_scopes):
            assert m.resolve_memory_recipe(tmp_path, agent_alpha).name == "agent_alpha_v1"
            assert m.resolve_memory_recipe(tmp_path, agent_beta).name == "agent_beta_v2"
        assert m.resolve_memory_recipe(tmp_path, agent_alpha).name == "agent_alpha_v1"
