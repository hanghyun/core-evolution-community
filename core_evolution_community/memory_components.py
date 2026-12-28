"""Replaceable, scoped stages over already-authorized memory evidence.

This module does not open memory stores, load models, authenticate a principal,
or promote private memories. The caller owns retrieval authorization and must
revalidate source identity/authority before using returned IDs. Components are
trusted in-process code, not a Python sandbox. Factories must return independent
per-request mutable state; sharing immutable code or model weights is separate
from sharing a character's memory, feedback or fine-tuned state.

The default is the existing lexical relevance check and upstream ranking. A
replacement filter may supply semantic relevance; its model quality must be
evaluated separately. A score is never a truth or permission decision.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
import math
import os
from pathlib import Path
from typing import Callable, Iterator


class MemoryComponentError(RuntimeError):
    """Fixed diagnostic code, never callback text or memory contents."""


def _text(value: object, *, optional: bool = False, empty: bool = False) -> None:
    if value is None and optional:
        return
    if type(value) is not str or (not empty and not value.strip()):
        raise MemoryComponentError("memory_component_text_invalid")


def _strings(value: object) -> None:
    if type(value) is not tuple:
        raise MemoryComponentError("memory_component_tuple_required")
    for item in value:
        _text(item)
    if len(value) != len(set(value)):
        raise MemoryComponentError("memory_component_duplicate_binding")


def _moment(value: str | None, *, optional: bool = False) -> datetime | None:
    if value is None and optional:
        return None
    _text(value)
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError()
        return parsed
    except (ValueError, TypeError, OverflowError):
        raise MemoryComponentError("memory_component_time_invalid") from None


@dataclass(frozen=True, slots=True)
class EvidenceView:
    memory_id: str
    content: str
    character_id: str
    scope: str
    source_ref: str | None
    event_time: str | None
    valid_from: str | None
    valid_until: str | None
    conflict_key: str | None
    source_score: float

    def __post_init__(self) -> None:
        for value in (self.memory_id, self.character_id, self.scope):
            _text(value)
        _text(self.content, empty=True)
        _text(self.source_ref, optional=True, empty=True)
        _text(self.conflict_key, optional=True, empty=True)
        _moment(self.event_time, optional=True)
        start = _moment(self.valid_from, optional=True)
        end = _moment(self.valid_until, optional=True)
        if start is not None and end is not None and end < start:
            raise MemoryComponentError("memory_component_time_interval_invalid")
        try:
            valid_score = type(self.source_score) in (int, float) and math.isfinite(self.source_score)
        except (ValueError, OverflowError):
            valid_score = False
        if not valid_score:
            raise MemoryComponentError("memory_component_score_invalid")


@dataclass(frozen=True, slots=True)
class RecallRequest:
    character_id: str
    principal_id: str | None
    allowed_scopes: tuple[str, ...]
    query_text: str
    at_time: str
    browsing: bool
    ignored_names: tuple[str, ...]
    limit: int
    requester_audiences: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.character_id)
        _text(self.principal_id, optional=True)
        _strings(self.allowed_scopes)
        _strings(self.ignored_names)
        _strings(self.requester_audiences)
        _text(self.query_text, empty=True)
        _moment(self.at_time)
        if type(self.browsing) is not bool:
            raise MemoryComponentError("memory_component_browse_invalid")
        if type(self.limit) is not int or self.limit < 1:
            raise MemoryComponentError("memory_component_limit_invalid")


MemoryStage = Callable[[RecallRequest, tuple[EvidenceView, ...]], tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class MemoryRecipe:
    name: str
    version: str
    filter: MemoryStage
    rank: MemoryStage
    pack: MemoryStage

    def __post_init__(self) -> None:
        _text(self.name)
        _text(self.version)
        if not all(callable(stage) for stage in (self.filter, self.rank, self.pack)):
            raise MemoryComponentError("memory_component_callable_required")


def _within_time(request: RecallRequest, evidence: EvidenceView) -> bool:
    moment = _moment(request.at_time)
    start = _moment(evidence.valid_from, optional=True)
    end = _moment(evidence.valid_until, optional=True)
    # Future event_time can describe a plan, not an invalid memory. Validity is
    # the explicit half-open interval; a component cannot widen that interval.
    return (start is None or start <= moment) and (end is None or moment < end)


def default_filter(request: RecallRequest, candidates: tuple[EvidenceView, ...]) -> tuple[str, ...]:
    from .memory_relevance import relevance
    return tuple(row.memory_id for row in candidates
                 if _within_time(request, row) and (request.browsing or
                     relevance(request.query_text, row.content, ignore=request.ignored_names) > 0.0))


def default_rank(request: RecallRequest, candidates: tuple[EvidenceView, ...]) -> tuple[str, ...]:
    # Keep the existing jointly ranked scope union. Scores are relevance only;
    # conflicts and opinions cannot be resolved by sorting a confidence value.
    return tuple(row.memory_id for row in candidates)


def default_pack(request: RecallRequest, candidates: tuple[EvidenceView, ...]) -> tuple[str, ...]:
    return tuple(row.memory_id for row in candidates[:request.limit])


def source_diverse_pack(request: RecallRequest, candidates: tuple[EvidenceView, ...]) -> tuple[str, ...]:
    """Optional exact duplicate removal; different evidence stays distinct."""
    seen: set[tuple[str, str | None]] = set()
    selected: list[str] = []
    for row in candidates:
        key = (row.content, row.source_ref)
        if key in seen:
            continue
        seen.add(key)
        selected.append(row.memory_id)
        if len(selected) >= request.limit:
            break
    return tuple(selected)


def _default_recipe() -> MemoryRecipe:
    return MemoryRecipe("existing_lexical", "1", default_filter, default_rank, default_pack)


def execute_memory_recipe(
    recipe: MemoryRecipe,
    request: RecallRequest,
    candidates: tuple[EvidenceView, ...],
) -> tuple[str, ...]:
    """Return an ordered authorized subset; no stage can reintroduce an ID."""
    if type(recipe) is not MemoryRecipe or type(request) is not RecallRequest:
        raise MemoryComponentError("memory_component_contract_required")
    recipe.__post_init__()
    request.__post_init__()
    if type(candidates) is not tuple:
        raise MemoryComponentError("memory_component_tuple_required")
    seen: set[str] = set()
    authorized: list[EvidenceView] = []
    for row in candidates:
        if type(row) is not EvidenceView:
            raise MemoryComponentError("memory_component_evidence_required")
        row.__post_init__()
        if row.memory_id in seen:
            raise MemoryComponentError("memory_component_duplicate_candidate")
        seen.add(row.memory_id)
        if (row.character_id != request.character_id or row.scope not in request.allowed_scopes
                or row.scope == "quarantine"):
            raise MemoryComponentError("memory_component_scope_mismatch")
        if _within_time(request, row):
            authorized.append(row)
    current = tuple(authorized)
    for stage in (recipe.filter, recipe.rank, recipe.pack):
        # Hold the preceding stage's identity map; callbacks return IDs only.
        by_id = {row.memory_id: row for row in current}
        try:
            # Also detach views from the internal identity map. Even trusted
            # Python code using object.__setattr__ cannot alter later stages'
            # original request, content, validity, or memory identities.
            selected = stage(replace(request), tuple(replace(row) for row in current))
        except Exception:
            raise MemoryComponentError("memory_component_execution_failed") from None
        if type(selected) is not tuple or any(type(mid) is not str for mid in selected):
            raise MemoryComponentError("memory_component_ids_required")
        if len(selected) != len(set(selected)):
            raise MemoryComponentError("memory_component_duplicate_result")
        if any(mid not in by_id for mid in selected):
            raise MemoryComponentError("memory_component_unknown_result")
        current = tuple(by_id[mid] for mid in selected)
    if len(current) > request.limit:
        raise MemoryComponentError("memory_component_budget_exceeded")
    return tuple(row.memory_id for row in current)


RecipeFactory = Callable[[], MemoryRecipe]
BindingKey = tuple[str, str, str | None, tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class _Binding:
    key: BindingKey
    factory: RecipeFactory


# Only scoped factory bindings are retained. Requests, resolved recipes,
# evidence, feedback, indexes and results are never cached here.
_BINDINGS: ContextVar[tuple[_Binding, ...]] = ContextVar("memory_recipe_bindings_v001", default=())


def _key(root: str | Path, character_id: str, principal_id: str | None,
         allowed_scopes: tuple[str, ...], requester_audiences: tuple[str, ...]) -> BindingKey:
    _text(character_id)
    _text(principal_id, optional=True)
    _strings(allowed_scopes)
    _strings(requester_audiences)
    try:
        normalized = os.path.normcase(str(Path(root).resolve()))
    except (TypeError, ValueError, OSError, RuntimeError):
        raise MemoryComponentError("memory_component_root_invalid") from None
    return normalized, character_id, principal_id, allowed_scopes, requester_audiences


@contextmanager
def use_memory_recipe(
    root: str | Path,
    character_id: str,
    principal_id: str | None,
    allowed_scopes: tuple[str, ...],
    factory: RecipeFactory,
    *,
    requester_audiences: tuple[str, ...] = (),
) -> Iterator[None]:
    """Trusted override keyed by exact project, identity, scopes and audiences.

    The factory is called on every resolution. No configuration strings are
    imported or executed. A nested override restores the previous binding even
    when the body raises, and unrelated Context instances see no override.
    """
    key = _key(root, character_id, principal_id, allowed_scopes, requester_audiences)
    if not callable(factory):
        raise MemoryComponentError("memory_component_factory_required")
    token = _BINDINGS.set((*_BINDINGS.get(), _Binding(key, factory)))
    try:
        yield
    finally:
        _BINDINGS.reset(token)


def resolve_memory_recipe(root: str | Path | None, request: RecallRequest) -> MemoryRecipe:
    if type(request) is not RecallRequest:
        raise MemoryComponentError("memory_component_contract_required")
    request.__post_init__()
    # Search-only adapters can lack a filesystem root. That never grants an
    # override from another project and still preserves existing lexical use.
    if root is None:
        return _default_recipe()
    key = _key(root, request.character_id, request.principal_id, request.allowed_scopes,
               request.requester_audiences)
    for binding in reversed(_BINDINGS.get()):
        if binding.key != key:
            continue
        try:
            recipe = binding.factory()
        except Exception:
            raise MemoryComponentError("memory_component_factory_failed") from None
        if type(recipe) is not MemoryRecipe:
            raise MemoryComponentError("memory_component_recipe_required")
        recipe.__post_init__()
        return recipe
    # Community preview: persistent recipe settings are not bundled.
    # Resolve the default when there is no exact in-process override.
    return _default_recipe()


__all__ = [
    "EvidenceView", "RecallRequest", "MemoryRecipe", "MemoryComponentError",
    "execute_memory_recipe", "resolve_memory_recipe", "use_memory_recipe",
    "default_filter", "default_rank", "default_pack", "source_diverse_pack",
]
