# Core Evolution Community

Early developer preview of the memory-retrieval subsystem of a larger local-first AI project.
It provides a reusable filter/rank/pack pipeline for already-authorized evidence, without an
LLM, network service, or runtime dependency.

## What works in this preview

- Exact character and scope checks and quarantine rejection.
- Explicit time validity, duplicate-ID rejection, and result budgets.
- Replaceable trusted in-process filter, rank and pack stages.
- Scoped recipe overrides keyed by project, character, principal, scopes and audiences.
- Lexical relevance (including Korean particles), with abstention when nothing matches.
- Optional exact duplicate removal without resolving conflicting claims by score.

This is not a complete AI VTuber, a trained Core-C model, a memory database, an authentication system,
or a sandbox. Callers are responsible for authorization, storage, source verification, and isolation.
No private character profiles, personal memories, model weights, voice files or training corpora are included.

## Quick start

Requires Python 3.10 or later. From the repository root:

    python -m core_evolution_community

Expected output: Matched memory IDs: m1.

Run contract tests:

    python -m pip install -e ".[test]"
    python -m pytest -q

## Status and roadmap

This is an early alpha (0.1.0a1), not the full Community Edition V1. Next stages are local
model integration, user-controlled persistent memory, evaluation-gated learning, model lineage
and rollback, and broader platform testing. These are not claimed as delivered here.
No public adoption, download metrics, or trained-model performance are claimed.

Report problems with synthetic data only. See SECURITY.md for the trust boundary.
Licensed under the MIT License. See LICENSE. Only this repository is covered; private project assets and models are not included.
