"""Synthetic memory-retrieval demonstration: no model, files, or network."""
from . import EvidenceView, RecallRequest, execute_memory_recipe, resolve_memory_recipe

def main():
    request = RecallRequest("demo", "owner", ("local",), "garden flowers",
                            "2026-12-29T00:00:00+00:00", False, (), 5)
    rows = (
        EvidenceView("m1", "Blue flowers grow in the garden.", "demo", "local",
                     "demo:1", None, None, None, None, 0.7),
        EvidenceView("m2", "A notebook is on the desk.", "demo", "local",
                     "demo:2", None, None, None, None, 0.9),
    )
    result = execute_memory_recipe(resolve_memory_recipe(None, request), request, rows)
    print("Matched memory IDs:", ", ".join(result) or "(none)")
    assert result == ("m1",)

if __name__ == "__main__":
    main()
