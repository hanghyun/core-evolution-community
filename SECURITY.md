# Security and privacy

The preview operates on evidence already authorized by the host application. It does not authenticate
the principal or enforce OS-level isolation. Scope checks are defense in depth, not a complete access
control system. Callback code runs in the same trusted process; never load arbitrary untrusted callbacks.
Memory relevance is a retrieval signal, not a truth or permission decision.

Use synthetic examples in issues and tests. Do not upload API keys, database files, private transcripts,
model weights, personal data, voice samples, or security-sensitive production logs.
Report privacy or security weaknesses privately to the maintainer.
