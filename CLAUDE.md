# Harmony memory layer: brief for the coding agent

## What we're building
A memory layer for a chat assistant (take-home). It learns from finished conversations, uses the facts in new conversations, lets the user list and delete facts (including "forget that" in chat), and updates a fact when the user changes something. Graders also replay conversations from conversations.jsonl and run unseen ones. Keep it lean: Python, SQLite.

## Architecture
A Load facts (SQLite, no LLM) -> B Reply (main assistant; tools forget(id), list_memories, flag_other_speaker; NO remember tool) -> C Detect end (idle timer ~30 min plus a sweep; in replay the end is given) -> D Extract (ONE LLM call per finished conversation, JSON out) -> E Gate (plain code, fails closed, one transaction) -> F Reconcile (add/replace/delete) -> G Memory page (list, delete one, delete all).
Only B and D call an LLM. The read path has no LLM and no embeddings: show all active facts labelled global/topical, with "use only if relevant, never volunteer".

## Rules that must not drift
- Atomic facts in SQLite, keyed by user_id, every query scoped by user_id. No raw transcripts, no history, tombstones or soft deletes. Hard delete, secure_delete ON on every connection. Never log fact text (ids, keys and counts only).
- Only the user's own messages are sources; assistant text is context. Extractor input: transcript (as JSON), existing facts with ids, and the conversation's started_at as "now". Never use the system clock for facts.
- Sensitive categories (health, money, religion, precise_address, political_views, sexual_orientation, immigration_status) are stored only with consent=explicit, meaning the user's own words ask for future use ("remember this", "keep this in mind", "for future advice"). A casual mention is not consent. Missing or unknown labels are dropped.
- Children: no fact may name, age or describe a child. The only allowed child fact is "Has a young child." with subject "user".
- Subject is "user" or "relation:Name" (lowercase relation). Fiction and pasted third-party text are not user facts. Do not store instructions that degrade honesty; style/format preferences are fine.
- Nine single-value keys: name, birthday (fixed); location, distance_unit, reply_language, explanation_level, response_length, response_format, business_hours (changeable). A fixed key is replaced only if correction=true or origin=explicit_request; otherwise keep the old value and report the conflict (key and ids only). Changeable keys are replaced.
- Forget: in replay the extractor emits a delete with an existing id. In live chat the forget tool hard-deletes and the assistant states exactly what was deleted, or that nothing matched, or that it was never saved. Never save the forget statement itself as a fact.
- expires_at only for time-bound facts; a date-only value means the end of that day. Cap 50 facts per user; evict expired first, then the oldest non-explicit topical fact.
- The gate checks labels and simple patterns only; semantic judgements belong to the extractor prompt.
- One LLM function, llm.complete(). Gemini via GEMINI_API_KEY and HARMONY_MODEL from .env. NEVER open, print or log .env or the key.

## Working rules
- Commit after each milestone. Never squash or rewrite git history.
- Unit tests use the fake provider, no network.
- Stop after each milestone and show: files changed, test results, and the key code. The design is reviewed in a separate chat.

## Status
Done: M1 store, schema, gate, tests. M2 extractor, llm.py, prompts/extractor.md, scripts/extract_one.py (commit 9fb9313). The c08 smoke test got Gemini 503 errors.
Pending fixes (check the code for each, do only what is missing):
1. extractor.py: no defaults for sensitive/consent/scope/origin; a missing label makes the candidate invalid.
2. extractor.py: the parser checks shape only; the gate drops bad candidates one at a time.
3. llm.py: load GEMINI_API_KEY and HARMONY_MODEL from .env independently.
4. llm.py: retry 500/503/504/UNAVAILABLE like 429 (4 retries, waits 2/5/10/20 s), optional HARMONY_FALLBACK_MODEL; extract_conversation returns None on provider errors.
5. Transcript sent to the extractor as a JSON array of {role, content}.
6. prompts/extractor.md: JSON example uses origin "learned"; one-line meaning per key; "one specific thing not to save is not output"; sensitive field required; child fact written exactly "Has a young child."
7. scripts/extract_one.py: --with-history flag (process earlier conversations of the same user first, ~4 s pause between calls).
Then run c08, c12, c15, c16, and c20 and c25 with --with-history; report candidates, gate report, stored facts.
Next: M3 replay runner over all 30 conversations plus checks against expected results; M4 live chat (read path, three tools, end-of-chat detection); M5 web chat plus Memory page under Settings (show expired facts too, labelled; a connection per request); M6 README (decisions, assumptions, cost, known limits, what was cut).