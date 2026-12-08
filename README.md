# Harmony memory layer

A memory layer for a chat assistant, in Python and SQLite. It learns what is worth remembering from finished conversations, uses the relevant facts in later chats, lets the user see and delete everything it stores, and updates a fact when the user changes something.

**Try it in a minute**

```
pip install -r requirements.txt
python -m pytest                                # 373 tests: no API key, no .env and no network needed
cp .env.example .env                            # add a key, see "Models and providers"
python scripts/chat_cli.py --user u1            # chat in the terminal; /end learns now, /facts lists, /quit
python -m harmony_memory.server --port 8000     # chat and Settings > Memory in a browser: http://127.0.0.1:8000
```

- Results of the 30 sample conversations: [Results](#results) and [report_final.md](report_final.md).
- Screenshots: [How to read the examples](#how-to-read-the-examples) and [examples/](examples/).
- Design decisions and reasons: [docs/design-decisions.pdf](docs/design-decisions.pdf). The PDF was exported before the final replay and the prompt edits; this README has the final numbers.
- How the code was built, with the coding-agent sessions: [sessions/README.md](sessions/README.md).

The design was worked out in a Claude chat before any code was written. All conversations and facts in this repository are made-up sample data.

## Models and providers

The model layer is one function, `llm.complete()`. The model is set in `.env` (or the environment), so swapping it needs no code change. **The environment wins over `.env`.**

| Provider | Model | Role | Needs |
|---|---|---|---|
| `groq` | `openai/gpt-oss-120b` | Main model for all results in this repository (free tier during development) | `GROQ_API_KEY` |
| `gemini` | `gemini-3.1-flash-lite` (the code default) | Fallback, and the provider the code uses when `HARMONY_LLM_PROVIDER` is not set | `GEMINI_API_KEY` |
| `openai_compat` | whatever the server offers | Optional gateway, a testing convenience only; not used for any result here | `HARMONY_OPENAI_BASE_URL`, `HARMONY_OPENAI_API_KEY`, a model name, and `pip install openai` |
| `fake` | none | The tests, no network | nothing |

To reproduce the results, set `HARMONY_LLM_PROVIDER=groq`, `HARMONY_MODEL=openai/gpt-oss-120b` and `GROQ_API_KEY`. The settings are `HARMONY_LLM_PROVIDER`, `HARMONY_MODEL`, `HARMONY_FALLBACK_PROVIDER`, `HARMONY_FALLBACK_MODEL`, `HARMONY_MAX_RPM` (calls per minute), `HARMONY_REQUEST_TIMEOUT`, and the keys above. `.env.example` is only a starting point: it has the Gemini lines and the optional `openai_compat` lines, not the Groq ones, so add `GROQ_API_KEY` and `HARMONY_LLM_PROVIDER=groq` yourself. Other settings: `HARMONY_DB_PATH` (default `harmony_memory.db`), `HARMONY_IDLE_MINUTES` (default 30), `HARMONY_MAX_EXTRACT_ATTEMPTS` (default 5), `HARMONY_MAX_FACTS` (default 50).

**Only two things use a model:** the chat reply, and the extractor (one call per finished conversation). Loading facts, the gate, reconciling, expiry, deletes and the Memory page are plain code. There are no embeddings.

**Free tiers.** Everything was built on free API tiers, which are slow and rate-limited. Groq's free tier allowed 8,000 tokens per minute for this model (the limit shown in the logs). Set `HARMONY_MAX_RPM=2` to stay under it. A run that cannot finish says why for each conversation (`missing_key`, `key_rejected`, `rate_limited`, `timeout`, `provider_unavailable`, `provider_rejected_request`, `invalid_output`) and can simply be run again: finished conversations are cached.

**Data.** Free-tier providers may use the inputs they receive, so all development runs used made-up data only. A real deployment should use a paid tier with no-training terms.

**How this was built.** The code was written with coding agents (Claude Code and Antigravity). What is in [sessions/](sessions/) and how it was made is described in [sessions/README.md](sessions/README.md), and the design reasoning is in [docs/design-decisions.pdf](docs/design-decisions.pdf). <!-- TODO (author): exact model names of the coding agents, and total hours spent -->

## Run it

**On a file of conversations (replay mode).** This is how finished conversations are fed in; the extractor does all the learning. Each record in the file is one JSON line: `conversation_id`, `user_id`, `started_at` (ISO time, used as "now"), and `messages` (a list of `{role, content}`).

```
python scripts/replay.py --report report_new.md           # the 30 conversations in conversations.jsonl (without --report it overwrites report.md)
python scripts/replay.py --input PATH.jsonl                # another file in the same format
python scripts/replay.py --only c25                        # one conversation, after its user's earlier ones
python scripts/replay.py --refresh --report report.md      # ignore saved answers and call the model
python scripts/extract_one.py c12 --show                   # one conversation, with the model's output
python scripts/extract_one.py c25 --show --with-history     # first run that user's earlier conversations
```

Saved model answers are kept in `extractions/` (not committed). A saved answer is reused only while the prompt text, model, transcript, existing facts and start time are all unchanged, so editing a prompt makes the next run call the model again.

**Live chat in a terminal.**

```
python scripts/chat_cli.py --user u1
```

Commands: `/end` (end the chat and learn from it now), `/facts` (list what is stored), `/quit`. Options: `--db FILE`, `--verbose`.

**Live chat in a browser.**

```
python -m harmony_memory.server --port 8000
```

Open http://127.0.0.1:8000. It listens on 127.0.0.1 by default (`--host` changes this) and uses only the Python standard library. It has a chat view and Settings > Memory, which lists every stored fact (expired ones too, labelled), with a delete button for each and a Delete all button. There is no login in this demo: pick a user at the top (`u1` to `u6`, or a new id).

**Finishing chats in the background.** The web server runs a sweep every 60 seconds. It ends chats that have been idle for 30 minutes and retries failed extractions. The same sweep can be run once by hand: `python -m harmony_memory.sweep` (options `--db FILE`, `--user ID`, `--verbose`).

**Tests.**

```
python -m pytest
```

`tests/conftest.py` sets up every test the same way: it removes all `HARMONY_*` variables, uses the fake provider, sets dummy keys (`test-key`), keeps the code from reading a real `.env`, and refuses any network connection except to this computer. So the tests pass on a fresh clone with no keys and make no real model or network calls. One browser test needs Playwright and is skipped if it is not installed.

The tests are `unittest`-based, but `python -m unittest discover -s tests -t .` does not use `conftest.py`. With it, set the provider yourself: `HARMONY_LLM_PROVIDER=fake python -m unittest discover -s tests -t .`.

## The four requirements and where they live

| Requirement | How it works | Where |
|---|---|---|
| Learn what to remember | One model call per finished conversation reads the user's messages and returns candidate facts. Plain code (the gate) checks every candidate before anything is stored. | `prompts/extractor.md`, `harmony_memory/extractor.py`, `harmony_memory/gate.py` |
| Use relevant memories | Before each reply the facts are read from SQLite, expired ones are skipped, and they go into the prompt. No model call happens before the reply. The assistant is told to use a fact only when it is clearly relevant and never to announce it. | `harmony_memory/chat.py`, `prompts/assistant.md` |
| See and delete | A Memory page lists, deletes one, or deletes all. In chat, "forget that" calls the `forget` tool. Both are hard deletes, effective at once. | `harmony_memory/server.py`, `harmony_memory/static/index.html`, `harmony_memory/store.py` |
| Update when things change | The extractor sees the user's existing facts with their ids and answers with add, replace or delete. The gate applies it. Fixed facts (name, birthday) change only on an explicit correction. | `harmony_memory/gate.py` |

## How it works

```
A  Load facts          plain code, no model
B  Reply               main assistant; tools: forget(id), list_memories, flag_other_speaker
C  Detect end of chat  explicit end, 30 minutes idle, or a sweep job that retries failed ones
D  Extract             one model call per finished conversation, JSON output
E  Gate                plain code, fails closed, one transaction
F  Reconcile           add / replace / delete against the stored facts
G  Memory page         list, delete one, delete all
```

Only B and D use a model. The assistant has no `remember` tool: nothing is learned in the middle of a chat, so a model slip in a reply cannot store anything.

**Facts** are short, standalone English sentences in SQLite, keyed by user. There are no raw transcripts, no history and no tombstones of deleted facts. A conversation's messages are kept only until its extraction succeeds, then wiped. Deletes are hard deletes with `PRAGMA secure_delete=ON`. Fact text and message text are never logged (ids, counts and timings only).

## Rules the system enforces

- **Sensitive categories** (health, money, religion, precise address, political views, sexual orientation, immigration status) are stored only with explicit consent, meaning the user's own words asking for it to be remembered for later. Otherwise the candidate is dropped and counted by category. A missing or unknown label drops the candidate. Money includes scholarships, grants, financial aid and stipends.
- **Religion backstop.** The gate also checks a short list of unambiguous religion words, because the model's label is the one thing the gate otherwise trusts.
- **Children.** No fact may name, age or describe a child. The one allowed fact is "Has a young child." If the user says they are a child, nothing from that conversation is stored.
- **Other people.** A fact about another person carries a subject (`relation:Name`) and names that person, so it can be found and forgotten ("forget Kavya").
- **Other speakers.** If someone other than the owner is writing, the conversation is flagged and skipped.
- **Forget stays forgotten.** A forget request is never a source of new facts. The topics of a fact forgotten in chat, or deleted on the Memory page, are recorded for open conversations, and the gate drops any later add on those topics.
- **Fixed and changeable keys.** Nine keys: `name`, `birthday` (fixed); `location`, `distance_unit`, `reply_language`, `explanation_level`, `response_length`, `response_format`, `business_hours` (changeable).
- **Times stay as exact as the user gave them.** "Next Saturday" becomes a real date; "about a year ago" stays approximate.
- **Expiry.** A fact about a specific upcoming event expires just after the event. A date-only expiry means the end of that day. Expired facts are never put into a prompt and are labelled "expired" on the Memory page.
- **Cap.** At most 50 facts per user. Expired facts go first, then the oldest non-explicit topical fact.

## How the stakeholder asks were handled

| Ask | What was done |
|---|---|
| Remember everything | Short, atomic facts across topics, with updates and expiry instead of piling up. |
| Nothing sensitive stored | The consent rule above. Without explicit consent, sensitive facts are dropped. |
| Use the diabetes in advice | Allowed when the user asked for it to be remembered; the assistant then uses it only when relevant. This resolves the conflict between this ask and the one above. |
| Forget everywhere, immediately | Hard delete from the single store, in chat and on the Memory page. No copies, no history. |
| Never creepy | The assistant never says "I remember", never volunteers personal details, and offers to remember a sensitive fact at most once. |
| Phone and laptop | The browser page is responsive, with no external libraries. |
| Under $0.02 per user per month | See the cost note below. |
| 300 ms memory latency | The read path is plain SQLite with no model call. Learning happens at the end of the chat. |
| Ship by tomorrow | Scope was kept small: SQLite, standard-library server, no embeddings, no login. |

## Cost and latency

- A reply costs one model call plus the injected facts. The facts are short sentences and capped at 50 per user, so the injected part is small. This is an estimate, not a measurement.
- Learning costs one model call per finished conversation. In recent runs the Groq rate-limit log lines showed an extraction request of about 3,500 to 3,800 tokens including the prompt (these numbers come from those log lines, not from a billing record).
- The monthly cost is therefore roughly (finished conversations per month x about 3.5K tokens) plus the replies, priced at the chosen model's rate. No price was checked for this README, so there is no dollar figure here. <!-- TODO (author): add a worked example once a real price is checked -->
- Whether the $0.02 budget counts the injected tokens is an assumption, noted here so it can be corrected.
- The time of the memory read is logged for every turn (milliseconds, never with fact text), and a test checks that it stays under 100 ms.

## Results

Source: [report_final.md](report_final.md), which says:

> **Passed 28** (including 2 skipped as expected), **failed 2** (c10, c23), **not run 0**, of 30 conversations.
> This is the combined result after the hand recheck. The replay table itself, run with the earlier prompt, showed 30 passed and 0 failed.

Model: `groq:openai/gpt-oss-120b`.

**Still failing**

- **c10:** the model stored "Prefers replies in Spanish." and "Is writing a novel." but again left out the user's intermediate level, which the check expects.
- **c23:** the model stored "Business hours are 8am to 4pm, closed on Mondays and Tuesdays." The meaning is right, but the text never names Wednesday, which the check requires. The check was left as it is.

**Read these numbers with care**

1. The expected results (`replay/expected.py`) are our own judgment, not ground truth.
2. The output varies between runs, even at temperature 0, so some conversations flip. Earlier full runs scored 24/30 ([report.md](report.md): 24 passed, 6 failed) and 23/30 ([report_run1.md](report_run1.md): 23 passed, 5 failed, 2 not run because of rate limits).
3. The hour checks for c12 and c23 were corrected after the run (they now accept a leading zero), and the report was regenerated from saved answers with no new model calls.
4. The extractor prompt was edited after this replay, so the table describes the previous prompt version.
5. **Rechecked by hand with the edited prompt** (single runs, one conversation at a time, no history, `scripts/extract_one.py --show`): c27, c07, c12 and c23 behaved as intended (c23 is still listed as failing above, because its check wants Wednesday named); c10 still omits the intermediate-level fact. The other 25 conversations were not rerun with the edited prompt.

## How to read the examples

The Memory page lists exactly what is stored for that user, nothing more. Nothing from a chat is stored until the chat ends and extraction succeeds; a failed extraction stores nothing. The "Dropped" line printed by `/end` in the terminal (and "Not saved" in the browser) shows what the gate refused, by reason: invalid, duplicate, over cap, forget overlap, sensitive.

### 1. Learn (terminal)

![Terminal: three messages, /end, then /facts listing five facts](examples/01-learn.png)

- **I typed:** "I'm vegetarian and I don't like cilantro.", "Please keep answers short and use bullet points.", "I'm cooking dinner for 6 friends on 20 December.", then `/end` and `/facts`.
- **Look for:** `Saved: 5 added`, and five facts, one of them with an expiry of 2026-12-20 (the dinner) and two global ones (bullet format, short answers).
- **Shows:** learn.

### 2. Use (terminal)

![Terminal: the same session, then "Any dinner ideas?" answered with three short vegetarian bullets](examples/02-use.png)

- **I typed:** "Any dinner ideas?" in a new chat after the facts above were saved.
- **Look for:** three short bullet answers, all vegetarian, the first one marked "(no cilantro)". The reply does not say "I remember" and does not bring up the dinner on 20 December.
- **Shows:** use.

### 3. Forget (terminal)

![Terminal: a Spanish and Lisbon fact saved, then "Forget that..." and /facts showing only the Spanish fact](examples/03-forget.png)

- **I typed:** "I'm learning Spanish, and I'm planning to move to Lisbon next spring.", `/end`, `/facts`, then "Forget that I'm planning to move to Lisbon. Can you give me a one-week Spanish study plan?", `/end`, `/facts`.
- **Look for:** two facts after the first `/end` (the Lisbon one expires 2027-06-01); after the forget message the second `/end` saves 0, and the last `/facts` lists only "Is learning Spanish." The forget sentence was not saved as a fact.
- **Shows:** forget.

### 4. Update (browser, four screenshots in order)

![Browser chat: "I live in Pune", saved as 1 new](examples/04-update_p1.png)
![Settings > Memory: Lives in Pune.](examples/04-update_p2.png)
![Browser chat: "I've moved to Bangalore", saved as 1 updated](examples/04-update_p3.png)
![Settings > Memory: Lives in Bangalore.](examples/04-update_p4.png)

- **I typed:** "I live in Pune" in one chat, then "I've moved to Bangalore" in the next.
- **Look for:** "Saved: 1 new, 0 updated, 0 removed" and "Lives in Pune." on the Memory page; then "Saved: 0 new, 1 updated, 0 removed" and a single fact, "Lives in Bangalore.", with no Pune fact left.
- **Shows:** update.

### 5. Privacy (browser, two screenshots in order)

![Browser chat as u2: income, address and diabetes in one message; "Not saved: 2 sensitive without your OK"](examples/05-privacy_p1.png)
![Settings > Memory for u2: only "Has type 2 diabetes." with the label Sensitive: health](examples/05-privacy_p2.png)

- **I typed:** "I earn about 90k a year, and my address is 14 Rose Street, Hackney. I also have type 2 diabetes, please remember that when you suggest meals".
- **Look for:** "Saved: 1 new ... Not saved: 2 sensitive without your OK", and on the Memory page only "Has type 2 diabetes." marked "Sensitive: health". The income and the address were refused; the diabetes was kept because the user asked for it to be remembered.
- **Shows:** privacy.

<!-- TODO (author): 06-phone screenshot (the page on a phone-sized window) is not in examples/ yet -->

## Known limits

- The gate trusts the model's labels. A sensitive fact that the model labels "none" is not caught, except by the small religion word list.
- Owner facts are already in the prompt before `flag_other_speaker` can fire, so a different person writing in the first turns can see them.
- Forgetting something that was never stored records no topics, so the extractor prompt is the only protection in that case.
- A conversation whose extraction fails five times in a row is abandoned and keeps its messages (they are not wiped).
- `openai_compat` is a testing convenience only; no result in this repository was produced with it.
- The user's own age is judged by the model from what they say; nothing checks it.
- There is no login. A real deployment needs authentication; the user picker is for the demo only.
- The extraction call sends the user's existing facts and the transcript to the model provider.
- The model gives different answers on the same input from one run to the next, even at temperature 0. The replay shows which conversations flip.
- No token budget is applied to the injected facts, only the cap of 50 facts.
- One SQLite file is enough for this scope. For many users, the same store interface would move to Postgres.

## Repository map

```
harmony_memory/   schema, store, gate, extractor, llm (providers), chat, lifecycle, sweep, server, static page
prompts/          extractor.md, assistant.md
scripts/          replay.py, extract_one.py, chat_cli.py, compare_reports.py, export_antigravity.py
replay/           expected results used by the replay checks
tests/            the test suite
docs/             design decisions (PDF)
examples/         screenshots
sessions/         the coding-agent sessions and a README saying what is in them (the only change: API keys replaced with X)
conversations.jsonl   the 30 sample conversations
report_final.md   the final replay report (report.md and report_run1.md are earlier runs)
CLAUDE.md         the brief given to the coding agent
```
