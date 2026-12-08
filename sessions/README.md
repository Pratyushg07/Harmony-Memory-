# Coding-agent sessions

This folder holds the sessions of the coding agents used to build Harmony. The design reasoning is in [../docs/design-decisions.pdf](../docs/design-decisions.pdf), and the project overview is in [../README.md](../README.md).

**The only change made to any file here:** API keys were replaced with the same number of `X` characters. Nothing else was edited.

```
sessions/
  antigravity/
    raw-conversations/   the raw database of the session (+ its .db-shm and .db-wal files)
    brain/               the agent's own working folder for that session, including its transcripts
    readable/            decoded, readable copies made from the raw database
  claude-code/
    Milestone 2 pending fixes - Claude.pdf    the Claude Code session, exported from the app
```

## Antigravity

One session, id `5911355e-4fdb-44dd-ab63-41896f1bf6ff`.

- **`raw-conversations/5911355e-....db`** (with `.db-shm` and `.db-wal`): the raw database as Antigravity stored it. This is the original record.
- **`brain/5911355e-.../`**: the agent's own working folder for the session. It contains its own transcripts (`.system_generated/logs/transcript.jsonl` and `transcript_full.jsonl`), message files, one folder per step, a task log, the two files attached to the first message (a PDF and a JSON file, in `.user_uploaded/`), and a `scratch/` folder.
- **`readable/`**: `conversation_full.json`, `conversation_full.txt` and `conversation_chat_only.txt`. These are **decoded copies made by [../scripts/export_antigravity.py](../scripts/export_antigravity.py), a convenience copy and not the original.** The script opens the raw database read-only, decompresses each step, pulls out the text it can decode, and labels each step as USER, AGENT, ERROR, TOOL or OTHER. `conversation_chat_only.txt` keeps only the USER, AGENT and ERROR steps. Strings that look like ids are dropped, so check the raw database if a detail matters. To make the copies again, run `python scripts/export_antigravity.py` from the repository root (an output folder can be given as the one argument).

Other Antigravity sessions on the same machine belong to other projects and were left out.

The Antigravity session ended when its free quota ran out.

## Claude Code

Claude Code sessions are not stored as local files, which is why this export is a PDF plus a link:

- **[Milestone 2 pending fixes - Claude.pdf](claude-code/Milestone%202%20pending%20fixes%20-%20Claude.pdf)**: the session exported from the app and added unedited.
- **Public link to the same session:** https://claude.ai/share/e8f3ecad-874f-42e6-ba07-fcd48d26a5f2

<!-- TODO (author): which milestones were built in which tool, and whether the public link shows more than the PDF (the PDF was exported on 2026-12-08 at 13:02 IST) -->
