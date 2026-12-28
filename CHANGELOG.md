# Changelog

## 0.2.0

A rewrite around one rule: a person approves every expense, and the numbers always add up.

**Added**

- Many expenses in one preview, so a whole note or receipt needs one approval.
- The server asks you directly before saving, in apps that support it. The model cannot answer for you.
- The approval text must match the preview exactly, so your app's own prompt shows every detail too.
- `splitwise_spending_summary` adds up spending exactly, so the model doesn't have to.
- A warning when an expense is already in Splitwise.
- Settings for strict approval and for read-only use.
- Tests, CI, and evals that run a real model against a fake Splitwise.
- Installation with one command, without cloning.

**Fixed**

- Shares that didn't add up to the cost were silently charged to the last person.
- When two friends had the same first name, the first one was picked.
- Negative shares, and the same person listed twice, were accepted.
- One confirmation could save an expense twice, and a second, real expense could be dropped.
- The preview showed user ids instead of names.
- Deleted expenses were listed as if they still existed.
- Requests to Splitwise had no timeout.
- In HTTP mode, web pages were not blocked from calling the server.

**Changed**

- `splitwise_create_expense_shares` is now `splitwise_preview_expenses` and `splitwise_save_expenses`.
- Only the API key is used. The consumer key and secret are ignored.
- HTTP mode only listens on this computer. `MCP_HOST` and `--host` are gone.
- Friends' email addresses are no longer sent to the model.
- `requirements.txt` is gone. Dependencies are in `pyproject.toml`.

## 0.1.0

First version.
