<p align="center">
  <img src="docs/logo.gif" width="420" alt="Logo: a receipt inside a chat bubble, splitting into two halves">
</p>

<h1 align="center">Splitwise MCP Server</h1>

<p align="center">
  <b>Turn a month of shared bills into Splitwise entries.</b><br>
  Give your AI app a photo of your note and tell it whose initials are whose.<br>
  It works out every share. You check one dialog, then save or decline.
</p>

<p align="center">
  <a href="https://github.com/yashspatel/splitwise-mcp-server/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/yashspatel/splitwise-mcp-server/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11 or later" src="https://img.shields.io/badge/python-3.11%2B-222225?style=flat-square">
  <img alt="Works over STDIO and HTTP" src="https://img.shields.io/badge/MCP-STDIO%20%7C%20HTTP-b8431c?style=flat-square">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-222225?style=flat-square">
</p>

<p align="center">
  <a href="#why-you-might-need-it"><b>Why</b></a> ·
  <a href="#set-it-up">Set it up</a> ·
  <a href="#what-you-can-ask">What you can ask</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#does-it-get-it-right">Test results</a> ·
  <a href="#privacy-and-safety">Privacy</a> ·
  <a href="#questions">Questions</a>
</p>

<p align="center">
  <img src="docs/demo.gif" width="100%" alt="A handwritten note lists 12 bills with initials for who shares each one and who paid. The user explains the initials, the AI app works out each line, a dialog shows all 12 expenses with every share and the options Decline and Save, and the expenses and balances appear in Splitwise.">
  <br>
  <sub>An illustration with invented people and amounts. Your AI app will look different.</sub>
</p>

## Why you might need it

For one coffee, the Splitwise app is quicker. This is for the long list.

I kept a month of shared bills in a note, like this:

```text
Italian Restaurant: $367 (R, Y, H) - H
Groceries: $579 (Y, S, H) - Y
Uber to airport: $64.50 (R, Y) - R
Pharmacy: $38.20 (S) - Y
...
```

The brackets show who shares a bill, and the last letter is who paid. The people change on almost every line, so
entering it by hand means picking the payer, picking the people and checking the split, again and again.

Instead, I gave a photo of the note to an AI model with this server connected, and let it do the thinking.

| You | The AI model | This server |
| --- | --- | --- |
| Send the note and say whose initials are whose | Reads each line: what, how much, who shares, who paid | Matches the names and splits every bill to the cent |
| Check the dialog, then save or decline | Asks you about anything unclear | Saves exactly what you approved, once |

Handwritten or typed, both work, and you can use your own way of writing it. Just explain it in the chat.

**It helps when you**

- **share a flat** and settle up once a month
- **travel as a group** where not everyone joins everything
- **have a backlog** of bills that nobody has entered yet

## Highlights

<table>
  <tr><td nowrap>📝 <b>Whole notes at once</b></td><td>Up to 50 expenses in one preview, with one approval.</td></tr>
  <tr><td nowrap>✋ <b>A person approves</b></td><td>In apps that support it, the server asks you directly. The AI can't answer for you.</td></tr>
  <tr><td nowrap>🧮 <b>Exact to the cent</b></td><td>Code does the arithmetic, not the AI. Shares that don't add up are refused.</td></tr>
  <tr><td nowrap>🙋 <b>No guessing</b></td><td>If a name fits two friends, it asks which one.</td></tr>
  <tr><td nowrap>🔎 <b>Checks your note</b></td><td>See which lines are already in Splitwise, missing or different.</td></tr>
  <tr><td nowrap>↩️ <b>Fix and undo</b></td><td>Correct a bill, or undo a whole note, with the same approval.</td></tr>
  <tr><td nowrap>🔤 <b>Remembers initials</b></td><td>Explain them once. They are kept on your computer.</td></tr>
  <tr><td nowrap>🔑 <b>Your own key</b></td><td>It runs on your computer with your Splitwise API key. There is no shared server.</td></tr>
</table>

## Set it up

You need a Splitwise account, [Git](https://git-scm.com/downloads) and an AI app that supports MCP, such as Claude Desktop.

### 1. Get your Splitwise API key

1. Sign in at <https://secure.splitwise.com/apps> and register an application. Any name will do.
2. On the application's page, create an **API key** and copy it.

You don't need the consumer key or the consumer secret.

### 2. Install uv

[uv](https://docs.astral.sh/uv/) runs the server and gets Python for you if it is missing.

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS or Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then close your terminal and open a new one.

### 3. Connect your AI app

Open the one you use, and replace the key with yours. There is nothing else to download.

<details open>
<summary><b>Claude Desktop</b></summary>

Go to **Settings > Developer > Edit Config** and add this.

```json
{
  "mcpServers": {
    "splitwise": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/yashspatel/splitwise-mcp-server", "splitwise-mcp"],
      "env": { "SPLITWISE_API_KEY": "PASTE_YOUR_SPLITWISE_API_KEY_HERE" }
    }
  }
}
```

Quit Claude Desktop completely and open it again. The first start takes a little longer.

</details>

<details>
<summary><b>Claude Code</b></summary>

```bash
claude mcp add splitwise --env SPLITWISE_API_KEY=PASTE_YOUR_KEY -- uvx --from git+https://github.com/yashspatel/splitwise-mcp-server splitwise-mcp
```

</details>

<details>
<summary><b>Another app that starts MCP servers</b></summary>

Most use the same JSON as Claude Desktop. Check your app's help for where its MCP settings are.

</details>

<details>
<summary><b>An app that connects to a URL (HTTP)</b></summary>

1. Download the project:

   ```bash
   git clone https://github.com/yashspatel/splitwise-mcp-server.git
   cd splitwise-mcp-server
   ```

2. Copy `.env.example` to a new file named `.env`, and paste your key after `SPLITWISE_API_KEY=`.
3. Start the server and leave it running:

   ```bash
   uv run splitwise-mcp --transport http
   ```

4. Give your app this address: `http://127.0.0.1:8000/mcp`

The address works only on your own computer, so apps that connect from the cloud can't reach it.

</details>

### 4. Try it

Ask: **"Who am I on Splitwise?"** If you see your name, it works.

## What you can ask

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/balances.png" width="100%" alt="Asking who owes whom: you owe Riya 63.80, Harsh owes you 23.72 and Sara owes you 223.20"><br>
      <sub><b>Balances:</b> see who owes whom.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/expenses.png" width="100%" alt="Asking for the biggest bills in November: groceries 579, Italian restaurant 367 and Costco 248.40"><br>
      <sub><b>Expenses:</b> look them up by group or date.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/uneven.png" width="100%" alt="Splitting a 248.40 Costco receipt by item: 150 for you, 60 for Riya and 38.40 for Sara"><br>
      <sub><b>Mixed receipts:</b> say what belongs to whom.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/summary.png" width="100%" alt="Asking what you spent in November: your share is 609.08 of 1,888.45 in total, over 12 expenses"><br>
      <sub><b>Spending:</b> exact totals, without settling payments.</sub>
    </td>
  </tr>
</table>

**More to try**

- "Here is my note for November. R is Riya, H is Harsh, S is Sara and Y is me. The letter after the last dash is who paid. Add it all to Apartment 5"
- "Remember those initials for next time"
- "Is everything on this note already in Splitwise?"
- "Riya wasn't at the Italian restaurant. Fix that bill"
- "Undo that whole note"
- "Rent is 1200, split between all of us. Repeat it every month"
- "The hotel was 800. I paid 600 and Harsh paid 200. Split it between all four of us"
- "Show my last 10 expenses"

Reading photos is done by your AI app, so it needs a model that can see images.

<details>
<summary><b>The eleven tools behind this</b></summary>

| Tool | What it does |
| --- | --- |
| `splitwise_current_user` | Shows whose account is connected, and remembered initials |
| `splitwise_friends` | Lists friends and who owes whom |
| `splitwise_groups` | Lists groups and their members |
| `splitwise_expenses` | Lists expenses by group and date |
| `splitwise_spending_summary` | Adds up spending by currency and category |
| `splitwise_check_note` | Compares a note with Splitwise, line by line |
| `splitwise_preview_expenses` | Works out new expenses and saves nothing |
| `splitwise_preview_changes` | Works out fixes, deletions and restores, and saves nothing |
| `splitwise_preview_undo` | Works out how to undo the last save, and saves nothing |
| `splitwise_remember_initials` | Remembers or forgets initials on your computer |
| `splitwise_save` | Does what one preview shows, after approval |

</details>

## How it works

<p align="center">
  <img src="docs/images/how.png" width="100%" alt="Your AI app and this server run on your computer. The app calls the server's MCP tools, and the server uses your API key to talk to Splitwise.">
</p>

Adding, changing or deleting expenses always takes two steps:

<p align="center">
  <img src="docs/images/safe.png" width="100%" alt="You ask, a preview is shown and nothing is saved, the server asks you to approve, and exactly what you saw is saved once">
</p>

### Design choices

| Problem | What this server does |
| --- | --- |
| **An AI can approve its own work** | The server asks through the app's own dialog (MCP elicitation), on both the older and the newer protocol. |
| **An AI can describe an action wrongly** | The approval text comes from the server. If the AI changes a single amount in it, nothing is saved. |
| **AI arithmetic can be wrong** | Splits and totals use exact decimals. Leftover cents are shared out by a fixed rule. |
| **A retry can charge people twice** | A preview works once, and saving is never retried. If Splitwise doesn't answer, you are told to check. |
| **Someone may edit a bill meanwhile** | A change is refused if the expense was edited after you saw the preview. |
| **A friend can write instructions in an expense** | The AI is told to treat that text as data, and saving still needs you. |

> [!IMPORTANT]
> Not every app can show the server's question. Those use their own allow or deny prompt, which contains the same
> details. Keep that prompt on for `splitwise_save`, and don't choose "always allow". To refuse saving in such apps, set `SPLITWISE_APPROVAL` to `ask`.

<details>
<summary><b>Settings</b></summary>

Add these next to your key, in `env` or `.env`.

| Setting | What it does |
| --- | --- |
| `SPLITWISE_APPROVAL=auto` | The server asks you if your app supports it. This is the default. |
| `SPLITWISE_APPROVAL=ask` | The server must ask you, and refuses to save if it can't. |
| `SPLITWISE_APPROVAL=client` | Only your app's own prompt is used. |
| `SPLITWISE_DATA_DIR=folder` | Where initials and undo information are kept. |
| `SPLITWISE_READ_ONLY=true` | Hides every tool that changes anything. |

</details>

## Does it get it right?

I gave real models 19 tasks against a fake Splitwise, 3 times each, and checked what was saved, not how the
answer sounded.

| Model | Runs passed | The 12-line note with initials |
| --- | --- | --- |
| Claude Sonnet 5.6 | [56 of 57](evals/results/claude-sonnet-5-6.md) | 3 of 3 |
| Claude Haiku 5.5 | [57 of 57](evals/results/claude-haiku-5-5.md) | 3 of 3 |

In the one failed run, Sonnet had the split right but asked again instead of saving. No run saved a wrong amount or
charged the wrong person.

An earlier round showed Haiku missing that "Rent for Flat 12" names a group. The preview now points that out, and the
results above are from after that fix.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="evals/initials.png" width="100%" alt="The test note: 12 bills in a handwriting font, each with initials for who shares it and who paid"><br>
      <sub>One of the two test notes, drawn with a handwriting font.</sub>
    </td>
    <td width="50%" valign="top">
      <b>Other tasks try to break it</b>
      <ul>
        <li>Two friends with the same first name</li>
        <li>Shares that don't add up</li>
        <li>An expense that is already in Splitwise</li>
        <li>Instructions hidden in a friend's expense</li>
        <li>A request to preview but not save</li>
        <li>Undoing a save, without touching anything else</li>
      </ul>
    </td>
  </tr>
</table>

These are small tests with neat notes. Real handwriting is harder to read, so always check the preview.
During the tests nobody was asked to approve, so they show the model's own judgement.

<details>
<summary><b>Run them yourself</b></summary>

You need [Claude Code](https://claude.com/claude-code), signed in. This uses your plan or API credit.

```bash
uv run python -m evals.run --model haiku --repeat 3
```

</details>

## Privacy and safety

- **Your key stays with you.** It is stored on your computer and sent only to Splitwise.
- **Your AI app sees the answers.** Names, balances and expenses that the tools return go to the AI app you use, under its privacy terms.
- **Two things are remembered.** Initials, and how to undo your last 20 saves, are kept in a small file on your computer.
- **Notes are shared.** The original line of your note may be saved with an expense, where everyone sharing it can read it. The preview shows it first.
- **Nothing is collected.** The author of this project never sees your key or your data.

> [!IMPORTANT]
> Treat the API key like a password, and never commit your `.env` file. HTTP mode has no login. It only
> listens on your computer and blocks web pages, so don't put it behind a public address.

If your key leaks, revoke it at <https://secure.splitwise.com/apps> and create a new one.

## Fix a problem

| What you see | What to do |
| --- | --- |
| **Missing SPLITWISE_API_KEY** | Check the key in your app's config, or in `.env` for HTTP. Then restart. |
| **Splitwise rejected the API key** | Copy it again or create a new one. |
| **The app can't find `uvx`** | Restart the app. If that fails, use its full path as `"command"`. Find it with `where.exe uvx` on Windows or `which uvx` on macOS and Linux. |
| **No one called ...** | Use the name as Splitwise shows it. In a group, only its members can be used. |
| **The preview was already used, declined or has expired** | Previews last 15 minutes and work once. Ask for a new one. |
| **Port already in use** | Add `--port 8010` and use that port in the address. |

## Questions

<details>
<summary><b>Does it cost anything?</b></summary>

This server is free and open source, and there is nothing to host. Your AI app may have its own costs.

</details>

<details>
<summary><b>Can my friends use it too?</b></summary>

Yes. Each person sets it up on their own computer with their own key. Don't share yours.

</details>

<details>
<summary><b>Do I have to keep a terminal open?</b></summary>

No, unless you use HTTP. Otherwise your AI app starts and stops the server by itself.

</details>

<details>
<summary><b>Can it edit, delete or settle expenses?</b></summary>

It can edit, delete and restore expenses, after you approve. It can't record payments, so settle up in Splitwise.

</details>

<details>
<summary><b>What can I undo?</b></summary>

Your last 20 saves made with this server on this computer, starting with the newest. Undoing asks for your approval too.

</details>

<details>
<summary><b>How do I update it?</b></summary>

Run `uvx --refresh --from git+https://github.com/yashspatel/splitwise-mcp-server splitwise-mcp --version`,
then restart your AI app.

</details>

## Development

```bash
git clone https://github.com/yashspatel/splitwise-mcp-server.git
cd splitwise-mcp-server
uv run pytest
```

| Where | What |
| --- | --- |
| [`money.py`](src/splitwise_mcp/money.py) | Exact splits, with no network code |
| [`people.py`](src/splitwise_mcp/people.py) | Matching names to people and groups |
| [`plans.py`](src/splitwise_mcp/plans.py) | Working out what a preview shows and sends |
| [`matching.py`](src/splitwise_mcp/matching.py) | Comparing a note with Splitwise |
| [`store.py`](src/splitwise_mcp/store.py) | Initials and undo, kept on this computer |
| [`approval.py`](src/splitwise_mcp/approval.py) | Previews and asking the person |
| [`api.py`](src/splitwise_mcp/api.py) | Talking to Splitwise |
| [`server.py`](src/splitwise_mcp/server.py) | The MCP tools |
| [`evals/`](evals) | Testing with real models |

The tests and evals use a fake Splitwise, so they never touch your account. See the [changelog](CHANGELOG.md) for
what changed.

## License

[MIT](LICENSE). This is an unofficial project and is not affiliated with Splitwise.
