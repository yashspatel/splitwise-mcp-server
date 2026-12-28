<p align="center">
  <img src="docs/logo.gif" width="420" alt="Logo: a receipt inside a chat bubble, splitting into two halves">
</p>

<h1 align="center">Splitwise MCP Server</h1>

<p align="center">
  <b>Split the bill by asking.</b><br>
  Check balances, look up expenses and add new ones in Splitwise<br>
  from Claude or any other app that supports MCP.
</p>

<p align="center">
  <img alt="Python 3.11 or later" src="https://img.shields.io/badge/python-3.11%2B-20243a?style=flat-square">
  <img alt="Works over STDIO and HTTP" src="https://img.shields.io/badge/MCP-STDIO%20%7C%20HTTP-c2452a?style=flat-square">
  <img alt="Runs on your computer" src="https://img.shields.io/badge/runs-on%20your%20computer-2e7d32?style=flat-square">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-20243a?style=flat-square">
</p>

<p align="center">
  <a href="#set-it-up"><b>Set it up</b></a> ·
  <a href="#what-you-can-ask">What you can ask</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#privacy-and-safety">Privacy</a> ·
  <a href="#fix-a-problem">Fix a problem</a> ·
  <a href="#questions">Questions</a>
</p>

<p align="center">
  <img src="docs/demo.gif" width="100%" alt="Asking an AI app to split a 90 euro dinner. It shows a preview, saves the expense after confirmation, and the balances in Splitwise update.">
  <br>
  <sub>An illustration with invented people and amounts. Your AI app will look different.</sub>
</p>

## Highlights

<table>
  <tr><td nowrap>💬 <b>Plain words</b></td><td>Say who paid and who shares it. Names are matched to your Splitwise friends and groups.</td></tr>
  <tr><td nowrap>👀 <b>Preview first</b></td><td>See every share before an expense is saved.</td></tr>
  <tr><td nowrap>➗ <b>Any split</b></td><td>Equal, by percentage or by exact amount, down to the last cent.</td></tr>
  <tr><td nowrap>🔑 <b>Your own key</b></td><td>It runs on your computer with your Splitwise API key. There is no shared server.</td></tr>
  <tr><td nowrap>🛟 <b>No edits or deletes</b></td><td>It can read and add expenses. It has no tool to change or delete them.</td></tr>
</table>

## Set it up

You need [Git](https://git-scm.com/downloads), a Splitwise account and an AI app that supports MCP, such as Claude Desktop.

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

### 3. Download the server

```bash
git clone https://github.com/yashspatel/splitwise-mcp-server.git
cd splitwise-mcp-server
uv sync
```

### 4. Connect your AI app

Open the one you use. In each, change the folder path and paste your key.

<details open>
<summary><b>Claude Desktop on Windows</b></summary>

Go to **Settings > Developer > Edit Config** and add this. Keep the double backslashes in the path.

```json
{
  "mcpServers": {
    "splitwise": {
      "command": "uv",
      "args": ["--directory", "C:\\Users\\YourName\\splitwise-mcp-server", "run", "python", "main.py", "--transport", "stdio"],
      "env": { "SPLITWISE_API_KEY": "PASTE_YOUR_SPLITWISE_API_KEY_HERE" }
    }
  }
}
```

Quit Claude Desktop completely and open it again.

</details>

<details>
<summary><b>Claude Desktop on macOS</b></summary>

Go to **Settings > Developer > Edit Config** and add this.

```json
{
  "mcpServers": {
    "splitwise": {
      "command": "uv",
      "args": ["--directory", "/Users/yourname/splitwise-mcp-server", "run", "python", "main.py", "--transport", "stdio"],
      "env": { "SPLITWISE_API_KEY": "PASTE_YOUR_SPLITWISE_API_KEY_HERE" }
    }
  }
}
```

Quit Claude Desktop completely and open it again.

</details>

<details>
<summary><b>Claude Code</b></summary>

```bash
claude mcp add splitwise --env SPLITWISE_API_KEY=PASTE_YOUR_KEY -- uv --directory "/path/to/splitwise-mcp-server" run python main.py --transport stdio
```

</details>

<details>
<summary><b>Another app that starts MCP servers</b></summary>

Most use the same JSON as Claude Desktop. Check your app's help for where its MCP settings are.

</details>

<details>
<summary><b>An app that connects to a URL (HTTP)</b></summary>

1. Copy `.env.example` to a new file named `.env`, and paste your key after `SPLITWISE_API_KEY=`.
2. Start the server and leave it running:

   ```bash
   uv run python main.py
   ```

3. Give your app this address: `http://127.0.0.1:8000/mcp`

The address works only on your own computer, so apps that connect from the cloud can't reach it.

</details>

### 5. Try it

Ask: **"Who am I on Splitwise?"** If you see your name, it works.

## What you can ask

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/balances.png" width="100%" alt="Asking for friends and balances: Mia owes 48 euros, Tom owes 36, and you owe Ana 12.50"><br>
      <sub><b>Balances:</b> see who owes whom.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/expenses.png" width="100%" alt="Asking what was spent on a trip: dinner, museum tickets and groceries with dates and amounts"><br>
      <sub><b>Expenses:</b> look them up by group or date.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/uneven.png" width="100%" alt="Splitting rent of 1200 euros by 50, 30 and 20 percent into 600, 360 and 240 euros"><br>
      <sub><b>Uneven splits:</b> use percentages or exact amounts.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/groups.png" width="100%" alt="Asking for a list of groups: Lisbon trip, Flat 12 and Sunday football"><br>
      <sub><b>Groups:</b> list them, then add an expense to one.</sub>
    </td>
  </tr>
</table>

**More to try**

- "Show my last 10 expenses"
- "Add 100 CAD for lunch with Tom. I paid, split it equally"
- "Add 45 EUR for groceries to Flat 12. Mia paid, split between me, Mia and Tom"
- "Taxi was 30 EUR. I owe 10 and Tom owes 20. Tom paid"

<details>
<summary><b>The five tools behind this</b></summary>

| Tool | What it does |
| --- | --- |
| `splitwise_current_user` | Shows your profile |
| `splitwise_friends` | Lists friends and balances |
| `splitwise_groups` | Lists groups |
| `splitwise_expenses` | Lists expenses, with optional group and date filters |
| `splitwise_create_expense_shares` | Previews an expense, then creates it |

</details>

## How it works

<p align="center">
  <img src="docs/images/how.png" width="100%" alt="Your AI app and this server run on your computer. The app calls the server's MCP tools, and the server uses your API key to talk to Splitwise.">
</p>

Adding an expense always takes two steps, so a misheard name or amount can be caught:

<p align="center">
  <img src="docs/images/safe.png" width="100%" alt="You ask, a preview is shown and nothing is saved, you confirm with the code from that preview, and the expense is saved">
</p>

If the details change after the preview, the save is blocked and a new preview is made. A preview expires after 15 minutes.

> [!TIP]
> Your AI app passes the confirmation on for you. Keep its approval prompt on for
> `splitwise_create_expense_shares`, so that nothing is saved without your click.

## Privacy and safety

- **Your key stays with you.** It is stored on your computer and sent only to Splitwise.
- **Your AI app sees the answers.** Names, emails, balances and expenses that the tools return go to the AI app you use, under its privacy terms.
- **Nothing is collected.** The author of this project never sees your key or your data.

> [!IMPORTANT]
> Treat the API key like a password, and never commit your `.env` file. In HTTP mode, keep the address at
> `127.0.0.1`. The server has no login, so anyone who can reach it can use your Splitwise account.

If your key leaks, revoke it at <https://secure.splitwise.com/apps> and create a new one.

## Fix a problem

| What you see | What to do |
| --- | --- |
| **Missing SPLITWISE_API_KEY** | Check the key in your app's config, or in `.env` for HTTP. Then restart. |
| **Please check your token or consumer id and secret** | Splitwise rejected the key. Copy it again or create a new one. |
| **The app can't find `uv`** | Restart the app. If that fails, use uv's full path as `"command"`. Find it with `where.exe uv` on Windows or `which uv` on macOS and Linux. |
| **Could not resolve participant names** | Use the first name or full name as Splitwise shows it. |
| **The wrong person was picked** | Two friends may share a first name. Use the full name. |
| **Port already in use** | Run `uv run python main.py --port 8010` and use that port in the address. |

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

No. Do that in Splitwise.

</details>

<details>
<summary><b>How do I update it?</b></summary>

In the project folder, run `git pull` and then `uv sync`. Restart your AI app.

</details>

## License

[MIT](LICENSE). This is an unofficial project and is not affiliated with Splitwise.
