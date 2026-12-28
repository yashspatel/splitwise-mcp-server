# Splitwise MCP Server

Use Splitwise from Claude or any other MCP client: check balances, list expenses, and add new ones.

It runs **on your own computer with your own Splitwise API key**. There is no shared server, and your key is only sent to Splitwise.

---

## What you need

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.11+ for you if needed)
- Git
- Your own Splitwise API key (step 1)

---

## 1) Get your Splitwise API key

1. Sign in and open <https://secure.splitwise.com/apps>.
2. Register a new application. Any name and description will do.
3. On the application's page, create an API key and copy it.

You do **not** need the consumer key or consumer secret.

> **Keep this key private.** Anyone who has it can read and change your Splitwise data.

---

## 2) Install uv

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### macOS / Linux
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen your terminal afterwards.

---

## 3) Download and install

```bash
git clone https://github.com/yashspatel/splitwise-mcp-server.git
cd splitwise-mcp-server
uv sync
```

---

## 4) Connect your MCP client

### Option A: STDIO (recommended)

Your client starts and stops the server by itself, so you don't need to run anything.

Add this to your client's MCP config. In Claude Desktop, that is **Settings > Developer > Edit Config**.

#### Windows (use double backslashes in the path)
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

#### macOS / Linux
```json
{
  "mcpServers": {
    "splitwise": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/splitwise-mcp-server", "run", "python", "main.py", "--transport", "stdio"],
      "env": { "SPLITWISE_API_KEY": "PASTE_YOUR_SPLITWISE_API_KEY_HERE" }
    }
  }
}
```

Change the folder path and the API key, then fully quit and reopen your client.

### Option B: HTTP

Use this if your client connects to a URL. Here you start the server yourself and keep it running.

1. Create your `.env` file:

   ```bash
   # macOS / Linux
   cp .env.example .env
   ```
   ```powershell
   # Windows
   copy .env.example .env
   ```

2. Open `.env` and paste your key after `SPLITWISE_API_KEY=`.

3. Start the server:

   ```bash
   uv run python main.py
   ```

4. Point your client at it:

   ```json
   {
     "mcpServers": {
       "splitwise": {
         "url": "http://127.0.0.1:8000/mcp"
       }
     }
   }
   ```

---

## 5) Try it

- `who am i on splitwise`
- `list my groups`
- `list my friends`
- `show my last 10 expenses`
- `add an expense of 100 CAD between me and Abhishek, equally split, i paid, for lunch`

New expenses are always previewed first. Nothing is saved until the preview is confirmed.

---

## Tools

| Tool | What it does |
| --- | --- |
| `splitwise_current_user` | Shows your profile |
| `splitwise_friends` | Lists friends and balances |
| `splitwise_groups` | Lists groups |
| `splitwise_expenses` | Lists expenses, with optional group and date filters |
| `splitwise_create_expense_shares` | Previews, then creates an expense |

---

## Security

- Never commit `.env` or share your API key. `.env` is already in `.gitignore`.
- In HTTP mode, keep the host at `127.0.0.1`. The server has no login, so anyone who can reach it can use your Splitwise account. Do not put it on the public internet.
- If your key leaks, revoke it at <https://secure.splitwise.com/apps> and create a new one.

---

## Troubleshooting

### Missing SPLITWISE_API_KEY
- **STDIO:** check the `env` block in your client config, then restart the client.
- **HTTP:** check that `.env` is in the same folder as `main.py`, then restart the server.

### "Please check your token or consumer id and secret"
Splitwise rejected your API key. Copy it again, or create a new one.

### The client can't find `uv`
Restart the client after installing uv. If it still fails, set `"command"` to the full path of uv. Find it with `where.exe uv` on Windows or `which uv` on macOS / Linux.

### Port already in use (HTTP)
Run `uv run python main.py --port 8010` and use `http://127.0.0.1:8010/mcp` in your client.

### Could not resolve participant names
Use the first name or full name exactly as Splitwise shows it. Ask `list my friends` to check.

---

## License

[MIT](LICENSE)

This is an unofficial project and is not affiliated with Splitwise.
