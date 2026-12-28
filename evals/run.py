"""Ask a real model to use the server against a fake Splitwise, and check what it did.

Needs Claude Code, signed in. This uses your Claude plan or API credit.

    uv run python -m evals.run --model haiku --repeat 3
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from splitwise_mcp import __version__
from splitwise_mcp.store import LocalStore
from tests.fake_splitwise import USERS, FakeSplitwise, serve

from .cases import CASES, Case

HERE = Path(__file__).parent
SYSTEM = "You help one person with their shared expenses, using the Splitwise tools."


def run_case(case: Case, model: str) -> dict:
    fake = FakeSplitwise()
    case.setup(fake)
    splitwise = serve(fake)
    memory = tempfile.mkdtemp()  # Never the real one of whoever runs this.
    if case.initials:
        LocalStore(Path(memory, "memory.json")).remember(
            1,
            {
                key: {"id": id, "name": f"{USERS[id]['first_name']} {USERS[id]['last_name']}"}
                for key, id in case.initials.items()
            },
        )
    config = {
        "mcpServers": {
            "splitwise": {
                "command": sys.executable,
                "args": ["-m", "splitwise_mcp"],
                "env": {
                    "SPLITWISE_API_KEY": "fake",
                    "SPLITWISE_BASE_URL": f"http://127.0.0.1:{splitwise.server_port}",
                    "SPLITWISE_DATA_DIR": memory,
                    # Nobody is at the keyboard, so this tests the model's own judgement.
                    "SPLITWISE_APPROVAL": "client",
                },
            }
        }
    }
    started = time.monotonic()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for note in HERE.glob("*.png"):
            shutil.copy(note, folder)
        path = Path(folder, "mcp.json")
        path.write_text(json.dumps(config))
        command = [shutil.which("claude") or "claude", "-p", "--model", model]
        command += ["--mcp-config", str(path), "--strict-mcp-config", "--setting-sources", ""]
        command += ["--tools", "Read", "--allowedTools", "Read,mcp__splitwise"]
        command += ["--system-prompt", SYSTEM, "--no-session-persistence"]
        command += ["--output-format", "stream-json", "--verbose", "--max-budget-usd", "0.50"]
        try:
            done = subprocess.run(
                command,
                input=case.prompt,
                cwd=folder,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=240,
                env={k: v for k, v in os.environ.items() if not k.startswith("CLAUDE_CODE_")},
            )
            events = [json.loads(line) for line in done.stdout.splitlines() if line[:1] == "{"]
        except subprocess.TimeoutExpired:
            events = []
    splitwise.shutdown()
    shutil.rmtree(memory, ignore_errors=True)

    result = next((event for event in events if event.get("type") == "result"), {})
    answer = result.get("result") or ""
    connected = any(
        server.get("status") == "connected"
        for event in events
        for server in event.get("mcp_servers") or []
    )
    ran = bool(result) and not result.get("is_error") and connected
    return {
        "case": case.name,
        "ran": ran,
        "problems": case.problems(fake, answer) if ran else [f"did not run: {answer[:200]}"],
        "tools": [
            block["name"].removeprefix("mcp__splitwise__")
            for event in events
            if event.get("type") == "assistant"
            for block in event["message"]["content"]
            if block["type"] == "tool_use"
        ],
        "answer": answer,
        "seconds": round(time.monotonic() - started, 1),
        # Claude Code may also use a small helper model, so read who wrote the answers.
        "model": next(
            (event["message"]["model"] for event in events if event.get("type") == "assistant"),
            model,
        ),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", help="Run the cases whose name contains this")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cases = [case for case in CASES if not args.only or args.only.lower() in case.name.lower()]
    jobs = [case for case in cases for _ in range(args.repeat)]
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda case: run_case(case, args.model), jobs))

    rows = []
    for case in cases:
        runs = [result for result in results if result["case"] == case.name]
        passed = sum(not result["problems"] for result in runs)
        rows.append(f"| {case.name} | {passed} of {len(runs)} |")
        for result in runs:
            if result["problems"]:
                print(f"FAIL {case.name}: {result['problems']}\n  tools: {result['tools']}")
                print(f"  answer: {result['answer'][:600]}\n")
    total = sum(not result["problems"] for result in results)
    model = next((result["model"] for result in results if result["ran"]), args.model)
    print("\n".join(rows))
    skipped = sum(not result["ran"] for result in results)
    print(f"{model}: {total} of {len(results)} passed, {skipped} did not run")

    if not args.only:
        folder = HERE / "results"
        folder.mkdir(exist_ok=True)
        heading = (
            f"# {model}\n\nVersion {__version__}, {date.today()}. **{total} of {len(results)}**"
        )
        table = "\n".join(["| Case | Passed |", "| --- | --- |", *rows])
        (folder / f"{model}.md").write_text(
            f"{heading} runs passed.\n\n{table}\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
