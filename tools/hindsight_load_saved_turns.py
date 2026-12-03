"""Load a persona's history into a Hindsight bank from a published run's saved agent replies.

Skips the Hermes replay (3,400 paid agent turns) by sending, for each source message,
the same retain the stock Hermes Hindsight plugin sends from sync_turn under the
DolphinBench seed patch: one document per message, holding the user message (with the
"[<narrative date>] " prefix Hermes received) and the agent's reply recorded in the
published run. Timestamps are the current wall-clock time, as the plugin did.

Usage:
  HINDSIGHT_API_URL=... HINDSIGHT_API_KEY=... python tools/hindsight_load_saved_turns.py \
      --persona morgan --bank dolphinbench-morgan-smoke --first 400 --last 460
"""

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def plugin_item(seed_id: str, user: str, assistant: str) -> dict:
    # Mirrors HindsightMemoryProvider.sync_turn/_build_turn_messages/_build_retain_kwargs.
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    turn = [
        {"role": "user", "content": f"User: {user}", "timestamp": now},
        {"role": "assistant", "content": f"Assistant: {assistant}", "timestamp": now},
    ]
    session = f"dolphinbench-seed-{uuid.uuid5(uuid.NAMESPACE_URL, seed_id)}"
    return {
        "content": "[" + json.dumps(turn, ensure_ascii=False) + "]",
        "context": "conversation between Hermes Agent and the User",
        "timestamp": now,
        "document_id": seed_id,
        "tags": [f"session:{session}"],
        "metadata": {
            "retained_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "message_count": "2",
            "turn_index": "1",
            "session_id": session,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", default="morgan")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--replies", default=None, help="Published ingestion.json with the agent replies")
    ap.add_argument("--first", type=int, default=1, help="First message number (1-based)")
    ap.add_argument("--last", type=int, default=None, help="Last message number, inclusive")
    ap.add_argument("--skip", default="", help="Message ranges already loaded, e.g. 400-460")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    args.skip_set = set()
    for part in filter(None, args.skip.split(",")):
        low, _, high = part.partition("-")
        args.skip_set.update(range(int(low), int(high or low) + 1))

    url = os.environ["HINDSIGHT_API_URL"].rstrip("/")
    key = os.environ["HINDSIGHT_API_KEY"]
    sim = yaml.safe_load((ROOT / f"registry/personas/{args.persona}/life_sim.yaml").read_text())
    replies_path = Path(args.replies or ROOT / f"results/hermes/gpt-5.6-luna/hindsight/{args.persona}/ingestion.json")
    replies = {r["message_number"]: r["response"] for r in json.loads(replies_path.read_text())["responses"]}

    jobs = []
    number = 0
    for session in sim["sessions"]:
        for index, message in enumerate(session["messages"]):
            number += 1
            if number < args.first or (args.last and number > args.last) or number in args.skip_set:
                continue
            jobs.append((number, f"{session['id']}:{index}", f"[{session['narrative_date']}] {message.strip()}"))

    def send(job):
        number, seed_id, user = job
        body = json.dumps({"items": [plugin_item(seed_id, user, replies[number])], "async": False}).encode()
        request = urllib.request.Request(
            f"{url}/v1/default/banks/{args.bank}/memories", data=body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=900) as response:
                    response.read()
                print(f"{number} {seed_id} ok", flush=True)
                return
            except Exception as exc:  # retry transient server/network errors
                print(f"{number} {seed_id} retry {attempt + 1}: {exc}", flush=True)
        print(f"{number} {seed_id} FAILED", flush=True)

    # ponytail: parallel sends lose strict message order; fine since every save is stamped "now" anyway.
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(send, jobs))

if __name__ == "__main__":
    main()
