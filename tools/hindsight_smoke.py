"""Run a few DolphinBench tests against an already-loaded Hindsight bank, without Docker.

Drives the pinned+patched Hermes checkout directly, using the benchmark's own app server
(mock_mcp), test files and deterministic graders. Assertions that need the LLM judge are
reported as skipped, not graded.

Usage:
  HINDSIGHT_API_URL=... HINDSIGHT_API_KEY=... \
  DOLPHINBENCH_HERMES_SOURCE=~/dev/hermes-dolphin \
  python tools/hindsight_smoke.py --bank dolphinbench-morgan-smoke-1203 --tests 015,018,051
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graders.mechanical import grade_tool_trace, load_tool_calls  # noqa: E402
from harness.dataset import load_test  # noqa: E402
from harness.runner import Runner  # noqa: E402
from harness.submission import read_release  # noqa: E402

BENCH_TOOLSETS = ["hermes-cli", "dolphinbench-apps", "memory", "session_search", "hindsight"]
TOOLSETS = BENCH_TOOLSETS  # newer Hermes rejects "hindsight": memory tools come from the provider


def write_profile(home: Path, args, apps: dict) -> str:
    profile = "dolphinbench-hindsight-smoke"
    root = home / "profiles" / profile
    root.mkdir(parents=True)
    config = {
        # Newer Hermes refuses configs without a version; 54 = the installed Hermes's current one.
        "_config_version": args.config_version,
        "model": {
            "provider": "openai-codex",
            "default": args.model,
            "api_mode": "codex_responses",
            "context_length": 1050000,
        },
        "memory": {
            "memory_enabled": True, "user_profile_enabled": True,
            "flush_min_turns": 6, "nudge_interval": 10, "provider": "hindsight",
        },
        "toolsets": TOOLSETS,
        "platform_toolsets": {"cli": TOOLSETS},
        "mcp_servers": {
            "dolphinbench-apps": {**apps, "tools": {"resources": False, "prompts": False}},
        },
        "agent": {
            "personalities": {"default": "You are Hermes Agent. Be direct, helpful, concise, and use tools to complete requested actions."},
            "api_max_retries": 8,
            "retry_rate_limits_until_success": True,
            "reasoning_effort": "high",
            "max_turns": 60,
        },
    }
    hindsight = {
        "mode": "local_external",
        "api_url": os.environ["HINDSIGHT_API_URL"],
        "bank_id": args.bank,
        "budget": "mid",
        "memory_mode": "hybrid",
        "auto_recall": True,
        "auto_retain": True,
        "retain_async": False,
    }
    if args.recall_sync:
        hindsight["recall_sync"] = True
    config["hindsight"] = hindsight
    if args.plugin_dir:
        # A user-installed plugin, as `hermes plugins install` would place it.
        shutil.copytree(Path(args.plugin_dir).expanduser(), root / "plugins" / "hindsight")
    (root / "hindsight").mkdir()
    (root / "hindsight" / "config.json").write_text(json.dumps(hindsight, indent=2))
    (root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    # Newer Hermes runs the agent in a gateway that reads secrets from the profile .env, not our env.
    (root / ".env").write_text(f"HINDSIGHT_API_KEY={os.environ['HINDSIGHT_API_KEY']}\n")
    # Codex subscription login, copied so the run never touches the user's own Hermes home.
    auth = json.loads((Path.home() / ".hermes" / "auth.json").read_text())
    pool = {"openai-codex": auth["credential_pool"]["openai-codex"]}
    (root / "auth.json").write_text(json.dumps({**auth, "credential_pool": pool, "active_provider": "openai-codex"}))
    return profile


RELEASE = read_release(ROOT)


def story_clock(spec: dict) -> dict:
    # Today = the test's story date: the published runs happened before it, so its dates were still ahead.
    return {
        "DOLPHINBENCH_TODAY": str(spec["narrative_anchor_date"]),
        "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "tools" / "storyclock"), os.environ.get("PYTHONPATH")])),
    }


def stop_gateway(home: Path) -> None:
    # Newer Hermes leaves a background gateway per Hermes home (its supervisor exits with it).
    pid_file = home / "gateway.pid"
    if pid_file.exists():
        pid = str(json.loads(pid_file.read_text())["pid"])
        subprocess.run(["pkill", "-9", "-P", pid], check=False)
        subprocess.run(["kill", "-9", pid], check=False, capture_output=True)


def run_test(test_id: str, args) -> dict:
    spec = load_test(ROOT / "tests" / args.persona / f"{test_id}.yaml")
    with tempfile.TemporaryDirectory(prefix=f"db-smoke-{test_id}-") as raw:
        # The benchmark runner's own per-test app setup: repair app server, per-test tool
        # scope, workspace directory and initial state.
        runner = Runner.__new__(Runner)
        runner.release, runner.directory, runner.release_root = RELEASE, Path(raw), ROOT
        runner.adapter = type("A", (), {"app_python": os.environ.get("DOLPHINBENCH_APP_PYTHON", sys.executable)})()
        apps = runner._apps("tests", args.persona, test_id, spec)
        apps["env"].update(story_clock(spec))
        calls_path = Path(apps["env"]["DOLPHINBENCH_LOG_PATH"])
        home = Path(raw) / "hermes-home"
        profile = write_profile(home, args, apps)
        env = {
            **os.environ,
            "HERMES_HOME": str(home),
            "DOLPHINBENCH_HINDSIGHT_READ_ONLY": "1",
            "DOLPHINBENCH_HERMES_TOOLSETS": ",".join(TOOLSETS),
            **story_clock(spec),
        }
        message = f"[{spec['narrative_anchor_date']}] {spec['test']}"
        hermes = Path(args.hermes_source).expanduser() / ".venv" / "bin" / "hermes"
        proc = subprocess.run(
            [str(hermes), "-p", profile, "chat", "-q", message, "-Q", "--yolo",
             # Newer Hermes refuses an explicit -t holding tools its CLI surface lacks; the config sets them.
             *([] if args.plugin_dir else ["-t", ",".join(TOOLSETS)])],
            env=env, capture_output=True, text=True, timeout=900, cwd=raw,
        )
        stop_gateway(home)
        calls = load_tool_calls(calls_path)
        config = dict(spec["grade"]["config"])
        assertions = config.get("assertions", [])
        config["assertions"] = [a for a in assertions if "judge" not in a["type"]]
        grade = grade_tool_trace(calls, config, spec["test"])
        if args.keep:
            shutil.copytree(raw, Path(args.keep) / test_id, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("auth.json", ".env", "auth.lock"))
        return {
            "id": test_id,
            "exit": proc.returncode,
            "answer": proc.stdout.strip(),
            "stderr": proc.stderr.strip()[-600:],
            "tools_called": [c.get("tool") for c in calls],
            "passed_deterministic": grade.get("passed"),
            "judge_checks_skipped": len(assertions) - len(config["assertions"]),
            # A test with judge checks is not decided until those are graded (from "calls", no rerun).
            "passed": grade.get("passed") if len(assertions) == len(config["assertions"]) else (
                False if not grade.get("passed") else None),
            "judge_checks": [a for a in assertions if "judge" in a["type"]],
            "calls": calls,
            "checks": grade.get("checks", grade.get("assertions")),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", default="morgan")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--tests", required=True)
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--hermes-source", default=os.environ.get("DOLPHINBENCH_HERMES_SOURCE", "~/dev/hermes-dolphin"))
    ap.add_argument("--recall-sync", action="store_true",
                    help="Stock plugin option: recall for the current message instead of the previous turn's")
    ap.add_argument("--plugin-dir", default=None,
                    help="Use this Hindsight plugin folder instead of the one bundled with Hermes")
    ap.add_argument("--config-version", type=int, default=54)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="Append one JSON line per test here")
    ap.add_argument("--keep", default=None, help="Copy each test's files here for inspection")
    args = ap.parse_args()
    if args.plugin_dir:
        global TOOLSETS
        TOOLSETS = [t for t in BENCH_TOOLSETS if t != "hindsight"]
    tests = [t.strip() for t in args.tests.split(",")]
    if args.tests == "all":
        tests = sorted(p.stem for p in (ROOT / "tests" / args.persona).glob("[0-9][0-9][0-9].yaml"))

    def one(test_id):
        try:
            result = run_test(test_id, args)
        except Exception as exc:  # keep going; a crashed test is reported, not fatal
            result = {"id": test_id, "error": repr(exc)}
        print(json.dumps(result, default=str), flush=True)
        if args.out:
            with open(args.out, "a") as out:
                out.write(json.dumps(result, default=str) + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, tests))


if __name__ == "__main__":
    main()
