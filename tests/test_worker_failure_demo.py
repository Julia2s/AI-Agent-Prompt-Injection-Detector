"""Exercise orchestration and its failure verdicts without touching Docker."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "worker_failure.py"
SPEC = importlib.util.spec_from_file_location("worker_failure_demo", SCRIPT)
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


class Scenario:
    def __init__(
        self, workers, capacity=50, missing=False, replacement=False, redelivery=True
    ):
        self.workers = [f"worker-{i}" for i in range(workers)]
        self.capacity = capacity
        self.started = False
        self.killed = None
        self.ids = []
        self.missing = missing
        self.replacement = replacement
        self.redelivery = redelivery
        self.now = 0.0

    def clock(self):
        self.now += 1
        return self.now

    def compose(self, *args, env=None):
        if args == ("ps", "-q", "app"):
            return "app"
        if args[0] == "up":
            assert f"worker={len(self.workers)}" in args
            self.started = True
            return ""
        if args == ("ps", "-q", "worker"):
            active = [w for w in self.workers if w != self.killed]
            if self.killed and self.replacement:
                active[-1] = "replacement-worker"
            return "\n".join(active)
        if args[0] == "exec":
            return "|".join([str(len(self.ids))] * 3)
        raise AssertionError(args)

    def docker(self, *args, env=None):
        assert args[:2] == ("kill", "--signal=SIGKILL")
        assert self.ids and not self.killed
        self.killed = args[2]
        return self.killed

    def info(self, cid):
        return {
            "State": {
                "Running": cid != self.killed,
                "ExitCode": 137 if cid == self.killed else 0,
                "OOMKilled": False,
            }
        }

    def config(self, cid):
        return {
            "QUEUE_NAME": "demo",
            "PREFETCH_COUNT": "1",
            "WORKER_CONCURRENCY": "1",
            "INFERENCE_DELAY": "5",
        }

    def queue(self, name):
        if name.endswith(".dlq"):
            return {"messages": 0}
        busy = bool(self.ids) and not self.killed
        return {
            "arguments": {"x-max-length": self.capacity},
            "consumers": len(self.workers) - bool(self.killed),
            "messages_ready": 1 if busy else 0,
            "messages_unacknowledged": len(self.workers) if busy else 0,
            "message_stats": {"redeliver": int(bool(self.killed) and self.redelivery)},
        }

    def request(self, url, data=None, management=False):
        if data is not None:
            task_id = f"task-{len(self.ids)}"
            self.ids.append(task_id)
            return 202, {"task_id": task_id}
        task_id = url.rsplit("/", 1)[-1]
        status = "PENDING" if self.missing and task_id == self.ids[0] else "SUCCESS"
        return 200, {
            "status": status,
            "is_injection": False,
            "finished_at": "2026-12-11",
        }


class WorkerFailureDemoTests(unittest.TestCase):
    def run_scenario(self, scenario, output):
        with contextlib.ExitStack() as stack:
            for name in ("compose", "docker", "info", "config", "queue", "request"):
                stack.enter_context(patch.object(demo, name, getattr(scenario, name)))
            stack.enter_context(patch.object(demo, "OUT", output))
            stack.enter_context(patch.object(demo.time, "monotonic", scenario.clock))
            stack.enter_context(patch.object(demo.time, "sleep"))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            demo.main(["--workers", str(len(scenario.workers))])

    def test_two_three_and_eight_workers_complete_all_accepted_tasks(self):
        for count in (2, 3, 8):
            with self.subTest(workers=count), tempfile.TemporaryDirectory() as tmp:
                scenario = Scenario(count)
                output = Path(tmp) / "run"
                self.run_scenario(scenario, output)
                report = json.loads((output / "summary.json").read_text())
                accepted = json.loads((output / "accepted_ids.json").read_text())
                self.assertEqual(report["workers_started"], count)
                self.assertEqual(report["consumers"], count - 1)
                self.assertEqual(report["surviving_workers"], scenario.workers[1:])
                self.assertEqual(report["success"], max(12, 2 * count) + 8)
                self.assertEqual(set(accepted), set(scenario.ids))
                self.assertEqual(report["verdict"], "PASS")

    def test_invalid_worker_counts_fail_before_docker(self):
        for value in ("1", "0", "-1", "abc"):
            with self.subTest(value=value), patch.object(demo, "compose") as compose:
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as error,
                ):
                    demo.main(["--workers", value])
                self.assertEqual(error.exception.code, 2)
                compose.assert_not_called()
        self.assertEqual(demo.parse_args([]).workers, 2)

    def test_small_queue_fails_before_recreating_workers(self):
        scenario = Scenario(8, capacity=20)
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(RuntimeError, "capacity >= 24"),
        ):
            self.run_scenario(scenario, Path(tmp) / "run")
        self.assertFalse(scenario.started)

    def test_missing_result_or_redelivery_never_produces_pass(self):
        for options in ({"missing": True}, {"redelivery": False}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "run"
                with self.assertRaisesRegex(
                    RuntimeError, "No convergence/redelivery evidence"
                ):
                    self.run_scenario(Scenario(3, **options), output)
                self.assertFalse((output / "summary.json").exists())

    def test_replacement_worker_cannot_masquerade_as_original_survivor(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with self.assertRaisesRegex(RuntimeError, "original 2 surviving workers"):
                self.run_scenario(Scenario(3, replacement=True), output)
            self.assertFalse((output / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
