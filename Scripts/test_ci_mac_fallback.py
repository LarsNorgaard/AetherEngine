#!/usr/bin/env python3
"""Checks ci-mac-fallback.py against a made-up GitHub and clock. Takes under a second."""
import contextlib
import glob
import importlib.util
import io
import os
import shlex
import tempfile
import threading
import unittest
import urllib.error
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

try:
    import yaml
except ImportError:
    yaml = None

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fallback", os.path.join(HERE, "ci-mac-fallback.py"))
fallback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fallback)

GATE = "gate"


def job(name, status, conclusion=None, runner=None, labels=("xcode-27",)):
    return {"id": 1, "name": name, "status": status, "conclusion": conclusion, "runner_name": runner,
            "labels": list(labels), "steps": [], "html_url": "job"}


def queued(name="build"):
    return job(name, "queued")


def running(name="build"):
    return job(name, "in_progress", runner="Mac")


def ended(name="build", conclusion="success", runner="Mac"):
    return job(name, "completed", conclusion, runner)


LINUX = job("scope", "completed", "success", "Ubuntu", ("ubuntu-latest",))


class FakeGitHub:
    """`scripts[runner]` is a list of (from second, jobs, run conclusion or None)."""

    def __init__(self, scripts, sha="abc", answers_id=True):
        self.scripts, self.sha, self.answers_id = scripts, sha, answers_id
        self.now, self.runs, self.cancelled = 0, [], []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def post(self, path, body=None):
        if path.endswith("/dispatches"):
            self.runs.append((self.now, body["inputs"]))
            return {"workflow_run_id": len(self.runs)} if self.answers_id else {}
        self.cancelled.append(int(path.split("/")[-2]))
        return {}

    def bot_runs(self, workflow):
        return list(range(1, len(self.runs) + 1))

    def _state(self, run_id):
        started, inputs = self.runs[run_id - 1]
        return [s for s in self.scripts[inputs["runner"]] if s[0] <= self.now - started][-1]

    def run(self, run_id):
        _, _, conclusion = self._state(run_id)
        if conclusion is None and run_id in self.cancelled:
            conclusion = "cancelled"
        return {"id": run_id, "html_url": f"run/{run_id}", "head_sha": self.sha, "conclusion": conclusion,
                "status": "completed" if conclusion else "in_progress"}

    def jobs(self, run_id):
        return self._state(run_id)[1]


class FallbackTests(unittest.TestCase):
    def go(self, scripts, needed=None, **options):
        self.api = FakeGitHub(scripts, **options)
        runner = fallback.Fallback(self.api, "ci.yml", "main", "abc", clock=self.api.clock,
                                   sleep=self.api.sleep, say=lambda text: None)
        runner, _, _, passed = runner.go({"fel": "true"}, {"ipa_tests_only": "true"}, needed, 5, 20)
        return runner, passed

    MACCI_OK = [(0, [queued()], None), (60, [running()], None), (900, [ended()], "success")]

    def test_a_free_github_mac_never_touches_macci(self):
        result = self.go({"xcode-27": [(0, [LINUX, queued()], None), (240, [running()], None),
                                       (2000, [ended()], "success")]})
        self.assertEqual(result, ("xcode-27", True))
        self.assertEqual(len(self.api.runs), 1)

    def test_no_mac_in_five_minutes_moves_to_macci(self):
        result = self.go({"xcode-27": [(0, [queued()], None)], "macci": self.MACCI_OK})
        self.assertEqual(result, ("macci", True))
        self.assertEqual(self.api.cancelled, [1])
        self.assertTrue(300 <= self.api.runs[1][0] <= 340)
        self.assertEqual(self.api.runs[0][1], {"fel": "true", "runner": "xcode-27"})
        self.assertEqual(self.api.runs[1][1], {"fel": "true", "runner": "macci", "ipa_tests_only": "true"})

    def test_a_job_github_gave_up_on_moves_to_macci(self):
        gave_up = ended(conclusion="failure", runner=None)
        result = self.go({"xcode-27": [(0, [queued()], None), (100, [gave_up], "failure")],
                          "macci": self.MACCI_OK})
        self.assertEqual(result, ("macci", True))

    def test_a_real_failure_is_not_paid_for_again(self):
        result = self.go({"xcode-27": [(0, [running()], None), (900, [ended(conclusion="failure")], "failure")]})
        self.assertEqual(result, ("xcode-27", False))
        self.assertEqual(len(self.api.runs), 1)

    def test_a_real_failure_beside_a_waiting_job_is_a_failure(self):
        jobs = [ended("tvos", "failure"), queued(GATE)]
        self.assertEqual(self.go({"xcode-27": [(0, jobs, None)]}, GATE), ("xcode-27", False))
        self.assertEqual(self.api.cancelled, [1])

    def test_jobs_behind_our_own_running_job_are_not_starved(self):
        result = self.go({"xcode-27": [(0, [running("a"), queued("b")], None),
                                       (3000, [ended("a"), running("b")], None),
                                       (4000, [ended("a"), ended("b")], "success")]})
        self.assertEqual(result, ("xcode-27", True))

    def test_a_passed_needed_job_is_enough_when_the_rest_starve(self):
        jobs = [ended(GATE), ended("other", "failure", None)]
        self.assertEqual(self.go({"xcode-27": [(0, jobs, "failure")]}, GATE), ("xcode-27", True))

    def test_no_mac_at_macci_fails_and_stops_the_run(self):
        result = self.go({"xcode-27": [(0, [queued()], None)], "macci": [(0, [queued()], None)]})
        self.assertEqual(result, ("macci", False))
        self.assertEqual(self.api.cancelled, [1, 2])

    def test_a_failure_on_macci_is_a_failure(self):
        result = self.go({"xcode-27": [(0, [queued()], None)],
                          "macci": [(0, [ended(conclusion="failure")], "failure")]})
        self.assertEqual(result, ("macci", False))

    def test_the_run_is_found_when_the_start_answers_without_its_id(self):
        # The fake lists a run only after the start, as GitHub does.
        self.assertEqual(self.go({"xcode-27": [(0, [ended()], "success")]}, answers_id=False),
                         ("xcode-27", True))

    def test_a_branch_that_moved_is_not_reported_as_this_commit(self):
        with self.assertRaises(SystemExit):
            self.go({"xcode-27": [(0, [running()], None)]}, sha="other")
        self.assertEqual(self.api.cancelled, [1])


class ArtifactTests(unittest.TestCase):
    def unpacked(self, entry):
        with tempfile.TemporaryDirectory() as folder:
            download, out = os.path.join(folder, "download"), os.path.join(folder, "out")
            os.mkdir(out)
            with zipfile.ZipFile(download, "w") as archive:
                archive.writestr(entry, "x")
            fallback.unpack(download, "Rivulet-1.ipa", out)
            return os.listdir(out)

    def test_an_ipa_uploaded_as_it_is_stays_whole(self):
        self.assertEqual(self.unpacked("Payload/Rivulet.app/Info.plist"), ["Rivulet-1.ipa"])

    def test_a_zipped_ipa_is_taken_out(self):
        self.assertEqual(self.unpacked("Rivulet-2.ipa"), ["Rivulet-2.ipa"])


class DownloadTests(unittest.TestCase):
    def test_the_token_does_not_follow_the_redirect_to_storage(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get("Authorization")))
                if self.path == "/storage":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"file")
                else:
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/storage")
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        api = fallback.GitHub("secret", "o/r", f"http://127.0.0.1:{server.server_port}")
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, "file")
            api.download("/x", target)
            with open(target, "rb") as file:
                self.assertEqual(file.read(), b"file")
        self.assertEqual(seen, [("/repos/o/r/x", "Bearer secret"), ("/storage", None)])


class RetryTests(unittest.TestCase):
    """The list endpoint can show a run before the read endpoint can: a 404 must be retried."""

    def serve(self, handler):
        server = HTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}"

    def test_a_404_is_retried_until_the_run_is_readable(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                calls.append(self.path)
                if len(calls) < 3:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"id": 7}')

            def log_message(self, *args):
                pass

        api = fallback.GitHub("secret", "o/r", self.serve(Handler))
        with mock.patch("time.sleep"):
            self.assertEqual(api.run(7), {"id": 7})
        self.assertEqual(len(calls), 3)

    def test_a_404_that_never_clears_still_fails(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                calls.append(self.path)
                self.send_response(404)
                self.end_headers()

            def log_message(self, *args):
                pass

        api = fallback.GitHub("secret", "o/r", self.serve(Handler))
        with mock.patch("time.sleep"):
            with self.assertRaises(urllib.error.HTTPError):
                api.run(7)
        self.assertEqual(len(calls), 6)


class FailureReportTests(unittest.TestCase):
    """The run that did the work has its log behind a sign-in, so the report must name the failing tests."""

    LOG = "\n".join("2026-12-24T01:02:03.4567890Z " + line for line in [
        "\x1b[32m✔\x1b[0m Test \"fine\" passed after 0.1 seconds.",
        "[AudioBridge] ERROR: a fine test's own log line",
        "\x1b[31m✘\x1b[0m Test \"dither\" recorded an issue at A.swift:1:2: 50% off",
        "/x/B.swift:3: error: -[Tests.B testC] : XCTAssertEqual failed",
        "✘ Test run with 9 tests in 2 suites failed after 3 seconds with 1 issue.",
    ] + ["noise"] * 400 + ["##[error]Process completed with exit code 1."])

    def report(self, download):
        class Api:
            pass
        Api.download = staticmethod(download)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(out):
            fallback.print_failures(Api, [ended(GATE, "failure")], folder)
        return out.getvalue()

    def write_log(self, path, target):
        with open(target, "w", encoding="utf-8") as file:
            file.write(self.LOG)

    def test_the_failing_tests_come_before_the_first_error_line_and_in_it(self):
        before, _, after = self.report(self.write_log).partition("::error::")
        annotation = after.splitlines()[0]
        for text in (before, annotation):
            self.assertIn("✘ Test \"dither\" recorded an issue at A.swift:1:2", text)
            self.assertIn("-[Tests.B testC]", text)
            self.assertNotIn("fine", text)
            self.assertNotIn("2026-12-24T", text)
        self.assertIn("50%25 off%0A", annotation)

    def test_a_log_that_cannot_be_read_still_gives_the_error(self):
        def refuse(path, target):
            raise OSError("gone")
        self.assertIn(f"::error::{GATE} failed in", self.report(refuse))


class WorkflowTests(unittest.TestCase):
    """A renamed job or input would only show as a refused start or a needless macCI run."""

    @unittest.skipIf(yaml is None, "PyYAML is not installed")
    def test_the_workflows_have_the_jobs_and_inputs_the_script_is_given(self):
        checked = 0
        for path in glob.glob(os.path.join(HERE, "..", ".github", "workflows", "*.yml")):
            with open(path, encoding="utf-8") as file:
                text = file.read()
            if "ci-mac-fallback.py run" not in text:
                continue
            checked += 1
            workflow = yaml.safe_load(text)
            # YAML 1.1 reads the key `on` as true.
            inputs = workflow[True]["workflow_dispatch"]["inputs"]
            jobs = workflow["jobs"]
            command = next(step["run"] for step in jobs["auto"]["steps"]
                           if "ci-mac-fallback.py run" in step.get("run", ""))
            words = shlex.split(command.replace("\\\n", " "))
            given = [words[i + 1] for i, word in enumerate(words) if word in ("--input", "--macci-input")]
            self.assertLessEqual({value.split("=")[0] for value in given} | {"runner"}, set(inputs))
            self.assertEqual(words[words.index("--workflow") + 1], os.path.basename(path))
            if "--needed-job" in words:
                self.assertIn(words[words.index("--needed-job") + 1], [j.get("name") for j in jobs.values()])
            self.assertEqual(jobs["auto"]["permissions"]["actions"], "write")
            self.assertIn("'auto'", workflow["concurrency"]["group"])
            self.assertIn("inputs.runner", workflow["concurrency"]["group"])
        self.assertEqual(checked, 1)


if __name__ == "__main__":
    unittest.main()
