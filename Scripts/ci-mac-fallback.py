#!/usr/bin/env python3
"""Run a workflow on GitHub's Mac, and on macCI when GitHub has none to give.

GitHub Actions cannot move a queued job to another runner. So a small Linux job runs this script: it
starts the same workflow again with `runner=<GitHub's image>`, watches it, and when no Mac has turned up
within --wait-minutes it cancels that run and starts one with `runner=macci` (paid per minute,
https://macci.dev). The result of the run that did the work becomes the result of the Linux job.

- A job that really failed on a Mac is never tried again on macCI: it would fail there too, for money.
- Jobs queued behind this run's own running jobs are not "no Mac": the clock only runs while nothing runs.
- A job GitHub gives up on ("not acquired by Runner") counts as no Mac.

    ci-mac-fallback.py run --workflow ci.yml [--input k=v] [--macci-input k=v] [--needed-job NAME]
    ci-mac-fallback.py cancel        # stops the started run, for a cancelled job

Reads GITHUB_TOKEN (needs `actions: write`), GITHUB_REPOSITORY, GITHUB_REF_NAME, GITHUB_SHA and
GITHUB_RUN_ID. The same file sits in Scripts/ of both AetherEngine and Rivulet; change both.
Tests: Scripts/test_ci_mac_fallback.py.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid
import zipfile

HOSTED = "xcode-27"
MACCI = "macci"
REAL_FAILURES = ("failure", "timed_out", "startup_failure")

# The time GitHub puts before each log line, and terminal colours.
LOG_NOISE = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z |\x1b\[[\d;]*[A-Za-z]")
# Case matters: green tests print the engine's own "ERROR:" lines.
FAILURE = re.compile(r"recorded an issue|^error: |:\d+: error: |^(##\[error\]|::error::)|Fatal error: |unexpected signal"
                     r"|\*\* [A-Z -]+ FAILED \*\*|Test run with .* failed|Executed .* with [1-9]\d* failure")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class GitHub:
    """The few REST calls the script needs."""

    def __init__(self, token, repository, base="https://api.github.com"):
        self.token, self.root = token, f"{base}/repos/{repository}"
        self.opener = urllib.request.build_opener(NoRedirect)

    def _open(self, method, path, body=None):
        request = urllib.request.Request(
            self.root + path, method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.token}",
                     "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json",
                     "User-Agent": "ci-mac-fallback",
                     "X-GitHub-Api-Version": "2026-03-10"})
        return self.opener.open(request, timeout=60)

    def get(self, path):
        # A watch lasts an hour or more, so one bad answer must not end it. A 404 is retried like a
        # transient error: the list endpoint can show a run a moment before the read endpoint can,
        # and that gap must not end the fallback with a traceback.
        for attempt in range(6):
            try:
                with self._open("GET", path) as response:
                    return json.load(response)
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as error:
                permanent = isinstance(error, urllib.error.HTTPError) and error.code in (401, 422)
                if permanent or attempt == 5:
                    raise
                time.sleep(10 * (attempt + 1))

    def post(self, path, body=None):
        with self._open("POST", path, body) as response:
            text = response.read()
        return json.loads(text) if text.strip() else {}

    def download(self, path, target):
        """Logs and artifacts answer with a redirect to storage that refuses GitHub's token."""
        try:
            response = self._open("GET", path)
        except urllib.error.HTTPError as error:
            if error.code not in (301, 302, 303, 307, 308):
                raise
            response = urllib.request.urlopen(error.headers["Location"], timeout=300)
        with response, open(target, "wb") as file:
            shutil.copyfileobj(response, file)

    def run(self, run_id):
        return self.get(f"/actions/runs/{run_id}")

    def jobs(self, run_id):
        return self.get(f"/actions/runs/{run_id}/jobs?per_page=100")["jobs"]

    def bot_runs(self, workflow):
        runs = self.get(f"/actions/workflows/{workflow}/runs?event=workflow_dispatch&per_page=30")
        return [r["id"] for r in runs["workflow_runs"]
                if (r.get("triggering_actor") or {}).get("login") == "github-actions[bot]"]


def is_mac(job):
    labels = job.get("labels") or []
    return bool(labels) and not any(label.startswith("ubuntu") for label in labels)


def had_runner(job):
    return bool(job.get("runner_name"))


def really_failed(jobs):
    return [j for j in jobs if j["conclusion"] in REAL_FAILURES and (had_runner(j) or not is_mac(j))]


def waits_for_mac(run, jobs):
    """True while the run needs a Mac and has none."""
    macs = [j for j in jobs if is_mac(j)]
    if any(j["status"] == "in_progress" for j in macs):
        return False
    if any(j["status"] not in ("completed", "in_progress") for j in macs):
        return True
    return not jobs and run["status"] in ("queued", "pending", "requested", "waiting")


def gave_up_on(jobs):
    """Mac jobs GitHub failed without ever finding a Mac for them."""
    return [j for j in jobs if is_mac(j) and j["conclusion"] in REAL_FAILURES and not had_runner(j)]


class Fallback:
    def __init__(self, api, workflow, ref, sha, state_file=None, clock=time.monotonic, sleep=time.sleep,
                 poll=20, say=lambda text: print(text, flush=True)):
        self.api, self.workflow, self.ref, self.sha = api, workflow, ref, sha
        self.state_file, self.clock, self.sleep, self.poll, self.say = state_file, clock, sleep, poll, say

    def start(self, runner, inputs):
        path = f"/actions/workflows/{self.workflow}/dispatches"
        before = set(self.api.bot_runs(self.workflow))
        answer = self.api.post(path, {"ref": self.ref, "inputs": {**inputs, "runner": runner}})
        run_id = answer.get("workflow_run_id")
        # An API version that answers without the id: the bot's new run is ours.
        deadline = self.clock() + 120
        while not run_id:
            new = set(self.api.bot_runs(self.workflow)) - before
            if new:
                run_id = max(new)
            elif self.clock() > deadline:
                raise SystemExit("::error::GitHub took the start but shows no new run.")
            else:
                self.sleep(5)
        if self.state_file:
            with open(self.state_file, "w") as file:
                file.write(str(run_id))
        try:
            run = self.api.run(run_id)
        except urllib.error.HTTPError as error:
            raise SystemExit(f"::error::GitHub lists run {run_id} but cannot read it ({error}).")
        self.say(f"Started on {runner}: {run['html_url']}")
        if run["head_sha"] != self.sha:
            self.cancel(run_id)
            raise SystemExit(f"::error::{self.ref} moved to {run['head_sha']} meanwhile; run this again.")
        return run_id

    def cancel(self, run_id):
        """Returns the run once it has stopped, so two runs never work at the same time."""
        for action, patience in (("cancel", 180), ("force-cancel", 120)):
            try:
                self.api.post(f"/actions/runs/{run_id}/{action}")
            except urllib.error.HTTPError as error:
                if error.code != 409:  # 409: it had already ended
                    raise
            deadline = self.clock() + patience
            while self.clock() < deadline:
                run = self.api.run(run_id)
                if run["status"] == "completed":
                    return run
                self.sleep(5)
        raise SystemExit(f"::error::Run {run_id} does not stop; not starting another one.")

    def watch(self, run_id, wait_seconds):
        """Returns ("done" | "no-mac", run, jobs)."""
        waiting_since = None
        shown = None
        while True:
            run, jobs = self.api.run(run_id), self.api.jobs(run_id)
            state = ", ".join(f"{j['name']}: {j['conclusion'] or j['status']}" for j in jobs if is_mac(j))
            if state != shown:
                self.say(state or run["status"])
                shown = state
            if run["status"] == "completed":
                if gave_up_on(jobs) and not really_failed(jobs):
                    return "no-mac", run, jobs
                return "done", run, jobs
            if waits_for_mac(run, jobs):
                waiting_since = self.clock() if waiting_since is None else waiting_since
                if self.clock() - waiting_since >= wait_seconds:
                    run = self.cancel(run_id)
                    jobs = self.api.jobs(run_id)
                    if run["conclusion"] == "success" or really_failed(jobs):
                        return "done", run, jobs
                    return "no-mac", run, jobs
            else:
                waiting_since = None
            self.sleep(self.poll)

    def go(self, inputs, macci_inputs, needed_job, wait_minutes, macci_wait_minutes):
        """Returns (runner, run, jobs, passed)."""
        run_id = self.start(HOSTED, inputs)
        outcome, run, jobs = self.watch(run_id, wait_minutes * 60)
        if outcome == "done":
            return HOSTED, run, jobs, run["conclusion"] == "success"
        if needed_job and any(j["name"] == needed_job and j["conclusion"] == "success" for j in jobs):
            self.say(f"::warning::GitHub had no Mac for every job, but '{needed_job}' passed there.")
            return HOSTED, run, jobs, True
        self.say(f"::notice::GitHub had no free Mac, so this runs on macCI. GitHub's run: {run['html_url']}")
        run_id = self.start(MACCI, {**inputs, **macci_inputs})
        outcome, run, jobs = self.watch(run_id, macci_wait_minutes * 60)
        if outcome == "no-mac":
            self.say("::error::macCI gave no Mac either. Check at https://macci.dev that its GitHub app is "
                     "installed for this repository and that the account has credit.")
            return MACCI, run, jobs, False
        return MACCI, run, jobs, run["conclusion"] == "success"


def failure_lines(lines, limit=40):
    """The lines that say what failed: Swift Testing issues, XCTest and compiler errors, crashes. A test
    log has thousands of lines, and the failing ones are rarely among the last."""
    found = []
    for line in lines:
        text = LOG_NOISE.sub("", line).strip()
        if FAILURE.search(text) and text[:300] not in found:
            found.append(text[:300])
    return found[:limit]


def annotation(text):
    """Text for a `::error::` command, where a line break would end it."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def print_failures(api, jobs, folder):
    for job in really_failed(jobs):
        steps = [s["name"] for s in job.get("steps") or [] if s["conclusion"] in REAL_FAILURES]
        log = os.path.join(folder, f"job-{job['id']}.log")
        lines = []
        try:
            api.download(f"/actions/jobs/{job['id']}/logs", log)
            with open(log, encoding="utf-8", errors="replace") as file:
                lines = file.read().splitlines()
        except OSError as error:
            print(f"The log of {job['name']} could not be read: {error}")
        failures = failure_lines(lines)
        # The log holds its own `::error::` lines, which must not run as commands of this job.
        token = uuid.uuid4().hex
        print(f"::stop-commands::{token}\nWhat failed in {job['name']}:")
        print("\n".join(failures) or "(no failure line found in its log)")
        print(f"::{token}::")
        # The first few go into the annotation too: that is readable on the run's page without signing in.
        summary = f"{job['name']} failed in: {', '.join(steps) or 'unknown step'}. {job['html_url']}"
        print(f"::error::{annotation(chr(10).join([summary] + failures[:10]))}")
        print(f"::group::Last lines of {job['name']}\n::stop-commands::{token}")
        print("\n".join(lines[-300:]))
        print(f"::{token}::\n::endgroup::", flush=True)


def unpack(download, name, folder):
    """An artifact arrives zipped, or as the file itself when it was uploaded with `archive: false`.
    An IPA is a zip too, told apart by its Payload folder."""
    if zipfile.is_zipfile(download):
        with zipfile.ZipFile(download) as archive:
            if not any(entry.startswith("Payload/") for entry in archive.namelist()):
                archive.extractall(folder)
                return
    shutil.copyfile(download, os.path.join(folder, os.path.basename(name)))


def fetch_artifacts(api, run_id, folder, scratch):
    os.makedirs(folder, exist_ok=True)
    for artifact in api.get(f"/actions/runs/{run_id}/artifacts?per_page=100")["artifacts"]:
        download = os.path.join(scratch, f"artifact-{artifact['id']}")
        api.download(f"/actions/artifacts/{artifact['id']}/zip", download)
        unpack(download, artifact["name"], folder)


def append(variable, text):
    if os.environ.get(variable):
        with open(os.environ[variable], "a") as file:
            file.write(text + "\n")


def pairs(values):
    return dict(value.split("=", 1) for value in values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--workflow", required=True)
    run.add_argument("--input", action="append", default=[], help="k=v, for both runs")
    run.add_argument("--macci-input", action="append", default=[], help="k=v, for the macCI run only")
    run.add_argument("--needed-job", help="enough on its own when GitHub ran out of Macs for the rest")
    run.add_argument("--wait-minutes", type=float, default=5)
    run.add_argument("--macci-wait-minutes", type=float, default=20)
    run.add_argument("--ipa-dir", help="download the run's IPA here and set the step output `ipa`")
    commands.add_parser("cancel")
    args = parser.parse_args(argv)

    env = os.environ
    scratch = env.get("RUNNER_TEMP", "/tmp")
    state_file = os.path.join(scratch, "ci-mac-fallback-run")
    api = GitHub(env["GITHUB_TOKEN"], env["GITHUB_REPOSITORY"])

    if args.command == "cancel":
        if os.path.exists(state_file):
            with open(state_file) as file:
                run_id = file.read().strip()
            try:
                api.post(f"/actions/runs/{run_id}/cancel")
                print(f"Cancelled run {run_id}.")
            except urllib.error.HTTPError as error:
                if error.code != 409:
                    raise
        return 0

    fallback = Fallback(api, args.workflow, env["GITHUB_REF_NAME"], env["GITHUB_SHA"], state_file)
    runner, result, jobs, passed = fallback.go(pairs(args.input), pairs(args.macci_input), args.needed_job,
                                               args.wait_minutes, args.macci_wait_minutes)
    append("GITHUB_STEP_SUMMARY", f"{'Passed' if passed else 'Failed'} on `{runner}`: {result['html_url']}")
    if not passed:
        print_failures(api, jobs, scratch)
        print(f"::error::The run on {runner} ended as {result['conclusion']}: {result['html_url']}")
        return 1
    if args.ipa_dir:
        fetch_artifacts(api, result["id"], args.ipa_dir, scratch)
        ipas = sorted(name for name in os.listdir(args.ipa_dir) if name.endswith(".ipa"))
        if len(ipas) != 1:
            print(f"::error::Expected one IPA from {result['html_url']}, got {ipas}.")
            return 1
        append("GITHUB_OUTPUT", f"ipa={os.path.join(args.ipa_dir, ipas[0])}")
    print(f"Passed on {runner}: {result['html_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
