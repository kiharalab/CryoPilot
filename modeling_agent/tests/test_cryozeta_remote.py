"""CryoZeta over SSH. The fake ssh runs each remote command with sh on this computer,
so the quoting, the runner sent on stdin and the job protocol are the real ones;
only `start` runs the job in this process, with a fake MSA server and fake GPUs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import gemmi

import cryozeta_local
import cryozeta_remote
from cryozeta_client import CryoZetaError
from cryozeta_remote import SSH, RemoteCryoZetaClient, SSHUnreachable, validate_host
from test_cryozeta_local import CryoZetaFixture, FakeColabFold
from tools import _authenticated_cryozeta_client


class FakeSSH(SSH):
    """ssh that runs the remote command string with sh here, in a scratch home."""

    def __init__(self, host, home, on_start):
        self.calls = []
        self.envs = []
        self.home = home
        self.on_start = on_start
        self.offline = False
        super().__init__(host, run=self.fake_run)

    def fake_run(self, command, **kwargs):
        self.calls.append(command)
        if self.offline:
            return subprocess.CompletedProcess(command, 255, b"", b"ssh: connect to host gpu-box port 22: No route to host\n")
        remote = command[-1]
        if " start " in remote:
            folder = Path(remote.rsplit(" ", 1)[-1].strip("'"))
            self.on_start(folder)
            return subprocess.CompletedProcess(command, 0, b'CRYOPILOT-JSON {"ok": true, "pid": 1}\n', b"")
        self.envs.append(kwargs.pop("env", None))
        env = {**os.environ, "HOME": str(self.home), "CRYOZETA_GPU_LOCKS": str(self.home / "locks")}
        # A login script that talks must not confuse the client.
        return subprocess.run(["sh", "-c", f"echo 'Welcome to gpu-box'; {remote}"], env=env, cwd=self.home, **kwargs)


class NotFound(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_error(404)

    def log_message(self, *args):
        pass


class RemoteCryoZetaTests(CryoZetaFixture):
    """Reuses the local tests' fake CryoZeta installation (self.install, self.map, ...)."""

    def setUp(self):
        super().setUp()
        # The check asks the MSA server for anything; a 404 means it is reachable.
        server = ThreadingHTTPServer(("127.0.0.1", 0), NotFound)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.msa = f"http://127.0.0.1:{server.server_address[1]}"
        self.home = self.root / "remote_home"
        self.home.mkdir()
        self.records = self.root / "records"
        self.ssh = FakeSSH("gpu-box", self.home, lambda folder: cryozeta_local.run_job(
            folder, client=FakeColabFold(), gpus=self.gpus))

    def remote_client(self, **options):
        return RemoteCryoZetaClient("gpu-box", str(self.install), self.records, python=sys.executable,
                                    gpus=[1], msa_server=self.msa, ssh=self.ssh, **options)

    def test_submit_status_and_download_over_ssh(self):
        client = self.remote_client(workdir="~/cz")
        submitted = client.submit_job(map_path=self.map, contour_level=0.12, resolution=3.4, protein_fasta=self.protein)
        job_id = submitted["job_id"]
        self.assertRegex(job_id, r"^remote-\d{8}-\d{6}-[0-9a-f]{6}$")
        folder = self.home / "cz" / "jobs" / job_id
        state = json.loads((folder / "job.json").read_text())
        self.assertEqual((state["status"], state["gpu"], state["merge"]), ("Completed", 1, False))
        self.assertTrue((folder / "input_map.mrc").is_file())
        self.assertFalse((folder / cryozeta_local.RESULT_NAME).exists())  # merged where CryoPilot runs
        self.assertEqual(len(state["candidates"]), 5)
        # The runner is installed in the work folder, named by its digest.
        self.assertEqual(len(list((self.home / "cz" / "runner").glob("cryozeta_runner_*.py"))), 1)
        for command in self.ssh.calls:
            self.assertEqual(command[:4], ["ssh", "-T", "-e", "none"])
            self.assertIn("BatchMode=yes", command)
            self.assertEqual(command[-3:-1], ["--", "gpu-box"])

        status = client.job_status(job_id)
        self.assertEqual((status["status"], status["result_ready"], status["host"]), ("Completed", True, "gpu-box"))
        output = self.root / "workspace" / "model.cif"
        result = client.download_result(job_id, output)
        self.assertEqual(result["host"], "gpu-box")
        merged = gemmi.read_structure(str(output))
        self.assertEqual([model.num for model in merged], [1, 2, 3, 4, 5])
        self.assertEqual(gemmi.cif.read(str(output))[0].name, f"CryoZeta_prediction_{job_id}")
        self.assertTrue((self.records / job_id / "result" / "cryozeta.log").is_file())

        # Once the result is here, it needs no connection.
        self.ssh.offline = True
        self.assertTrue(client.job_status(job_id)["result_ready"])

    def test_an_unreachable_host_is_not_a_failed_job(self):
        client = self.remote_client()
        job_id = client.submit_job(map_path=self.map, contour_level=0.1, resolution=3, protein_fasta=self.protein)["job_id"]
        self.ssh.offline = True
        status = client.job_status(job_id)
        self.assertEqual((status["status"], status["result_ready"]), ("Unreachable", False))
        self.assertIn("No route to host", status["message"])
        self.assertIn("SSH key", status["message"])
        with self.assertRaises(SSHUnreachable):
            client.check()

    def test_failed_job_reports_the_runners_message(self):
        (self.install / "inference_demo.sh").write_text("#!/bin/bash\necho out of memory\nexit 3\n")
        client = self.remote_client()
        job_id = client.submit_job(map_path=self.map, contour_level=0.1, resolution=3, protein_fasta=self.protein)["job_id"]
        status = client.job_status(job_id)
        self.assertEqual(status["status"], "Failed")
        self.assertIn("out of memory", status["message"])
        with self.assertRaisesRegex(CryoZetaError, "not finished"):
            client.download_result(job_id, self.root / "x.cif")

    def test_check_reports_installation_problems_and_gpus(self):
        with patch.object(cryozeta_local, "list_gpus", return_value=[]):
            good = self.remote_client().check()
        self.assertTrue(good["ok"], good)
        bad = self.remote_client()
        bad.install_dir = str(self.root / "nowhere")
        result = bad.check()
        self.assertFalse(result["ok"])
        self.assertIn("is not a folder", result["problems"][0])
        with self.assertRaisesRegex(CryoZetaError, "not ready"):
            bad.submit_job(map_path=self.map, contour_level=0.1, resolution=3, protein_fasta=self.protein)

    def test_setup_command_runs_first_and_the_job_keeps_its_environment(self):
        client = self.remote_client(setup="export CRYOZETA_TEST_SETUP=yes")
        self.assertTrue(client.check()["ok"])
        self.assertTrue(all(command[-1].startswith("export CRYOZETA_TEST_SETUP=yes && ") for command in self.ssh.calls))
        job_id = client.submit_job(map_path=self.map, contour_level=0.1, resolution=3, protein_fasta=self.protein)["job_id"]
        self.ssh.calls.clear()
        client.setup = ""  # a later change of the setting does not change the job's own
        client.job_status(job_id)
        self.assertTrue(self.ssh.calls[-1][-1].startswith("export CRYOZETA_TEST_SETUP=yes && "))

    def test_check_reports_an_unreachable_msa_server(self):
        client = self.remote_client()
        client.msa_server = "http://127.0.0.1:9"  # discard port: nothing listens
        result = client.check()
        self.assertFalse(result["ok"])
        self.assertIn("cannot reach the MSA server", result["problems"][-1])

    def test_old_python_is_refused(self):
        old = self.root / "python2"
        old.write_text("#!/bin/sh\necho 'CRYOPILOT-JSON [2,7,18]'\n")
        old.chmod(0o755)
        client = self.remote_client()
        client.python = str(old)
        with self.assertRaisesRegex(CryoZetaError, "needs 3.9 or newer"):
            client.check()


class RunnerTests(unittest.TestCase):
    def test_runner_needs_only_the_standard_library(self):
        # -I -S: no site-packages and no folder of this repository on the path.
        with tempfile.TemporaryDirectory() as folder:
            completed = subprocess.run([sys.executable, "-I", "-S", "-", "check", folder],
                                       input=cryozeta_remote.runner_source(), capture_output=True, cwd=folder)
        self.assertEqual(completed.returncode, 0, completed.stderr.decode())
        line = completed.stdout.decode().strip().splitlines()[-1]
        self.assertTrue(line.startswith("CRYOPILOT-JSON "))
        self.assertFalse(json.loads(line.split(" ", 1)[1])["ok"])

    def test_receive_refuses_paths_outside_the_job_folder(self):
        import io
        import tarfile

        with tempfile.TemporaryDirectory() as folder:
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w") as archive:
                info = tarfile.TarInfo("../escape.txt")
                info.size = 1
                archive.addfile(info, io.BytesIO(b"x"))
            data.seek(0)
            with self.assertRaisesRegex(CryoZetaError, "Unexpected file"):
                cryozeta_local.serve_receive(folder, "remote-20261201-120000-abcdef", data)
            self.assertFalse((Path(folder) / "escape.txt").exists())

    def test_host_must_be_an_ssh_destination(self):
        for host in ("gpu-box", "me@gpu-box.lab.org", "ssh://me@gpu-box:2222"):
            self.assertEqual(validate_host(host), host)
        for host in ("", "-oProxyCommand=touch /tmp/x", "gpu box"):
            with self.assertRaises(CryoZetaError):
                validate_host(host)


class RemoteRoutingTests(unittest.TestCase):
    def test_remote_jobs_follow_their_id_and_new_jobs_the_setting(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"CRYOZETA_LOCAL_JOBS": folder, "CRYOZETA_MODE": ""}):
            self.assertIsInstance(_authenticated_cryozeta_client("remote-20261201-120000-abcdef"), RemoteCryoZetaClient)
            with patch.dict(os.environ, {"CRYOZETA_MODE": "remote", "CRYOZETA_REMOTE_HOST": ""}):
                with self.assertRaisesRegex(CryoZetaError, "SSH host"):
                    _authenticated_cryozeta_client()


class SSHCredentialTests(unittest.TestCase):
    def test_ssh_gets_the_agent_socket_from_secrets_and_no_other_credential(self):
        seen = {}

        def fake_run(command, **kwargs):
            seen.update(kwargs)
            return subprocess.CompletedProcess(command, 0, b'CRYOPILOT-JSON {"ok": true}\n', b"")

        with patch.dict(os.environ, {"CRYOZETA_REMOTE_HOST": "gpu-box", "OPENAI_API_KEY": "do-not-pass"}):
            os.environ.pop("SSH_AUTH_SOCK", None)
            client = RemoteCryoZetaClient.from_environment({"SSH_AUTH_SOCK": "/tmp/agent.sock", "CRYOZETA_PASSWORD": "x"})
        ssh = client.ssh()
        ssh._run = fake_run
        ssh.run(["true"])
        self.assertEqual(seen["env"]["SSH_AUTH_SOCK"], "/tmp/agent.sock")
        self.assertNotIn("OPENAI_API_KEY", seen["env"])
        self.assertNotIn("CRYOZETA_PASSWORD", seen["env"])
        self.assertEqual(client.ssh("other-box").env, ssh.env)

    def test_without_secrets_ssh_has_no_agent_socket(self):
        with patch.dict(os.environ, {"CRYOZETA_REMOTE_HOST": "gpu-box"}):
            client = RemoteCryoZetaClient.from_environment()
        self.assertNotIn("SSH_AUTH_SOCK", client.ssh().env)

    def test_a_stopped_ssh_call_ends_its_process_group(self):
        import signal
        import threading
        import time

        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        timer = threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        self.addCleanup(timer.cancel)
        ssh = SSH("gpu-box", env=dict(os.environ))
        ssh.command = lambda args, setup="": ["sh", "-c", "sleep 30"]
        started = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            ssh.run(["anything"], timeout=60)
        self.assertLess(time.monotonic() - started, 10)

if __name__ == "__main__":
    unittest.main()
