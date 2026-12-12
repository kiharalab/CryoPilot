from __future__ import annotations

import io
import json
import os
import stat
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gemmi

import cryozeta_local
from cryozeta_client import CryoZetaError
from cryozeta_local import (
    ColabFoldClient,
    LocalCryoZetaClient,
    acquire_gpu,
    build_msas,
    check_installation,
    collect_entities,
    run_job,
)
from tools import _authenticated_cryozeta_client, _wait_for_cryozeta_success

A = "MKTAYIAKQR"
B = "GSHMLEDPVV"


def colabfold_a3m(blocks):
    """ColabFold's layout: one NUL-separated block per query, each starting with it."""
    chunks = []
    for number, (query, rows) in blocks.items():
        lines = [f">{number}", query] + [line for header, seq in rows for line in (f">{header}", seq)]
        chunks.append("\n".join(lines) + "\n")
    return "\x00".join(chunks) + "\x00"


class FakeColabFold:
    base_url = "https://msa.test"

    def __init__(self):
        self.calls = []

    def search(self, sequences):
        self.calls.append(tuple(sequences))
        uniref = {101 + i: (seq, [(f"UniRef100_U{i}\t99\t0.9", seq)]) for i, seq in enumerate(sequences)}
        env = {101 + i: (seq, [(f"MGYP{i}\t50\t0.4", seq)]) for i, seq in enumerate(sequences)}
        return {"uniref.a3m": colabfold_a3m(uniref), "bfd.mgnify30.metaeuk30.smag30.a3m": colabfold_a3m(env)}


def read_a3m(path):
    lines = Path(path).read_text().splitlines()
    return list(zip(lines[0::2], lines[1::2]))


def write_cif(path, chains=("A",)):
    structure = gemmi.Structure()
    model = gemmi.Model(1)
    for name in chains:
        chain = gemmi.Chain(name)
        residue = gemmi.Residue()
        residue.name, residue.seqid = "ALA", gemmi.SeqId(1, " ")
        atom = gemmi.Atom()
        atom.name, atom.element, atom.pos = "CA", gemmi.Element("C"), gemmi.Position(1, 2, 3)
        residue.add_atom(atom)
        chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    structure.make_mmcif_document().write_file(str(path))


FAKE_SCRIPT = """#!/bin/bash
# Stands in for CryoZeta's inference_demo.sh: records its arguments, writes five samples.
echo "$@" > "$PWD/args.txt"
while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift 2;; *) shift;; esac; done
mkdir -p "$out/target/CryoZeta-Final"
for i in 0 1 2 3 4; do cp "{sample}" "$out/target/CryoZeta-Final/target_sample_$i.cif"; done
echo done
"""


class CryoZetaFixture(unittest.TestCase):
    """A fake CryoZeta installation, a map, a FASTA and fake GPUs."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.install = self.root / "CryoZeta"
        (self.install / "assets").mkdir(parents=True)
        (self.install / ".pixi" / "envs" / "default").mkdir(parents=True)
        for name in cryozeta_local.ASSETS:
            (self.install / "assets" / name).write_text("weights")
        sample = self.root / "sample.cif"
        write_cif(sample, ("A", "B"))
        for name in cryozeta_local.SCRIPTS:
            script = self.install / name
            script.write_text(FAKE_SCRIPT.replace("{sample}", str(sample)))
            script.chmod(script.stat().st_mode | stat.S_IEXEC)
        pixi = self.install / ".pixi" / "bin" / "pixi"
        pixi.parent.mkdir(parents=True)
        pixi.write_text("#!/bin/sh\necho pixi 0.84.2\n")
        pixi.chmod(0o755)
        self.map = self.root / "map.mrc"
        self.map.write_bytes(b"map")
        self.protein = self.root / "protein.fasta"
        self.protein.write_text(f">A1\n{A}\n>A2\n{A}\n>B1\n{B}*\n")
        self.jobs = self.root / "jobs"
        locks = patch.dict(os.environ, {"CRYOZETA_GPU_LOCKS": str(self.root / "gpu_locks")})
        locks.start()
        self.addCleanup(locks.stop)

    def gpus(self):
        return [{"index": 0, "name": "small", "memory_mb": 4000, "used_mb": 100},
                {"index": 1, "name": "big", "memory_mb": 98000, "used_mb": 2000}]


class LocalCryoZetaTests(CryoZetaFixture):
    def client(self, launched):
        return LocalCryoZetaClient(self.install, self.jobs, gpus=[1], msa_server="https://msa.test",
                                   launch=launched.append)

    def test_entities_group_copies_by_type(self):
        dna = self.root / "dna.fasta"
        dna.write_text(">d\nACGT\n")
        entities = collect_entities(self.protein, dna, None)
        self.assertEqual(entities, [{"type": "protein", "sequence": A, "count": 2},
                                    {"type": "protein", "sequence": B, "count": 1},
                                    {"type": "dna", "sequence": "ACGT", "count": 1}])
        dna.write_text(">d\nACGU\n")
        with self.assertRaisesRegex(CryoZetaError, "not DNA"):
            collect_entities(None, dna, None)

    def test_installation_check_names_what_is_missing(self):
        self.assertTrue(check_installation(self.install)["ok"])
        (self.install / "assets" / "cryozeta-v0.0.1.safetensors").unlink()
        check = check_installation(self.install)
        self.assertFalse(check["ok"])
        self.assertIn("download-assets", " ".join(check["problems"]))
        self.assertIn("Choose the folder", check_installation("")["problems"][0])

    def test_msas_follow_cryozetas_example_split_and_are_cached(self):
        fake = FakeColabFold()
        entities = [{"type": "protein", "sequence": A, "count": 2}, {"type": "protein", "sequence": B, "count": 1},
                    {"type": "dna", "sequence": "ACGT", "count": 1}, {"type": "rna", "sequence": "ACGU", "count": 1}]
        folders = build_msas(entities, self.root / "msa", self.root / "cache", fake, lambda message: None)
        self.assertIsNone(folders[2])
        self.assertEqual(read_a3m(Path(folders[1]) / "uniref100_hits.a3m"), [(">query", B), (">UniRef100_U1\t99\t0.9", B)])
        self.assertEqual(read_a3m(Path(folders[1]) / "mmseqs_other_hits.a3m"), [(">query", B), (">MGYP1\t50\t0.4", B)])
        self.assertEqual(read_a3m(Path(folders[3]) / "rnacentral.a3m"), [(">query", "ACGU")])
        self.assertEqual(fake.calls, [(A, B)])
        build_msas(entities, self.root / "msa2", self.root / "cache", fake, lambda message: None)
        self.assertEqual(len(fake.calls), 1)

    def test_an_incomplete_msa_result_is_not_cached(self):
        class Broken(FakeColabFold):
            def search(self, sequences):
                return {"uniref.a3m": colabfold_a3m({101: (A, [])})}

        entities = [{"type": "protein", "sequence": A, "count": 1}]
        with self.assertRaisesRegex(CryoZetaError, "bfd"):
            build_msas(entities, self.root / "msa", self.root / "cache", Broken(), lambda message: None)
        self.assertFalse(any((self.root / "cache").rglob("done")))

    def test_old_pixi_and_foreign_environments_are_reported(self):
        pixi = self.install / ".pixi" / "bin" / "pixi"
        pixi.write_text("#!/bin/sh\necho pixi 0.63.2\n")
        with patch.object(cryozeta_local.Path, "home", return_value=self.root / "nohome"), \
             patch.object(cryozeta_local.shutil, "which", return_value=None):
            problems = " ".join(check_installation(self.install)["problems"])
        self.assertIn("older than 0.84.2", problems)
        python = self.install / ".pixi" / "envs" / "default" / "bin" / "python"
        python.parent.mkdir(parents=True)
        other = 0x3E if cryozeta_local.platform.machine().lower() in ("arm64", "aarch64") else 0xB7
        python.write_bytes(b"\x7fELF" + bytes(14) + other.to_bytes(2, "little"))
        problems = " ".join(check_installation(self.install)["problems"])
        self.assertIn("not this computer", problems)

    def test_colabfold_client_retries_and_reads_archive(self):
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            data = b">101\nAAA\n"
            info = tarfile.TarInfo("uniref.a3m")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        class Response:
            def __init__(self, payload=None, content=b""):
                self.payload, self.content, self.ok, self.status_code = payload, content, True, 200

            def json(self):
                return self.payload

        replies = iter([Response({"status": "RATELIMIT"}), Response({"status": "PENDING", "id": "t1"}),
                        Response({"status": "RUNNING"}), Response({"status": "COMPLETE"}),
                        Response(content=archive.getvalue())])

        class Session:
            headers = {}
            calls = []

            def request(self, method, url, **kwargs):
                self.calls.append((method, url, kwargs.get("data")))
                return next(replies)

        session = Session()
        sleeps = []
        client = ColabFoldClient("https://msa.test/", session=session, sleep=sleeps.append, poll_seconds=5)
        files = client.search([A, B])
        self.assertEqual(files, {"uniref.a3m": ">101\nAAA\n"})
        self.assertEqual(session.calls[0][1], "https://msa.test/ticket/msa")
        self.assertEqual(session.calls[0][2], {"q": f">101\n{A}\n>102\n{B}\n", "mode": "env"})
        self.assertEqual(session.calls[-1][1], "https://msa.test/result/download/t1")
        self.assertEqual(sleeps, [60, 5, 5])
        self.assertTrue(session.headers["User-Agent"].startswith("CryoPilot/"))

    def test_gpu_choice_skips_small_locked_and_missing_gpus(self):
        locks = self.root / "locks"
        gpu, first = acquire_gpu([], locks, gpus=self.gpus)
        self.assertEqual(gpu, 1)
        sleeps, messages = [], []

        def sleep(seconds):
            sleeps.append(seconds)
            first.close()  # the other job finishes while this one waits

        gpu, second = acquire_gpu([1], locks, gpus=self.gpus, on_wait=messages.append, sleep=sleep)
        second.close()
        self.assertEqual((gpu, sleeps), (1, [60]))
        self.assertIn("runs another CryoZeta job", messages[0])
        with self.assertRaisesRegex(CryoZetaError, "not on this computer|None of the allowed"):
            acquire_gpu([5], locks, gpus=self.gpus)
        with self.assertRaisesRegex(CryoZetaError, "memory"):
            acquire_gpu([0], locks, gpus=self.gpus)

    def test_unified_memory_gpu_reports_and_uses_system_memory(self):
        reply = cryozeta_local.subprocess.CompletedProcess([], 0, stdout="0, NVIDIA GB10, [N/A], [N/A]\n", stderr="")
        with patch.object(cryozeta_local.subprocess, "run", return_value=reply):
            gpus = cryozeta_local.list_gpus(system_memory=lambda: (124_544, 119_682))
            unreadable = cryozeta_local.list_gpus(system_memory=lambda: None)
        self.assertEqual(gpus, [{"index": 0, "name": "NVIDIA GB10", "memory_mb": 124_544, "used_mb": 4_862, "unified": True}])
        self.assertEqual(unreadable[0]["memory_mb"], None)
        gpu, handle = acquire_gpu([], self.root / "locks", gpus=lambda: gpus)
        handle.close()
        self.assertEqual(gpu, 0)
        full = [{**gpus[0], "used_mb": 110_000}]
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            full[0]["used_mb"] = 4_862  # another job finished and gave its memory back

        gpu, handle = acquire_gpu([], self.root / "locks", gpus=lambda: [dict(full[0])], sleep=sleep)
        handle.close()
        self.assertEqual((gpu, sleeps), (0, [60]))

    def test_submit_run_status_and_download(self):
        launched = []
        client = self.client(launched)
        submitted = client.submit_job(map_path=self.map, contour_level=0.12, resolution=3.4, protein_fasta=self.protein)
        job_id = submitted["job_id"]
        self.assertRegex(job_id, r"^local-\d{8}-\d{6}-[0-9a-f]{6}$")
        self.assertEqual(launched, [self.jobs / job_id])
        self.assertEqual(client.job_status(job_id)["status"], "Queued")

        self.assertEqual(run_job(self.jobs / job_id, client=FakeColabFold(), gpus=self.gpus), 0)
        status = client.job_status(job_id)
        self.assertEqual((status["status"], status["result_ready"], status["gpu"]), ("Completed", True, 1))
        args = (self.jobs / job_id / "args.txt").read_text().split()
        self.assertEqual(args[:2], ["-g", "1"])
        payload = json.loads((self.jobs / job_id / "input.json").read_text())[0]
        self.assertEqual((payload["contour_level"], payload["resolution"]), (0.12, 3.4))
        self.assertTrue(payload["map_path"].endswith("input_map.mrc"))
        self.assertEqual([(s["proteinChain"]["sequence"], s["proteinChain"]["count"]) for s in payload["sequences"]],
                         [(A, 2), (B, 1)])

        output = self.root / "workspace" / "model.cif"
        client.download_result(job_id, output)
        merged = gemmi.read_structure(str(output))
        self.assertEqual([model.num for model in merged], [1, 2, 3, 4, 5])
        self.assertEqual(gemmi.cif.read(str(output))[0].name, f"CryoZeta_prediction_{job_id}")

    def test_failed_run_and_dead_runner_are_reported(self):
        launched = []
        client = self.client(launched)
        job_id = client.submit_job(map_path=self.map, contour_level=0.1, resolution=3, protein_fasta=self.protein)["job_id"]
        (self.install / "inference_demo.sh").write_text("#!/bin/bash\necho out of memory\nexit 3\n")
        self.assertEqual(run_job(self.jobs / job_id, client=FakeColabFold(), gpus=self.gpus), 1)
        status = client.job_status(job_id)
        self.assertEqual(status["status"], "Failed")
        self.assertIn("out of memory", status["message"])

        other = client.submit_job(map_path=self.map, contour_level=0.1, resolution=3, protein_fasta=self.protein)["job_id"]
        cryozeta_local.Job(self.jobs / other).update(status="Running", pid=2 ** 22 + 12345, host=cryozeta_local.socket.gethostname())
        self.assertEqual(client.job_status(other)["status"], "Failed")
        with self.assertRaisesRegex(CryoZetaError, "not finished"):
            client.download_result(other, self.root / "x.cif")

    def test_submit_refuses_when_install_is_not_ready(self):
        client = LocalCryoZetaClient(self.root / "nowhere", self.jobs, launch=lambda folder: None)
        with self.assertRaisesRegex(CryoZetaError, "not ready"):
            client.submit_job(map_path=self.map, contour_level=0.1, resolution=3, protein_fasta=self.protein)


class ToolRoutingTests(unittest.TestCase):
    def test_existing_jobs_follow_their_id_and_new_jobs_the_setting(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"CRYOZETA_LOCAL_JOBS": folder, "CRYOZETA_MODE": ""}):
            self.assertIsInstance(_authenticated_cryozeta_client("local-20261130-120000-abcdef"), LocalCryoZetaClient)
            with patch.dict(os.environ, {"CRYOZETA_MODE": "local", "CRYOZETA_LOCAL_PATH": folder}):
                with self.assertRaisesRegex(CryoZetaError, "Local CryoZeta is not ready"):
                    _authenticated_cryozeta_client()

    def test_local_jobs_poll_every_five_minutes_without_signing_in(self):
        class Client:
            def __init__(self):
                self.states = iter([{"status": "Running", "message": "Waiting for a free GPU", "result_ready": False},
                                    {"status": "Completed", "result_ready": True}])

            def sign_in(self, secrets):
                raise AssertionError("a local job needs no sign-in")

            def job_status(self, job_id):
                return {"job_id": job_id, **next(self.states)}

            def result_metadata(self, job_id):
                return {"ok": True, "result_url": "/r.cif"}

        sleeps = []
        result = _wait_for_cryozeta_success(Client(), "local-20261130-120000-abcdef", sleeper=sleeps.append)
        self.assertEqual((sleeps, result["status"]), ([300.0], "Completed"))

    def test_the_runner_starts_without_credentials(self):
        launched = {}

        def fake_popen(command, **kwargs):
            launched.update(kwargs)

        with tempfile.TemporaryDirectory() as folder, \
                patch.dict(os.environ, {"CRYOZETA_PASSWORD": "do-not-pass", "OPENAI_API_KEY": "do-not-pass"}), \
                patch.object(cryozeta_local.subprocess, "Popen", side_effect=fake_popen):
            (Path(folder) / "runner.log").touch()
            LocalCryoZetaClient._launch(Path(folder))
        self.assertTrue(launched["start_new_session"])
        self.assertNotIn("CRYOZETA_PASSWORD", launched["env"])
        self.assertNotIn("OPENAI_API_KEY", launched["env"])

if __name__ == "__main__":
    unittest.main()
