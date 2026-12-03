"""Tests for the RELION job runner. Jobs here are small shell commands."""

import contextlib
import json
import os
import stat
import time

import pytest

import relion_runner as runner


def wait_for(path, statuses=runner.TERMINAL_STATUSES, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = runner.job_state(path)
        if state["status"] in statuses:
            return state
        time.sleep(0.1)
    raise AssertionError(f"job still {runner.job_state(path)['status']}")


def start(root, job_type, commands, setup="", debris=()):
    job_id, path = runner.new_job_dir(root, job_type)
    record = {"id": job_id, "type": job_type}
    record.update(runner.start_job(root, path, commands, setup, debris))
    runner.write_record(path, record)
    return job_id, path


def test_settings_from_the_environment():
    assert runner.enabled({"CRYOPILOT_RELION": "1"}) and not runner.enabled({"CRYOPILOT_RELION": "0"}) and not runner.enabled({})
    settings = runner.settings_from_env(
        {"CRYOPILOT_RELION_SETUP": " module load relion ", "CRYOPILOT_RELION_DIR": "/scratch/r", "CRYOPILOT_RELION_GPUS": "1, 0,1"}
    )
    assert settings == {"setup": "module load relion", "workdir": "/scratch/r", "gpus": [1, 0], "mpirun": "mpirun"}
    assert runner.parse_gpu_list([2, "3"]) == [2, 3] and runner.parse_gpu_list("") == []
    with pytest.raises(ValueError, match="whole numbers"):
        runner.parse_gpu_list("0,a")


def test_job_numbers_are_unique_across_job_types(tmp_path):
    first, first_path = runner.new_job_dir(tmp_path, "Export")
    second, second_path = runner.new_job_dir(tmp_path, "Refine3D")
    third, _ = runner.new_job_dir(tmp_path, "Export")
    # A folder is a job once it has a record.
    assert runner.list_job_dirs(tmp_path) == []
    runner.write_record(first_path, {"id": first})
    runner.write_record(second_path, {"id": second})
    assert (first, second, third) == ("Export/job001", "Refine3D/job002", "Export/job003")
    assert first_path == tmp_path / "Export" / "job001" and first_path.is_dir()
    assert [job_id for job_id, _ in runner.list_job_dirs(tmp_path)] == [first, second]
    assert runner.job_dir(tmp_path, "Refine3D/job002") == tmp_path / "Refine3D" / "job002"
    for bad in ("../x/job001", "Refine3D", "Refine3D/job1", "/abs/job001", third):
        with pytest.raises(runner.RelionError):
            runner.job_dir(tmp_path, bad)
    with pytest.raises(runner.RelionError):
        runner.new_job_dir(tmp_path, "bad type")


def test_a_job_runs_its_commands_in_the_relion_folder(tmp_path):
    job_id, path = start(
        tmp_path,
        "Custom",
        [["sh", "-c", "pwd; echo \"$GREETING world\" > " + "Custom/job001/out.txt"], ["echo", "second step"]],
        setup="export GREETING=hello",
    )
    assert runner.job_state(path)["status"] in ("running", "completed")
    state = wait_for(path)
    assert state == {"status": "completed", "exit_code": 0, "elapsed_s": state["elapsed_s"]}
    assert (path / "out.txt").read_text().strip() == "hello world"
    log = runner.tail(path / runner.JOB_STDOUT)
    assert str(tmp_path.resolve()) in os.path.realpath(log.splitlines()[1]) or str(tmp_path) in log
    assert "second step" in log
    script = (path / runner.JOB_SCRIPT).read_text()
    assert "export GREETING=hello" in script and "echo 'second step'" in script.replace('"', "'")


def test_a_failed_command_stops_the_job(tmp_path):
    _, path = start(tmp_path, "Custom", [["sh", "-c", "echo broken >&2; exit 3"], ["touch", "never"]])
    state = wait_for(path)
    assert state["status"] == "failed" and state["exit_code"] == 3
    assert not (tmp_path / "never").exists()
    assert "broken" in runner.tail(path / runner.JOB_STDERR)


def test_a_failed_setup_command_fails_the_job(tmp_path):
    _, path = start(tmp_path, "Custom", [["touch", "never"]], setup="module_that_does_not_exist load relion")
    state = wait_for(path)
    assert state["status"] == "failed"
    assert not (tmp_path / "never").exists()


def test_a_job_removes_its_intermediate_files(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "DEBRIS_SWEEP_SECONDS", 0.2)
    # The program writes the files of iterations 1 and 2, lists its folder later, then writes iteration 3.
    program = (
        'cd "$0" && touch run_it001_half1_class001_external_reconstruct_weight.mrc run_it001_half1_class001.mrc '
        "run_it002_half1_class001_external_reconstruct_weight.mrc run_class001_external_reconstruct_weight.mrc "
        "&& sleep 1.5 && ls > during.txt && touch run_it003_half1_class001_external_reconstruct_weight.mrc"
    )
    job_id, path = runner.new_job_dir(tmp_path, "Refine3D")
    record = {"id": job_id, "type": "Refine3D"}
    record.update(runner.start_job(tmp_path, path, [["sh", "-c", program, str(path)]], "", ["*_external_reconstruct_weight.mrc"]))
    runner.write_record(path, record)
    assert wait_for(path)["status"] == "completed"
    during = (path / "during.txt").read_text().split()
    assert "run_it001_half1_class001_external_reconstruct_weight.mrc" not in during
    assert "run_it002_half1_class001_external_reconstruct_weight.mrc" in during
    assert "run_class001_external_reconstruct_weight.mrc" in during
    assert sorted(file.name for file in path.glob("*.mrc")) == ["run_it001_half1_class001.mrc"]
    # Nothing of the job stays behind: collect the finished script, then look for its process group.
    with contextlib.suppress(ChildProcessError):
        os.waitpid(record["pid"], 0)
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            os.killpg(record["pid"], 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("a process of the job is still there")


def test_remove_debris_after_a_stopped_job(tmp_path):
    (tmp_path / "run_it001_half1_class001_external_reconstruct_weight.mrc").write_bytes(b"0" * 7)
    (tmp_path / "run_it001_half1_class001.mrc").write_bytes(b"0" * 7)
    assert runner.remove_debris(tmp_path, ["*_external_reconstruct_weight.mrc"]) == 7
    assert [file.name for file in tmp_path.iterdir()] == ["run_it001_half1_class001.mrc"]


def test_kill_stops_the_job_and_its_children(tmp_path):
    _, path = start(tmp_path, "Custom", [["sh", "-c", "sleep 120 & wait"]])
    assert wait_for(path, statuses=("running",))["status"] == "running"
    assert runner.kill_job(path)
    state = runner.job_state(path)
    assert state["status"] == "killed"
    record = runner.read_record(path)
    with pytest.raises(ProcessLookupError):
        os.killpg(record["pid"], 0)


def test_a_job_whose_process_vanished_is_failed(tmp_path):
    job_id, path = runner.new_job_dir(tmp_path, "Custom")
    runner.write_record(path, {"id": job_id})
    assert runner.job_state(path)["status"] == "building"
    runner.write_record(path, {"id": job_id, "pid": 2**22 + 12345, "pid_start": "x", "started_at": time.time()})
    assert runner.job_state(path)["status"] == "failed"


def test_choose_gpus_takes_the_ones_with_most_free_memory():
    gpus = [
        {"index": 0, "name": "A", "memory_total_mb": 48000, "memory_free_mb": 2000},
        {"index": 1, "name": "A", "memory_total_mb": 48000, "memory_free_mb": 47000},
        {"index": 2, "name": "A", "memory_total_mb": 48000, "memory_free_mb": 30000},
        {"index": 3, "name": "A", "memory_total_mb": 48000, "memory_free_mb": 46000},
    ]
    assert runner.choose_gpus(2, gpus=gpus) == [1, 3]
    assert runner.choose_gpus(1, gpus=gpus, allowed=[0, 2]) == [2]
    assert runner.choose_gpus(1, gpus=gpus, busy=[1]) == [3]
    assert runner.choose_gpus(0, gpus=gpus) == []
    with pytest.raises(runner.RelionError, match="GPU 0: 2000 MB free"):
        runner.choose_gpus(4, gpus=gpus)
    with pytest.raises(runner.RelionError, match="No NVIDIA GPU"):
        runner.choose_gpus(1, gpus=[])


def fake_programs(folder, names, version="5.0.1"):
    folder.mkdir()
    for name in names:
        script = folder / name
        script.write_text(f"#!/bin/sh\necho 'RELION version: {version}-commit-abc'\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return f"export PATH={folder}:$PATH"


def test_check_installation_finds_the_programs_after_the_setup_command(tmp_path):
    setup = fake_programs(tmp_path / "bin", [*runner.REQUIRED_PROGRAMS, "relion_refine_mpi", "relion_python_blush", "mpirun"])
    found = runner.check_installation(setup)
    assert found["ok"] and found["error"] == ""
    assert found["version"] == "5.0.1-commit-abc"
    assert found["blush"] and found["mpi"]
    assert found["programs"]["relion_refine"] == str(tmp_path / "bin" / "relion_refine")
    assert found["programs"]["relion_motion_refine"] is None


def test_check_installation_reports_what_is_wrong(tmp_path):
    setup = fake_programs(tmp_path / "bin", ["relion_refine"])
    found = runner.check_installation(setup)
    assert not found["ok"] and "relion_reconstruct" in found["missing"]
    assert "after the setup command" in found["error"]
    assert not found["blush"] and not found["mpi"]

    found = runner.check_installation("module_that_does_not_exist load relion")
    assert not found["ok"] and found["error"].startswith("The setup command failed")


def test_records_are_json(tmp_path):
    _, path = runner.new_job_dir(tmp_path, "Custom")
    runner.write_record(path, {"id": "Custom/job001", "params": {"a": 1}})
    assert json.loads((path / runner.JOB_RECORD).read_text())["params"] == {"a": 1}
    assert runner.read_record(path)["id"] == "Custom/job001"
