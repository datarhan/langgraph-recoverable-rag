"""A file that is created or replaced in the run folder is on disk, name included, before the
head next to the key is moved on.

The head was fsynced with its folder, but run.json (replaced through a rename) and a new
decisions.jsonl were not: after a power cut the head could name a run.json or a record
whose directory entry never reached the disk, and the resume would refuse a legitimate run
as a rollback (exit 5). The run folder is now fsynced after either.
"""
import os
import stat

import pytest

from conftest import new_signed_run
from ragdemo import jsonl, manifest


@pytest.fixture
def synced_folders(monkeypatch):
    """(device, inode) of every folder that was fsynced."""
    found, real = [], os.fsync

    def fsync(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            found.append((info.st_dev, info.st_ino))
        return real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    return found


def identity(path):
    info = os.stat(path)
    return info.st_dev, info.st_ino


def test_creating_a_jsonl_file_fsyncs_its_folder(tmp_path, synced_folders):
    jsonl.append_line(tmp_path / "decisions.jsonl", {"a": 1})
    assert identity(tmp_path) in synced_folders
    synced_folders.clear()
    jsonl.append_line(tmp_path / "decisions.jsonl", {"a": 2})  # the name is on disk already
    assert identity(tmp_path) not in synced_folders


def test_saving_run_json_fsyncs_the_run_folder(tmp_path, synced_folders):
    run = new_signed_run(tmp_path / "run")
    stored = {"run_id": run.run_id, "instance": run.instance, "mac": "0" * 64}
    synced_folders.clear()
    manifest.save(tmp_path / "run", stored, run)
    assert identity(tmp_path / "run") in synced_folders
