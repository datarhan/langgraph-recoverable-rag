"""The head of a run: a small file next to the approval key that says how far the run got.

run.json and decisions.jsonl are signed (manifest.py, decisions.py), so nobody without the
key can change what they say. A signature does not show that a file is the latest one,
though: an older signed run.json, or decisions.jsonl with its last records cut off (a
rejection, say), still verifies. So every run keeps a head outside the run folder, at
<key folder>/runs/<instance>.json:

    {"v": 1, "run_id": "run-...", "instance": "<32 hex>", "folder": "/where/it/started",
     "run_json_mac": "<MAC of the run.json saved last>", "decisions": 61,
     "last_decision_mac": "<MAC of record 61>"}

`instance` is random, made when the run starts and stored in run.json. It tells apart two
runs started with the same inputs, which share run_id. A resume refuses (exit 5) when
run.json is not the version the head names, or decisions.jsonl does not end where the head
says.

Each update writes the run folder first and the head second. A crash in between leaves the
head exactly one step behind: run.json one version ahead (its previous_mac is the MAC the
head holds), or decisions.jsonl one valid record longer (that record follows the one the
head names). A resume accepts that lag, and only that, and brings the head up to date once
every check has passed. If writing the head fails, the next record waits until the head has
caught up, so the lag never grows past one step.

A run is tied to the machine and the key it was started with. Resumed somewhere else, or
with another key file, it finds no head and is refused (exit 2). A copy of a run folder on
the same machine shares the head of the original, so the copy resumed second is refused as
a rollback (exit 5).
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

from ragdemo.approval_key import KEY_FILE_ENV, check_private, read_private, write_private
from ragdemo.errors import DamagedRun, UsageError

VERSION = 1
HEADS_FOLDER = "runs"
_FIELDS = {"v": int, "run_id": str, "instance": str, "folder": str, "run_json_mac": str, "decisions": int,
           "last_decision_mac": str}
_MAX_BYTES = 64 * 1024
LABEL = "run head"


def head_file(key_path: Path, instance: str) -> Path:
    return Path(key_path).parent / HEADS_FOLDER / f"{instance}.json"


class RunHead:
    def __init__(self, path: Path, fields: dict):
        self.path, self.fields = path, fields
        self.stale = False  # behind the files by the one step a crash can leave

    @classmethod
    def create(cls, key_path: Path, stored: dict, folder: Path) -> "RunHead":
        path = head_file(key_path, stored["instance"])
        if not os.path.lexists(path.parent):
            path.parent.mkdir(mode=0o700)
        check_private(path.parent, directory=True, label=LABEL)
        head = cls(path, {"v": VERSION, "run_id": stored["run_id"], "instance": stored["instance"],
                          "folder": str(Path(folder).resolve()), "run_json_mac": stored["mac"],
                          "decisions": 0, "last_decision_mac": ""})
        head._write()
        return head

    @classmethod
    def load(cls, key_path: Path, stored: dict, run_json: Path) -> "RunHead":
        """The head of the run described by `stored`, checked against it. Reads only."""
        path = head_file(key_path, stored["instance"])
        if not os.path.lexists(path):
            raise UsageError(f"this run has no head at {path}. A run keeps its head next to the approval key "
                             f"({KEY_FILE_ENV}) on the machine it was started on, and can only be resumed "
                             "there, with that key. Start a new run in another --dir")
        check_private(path.parent, directory=True, label=LABEL)
        check_private(path, directory=False, label=LABEL)
        data = read_private(path, LABEL, _MAX_BYTES)
        try:
            fields = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            fields = None
        if (not isinstance(fields, dict) or set(fields) != set(_FIELDS) or fields["v"] != VERSION
                or any(type(fields[name]) is not kind for name, kind in _FIELDS.items())):
            raise DamagedRun(f"the run head {path} is not one this version of ragdemo writes. Nothing was "
                             "changed; the run cannot be checked against it")
        if (fields["run_id"], fields["instance"]) != (stored["run_id"], stored["instance"]):
            raise DamagedRun(f"the run head {path} belongs to another run. Nothing was changed")
        head = cls(path, fields)
        head._check_run_json(stored, run_json)
        return head

    def _check_run_json(self, stored: dict, run_json: Path) -> None:
        if stored["mac"] == self.fields["run_json_mac"]:
            return
        if stored["previous_mac"] == self.fields["run_json_mac"]:
            self.fields["run_json_mac"] = stored["mac"]  # killed after run.json was saved, before the head
            self.stale = True
            return
        raise DamagedRun(f"{run_json} is not the version this run saved last (its head {self.path} names "
                         "another): an older copy was put back, or another run's file. It releases nothing "
                         "and the run is stopped. Nothing was changed")

    def check_decisions(self, count: int, last_mac: str, last_prev: str, path: Path) -> None:
        """`count` complete records ending in `last_mac`, whose last record follows `last_prev`."""
        known, last = self.fields["decisions"], self.fields["last_decision_mac"]
        if (count, last_mac) == (known, last):
            return
        if count == known + 1 and last_prev == last:
            self.fields.update(decisions=count, last_decision_mac=last_mac)  # killed before the head
            self.stale = True
            return
        if count < known:
            problem = (f"holds {count} records, but this run wrote {known}: records were removed from its end, "
                       "or the folder is an older copy")
        elif count == known:
            problem = f"ends in a record other than the one this run wrote last (record {known})"
        else:
            problem = f"holds {count} records, but this run wrote {known}"
        raise DamagedRun(f"{path} {problem}. It releases nothing and the run is stopped. Nothing was changed; "
                         "the run cannot go on from this file")

    @property
    def decisions(self) -> int:
        return self.fields["decisions"]

    @property
    def last_decision_mac(self) -> str:
        return self.fields["last_decision_mac"]

    def repair(self) -> None:
        """Bring a head that a crash left one step behind up to date. Call it once every check
        before a resume has passed."""
        if self.stale:
            self._write()

    def set_run_json(self, mac: str) -> None:
        self.fields["run_json_mac"] = mac
        self.stale = True
        self._write()

    def set_decisions(self, count: int, last_mac: str) -> None:
        """Called before and after every record is appended: before, it writes only a head that
        an earlier failed write left behind."""
        if (count, last_mac) != (self.fields["decisions"], self.fields["last_decision_mac"]) or self.stale:
            self.fields.update(decisions=count, last_decision_mac=last_mac)
            self.stale = True
            self._write()

    def _write(self) -> None:
        """`stale` stays True if this fails, so the next call writes the head again."""
        write_private(self.path, (json.dumps(self.fields, indent=2) + "\n").encode())
        self.stale = False


@dataclass(frozen=True)
class SignedRun:
    """A batch run as the code that signs and checks its files sees it."""
    run_id: str
    instance: str
    key: bytes
    key_path: Path
    head: RunHead
