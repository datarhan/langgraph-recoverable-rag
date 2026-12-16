"""The README's reference tables list what the code does: every trace event it emits and
every exit code a batch run can end with, no more and no fewer."""
import re

from conftest import REPO

README = (REPO / "README.md").read_text()
# tracer.emit("name", ...), self._trace("name", ...), _trace_if_possible(tracer, "name", ...),
# and emit("a" if flag else "b", ...)
EMIT = re.compile(r"""(?:\.emit|\b_trace|\b_trace_if_possible)\((?:[\w\[\]"']+, )?"([a-z_]+)"(?: if \w+ else "([a-z_]+)")?""")


def section(heading: str, level: str) -> str:
    return README.split(f"{level} {heading}\n", 1)[1].split(f"\n{level} ", 1)[0]


def test_the_trace_event_table_lists_exactly_the_events_the_code_emits():
    emitted = set()
    for path in (REPO / "ragdemo").rglob("*.py"):
        for match in EMIT.finditer(path.read_text()):
            emitted |= {name for name in match.groups() if name}
    documented = set(re.findall(r"^\| `([a-z_]+)` \|", section("Trace events", "##"), re.M))
    assert len(emitted) > 25  # the pattern still finds the calls
    assert sorted(emitted - documented) == [] and sorted(documented - emitted) == []


def test_the_run_exit_code_table_lists_exactly_the_codes_the_code_defines():
    from ragdemo import cli, outbox, runner

    defined = {value for module in (cli, runner) for name, value in vars(module).items()
               if name.startswith("EXIT_")} | {outbox.CRASH_EXIT_CODE}
    documented = {int(code) for code in re.findall(r"^\| (\d+) \|", section("`run`", "###"), re.M)}
    assert documented == defined == {0, 1, 2, 3, 4, 5, 6, 70}
