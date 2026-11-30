"""Errors the command line turns into an exit code and one line on stderr."""


class UsageError(Exception):
    """Exit 2: the command cannot do what was asked with this folder or these flags."""


class DamagedRun(Exception):
    """Exit 5: a file of the run folder is damaged in a way the program will not repair."""
