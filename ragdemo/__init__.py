"""Recoverable multi-agent RAG demo on LangGraph. See README.md."""
import os

# One thread per process for the linear algebra under numpy. The vectors here are small,
# so extra threads add nothing, and in a container with a CPU quota every process would
# start one thread per host core and they would all wait for the same two. This must
# run before numpy is imported; a value set by the caller is kept.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

__version__ = "0.2.0"
