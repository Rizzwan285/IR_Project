"""CPU thread settings shared by the app, the benchmark and the experiments.

PyTorch (question encoding) and OpenBLAS (the 57,638 x 384 matrix product) each start a thread pool sized to
the machine. Used one after the other on every Dense query, the two pools compete for the same cores; on the
project laptop that made a Dense query take about 90 ms instead of about 20 ms. Limiting BLAS to one thread
(a single matrix-vector product does not benefit from more) and PyTorch to at most four removes the contention.
The limits change speed only, not which passages are retrieved.
"""
import os

_configured = None


def configure_threads(torch_threads=None):
    """Apply the limits once per process and return them (recorded in experiment outputs)."""
    global _configured
    if _configured is not None:
        return _configured
    torch_threads = torch_threads or min(4, os.cpu_count() or 1)
    settings = {"blas_threads": 1, "torch_threads": torch_threads}
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1, user_api="blas")
    except Exception:  # threadpoolctl missing or no BLAS found: leave defaults, still functional
        settings["blas_threads"] = "default"
    try:
        import torch
        torch.set_num_threads(torch_threads)
    except Exception:
        settings["torch_threads"] = "default"
    _configured = settings
    return settings
