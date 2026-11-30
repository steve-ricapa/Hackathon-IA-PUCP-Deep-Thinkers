"""Reuse the platform's process high-water mark without importing the fit CLI."""
import sys


def peak_mib():
    if sys.platform=='win32':
        import psutil
        return psutil.Process().memory_info().peak_wset/2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)
