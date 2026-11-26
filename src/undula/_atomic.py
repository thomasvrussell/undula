"""Publish one complete artifact without exposing a partially written final file.

The temporary file lives beside its destination, so replacement is a same-filesystem
rename. This protects an individual publication, not an entire output directory or
against arbitrary storage failure. A killed process may leave an ignored temporary
file. The workflow checkpoints only artifacts whose publication has completed.
"""

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def _umask():
    """The process umask (it can only be read by setting it)."""
    mask = os.umask(0)
    os.umask(mask)
    return mask


@contextmanager
def atomic_path(path):
    """Yield a private temporary path and atomically publish it on success.

    Writers must close their handles before leaving the context. NumPy writers
    should receive an open binary handle so they do not append an extension to
    the temporary filename. Temporary names end in ``.tmp`` and are excluded
    from the product reader's FITS glob. Only this context's temporary file is
    removed on failure; an existing published destination is preserved.
    """
    destination = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.' + destination.name + '.',
                                     suffix='.tmp', dir=destination.parent)
    os.close(fd)
    try:
        yield Path(temporary)
        with open(temporary, 'rb') as handle:
            os.fsync(handle.fileno())
        # mkstemp creates the file with mode 0600: give the published file
        # the mode an ordinary open() would have given it under the process
        # umask, so that a group that can read the directory can read the
        # product
        os.chmod(temporary, 0o666 & ~_umask())
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
