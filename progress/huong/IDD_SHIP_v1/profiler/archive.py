"""Read-only streaming access to ZIP / tar(.gz) archives. Nothing is extracted to disk."""
from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path, PurePosixPath


class ArchiveError(Exception):
    pass


def is_safe_name(name: str) -> bool:
    if not name or name.startswith('/') or '\\' in name or ':' in name.split('/')[0]:
        return False
    return '..' not in PurePosixPath(name).parts


def iter_members(path, want=None):
    """Yield (name, size, data, safe) for every regular file, in archive order.

    data is bytes only when the member is safe and want(name) is true; otherwise None.
    A tar.gz is read in a single sequential pass.
    """
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                safe = is_safe_name(info.filename)
                data = z.read(info) if safe and want and want(info.filename) else None
                yield info.filename, info.file_size, data, safe
        return
    try:
        tf = tarfile.open(path, mode='r|*')
    except (tarfile.TarError, OSError) as e:
        raise ArchiveError(f'cannot open archive {path}: {e}') from e
    try:
        with tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name[2:] if m.name.startswith('./') else m.name
                safe = is_safe_name(name)
                data = None
                if safe and want and want(name):
                    f = tf.extractfile(m)
                    data = f.read() if f else None
                yield name, m.size, data, safe
    except (tarfile.TarError, EOFError, OSError) as e:
        raise ArchiveError(f'error reading archive {path}: {e}') from e
