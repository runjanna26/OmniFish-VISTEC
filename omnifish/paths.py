"""File-system helpers that also work on Windows.

Windows limits ordinary paths to 260 characters. A project inside OneDrive
(C:\\Users\\<name>\\OneDrive - <organisation>\\...) plus long recording names easily goes past that,
and then files cannot be created. The \\\\?\\ prefix lifts the limit. Windows also often keeps a
just-written file open for a moment (OneDrive, antivirus, search indexer), which makes renaming it fail.
"""
import ntpath
import os
import time

WINDOWS = os.name == 'nt'
LONG_PATH_FROM = 240      # add the prefix a bit before the limit (Windows adds its own suffixes)


def long_path_nt(path):
    """Windows form of long_path (pure string handling, testable anywhere)."""
    path = ntpath.normpath(path)
    if path.startswith('\\\\?\\') or len(path) < LONG_PATH_FROM:
        return path
    if path.startswith('\\\\'):                    # network share \\server\share\...
        return '\\\\?\\UNC\\' + path[2:]
    return '\\\\?\\' + path


def long_path(path):
    """A path that may be longer than 260 characters on Windows; unchanged elsewhere."""
    if not WINDOWS:
        return path
    return long_path_nt(os.path.abspath(path))


def short_path(path):
    """The \\\\?\\ prefix removed again, for messages and for comparing paths."""
    if path.startswith('\\\\?\\UNC\\'):
        return '\\\\' + path[8:]
    if path.startswith('\\\\?\\'):
        return path[4:]
    return path


def replace_file(source, destination, attempts=20):
    """os.replace, retried for ~2 s while Windows keeps either file locked."""
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1)


def files_ending(folder, suffix):
    """Sorted files in folder whose name ends with suffix (no glob: [ ] or ? in a path are no wildcards)."""
    try:
        names = os.listdir(long_path(folder))
    except OSError:
        return []
    return sorted(os.path.join(folder, n) for n in names if n.lower().endswith(suffix.lower()))
