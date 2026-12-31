"""Test-only temporary directories with inherited permissions on Windows."""
import shutil
from pathlib import Path
from uuid import uuid4


class TemporaryDirectory:
    def __init__(self):
        self.name = str(Path.cwd() / (".test-" + uuid4().hex))
        Path(self.name).mkdir()

    def cleanup(self):
        if Path(self.name).is_dir():
            shutil.rmtree(self.name)

    def __enter__(self):
        return self.name

    def __exit__(self, *exc):
        self.cleanup()
