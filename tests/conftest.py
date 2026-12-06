"""Keep the tests away from the real bot's data.

load_config() reloads `.env` with override=True, which used to undo the DATA_DIR / token a test
had set: on the server, `pytest` then claimed real queued jobs from data/clipfarm.db and deleted
the download of the stream the worker was busy with. Here every test gets its own DATA_DIR, the
project's real `.env` is never loaded, and opening or deleting anything under the real data folder
fails the test instead of doing it.
"""

import shutil
from pathlib import Path

import dotenv
import pytest

from clipfarm import config as config_module
from clipfarm import db as dbm

ROOT = Path(__file__).resolve().parent.parent
REAL_ENV = ROOT / ".env"
REAL_DATA = ROOT / "data"

_real_load_dotenv = dotenv.load_dotenv
_real_db_init = dbm.Database.__init__
_real_rmtree = shutil.rmtree


def _is_real_data(path) -> bool:
    p = Path(path).resolve()
    return p == REAL_DATA or REAL_DATA in p.parents


def _safe_load_dotenv(dotenv_path=None, *args, **kwargs):
    if dotenv_path is None or Path(dotenv_path).resolve() == REAL_ENV:
        return False  # never the real .env (default ".env" is relative to the cwd: the repo)
    return _real_load_dotenv(dotenv_path, *args, **kwargs)


def _safe_db_init(self, path, *args, **kwargs):
    if _is_real_data(path):
        raise RuntimeError(f"test tried to open the real database {path}")
    return _real_db_init(self, path, *args, **kwargs)


def _safe_rmtree(path, *args, **kwargs):
    if _is_real_data(path):
        raise RuntimeError(f"test tried to delete {path} in the real data folder")
    return _real_rmtree(path, *args, **kwargs)


@pytest.fixture(autouse=True)
def _isolate_from_real_data(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(config_module, "load_dotenv", _safe_load_dotenv)
    monkeypatch.setattr(dbm.Database, "__init__", _safe_db_init)
    monkeypatch.setattr(shutil, "rmtree", _safe_rmtree)
    # Default for tests that don't set their own; values from a sourced .env in the shell are
    # replaced so nothing reaches the real group.
    monkeypatch.setenv("DATA_DIR", str(tmp_path_factory.mktemp("data")))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
