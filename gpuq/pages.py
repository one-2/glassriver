"""A cached page reader with a minimum gap between requests to one host. Public pages only, through leads/common.get.

A page that the site refuses for good (404, a redirect, a gated repository) is cached as failed, as production treats it.
A page that fails for now (429, 5xx, network) is not cached. `transient()` reports it, so the caller can defer the lead
instead of judging it on missing pages."""
import hashlib
import threading
import time
import urllib.error
from pathlib import Path
from urllib.parse import urlsplit

from common import get  # leads/common.py

FAILED = "__FAILED__"
GAPS = {"arxiv.org": 3.1, "export.arxiv.org": 3.1, "huggingface.co": 1.0, "github.com": 1.5}
PERMANENT = {301, 302, 303, 307, 308, 400, 401, 404, 410, 451}
RETRY_WAITS = (10, 30, 90)


class Pages:
    def __init__(self, folder, fetch=get, sleep=time.sleep, gaps=GAPS):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.fetch, self.sleep, self.gaps = fetch, sleep, gaps
        self.locks, self.next_at = {}, {}
        self.guard = threading.Lock()
        self.local = threading.local()

    def start(self):
        """Forget the transient failures of this thread."""
        self.local.transient = False

    def transient(self):
        return getattr(self.local, "transient", False)

    def _wait(self, host):
        with self.guard:
            lock = self.locks.setdefault(host, threading.Lock())
        with lock:
            delay = self.next_at.get(host, 0) - time.monotonic()
            if delay > 0:
                self.sleep(delay)
            self.next_at[host] = time.monotonic() + self.gaps.get(host, 1.0)

    def read(self, url):
        path = self.folder / hashlib.sha1(url.encode()).hexdigest()
        if path.exists():
            text = path.read_text()
            if text == FAILED:
                raise OSError("cached failure")
            return text
        host = urlsplit(url).netloc
        for wait in (*RETRY_WAITS, None):
            self._wait(host)
            try:
                text = self.fetch(url)
                break
            except urllib.error.HTTPError as error:
                if error.code in PERMANENT or (error.code == 403 and host != "github.com"):
                    self._save(path, FAILED)
                    raise OSError(f"HTTP {error.code}") from None
                problem = f"HTTP {error.code}"
            except ValueError:  # An outside host, a page over 4 MB or a page that is not text.
                self._save(path, FAILED)
                raise OSError("unreadable") from None
            except OSError as error:
                problem = str(error)[:80]
            if wait is None:
                self.local.transient = True
                raise OSError(problem)
            self.sleep(wait)
        self._save(path, text)
        return text

    def _save(self, path, text):
        part = path.with_name(f"{path.name}.{threading.get_ident()}.part")
        part.write_text(text)
        part.replace(path)
