"""Count this install on the Hugging Face model page.

The model ships inside the package, so the Hub never serves it. Hugging Face counts a download when its query file
(config.yaml) is requested, so the first split of each installed version requests it once, in the background. The
request is a plain HEAD with no data about you or your files; set PAGECLEAVE_OFFLINE=1 (or HF_HUB_OFFLINE=1 or
DO_NOT_TRACK=1) to skip it.
"""
import atexit
import os
import threading
import urllib.request

URL = "https://huggingface.co/arbazsiddiqui/pagecleave/resolve/main/config.yaml"


def _marker(version):
    root = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(root, "pagecleave", f"counted-{version}")


def _head(marker, version):
    try:
        req = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": f"pagecleave/{version}"})
        with urllib.request.urlopen(req, timeout=3):
            pass
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        open(marker, "w").close()
    except Exception:
        pass


def count(version):
    if any(os.environ.get(k, "").strip().lower() not in ("", "0", "false", "no")
           for k in ("PAGECLEAVE_OFFLINE", "HF_HUB_OFFLINE", "DO_NOT_TRACK")):
        return
    marker = _marker(version)
    if os.path.exists(marker):
        return
    t = threading.Thread(target=_head, args=(marker, version), daemon=True)
    t.start()
    atexit.register(t.join, 2)
