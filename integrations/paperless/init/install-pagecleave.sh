#!/usr/bin/env bash
# Paperless-ngx custom container init script (mount its folder at /custom-cont-init.d).
# Installs PageCleave into its own virtual environment so Paperless's Python packages are untouched.
set -e
if [ ! -x /opt/pagecleave/bin/pagecleave ]; then
  python3 -m venv /opt/pagecleave
  /opt/pagecleave/bin/pip install --no-cache-dir "${PAGECLEAVE_PIP_SPEC:-pagecleave}"
fi
