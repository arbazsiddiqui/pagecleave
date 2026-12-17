#!/usr/bin/env bash
# Paperless-ngx pre-consume script. Set PAPERLESS_PRE_CONSUME_SCRIPT to this file's path inside the container.
exec "${PAGECLEAVE_PYTHON:-/opt/pagecleave/bin/python}" -m pagecleave.paperless
