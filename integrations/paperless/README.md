# PageCleave for Paperless-ngx

Paperless-ngx splits scans on barcode separator pages. PageCleave splits them without separator pages, with a pre-consume script. When a PDF holds more than one document, the script keeps the first one in place for Paperless to file and puts the others back in the consumption folder as `<name>.pagecleave-partNN.pdf`, where Paperless picks each up as a new document.

With Docker Compose, copy this folder next to your `docker-compose.yml` as `./pagecleave`, then add:

```yaml
services:
  webserver:
    volumes:
      - ./pagecleave/init:/custom-cont-init.d:ro
      - ./pagecleave/pagecleave-pre-consume.sh:/usr/local/bin/pagecleave-pre-consume.sh:ro
    environment:
      PAPERLESS_PRE_CONSUME_SCRIPT: /usr/local/bin/pagecleave-pre-consume.sh
```

At container start, [`init/install-pagecleave.sh`](init/install-pagecleave.sh) installs PageCleave in its own virtual environment, `/opt/pagecleave`, so Paperless's own packages are not touched. Paperless runs init scripts only from a folder owned by root and writable only by root. The hook reads the OCR language from `PAPERLESS_OCR_LANGUAGE`; set `PAGECLEAVE_LANG` to override it and `PAGECLEAVE_CUT` to change the cut. `PAGECLEAVE_RENDERER` picks the PDF renderer (auto, pdfium or mupdf). Files that are not PDFs, files with one document and parts it made itself go through unchanged. All parts are written before any is queued, a part whose name is taken gets `-2`, `-3` and so on instead of replacing the file, and an error removes whatever was queued and leaves the scan as it was.

Tags and other details set at upload apply to the first document only, since the others arrive as new files. The parts go to `/usr/src/paperless/consume` (`PAGECLEAVE_CONSUME_DIR` to change). Without Docker, `pip install pagecleave` into a virtual environment and point `PAGECLEAVE_PYTHON` at its `python`. Tested in the Paperless-ngx 3.6.1 image (Python 3.14, Tesseract 5.5.0) with the environment Paperless passes to the script.
