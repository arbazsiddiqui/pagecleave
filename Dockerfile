# PageCleave command line with Tesseract and the language packs for its 15 languages (Chinese in both scripts).
#   docker build -t pagecleave .
#   docker run --rm -v "$PWD:/data" pagecleave split /data/scan.pdf --out /data/docs --lang deu
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
      tesseract-ocr-eng tesseract-ocr-deu tesseract-ocr-fra tesseract-ocr-spa tesseract-ocr-ita tesseract-ocr-por \
      tesseract-ocr-pol tesseract-ocr-nld tesseract-ocr-hin tesseract-ocr-ind tesseract-ocr-jpn \
      tesseract-ocr-kor tesseract-ocr-tha tesseract-ocr-vie tesseract-ocr-chi-sim tesseract-ocr-chi-tra \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES /src/
COPY pagecleave /src/pagecleave
RUN pip install --no-cache-dir /src && rm -rf /src
WORKDIR /data
ENTRYPOINT ["pagecleave"]
