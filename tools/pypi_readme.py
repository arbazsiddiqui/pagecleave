"""Write README.pypi.md from README.md for the PyPI page, which cannot follow relative links or play GitHub's video.

    python3 tools/pypi_readme.py

Relative links point to GitHub, relative images to raw GitHub, and the film line becomes its poster linking to the
repo. Run it before every build.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GH = "https://github.com/arbazsiddiqui/pagecleave"
RAW = "https://raw.githubusercontent.com/arbazsiddiqui/pagecleave/main/"


def main():
    body = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    body = re.sub(r"^https://github\.com/user-attachments/assets/\S+$",
                  f'<a href="{GH}"><img src="{RAW}assets/demo-poster.jpg" alt="PageCleave launch film" width="100%"></a>',
                  body, flags=re.M)
    body = re.sub(r"\]\((?!https?://|#)([^)]+)\)", lambda m: f"]({GH}/blob/main/{m.group(1)})", body)
    body = re.sub(r'src="(?!https?://)([^"]+)"', lambda m: f'src="{RAW}{m.group(1)}"', body)
    body = re.sub(r'href="(?!https?://|#)([^"]+)"', lambda m: f'href="{GH}/blob/main/{m.group(1)}"', body)
    with open(os.path.join(ROOT, "README.pypi.md"), "w", encoding="utf-8") as f:
        f.write(body)


if __name__ == "__main__":
    main()
