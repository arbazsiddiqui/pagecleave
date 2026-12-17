"""Write hf/README.md (the Hugging Face model card) from README.md: YAML metadata plus the same body, with
repository-relative links pointed at GitHub.

  python tools/make_hf_card.py
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GH = "https://github.com/arbazsiddiqui/pagecleave/blob/main/"
META = """---
license: apache-2.0
library_name: pagecleave
pipeline_tag: tabular-classification
language:
  - en
  - de
  - fr
  - es
  - it
  - pt
  - pl
  - nl
  - ja
  - ko
  - zh
  - hi
  - th
  - vi
  - id
datasets:
  - nutrientdocs/openpss-mirror
  - bevaya/TABMEpp
# Scored with the dataset's score.py and bench/lang16/predictions/pagecleave-fix2.lang16.json.
model-index:
  - name: PageCleave
    results:
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          split: test
        metrics:
          - type: f1
            value: 0.9555
            name: Boundary F1 (13-language mean)
          - type: cohen_kappa
            value: 0.9449
            name: Cohen's kappa (13-language mean)
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: zh-Hant
          split: test
        metrics:
          - type: f1
            value: 0.9892
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9870
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: ja
          split: test
        metrics:
          - type: f1
            value: 0.8361
            name: Boundary F1
          - type: cohen_kappa
            value: 0.7863
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: ko
          split: test
        metrics:
          - type: f1
            value: 0.9615
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9500
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: hi
          split: test
        metrics:
          - type: f1
            value: 1.0000
            name: Boundary F1
          - type: cohen_kappa
            value: 1.0000
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: th
          split: test
        metrics:
          - type: f1
            value: 0.9322
            name: Boundary F1
          - type: cohen_kappa
            value: 0.8962
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: vi
          split: test
        metrics:
          - type: f1
            value: 0.9683
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9641
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: id
          split: test
        metrics:
          - type: f1
            value: 0.9130
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9051
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: de
          split: test
        metrics:
          - type: f1
            value: 0.9735
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9691
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: fr
          split: test
        metrics:
          - type: f1
            value: 0.9759
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9720
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: es
          split: test
        metrics:
          - type: f1
            value: 0.9775
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9744
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: it
          split: test
        metrics:
          - type: f1
            value: 0.9775
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9744
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: pt
          split: test
        metrics:
          - type: f1
            value: 0.9536
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9469
            name: Cohen's kappa
      - task:
          type: image-classification
          name: Page stream segmentation
        dataset:
          name: PageCleave-Bench
          type: arbazsiddiqui/pagecleave-bench
          config: pl
          split: test
        metrics:
          - type: f1
            value: 0.9634
            name: Boundary F1
          - type: cohen_kappa
            value: 0.9579
            name: Cohen's kappa
tags:
  - page-stream-segmentation
  - document-splitting
  - document-separation
  - document-boundary-detection
  - document-ai
  - scanning
  - ocr
  - tesseract
  - pdf
  - paperless-ngx
  - gradient-boosting
  - decision-trees
  - scikit-learn
  - cpu
  - multilingual
---
"""

HF = "https://huggingface.co/arbazsiddiqui/pagecleave/resolve/main/"


def main():
    body = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    # the film plays from the model repo on Hugging Face (GitHub's README uses its own attachment link)
    body = re.sub(r"^https://github\.com/user-attachments/assets/\S+$",
                  f'<video src="{HF}demo.mp4" poster="{HF}demo-poster.jpg" controls width="100%"></video>', body, flags=re.M)
    body = body.replace('src="assets/results.png"', f'src="{HF}results.png"')
    # on Hugging Face the demo link goes to the Space; everywhere else it goes to the website
    body = body.replace("https://arbazsiddiqui.me/pagecleave#demo", "https://huggingface.co/spaces/arbazsiddiqui/pagecleave")
    body = re.sub(r"\]\((?!https?://|#)([^)]+)\)", lambda m: f"]({GH}{m.group(1)})", body)
    body = re.sub(r'src="(?!https?://)([^"]+)"', lambda m: f'src="{GH.replace("/blob/", "/raw/")}{m.group(1)}"', body)
    body = re.sub(r'href="(?!https?://|#)([^"]+)"', lambda m: f'href="{GH}{m.group(1)}"', body)
    os.makedirs(os.path.join(ROOT, "hf"), exist_ok=True)
    with open(os.path.join(ROOT, "hf", "README.md"), "w", encoding="utf-8") as f:
        f.write(META + "\n" + body)


if __name__ == "__main__":
    main()
