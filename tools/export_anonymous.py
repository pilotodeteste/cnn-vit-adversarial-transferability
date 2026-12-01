"""Anonymized export of the repository for double-blind review (e.g., IJCNN), without git history.

Copies the tracked files that reviewers need (code, notebooks, data mirror, audit, decision log, README), replaces every
author/institution identifier, and fails if any identifier is left. The course reports (report/), the original
proposal and the literature search are not exported. The output folder can be pushed as a single-commit repository and
served through an anonymizing proxy such as anonymous.4open.science.

Usage: python tools/export_anonymous.py <output folder>
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXCLUDE = ("report/", "docs/proposal/", "literature/", "docs/video_roteiro.md", "colab/src/relatorio_word.py",
           "colab/12_draft1_notebook_completo.ipynb", "tools/export_anonymous.py", "tools/README.md")

# (pattern, replacement); longest first so that full names are replaced before their parts
REPLACE = [
    (r"Edson Gon[cç]alves dos Santos Junior", "Anonymous Author"),
    (r"egsj2@cin\.ufpe\.br", "anonymous@example.org"),
    (r"https://github\.com/pilotodeteste/cnn-vit-adversarial-transferability", "https://anonymous.4open.science/r/ANON"),
    (r"https://huggingface\.co/datasets/biboy1/cnn-vit-adversarial-transferability", "<anonymized Hugging Face dataset>"),
    (r"pilotodeteste/cnn-vit-adversarial-transferability", "ANON/cnn-vit-adversarial-transferability"),
    (r"biboy1/cnn-vit-adversarial-transferability", "ANON/cnn-vit-adversarial-transferability"),
    (r"Centro de Inform[aá]tica", "Anonymous Institution"),
    (r"Universidade Federal de Pernambuco", "Anonymous University"),
    (r"Cleber Zanchettin", "the course instructor"),
    (r"Prof\. Cleber", "the course instructor"),
    (r"CIn[/-]UFPE", "ANON"),
    (r"CIn-DL", "project"),
    (r"\bUFPE\b", "ANON"),
    (r"\begsj2\b", "anon"),
    (r"\bpilotodeteste\b", "ANON"),
    (r"\bbiboy1\b", "ANON"),
    (r"\bEdson\b", "Anonymous"),
]
# anything matching these after the replacement aborts the export
# (a citation of Santos and Zanchettin's paper is a third-party reference, not self-identification, and stays)
LEFTOVER = re.compile(r"egsj2|pilotodeteste|biboy1|Edson|Gon[cç]alves|ufpe|UFPE|(?<!Santos e )(?<!Santos & )Zanchettin|"
                      r"Cleber|CIn-DL|Centro de Inform", re.IGNORECASE)
TEXT_EXT = (".py", ".md", ".ipynb", ".txt", ".json", ".csv", ".tex", ".sh", ".cfg", ".toml", ".yml", ".yaml", "")


def tracked_files():
    out = subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if not f.startswith(EXCLUDE)]


def scrub(text):
    for pat, rep in REPLACE:
        text = re.sub(pat, rep, text)
    return text


def main(dest):
    if os.path.exists(dest) and os.listdir(dest):
        sys.exit(f"{dest} is not empty")
    left = []
    for rel in tracked_files():
        src, dst = os.path.join(ROOT, rel), os.path.join(dest, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.splitext(rel)[1] in TEXT_EXT and os.path.getsize(src) < 20_000_000:
            try:
                text = open(src, encoding="utf-8", newline="").read()   # keep line endings (manifest hashes)
            except UnicodeDecodeError:
                shutil.copy2(src, dst)
                continue
            text = scrub(text)
            open(dst, "w", encoding="utf-8", newline="").write(text)
            left += [f"{rel}: {m.group(0)}" for m in LEFTOVER.finditer(text)]
        else:
            shutil.copy2(src, dst)
    if left:
        print("identifiers left after scrubbing:\n  " + "\n  ".join(sorted(set(left))[:50]))
        sys.exit(1)
    print(f"anonymized export written to {dest} ({len(tracked_files())} files). Check binary files (PDF/PNG metadata) "
          f"before publishing; data/MANIFEST.sha256 still matches the data files, which are copied unchanged.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
