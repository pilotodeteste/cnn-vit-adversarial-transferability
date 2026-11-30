#!/usr/bin/env bash
# Literature search with hyperresearch (https://github.com/jordan-gibbs/hyperresearch, MIT).
# Install it OUTSIDE this repository (it adds skills, agents and a hook to the folder it is installed in):
#   mkdir ../pesquisa_literatura && cd ../pesquisa_literatura
#   uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python hyperresearch
#   .venv/bin/hyperresearch install .
# Then run this script from that folder:  bash ../proposta_ataques_adversariais/literature/search.sh
# For a full cited report, open Claude Code in that folder and run /hyperresearch <question>.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p buscas
i=0
while IFS= read -r q; do
  i=$((i + 1))
  .venv/bin/hyperresearch scholar search "$q" --scope papers --year-from 2017 -n 15 -j > "buscas/q$(printf %02d $i).json"
  echo "q$i: $q"
done < "$HERE/queries.txt"
python3 "$HERE/merge.py" buscas "$HERE/search_results.json"
