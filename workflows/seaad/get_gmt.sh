#!/bin/bash
# Download gene-set libraries (Enrichr text format = GMT) into gmt/ for Fig. 4d / 6a. Run on a login node.
#   bash get_gmt.sh                       # GO Biological Process 2023, GO Cellular Component 2023, Reactome 2022
#   bash get_gmt.sh KEGG_2021_Human       # any other Enrichr library name
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p gmt
LIBS=("$@")
[ ${#LIBS[@]} -eq 0 ] && LIBS=(GO_Biological_Process_2023 GO_Cellular_Component_2023 Reactome_2022)
for L in "${LIBS[@]}"; do
  curl -fsSL "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=$L" -o "gmt/$L.txt"
  echo "gmt/$L.txt: $(wc -l < gmt/$L.txt) gene sets"
done
