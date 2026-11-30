#!/usr/bin/env bash
# Build the Zenodo preprint (preprint.pdf, preprint.tex) from ../paper.md, the JOSS
# source, so the two versions share their text. Needs pandoc and LuaLaTeX.
#
#     paper/zenodo/build.sh
#
# The JOSS front matter is replaced by header.md (abstract, author block), the
# applications and availability sections are inserted before the references, and citations are resolved
# with citeproc from ../paper.bib.
set -euo pipefail
cd "$(dirname "$0")"
body=$(awk 'BEGIN{n=0} /^---$/{n++; next} n>=2' ../paper.md)
{
    cat header.md
    printf '%s\n' "$body" | sed '/^# References/,$d'
    echo
    cat applications.md
    cat availability.md
    echo '# References'
} > preprint.md
pandoc preprint.md --citeproc --bibliography=../paper.bib -s -o preprint.tex
# Author block with affiliation and ORCID (pandoc's \author holds the name only).
perl -0pi -e 's/\\author\{Nigel Randsley\}/\\author{Nigel Randsley\\\\[2pt]\n\\small Independent Researcher\\\\\n\\small ORCID: \\href{https:\/\/orcid.org\/0000-0001-5291-8938}{0000-0001-5291-8938}}/' preprint.tex
grep -q 'ORCID' preprint.tex || { echo "author block not replaced" >&2; exit 1; }
work=$(mktemp -d)
cp preprint.tex "$work"/
(cd "$work" && lualatex -interaction=nonstopmode preprint.tex >/dev/null && lualatex -interaction=nonstopmode preprint.tex >/dev/null)
cp "$work"/preprint.pdf .
rm preprint.md
echo "wrote paper/zenodo/preprint.pdf and preprint.tex"
