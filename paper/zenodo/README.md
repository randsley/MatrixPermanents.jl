# Zenodo preprint

The Zenodo version of the paper: a standalone preprint, built from the same text as the
JOSS paper (`../paper.md`), with an abstract, an applications section (the worked
examples and the floating-point accuracy table), a software-availability section and a
CC BY 4.0 license statement, and without JOSS branding.

* `preprint.pdf` is the file to upload.
* `preprint.tex` is its LaTeX source (the references are written in, so it compiles
  on its own, e.g. for arXiv).
* `zenodo-metadata.json` holds the deposit metadata in Zenodo's API format: title,
  creator with affiliation and ORCID, abstract, keywords, CC BY 4.0, and links to the
  repository and documentation. Use it to fill in the web form, or send it with the API.
* `header.md` (front matter and abstract), `applications.md` and `availability.md` are
  the parts specific to this version. `build.sh` regenerates the PDF and LaTeX after `../paper.md` changes.

Uploading through the web form, at <https://zenodo.org/uploads/new>: upload
`preprint.pdf`, choose resource type *Publication / Preprint*, and copy the fields
from `zenodo-metadata.json`. Zenodo assigns the DOI when the record is published, and
a published file cannot be replaced, only superseded by a new version. Test first on
the Zenodo sandbox (<https://sandbox.zenodo.org>) if in doubt.

Archiving the *software* itself is a separate step. With the Zenodo–GitHub
integration enabled, every GitHub release is archived with its own DOI. That DOI can
then be added to this record as a related identifier (`isSupplementedBy`).
