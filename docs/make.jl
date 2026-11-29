using MatrixPermanents
using Documenter
using DocumenterCitations

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style = :authoryear)

DocMeta.setdocmeta!(MatrixPermanents, :DocTestSetup, :(using MatrixPermanents); recursive=true)

makedocs(;
    modules=[MatrixPermanents],
    authors="Nigel Randsley",
    sitename="MatrixPermanents.jl",
    plugins=[bib],
    format=Documenter.HTML(;
        canonical="https://randsley.github.io/MatrixPermanents.jl",
        edit_link="main",
        assets=String["assets/citations.css"],
    ),
    pages=[
        "Home" => "index.md",
        "Algorithms" => "algorithms.md",
        "Benchmarks" => "benchmarks.md",
        "API" => "api.md",
        "Internals" => "internals.md",
        "References" => "references.md",
    ],
)

deploydocs(;
    repo="github.com/randsley/MatrixPermanents.jl",
    devbranch="main",
)
