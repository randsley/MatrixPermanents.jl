using MatrixPermanents
using Documenter

DocMeta.setdocmeta!(MatrixPermanents, :DocTestSetup, :(using MatrixPermanents); recursive=true)

makedocs(;
    modules=[MatrixPermanents],
    authors="Nigel Randsley",
    sitename="MatrixPermanents.jl",
    format=Documenter.HTML(;
        canonical="https://randsley.github.io/MatrixPermanents.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
        "Algorithms" => "algorithms.md",
        "Benchmarks" => "benchmarks.md",
        "API" => "api.md",
        "Internals" => "internals.md",
    ],
)

deploydocs(;
    repo="github.com/randsley/MatrixPermanents.jl",
    devbranch="main",
)
