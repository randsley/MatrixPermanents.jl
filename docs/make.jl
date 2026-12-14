using MatrixPermanents
using Documenter
using DocumenterCitations
using Literate

# Tutorials and worked examples: Literate scripts in examples/ become executed pages in
# src/tutorials/ and src/examples/.
include(joinpath(@__DIR__, "..", "examples", "examples.jl"))
for (name, _) in TUTORIALS
    Literate.markdown(joinpath(@__DIR__, "..", "examples", "$name.jl"),
                      joinpath(@__DIR__, "src", "tutorials");
                      preprocess = s -> add_notebook_link(s, name),
                      documenter = true, credit = false)
end
for (name, _) in EXAMPLES
    Literate.markdown(joinpath(@__DIR__, "..", "examples", "$name.jl"),
                      joinpath(@__DIR__, "src", "examples");
                      preprocess = s -> add_notebook_link(s, name),
                      documenter = true, credit = false)
end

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
        # algorithms.md passed the 100 KiB default; the hard limit stays 200 KiB.
        size_threshold_warn=150 * 1024,
    ),
    pages=[
        "Home" => "index.md",
        "Tutorials" => vcat(["tutorials/$name.md" for (name, _) in TUTORIALS], ["gpus.md"]),
        "Algorithms" => "algorithms.md",
        "Benchmarks" => "benchmarks.md",
        "Examples" => ["examples/$name.md" for (name, _) in EXAMPLES],
        "API" => "api.md",
        "Internals" => "internals.md",
        "References" => "references.md",
    ],
)

deploydocs(;
    repo="github.com/randsley/MatrixPermanents.jl",
    devbranch="main",
)
