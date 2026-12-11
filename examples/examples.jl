# The tutorials and worked examples, shared by the documentation build and the notebooks.
#
# Each example is a Literate.jl script in this directory. `docs/make.jl` turns it into an
# executed documentation page, and `examples/make_notebooks.jl` into a Jupyter notebook
# in `examples/notebooks/`, so the two never drift apart.

const EXAMPLES = [
    "boson_sampling" => "Boson sampling",
    "kekule_structures" => "Kekulé structures",
    "dimer_coverings" => "Dimer coverings",
    "order_statistics" => "Order statistics",
    "victim_identification" => "Victim identification",
]

# Tutorials on using the package, in reading order; same pipeline as the examples.
const TUTORIALS = [
    "getting_started" => "Getting started",
    "exact_arithmetic" => "Exact arithmetic",
    "floating_point" => "Floating point and accuracy",
    "structure_and_auto" => "Structure and :auto",
    "performance" => "Performance",
]

const REPO = "https://github.com/randsley/MatrixPermanents.jl"

# Adds a link to the notebook version below the title of each documentation page.
function add_notebook_link(content, name)
    title, rest = split(content, '\n'; limit = 2)
    link = "#md # *This page is also available as a Jupyter notebook: " *
           "[`$name.ipynb`]($REPO/blob/main/examples/notebooks/$name.ipynb).*"
    return string(title, "\n#\n", link, "\n", rest)
end

# In notebooks, a first cell that activates `examples/Project.toml`.
function add_notebook_setup(content)
    title, rest = split(content, '\n'; limit = 2)
    setup = """
    #nb # Run this notebook from a clone of the repository. The next cell activates
    #nb # `examples/Project.toml`, which uses the package in the clone.
    #nb import Pkg; Pkg.activate(joinpath(@__DIR__, "..")); Pkg.instantiate()
    """
    return string(title, "\n", setup, rest)
end
