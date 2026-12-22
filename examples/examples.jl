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

colab_url(name) = "https://colab.research.google.com/github/randsley/MatrixPermanents.jl/" *
                  "blob/main/examples/notebooks/$name.ipynb"

# Adds a link to the notebook version below the title of each documentation page.
function add_notebook_link(content, name)
    title, rest = split(content, '\n'; limit = 2)
    link = "#md # *This page is also available as a Jupyter notebook: " *
           "[`$name.ipynb`]($REPO/blob/main/examples/notebooks/$name.ipynb) " *
           "([open in Colab]($(colab_url(name)))).*"
    return string(title, "\n#\n", link, "\n", rest)
end

# In notebooks, an "Open in Colab" badge and a first cell that activates
# `examples/Project.toml` in a clone of the repository, or installs the registered
# package elsewhere (Colab, or a notebook downloaded on its own).
function add_notebook_setup(content, name)
    title, rest = split(content, '\n'; limit = 2)
    setup = """
    #nb # [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]($(colab_url(name)))
    #nb #
    #nb # In a clone of the repository, the next cell activates `examples/Project.toml`,
    #nb # which uses the package in the clone. Elsewhere, for example on Google Colab, it
    #nb # installs the registered package in a fresh temporary environment.
    #nb import Pkg
    #nb if isfile(joinpath(@__DIR__, "..", "examples.jl"))
    #nb     Pkg.activate(joinpath(@__DIR__, "..")); Pkg.instantiate()
    #nb else
    #nb     Pkg.activate(; temp = true); Pkg.add("MatrixPermanents")
    #nb end
    """
    return string(title, "\n", setup, rest)
end
