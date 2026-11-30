# Regenerate the executed notebooks in examples/notebooks/:
#
#     julia --project=examples -t 4 examples/make_notebooks.jl
#
# Run it after changing an example, and commit the notebooks with their outputs.

using Literate
include(joinpath(@__DIR__, "examples.jl"))

for (name, _) in EXAMPLES
    Literate.notebook(joinpath(@__DIR__, "$name.jl"), joinpath(@__DIR__, "notebooks");
                      preprocess = add_notebook_setup, execute = true, credit = false)
end
