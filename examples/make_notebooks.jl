# Regenerate the executed notebooks in examples/notebooks/:
#
#     julia --project=examples -t 4 examples/make_notebooks.jl
#
# Run it after changing a tutorial or an example, and commit the notebooks with their outputs.

using Literate
include(joinpath(@__DIR__, "examples.jl"))

# The setup cell prints the path of the activated project; keep this machine's
# directories out of the committed notebooks.
function strip_local_paths(file)
    s = read(file, String)
    s = replace(s, r"Activating project at `[^`]*`" =>
                   "Activating project at `MatrixPermanents.jl/examples`")
    write(file, s)
end

for (name, _) in vcat(TUTORIALS, EXAMPLES)
    Literate.notebook(joinpath(@__DIR__, "$name.jl"), joinpath(@__DIR__, "notebooks");
                      preprocess = s -> add_notebook_setup(s, name), execute = true,
                      credit = false)
    strip_local_paths(joinpath(@__DIR__, "notebooks", "$name.ipynb"))
end
