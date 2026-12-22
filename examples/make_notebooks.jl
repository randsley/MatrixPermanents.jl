# Regenerate the executed notebooks in examples/notebooks/:
#
#     julia --project=examples -t 4 examples/make_notebooks.jl
#
# Run it after changing a tutorial or an example, and commit the notebooks with their outputs.

using Literate
include(joinpath(@__DIR__, "examples.jl"))

# Two fixes to each generated notebook:
# - the setup cell prints the path of the activated project; keep this machine's
#   directories out of the committed notebooks;
# - Literate names the kernel after this machine's Julia version ("julia-1.13"), which
#   Google Colab does not recognise (it falls back to Python); "julia" is the name
#   Colab's Julia runtime uses. Jupyter elsewhere asks which Julia kernel to use.
function fix_notebook(file)
    s = read(file, String)
    s = replace(s, r"Activating project at `[^`]*`" =>
                   "Activating project at `MatrixPermanents.jl/examples`")
    s = replace(s, r"\"display_name\": \"Julia [^\"]*\"" => "\"display_name\": \"Julia\"")
    s = replace(s, r"\"name\": \"julia-[^\"]*\"" => "\"name\": \"julia\"")
    write(file, s)
end

for (name, _) in vcat(TUTORIALS, EXAMPLES)
    Literate.notebook(joinpath(@__DIR__, "$name.jl"), joinpath(@__DIR__, "notebooks");
                      preprocess = s -> add_notebook_setup(s, name), execute = true,
                      credit = false)
    fix_notebook(joinpath(@__DIR__, "notebooks", "$name.ipynb"))
end
