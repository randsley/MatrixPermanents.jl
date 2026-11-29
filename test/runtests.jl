using MatrixPermanents
using Test
using Aqua
using JET

@testset "MatrixPermanents.jl" begin
    @testset "Code quality (Aqua.jl)" begin
        Aqua.test_all(MatrixPermanents)
    end
    @testset "Code linting (JET.jl)" begin
        JET.test_package(MatrixPermanents; target_defined_modules = true)
    end
    # Write your tests here.
end
