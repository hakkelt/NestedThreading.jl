@testitem "planned_nthreads outside of precompilation" tags = [:precompile] begin
    using NestedThreading
    const NT = NestedThreading

    @test NT.planned_nthreads() == Threads.nthreads()
    @test_throws "must be positive" NT.with_planned_nthreads(() -> nothing, 0)
    @test_throws "only for the workload of a package" NT.with_planned_nthreads(() -> nothing, 4)
    @test NT.planned_nthreads() == Threads.nthreads()
end

# Precompiles a package in a process of its own, because the scope works only there.
@testitem "with_planned_nthreads while a package is precompiled" tags = [:precompile] begin
    mktempdir() do dir
        package = mkpath(joinpath(dir, "packages", "PlannedProbe", "src"))
        write(
            joinpath(dirname(package), "Project.toml"), """
            name = "PlannedProbe"
            uuid = "0f3c2b9e-5a53-4a0c-9d5b-6c1f0e6f7a11"
            version = "0.1.0"

            [deps]
            NestedThreading = "e10243f7-6390-482b-b557-80f41d32665c"
            """
        )
        write(
            joinpath(package, "PlannedProbe.jl"), """
            module PlannedProbe
            import NestedThreading as NT
            const COUNTS = Int[]
            record() = push!(COUNTS, NT.planned_nthreads())
            record()
            const VALUE = NT.with_planned_nthreads(4) do
                record()
                NT.with_planned_nthreads(record, 2)
                record()
                :value
            end
            try
                NT.with_planned_nthreads(() -> error(), 8)
            catch
            end
            record()
            end
            """
        )
        separator = Sys.iswindows() ? ";" : ":"
        script = "using PlannedProbe; print(PlannedProbe.COUNTS, PlannedProbe.VALUE, PlannedProbe.NT.planned_nthreads())"
        cmd = addenv(
            `$(Base.julia_cmd()) --startup-file=no --threads=3 -e $script`,
            "JULIA_PROJECT" => dirname(Base.active_project()),
            "JULIA_LOAD_PATH" => join(["@", joinpath(dir, "packages"), "@stdlib"], separator),
            "JULIA_DEPOT_PATH" => join([joinpath(dir, "depot"); DEPOT_PATH], separator),
        )
        @test read(cmd, String) == "[1, 4, 2, 4, 1]value3"
    end
end
