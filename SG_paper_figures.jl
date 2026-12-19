# Simulation of atom trajectories in the Stern–Gerlach experiment
# Kelvin Titimbo
# California Institute of Technology
# February 2026

# ── Plotting setup (CairoMakie) ─────────────────────────────────────────────────────────────────
using CairoMakie
const FIG_EXTS    = ["png", "pdf", "svg"]   # every figure is saved once in each of these formats
const SAVE_FIG    = true
const PX_PER_UNIT = 4                     # PNG resolution: pixels per figure unit (pt)
CairoMakie.activate!(type = "png", px_per_unit = PX_PER_UNIT, pt_per_unit = 1)

# Figure width = LaTeX line width of a one-column US Letter manuscript (6.5 in text block),
# so figures are included WITHOUT scaling and `fontsize` is the printed point size:
#   \includegraphics[width=\linewidth]     → 6.5 in  = 468 pt
#   \includegraphics[width=0.9\linewidth]  → 5.85 in = 421 pt
#   \includegraphics[width=0.8\linewidth]  → 5.2 in  = 374 pt
const FIG_WIDTH_PT  = 468                 # [pt]
const FIG_ASPECT    = 1.4                 # width / height of the default figure

set_theme!(theme_latexfonts())           # Computer Modern text and math, matching LaTeX (same base as other plots)
update_theme!(                            # paper-figure settings layered on top of the LaTeX-fonts theme
        fontsize       = 10,
        size           = (FIG_WIDTH_PT, round(Int, FIG_WIDTH_PT / FIG_ASPECT)),   # 468 × 334 pt
        figure_padding = (4, 12, 4, 8),   # white border (left, right, bottom, top) [pt]; room for edge tick labels
        Axis = (
            xgridvisible        = true,  ygridvisible        = true,
            xminorgridvisible   = true,  yminorgridvisible   = true,
            xminorticksvisible  = true,  yminorticksvisible  = true,
            xgridcolor          = (:black, 0.12), ygridcolor = (:black, 0.12),
            xminorgridcolor     = (:black, 0.05), yminorgridcolor = (:black, 0.05),
            xtickalign          = 1,     ytickalign          = 1,     # ticks point inwards
            xminortickalign     = 1,     yminortickalign     = 1,
            spinewidth          = 0.8,                                # full box frame (Makie default)
        ),
        Legend = (framevisible = false, padding = (4, 4, 2, 2), rowgap = 0),
        Lines  = (linewidth = 1.5,),
        Scatter = (markersize = 5, strokewidth = 0.8),
)

"""
    save_figure(fig, name; exts = FIG_EXTS) -> Vector{String}

Save `fig` as `OUTDIR/name.<ext>` once for every extension in `exts` (default `FIG_EXTS`:
png, pdf and svg) and return the paths written. Does nothing when `SAVE_FIG` is false.

PNG uses `PX_PER_UNIT` pixels per pt; PDF/SVG use 1 pt per unit, so the figure's `size`
is its printed size in points. Pass `exts` to skip a format for one figure, e.g.
`exts = ["png", "pdf"]` for a heatmap whose SVG would embed a large raster.
"""
function save_figure(fig, name::AbstractString; exts = FIG_EXTS)
    SAVE_FIG || return String[]
    paths = String[]
    for ext in exts
        path = joinpath(OUTDIR, "$(name).$(ext)")
        ext == "png" ? save(path, fig; px_per_unit = PX_PER_UNIT) : save(path, fig; pt_per_unit = 1)
        push!(paths, path)
    end
    @info "Saved figure" name formats = join(exts, ", ") folder = OUTDIR
    return paths
end

# Aesthetics and output formatting
using Colors, ColorSchemes
using LaTeXStrings, Printf, PrettyTables
# Time-stamping/logging
using Dates
const T_START = Dates.now() ; # Timestamp start for execution timing
# Numerical tools
using LinearAlgebra, DataStructures
using Interpolations, Roots, Loess, Optim
using BSplineKit
using Polynomials
using DSP
using LambertW, PolyLog
using StatsBase
using Random, Statistics, NaNStatistics, Distributions, StaticArrays
using Alert
# Data manipulation
using OrderedCollections
using DelimitedFiles, CSV, DataFrames, JLD2
# include("./Modules/MyPolylogarithms.jl");
# Multithreading setup
using Base.Threads
LinearAlgebra.BLAS.set_num_threads(4)
@info "BLAS threads" count = BLAS.get_num_threads()
@info "Julia threads" count = Threads.nthreads()
# Set the working directory to the current location
cd(@__DIR__) ;
const BASE_PATH = raw"F:\SternGerlachExperiments";
const RUN_STAMP = Dates.format(T_START, "yyyymmddTHHMMSSsss");
const OUTDIR    = joinpath(@__DIR__, "data_studies", RUN_STAMP);
isdir(OUTDIR) || mkpath(OUTDIR);
@info "Created output directory" OUTDIR
const TEMP_DIR = joinpath(@__DIR__,"artifacts", "JuliaTemp")
isdir(TEMP_DIR) || mkpath(TEMP_DIR);
ENV["TMPDIR"] = TEMP_DIR
ENV["TEMP"]   = TEMP_DIR
ENV["TMP"]    = TEMP_DIR
@info "Temporary directory configured" TEMP_DIR
# General setup
HOSTNAME = gethostname();
@info "Running on host" HOSTNAME=HOSTNAME
# Random seeds
base_seed_set = 145;
rng_set = MersenneTwister(base_seed_set)
# rng_set = TaskLocalRNG();
# Custom modules
include("./Modules/atoms.jl");
include("./Modules/samplings.jl");
include("./Modules/JLD2_MyTools.jl");
include("./Modules/MyExperimentalAnalysis.jl");
include("./Modules/TheoreticalSimulation.jl");
TheoreticalSimulation.set_magnetic_field!(:calibration)       # back to the default (apparatus manual)
@info "Magnetic-field model" mode = TheoreticalSimulation.magnetic_field_mode()             # which one is active
using .TheoreticalSimulation;
TheoreticalSimulation.SAVE_FIG = SAVE_FIG;
TheoreticalSimulation.FIG_EXT  = first(FIG_EXTS);   # the module (Plots) saves a single format
TheoreticalSimulation.OUTDIR   = OUTDIR;

println("\n\t\tRunning process on:\t $(RUN_STAMP) \n")

# Math constants
const TWOπ = 2π;
const INV_E = exp(-1);
atom        = "39K"  ;
## PHYSICAL CONSTANTS from NIST
# RSU : Relative Standard Uncertainty
const kb    = 1.380649e-23 ;       # Boltzmann constant (J/K)
const ħ     = 6.62607015e-34/2π ;  # Reduced Planck constant (J s)
const μ₀    = 1.25663706127e-6;    # Vacuum permeability (Tm/A)
const μB    = 9.2740100657e-24 ;   # Bohr magneton (J/T)
const γₑ    = -1.76085962784e11 ;  # Electron gyromagnetic ratio  (1/sT). Relative Standard Uncertainty = 3.0e-10
const μₑ    = 9.2847646917e-24 ;   # Electron magnetic moment (J/T). RSU = 3.0e-10
const Sspin = 1/2 ;                # Electron spin
const gₑ    = -2.00231930436092 ;  # Electron g-factor
## ATOM INFORMATION: 
# atom_info       = AtomicSpecies.atoms(atom);
K39_params = AtomParams(atom); # [R μn γn Ispin Ahfs M ] 
quantum_numbers = fmf_levels(K39_params);

##################################################################################################
# STERN–GERLACH EXPERIMENT
##################################################################################################

# ── Camera: intrinsic properties ────────────────────────────────────────────────────────────────
const CAM_PIXEL_SIZE  = 6.5e-6            # Physical pixel size                 [m]
const CAM_NX_PIXELS   = 2160              # Number of pixels along x
const CAM_NZ_PIXELS   = 2560              # Number of pixels along z

# ── Simulation resolution (camera binning) ──────────────────────────────────────────────────────
const SIM_BIN_X       = 1                 # Binning along x
const SIM_BIN_Z       = 1                 # Binning along z
const SIM_PIXEL_X     = SIM_BIN_X * CAM_PIXEL_SIZE      # Effective pixel size along x [m]
const SIM_PIXEL_Z     = SIM_BIN_Z * CAM_PIXEL_SIZE      # Effective pixel size along z [m]
const SIM_NX_PIXELS   = CAM_NX_PIXELS ÷ SIM_BIN_X       # Number of x-pixels after binning
const SIM_NZ_PIXELS   = CAM_NZ_PIXELS ÷ SIM_BIN_Z       # Number of z-pixels after binning

# Spatial axes, shifted to the pixel centres [m]
const X_POSITION      = pixel_coordinates(SIM_NX_PIXELS, SIM_BIN_X, SIM_PIXEL_X)
const Z_POSITION      = pixel_coordinates(SIM_NZ_PIXELS, SIM_BIN_Z, SIM_PIXEL_Z)

println("""
***************************************************
CAMERA FEATURES
    Number of pixels        : $(CAM_NX_PIXELS) × $(CAM_NZ_PIXELS)
    Pixel size              : $(1e6*CAM_PIXEL_SIZE) μm

SIMULATION INFORMATION
    Binning                 : $(SIM_BIN_X) × $(SIM_BIN_Z)
    Effective pixels        : $(SIM_NX_PIXELS) × $(SIM_NZ_PIXELS)
    Pixel size              : $(1e6*SIM_PIXEL_X)μm × $(1e6*SIM_PIXEL_Z)μm
    xlims                   : ($(round(1e3*minimum(X_POSITION), digits=4)) mm, $(round(1e3*maximum(X_POSITION), digits=4)) mm)
    zlims                   : ($(round(1e3*minimum(Z_POSITION), digits=4)) mm, $(round(1e3*maximum(Z_POSITION), digits=4)) mm)
***************************************************
""")

# ── Apparatus geometry common to every setup ────────────────────────────────────────────────────
const T_CELSIUS    = 205.0             # Furnace temperature                 [°C]
const T_K          = 273.15 + T_CELSIUS  # Furnace temperature               [K]
const X_FURNACE    = 2.0e-3            # Furnace aperture (x)                [m]
const Z_FURNACE    = 100e-6            # Furnace aperture (z)                [m]
const X_SLIT       = 4.0e-3            # Pre-SG slit (x)                     [m]
const Z_SLIT       = 300e-6            # Pre-SG slit (z)                     [m]
const R_APERTURE   = 5.8e-3 / 2        # Post-SG circular aperture radius    [m]
const Y_SLITTOSG   = 44.0e-3           # Slit → SG magnet                    [m]
const Y_SG         = 7.0e-2            # SG magnet length                    [m]
const R_TUBE       = 35e-3 / 2         # Connecting pipe radius              [m]

# ── Apparatus geometry that depends on the setup ────────────────────────────────────────────────
const SG_SETUPS = Dict(
    "2025" => (
        Y_FURNACETOSLIT = 224.0e-3,       # Furnace → slit                      [m]
        Y_SGTOSCREEN    = 320.0e-3,       # SG magnet → screen                  [m]
        Y_SGTOAPERTURE  = 42.0e-3,        # SG magnet → post-SG aperture        [m]
    ),
    "2026" => (
        Y_FURNACETOSLIT = 541.75e-3,
        Y_SGTOSCREEN    = 395.25e-3,
        Y_SGTOAPERTURE  = 1.0e-3,
    ),
)
# Select the setup: edit the default here, or set ENV["SG_SETUP"] = "2025" before running
const SG_SETUP = get(ENV, "SG_SETUP", "2026")
haskey(SG_SETUPS, SG_SETUP) ||
    error("Unknown setup \"$SG_SETUP\". Valid options: $(join(sort(collect(keys(SG_SETUPS))), ", ")).")
const SETUP = SG_SETUPS[SG_SETUP]
@info "Apparatus setup" SG_SETUP

const Y_FURNACETOSLIT = SETUP.Y_FURNACETOSLIT
const Y_SGTOSCREEN    = SETUP.Y_SGTOSCREEN
const Y_SGTOAPERTURE  = SETUP.Y_SGTOAPERTURE

effusion_params = BeamEffusionParams(X_FURNACE,Z_FURNACE,X_SLIT,Z_SLIT,Y_FURNACETOSLIT,T_K,K39_params);
println("""
***************************************************
SETUP FEATURES ($(SG_SETUP))
    Temperature             : $(T_K) K
    Furnace aperture (x,z)  : ($(1e3*X_FURNACE)mm , $(1e6*Z_FURNACE)μm)
    Slit (x,z)              : ($(1e3*X_SLIT)mm , $(1e6*Z_SLIT)μm)
    Post-SG aperture radius : $(1e3*R_APERTURE)mm
    Furnace → Slit          : $(1e3*Y_FURNACETOSLIT)mm
    Slit → SG magnet        : $(1e3*Y_SLITTOSG)mm
    SG magnet               : $(1e3*Y_SG)mm
    SG magnet → Screen      : $(1e3*Y_SGTOSCREEN)mm
    SG magnet → Aperture    : $(1e3*Y_SGTOAPERTURE)mm
    Tube radius             : $(1e3*R_TUBE)mm
***************************************************
""")
# Setting the variables for the module
TheoreticalSimulation.DEFAULT_camera_pixel_size = CAM_PIXEL_SIZE;
TheoreticalSimulation.DEFAULT_x_pixels          = CAM_NX_PIXELS;
TheoreticalSimulation.DEFAULT_z_pixels          = CAM_NZ_PIXELS;
TheoreticalSimulation.DEFAULT_x_furnace         = X_FURNACE;
TheoreticalSimulation.DEFAULT_z_furnace         = Z_FURNACE;
TheoreticalSimulation.DEFAULT_x_slit            = X_SLIT;
TheoreticalSimulation.DEFAULT_z_slit            = Z_SLIT;
TheoreticalSimulation.DEFAULT_y_FurnaceToSlit   = Y_FURNACETOSLIT;
TheoreticalSimulation.DEFAULT_y_SlitToSG        = Y_SLITTOSG;
TheoreticalSimulation.DEFAULT_y_SG              = Y_SG;
TheoreticalSimulation.DEFAULT_y_SGToScreen      = Y_SGTOSCREEN;
TheoreticalSimulation.DEFAULT_R_tube            = R_TUBE;
TheoreticalSimulation.DEFAULT_c_aperture        = R_APERTURE;
TheoreticalSimulation.DEFAULT_y_SGToAperture    = Y_SGTOAPERTURE;
##################################################################################################
function standard_error(x)
    return std(x; corrected=true) ./ sqrt.(length(x))
end
##################################################################################################

# ── CQD fit result ──────────────────────────────────────────────────────────────────────────────
const KI_FIT = 1.73e-6                    # Fitted induction coefficient kᵢ (dimensionless)

# ── CQD 8M simulation (2026Q2 setup): kᵢ grid, source files and coil currents ───────────────────
const CQD_DIR           = joinpath(BASE_PATH, "SIMULATIONS", "2026Q2_SETUP", "CQD_T205_8M_Bexp")
const CQD_PROFILES_PATH = joinpath(CQD_DIR, "cqd_8M_up_profiles.jld2")
isfile(CQD_PROFILES_PATH) || error("CQD profiles file not found: $CQD_PROFILES_PATH")

const CQD_BRANCH, CQD_kis, CQD_files, CQD_currents = jldopen(CQD_PROFILES_PATH, "r") do file
    branch = file["meta/branch"]          # "up" or "dw"
    kis    = file["meta/ki"]              # kᵢ grid (plain values; the group keys store them ×1e6)
    files  = file["meta/files"]           # source *_screen.jld2 file for each kᵢ, same order
    # Currents are stored per profile; read them from the first (branch, kᵢ, nz, σw, λ0) entry
    key0   = JLD2_MyTools.make_keypath_cqd(Symbol(branch), 1e6 * kis[1],
                                           file["meta/nz"][1], file["meta/σw"][1], file["meta/λ0"][1])
    prof   = file[key0]
    Ic     = [prof[i][:Icoil] for i in sort!(collect(keys(prof)))]
    return branch, kis, files, Ic
end
@assert length(CQD_kis) == length(CQD_files) "meta/ki and meta/files have different lengths"
@info "CQD 8M profiles" branch = CQD_BRANCH n_ki = length(CQD_kis) n_currents = length(CQD_currents) ki_range = extrema(CQD_kis)

# ── Simulated kᵢ closest to KI_FIT ──────────────────────────────────────────────────────────────
# The grid is log-spaced (1, 2, …, 9 per decade), so compare by ratio, i.e. log distance
const J_FIT       = argmin(abs.(log.(CQD_kis) .- log(KI_FIT)))
const KI_SIM_FIT  = CQD_kis[J_FIT]
const FILE_KI_FIT = CQD_files[J_FIT]
const PATH_KI_FIT = joinpath(CQD_DIR, CQD_BRANCH, FILE_KI_FIT)
@info "Closest simulated kᵢ to KI_FIT" KI_FIT KI_SIM_FIT index = J_FIT ratio = KI_SIM_FIT / KI_FIT file = FILE_KI_FIT

# ── Screen data for that kᵢ (≈16 GB on disk; takes about a minute to load) ──────────────────────
# data[i] : one row per atom reaching the screen at current CQD_currents[i], 11 columns (SI):
#   1–3 x0, y0, z0 │ 4–6 v0x, v0y, v0z │ 7–8 θe, θn │ 9–10 x_screen, z_screen │ 11 v_z_exit
isfile(PATH_KI_FIT) || error("CQD screen file not found: $PATH_KI_FIT")
cqd_screen = load(PATH_KI_FIT, "screen")
isapprox(cqd_screen[:ki], KI_SIM_FIT; rtol=1e-9) ||
    error("kᵢ stored in $FILE_KI_FIT ($(cqd_screen[:ki])) does not match meta/ki ($KI_SIM_FIT)")
cqd_screen[:Icoils] == CQD_currents ||
    error("Currents stored in $FILE_KI_FIT do not match those in the profiles file")
cqd_ki = cqd_screen[:data]                # OrderedDict{Int, Matrix{Float64}}, keys 1:length(CQD_currents)
@info "Loaded CQD screen data" N = cqd_screen[:N] T = cqd_screen[:T] ki = cqd_screen[:ki] atoms_per_current = extrema(size(m, 1) for m in values(cqd_ki))

# ── Collapse time τc = 1 / (kᵢ |γₑ| B(I)) ──────────────────────────────────────────────────────────
# I = 0 is excluded: B → 0 there and τc diverges
const I_POS         = findall(>(0), CQD_currents)          # indices of currents with I > 0
const IC_POS        = CQD_currents[I_POS]                 # those currents [A]
number_precessions  = round(1 / (TWOπ * KI_FIT))          # ≈ 1/(2π kᵢ)
collapse_time       = inv.(KI_FIT * abs(γₑ) .* TheoreticalSimulation.BvsI.(IC_POS))   # τc(I) [s]

# ── Figure helpers ──────────────────────────────────────────────────────────────────────────────
"Decade ticks `(positions, labels)` for a log10 axis, e.g. `latex_log_ticks(-3:0)`."
latex_log_ticks(pows) = (exp10.(pows), [L"10^{%$p}" for p in pows])

"Integer decade exponents spanning the (positive) values in `v`, e.g. 4.4–6321 → 0:4."
decade_range(v) = floor(Int, log10(minimum(v))):ceil(Int, log10(maximum(v)))

# ── Figure: collapse time vs coil current ───────────────────────────────────────────────────────
let
    τc_us = 1e6 .* collapse_time                          # [μs]
    ydec  = decade_range(τc_us)                           # y range from the data (old ylims clipped 1 mA)

    fig = Figure()
    ax  = Axis(fig[1, 1];
        xlabel      = "Current (A)",
        ylabel      = "Collapse time (μs)",
        xscale      = log10,                yscale      = log10,
        xticks      = latex_log_ticks(-3:0), yticks     = latex_log_ticks(ydec),
        xminorticks = IntervalsBetween(9),  yminorticks = IntervalsBetween(9),
    )
    lines!(ax, IC_POS, τc_us; color = :blue, linewidth = 2, label = L"Collapse time $\tau_{c}$")
    xlims!(ax, 1e-3, 1)
    ylims!(ax, exp10(first(ydec)), exp10(last(ydec)))
    axislegend(ax; position = :rt)

    save_figure(fig, "collapse_time")
    display(fig)
end

# ── Time of flight through the SG magnet, Δt_SG = Y_SG / v0y, for every atom reaching the screen ──
const V0Y_COL  = 5                        # column of v0y [m/s] in cqd_ki[i] (see column list above)
const TOF_BAND = :std                     # ribbon: :std = spread of Δt_SG among the atoms
                                          #         :sem = standard error of the mean (invisible for ~4M atoms)
tof_stats = map(I_POS) do i
    t = Y_SG ./ @view(cqd_ki[i][:, V0Y_COL])              # Δt_SG per atom [s]
    (mean = mean(t), std = std(t), sem = standard_error(t))
end
travel_times = getfield.(tof_stats, :mean)               # ⟨Δt_SG⟩(I) [s]
travel_band  = getfield.(tof_stats, TOF_BAND)            # ribbon half-width [s]

@info @sprintf("Time of flight through the SG: ⟨Δt_SG⟩ = %.2f–%.2f μs over the currents; spread among atoms σ ≈ %.1f μs",
               1e6 * minimum(travel_times), 1e6 * maximum(travel_times), 1e6 * mean(getfield.(tof_stats, :std)))

# ── Figure: time of flight vs coil current ──────────────────────────────────────────────────────
let
    μ   = 1e6 .* travel_times                             # [μs]
    δ   = 1e6 .* travel_band                              # [μs]
    lbl = L"Time of flight $\Delta t_{\mathrm{SG}}$"

    fig = Figure()
    ax  = Axis(fig[1, 1];
        xlabel      = "Current (A)",
        ylabel      = "Time of flight (μs)",
        xscale      = log10,
        xticks      = latex_log_ticks(-3:0),
        xminorticks = IntervalsBetween(9),
    )
    band!(ax, IC_POS, μ .- δ, μ .+ δ; color = (:dodgerblue3, 0.1), label = lbl)
    scatterlines!(ax, IC_POS, μ; color = :dodgerblue3, linewidth = 2,
        marker = :circle, markersize = 5, markercolor = :white, strokecolor = :dodgerblue3, strokewidth = 1,
        label = lbl)
    xlims!(ax, 1e-3, 1)
    axislegend(ax; position = :lb, merge = true)          # band + line shown as one legend entry

    save_figure(fig, "time_flight")
    display(fig)
end


###############################################################################################################
###############################################################################################################
###############################################################################################################
###############################################################################################################
###############################################################################################################
###############################################################################################################
###############################################################################################################
###############################################################################################################
# Coil currents
Icoils = [0.00,
            0.001,0.002,0.003,0.004,0.005,0.006,0.007,0.008,0.009,
            0.010,0.015,0.020,0.025,0.030,0.035,0.040,0.045,0.050,
            0.055,0.060,0.065,0.070,0.075,0.080,0.085,0.090,0.095,
            0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,
            0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,1.00
];
nI = length(Icoils);

ki_6M = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 
        1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 
        2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 
        3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 
        4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5.0, 
        5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 6.0, 
        6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9, 7.0, 
        7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9, 8.0, 
        8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9, 9.0, 
        9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9, 10.0, 
        100.0, 1000.0, 10000.0, 100000.0]



cqd_ki_path = joinpath(BASE_PATH,"SIMULATIONS","2025_SETUP","CQD_T205_6M","up","cqd_6000000_ki034_up_screen.jld2");
cqd_ki = load(cqd_ki_path,"screen")[:data]

Ic = Icoils[2:end]

number_precessions = round(1/(TWOπ*KI_FIT))
collapse_time = inv.(KI_FIT * abs(γₑ)* TheoreticalSimulation.BvsI.(Ic))

fig = plot(Ic,1e6*collapse_time,
    label=L"Collapse time $\tau_{c}$",
    line=(:blue,2),
    xlabel="Current (A)",
    ylabel="Collapse time (μs)",
    xaxis=:log10,
    yaxis=:log10,
    xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    yticks = ([1, 10, 100], [L"10^{0}", L"10^{1}", L"10^{2}"]),
    xlims=(1e-3,1),
    ylims=(1,3500)
)
savefig(fig, joinpath(OUTDIR,"collapse_time.png"))

travel_times = [mean(inv.(cqd_ki[ic][:,5] / Y_SG)) for ic=2:47]
fig = plot(Ic,
    1e6*travel_times,
    ribbon=1e6*[standard_error(inv.(cqd_ki[ic][:,5] / Y_SG)) for ic=2:47],
    label=L"Time of flight $\Delta t_{\mathrm{SG}}$",
    line=(:solid,:dodgerblue3,2),
    marker=(:circle,:white,2),
    markerstrokecolor=:dodgerblue3,
    xlabel="Current (A)",
    ylabel="Time of flight (μs)",
    xaxis=:log10,
    xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    xlims=(1e-3,1),
    fillalpha=0.1,
    legend=:bottomleft,
)
@info @sprintf("The mean time of flight is (%d ± %d) μs ",mean(1e6*travel_times),std(1e6*travel_times))
savefig(fig, joinpath(OUTDIR,"time_flight.png"))




plot(Ic,
    1e6*travel_times,
    ribbon=1e6*[standard_error(inv.(cqd_ki[ic][:,5] / 0.07)) for ic=2:47],
    line=(:solid,:dodgerblue3,2),
    label=L"Time of flight $\Delta t_{\mathrm{SG}}$",
    xaxis=:log10,
    xticks = ([1e-2, 1e-1, 1.0], [L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    xlims=(1e-2,1),
    fillalpha=0.1,
)
plot!(Ic,1e6*collapse_time,
    label=L"Collapse time $\tau_{c}$",
    line=(:darkgreen,2),
    xlabel="Current (A)",
    ylabel="Time (μs)",
    xaxis=:log10,
    yaxis=:log10,
    xticks = xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    yticks = ([1, 10, 100], [L"10^{0}", L"10^{1}", L"10^{2}"]),
    xlims=(1e-3,1),
    ylims=(1,4000),
    legend=:bottomleft
)

fig = plot(Ic,travel_times ./ collapse_time,
    label=L"$\Delta t_{\mathrm{SG}} / \tau_{c}$",
    line=(:red,2),
    xaxis=:log10,
    yaxis=:log10,
    xlims=(1e-2,1),
    ylims=(0.7,40),
    xticks = ([1e-2, 1e-1, 1.0], [L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    xlabel="Current (A)",
    ylabel="Number of collapse times",
    size=(800,600),
    left_margin=3mm,
    legendfontsize=12,
)
hspan!([0.1,1], color=:black, fillalpha=0.2, label=false)
savefig(fig, joinpath(OUTDIR,"collapse_cycles.png"))

plot(Ic, inv.(travel_times ./ collapse_time),
    label=L"$\tau_{c} / \Delta t_{\mathrm{SG}} $",
    line=(:red,2),
    xaxis=:log10,
    yaxis=:log10,
    xlims=(1e-2,1),
    # ylims=(0.7,40),
    xticks = ([1e-2, 1e-1, 1.0], [L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    xlabel="Current (A)",
    ylabel= nothing,
    size=(800,600),
    left_margin=3mm,
    legendfontsize=12,
)


###########################################################################################
#******************************************************************************************
#+++++++++++++++++++++ Magnetic field measurements ++++++++++++++++++++++++++++++++++++++++



data_directories = ["20260220", "20260225", "20260226am","20260226pm","20260227", "20260303", "20260306r1", "20260306r2"]
no = length(data_directories);
colores = palette(:darkrainbow, no);

exp_data = Vector{Matrix{Float64}}(undef, no)
for (idx, dir) in enumerate(data_directories)
    data = load(joinpath(@__DIR__,"EXPERIMENTS",dir,"data_processed.jld2"),"data")
    Ic = data[:Currents]
    Bz = data[:BzTesla]
    exp_data[idx] = hcat(Ic,Bz)
end

fig1 = plot(xlabel="Currents (A)",
    ylabel="Magnetic field (mT)");
for (idx, dir) in enumerate(data_directories)
    data = exp_data[idx]
    Ic = data[:,1]
    Bz = data[:,2]

    plot!(fig1, Ic, 1000*Bz,
        label="$(dir) (degauss = $(round(1e3*Ic[1]; digits=6))mA , $(Int(round(1e4*Bz[1])))G )",
        marker=(:circle, 2, :white),
        markerstrokecolor=colores[idx],
        line=(:dot, colores[idx], 1)
    )

end
plot!(fig1,Icoils[2:end], 1e3*TheoreticalSimulation.BvsI.(Icoils)[2:end],
    label="SG manual",
    line=(:solid,2,:black));
display(fig1)
plot!(fig1,
    xscale=:log10,
    yscale=:log10,
    xlims=(1e-3,1.02),
    ylims=(1e-2,1e3),
    xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    yticks = ([0.01, 0.1, 1, 10, 100], [L"10^{-2}", L"10^{-1}", L"10^{0}", L"10^{1}", L"10^{2}"]),
    legend=:bottomright,
    legendfontsize = 6,
    foreground_color_legend = nothing,
    background_color_legend = nothing,
);
display(fig1)

fig2 = plot(xlabel="Currents (A)",
    ylabel="Magnetic field (mT)");
for (idx, dir) in enumerate(data_directories)
    data = exp_data[idx]
    Ic = data[:,1]
    Bz = data[:,2]

    plot!(fig2, Ic, 1000*Bz,
        label="$(dir) (degauss = $(round(1e3*Ic[1]; digits=6))mA , $(Int(round(1e4*Bz[1])))G )",
        marker=(:circle, 2, :white),
        markerstrokecolor=colores[idx],
        line=(:dot, colores[idx], 1)
    )

end
plot!(fig2,Icoils, 1e3*TheoreticalSimulation.BvsI.(Icoils),
    label="SG manual",
    line=(:solid,2,:black));
plot!(fig2,
    # xscale=:log10,
    # yscale=:log10,
    # xlims=(1e-3,1.02),
    # ylims=(1e-2,1e3),
    # xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    # yticks = ([0.01, 0.1, 1, 10, 100], [L"10^{-2}", L"10^{-1}", L"10^{0}", L"10^{1}", L"10^{2}"]),
    legend=:bottomright,
    legendfontsize = 6,
    foreground_color_legend = nothing,
    background_color_legend = nothing,
);
display(fig2)

fig3 = plot(xlabel="Currents (A)",
    ylabel="Magnetic field (mT)");
for (idx, dir) in enumerate(data_directories)
    data = exp_data[idx]
    Ic = data[:,1]
    Bz = data[:,2]

    plot!(fig3, Ic, 1000*Bz,
        label="$(dir) (degauss = $(round(1e3*Ic[1]; digits=6))mA , $(Int(round(1e4*Bz[1])))G )",
        marker=(:circle, 2, :white),
        markerstrokecolor=colores[idx],
        line=(:dot, colores[idx], 1)
    )

end
plot!(fig3,Icoils, 1e3*TheoreticalSimulation.BvsI.(Icoils),
    label="SG manual",
    line=(:solid,2,:black));
plot!(fig3,
    # xscale=:log10,
    # yscale=:log10,
    xlims=(0.0,15e-3),
    ylims=(-5,15),
    # xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    # yticks = ([0.01, 0.1, 1, 10, 100], [L"10^{-2}", L"10^{-1}", L"10^{0}", L"10^{1}", L"10^{2}"]),
    legend=:bottomright,
    legendfontsize = 6,
    foreground_color_legend = nothing,
    background_color_legend = nothing,
);
display(fig3)


BvsI_comparison = Vector{Matrix{Float64}}(undef, no)
for (idx, dir) in enumerate(data_directories)
    vs = exp_data[idx]

    mask, inds, rows_view = subset_rows_by_cols(vs, [1,2]; thr=1e-3, include_equal = true)
    BvsI_comparison[idx] = Matrix(rows_view)  # store a copy; or keep the view (see B)
end


fig4 = plot(xlabel="Currents (A)",
    ylabel=L"$B_{\mathrm{exp}} / B_{\mathrm{manual}}$")
for (idx, dir) in enumerate(data_directories)
    B_ratio = BvsI_comparison[idx][:,2] ./ TheoreticalSimulation.BvsI.(BvsI_comparison[idx][:,1])
    
    plot!(fig4,  BvsI_comparison[idx][:,1] , B_ratio,
        label=data_directories[idx],
        marker=(:circle, 2, :white),
        markerstrokecolor=colores[idx],
        line=(:solid,1,colores[idx])
    )
    y0 , σ0 = mean(B_ratio), standard_error(B_ratio)

    x = range(1e-3, 1.1, length=200)
    plot!(fig4, x, fill(y0, length(x)),
     ribbon = σ0,
     color = colores[idx],
     fillalpha = 0.25,
     line=(:dash,0.5,colores[idx]),
     label = "$(round(y0; digits=3)) ± $(round(σ0; sigdigits=1))")
    # hline!([y0], ine=(:dot,0.5,colores[idx]), label= "")
end
plot!(fig4,
    legend=:bottomright,
    xscale=:log10,
    yscale=:log10,
    xlims=(1e-3,1.05),
    ylims=(3e-1,2),
    xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    yticks = ([0.01, 0.1, 1, 10], [L"10^{-2}", L"10^{-1}", L"10^{0}", L"10^{1}"]),
    legendfontsize = 6,
    foreground_color_legend = nothing,
    background_color_legend = nothing,
)
display(fig4)

exp_data_corr = Vector{Matrix{Float64}}(undef, no)
for (idx, dir) in enumerate(data_directories)
    exp_data_corr[idx] = hcat(exp_data[idx][:,1] , exp_data[idx][:,2] .- exp_data[idx][1,2] )
end

fig5 = plot(xlabel="Currents (A)",
    ylabel="Magnetic field (mT)",
    title="Shifted B field");
for (idx, dir) in enumerate(data_directories)
    data = exp_data_corr[idx]
    Ic = data[:,1]
    Bz = data[:,2]

    plot!(fig5, Ic, 1000*Bz,
        label="$(dir) (degauss = $(round(1e3*Ic[1]; digits=6))mA , $(Int(round(1e4*Bz[1])))G )",
        marker=(:circle, 2, :white),
        markerstrokecolor=colores[idx],
        line=(:dot, colores[idx], 1)
    )

end
plot!(fig5,Icoils[2:end], 1e3*TheoreticalSimulation.BvsI.(Icoils)[2:end],
    label="SG manual",
    line=(:solid,2,:black));
plot!(fig5,
    xscale=:log10,
    yscale=:log10,
    xlims=(1e-3,1.02),
    ylims=(1e-2,1e3),
    xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    yticks = ([0.01, 0.1, 1, 10, 100], [L"10^{-2}", L"10^{-1}", L"10^{0}", L"10^{1}", L"10^{2}"]),
    legend=:bottomright,
    legendfontsize = 6,
    foreground_color_legend = nothing,
    background_color_legend = nothing,
);
display(fig5)

fig6 = plot(xlabel="Currents (A)",
    ylabel="Magnetic field (mT)",
    title="Shifted B field");
for (idx, dir) in enumerate(data_directories)
    data = exp_data_corr[idx]
    Ic = data[:,1]
    Bz = data[:,2]

    plot!(fig6, Ic, 1000*Bz,
        label="$(dir) (degauss = $(round(1e3*Ic[1]; digits=6))mA , $(Int(round(1e4*Bz[1])))G )",
        marker=(:circle, 2, :white),
        markerstrokecolor=colores[idx],
        line=(:dot, colores[idx], 1)
    )

end
plot!(fig6,Icoils, 1e3*TheoreticalSimulation.BvsI.(Icoils),
    label="SG manual",
    line=(:solid,2,:black));
plot!(fig6,
    # xscale=:log10,
    # yscale=:log10,
    # xlims=(1e-3,1.02),
    # ylims=(1e-2,1e3),
    # xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    # yticks = ([0.01, 0.1, 1, 10, 100], [L"10^{-2}", L"10^{-1}", L"10^{0}", L"10^{1}", L"10^{2}"]),
    legend=:bottomright,
    legendfontsize = 6,
    foreground_color_legend = nothing,
    background_color_legend = nothing,
);
display(fig6)

fig7 = plot(xlabel="Currents (A)",
    ylabel="Magnetic field (mT)",
    title="Shifted B field");
for (idx, dir) in enumerate(data_directories)
    data = exp_data_corr[idx]
    Ic = data[:,1]
    Bz = data[:,2]

    plot!(fig7, Ic, 1000*Bz,
        label="$(dir) (degauss = $(round(1e3*Ic[1]; digits=6))mA , $(Int(round(1e4*Bz[1])))G )",
        marker=(:circle, 2, :white),
        markerstrokecolor=colores[idx],
        line=(:dot, colores[idx], 1)
    )

end
plot!(fig7,Icoils, 1e3*TheoreticalSimulation.BvsI.(Icoils),
    label="SG manual",
    line=(:solid,2,:black));
plot!(fig7,
    # xscale=:log10,
    # yscale=:log10,
    xlims=(0.0,15e-3),
    ylims=(-5,15),
    # xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    # yticks = ([0.01, 0.1, 1, 10, 100], [L"10^{-2}", L"10^{-1}", L"10^{0}", L"10^{1}", L"10^{2}"]),
    legend=:bottomright,
    legendfontsize = 6,
    foreground_color_legend = nothing,
    background_color_legend = nothing,
);
display(fig7)

BvsI_comparison_corr = Vector{Matrix{Float64}}(undef, no)
for (idx, dir) in enumerate(data_directories)
    vs = exp_data_corr[idx]

    mask, inds, rows_view = subset_rows_by_cols(vs, [1,2]; thr=1e-3, include_equal = true)
    BvsI_comparison_corr[idx] = Matrix(rows_view)  # store a copy; or keep the view (see B)
end


fig8 = plot(xlabel="Currents (A)",
    ylabel=L"$B_{\mathrm{exp}} / B_{\mathrm{manual}}$",
    title="Shifted B field")
for (idx, dir) in enumerate(data_directories)
    B_ratio = BvsI_comparison_corr[idx][:,2] ./ TheoreticalSimulation.BvsI.(BvsI_comparison_corr[idx][:,1])
    
    plot!(fig8,
        BvsI_comparison_corr[idx][:,1] , B_ratio,
        label=data_directories[idx],
        marker=(:circle, 2, :white),
        markerstrokecolor=colores[idx],
        line=(:solid,1,colores[idx])
    )
    y0 , σ0 = mean(B_ratio), standard_error(B_ratio)

    x = range(1e-3, 1.1, length=200)
    plot!(fig8,
    x, fill(y0, length(x)),
    ribbon = σ0,
    color = colores[idx],
    fillalpha = 0.25,
    line=(:dash,0.5,colores[idx]),
    label = "$(round(y0; digits=3)) ± $(round(σ0; sigdigits=1))")
end
plot!(fig8,legend=:bottomright,
    xscale=:log10,
    yscale=:log10,
    xlims=(1e-3,1.05),
    ylims=(3e-1,2),
    xticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    yticks = ([0.01, 0.1, 1, 10], [L"10^{-2}", L"10^{-1}", L"10^{0}", L"10^{1}"]),
    legendfontsize = 6,
    foreground_color_legend = nothing,
    background_color_legend = nothing,
)
display(fig8)


plot(fig1,fig5,
layout=(1,2),
size=(1000,600),
left_margin=5mm,
bottom_margin=2mm,
)

plot(fig2,fig6, fig3,fig7,
layout=(2,2),
size=(1000,600),
left_margin=5mm,
bottom_margin=2mm,
)

plot(fig4,fig8,
layout=(1,2),
size=(1000,600),
left_margin=5mm,
bottom_margin=2mm,
)



########################################################################################
#+++++++++++++++++++++++++++ Kahraman & Ku +++++++++++++++++++++++++++++++++++++++++++++
data_directories = ["20260220", "20260225", "20260226am","20260226pm","20260227", "20260303", "20260306r1", "20260306r2"]
colores = palette(:darkrainbow,8)

fig = plot(
    xlabel="Currents (mA)",
    ylabel=L"$F=1$ Peak position (mm)"
);
for (idx,dir) in enumerate(data_directories)
    kk_path = joinpath(@__DIR__, "EXPDATA_ANALYSIS","summary", dir, dir * "_report_summary.jld2")
    data = jldopen(kk_path, "r") do file
        ic = file["meta/Currents"]
        bz = file["meta/BzTesla"]

        dd = file[JLD2_MyTools.make_keypath_exp(dir,2,0.01)]
        return ( Ic=ic, Bz=bz, F1 = dd[:fw_F1_peak_pos_raw], F2 = dd[:fw_F2_peak_pos_raw], C0 = dd[:centroid_fw_mm] )
    end

    plot!(fig,
        1000*data.Ic, data.F1[1],
        yerror = data.F1[2],
        seriestype=:scatter,
        label="$(dir) (degauss = $(round(1e3*data.Ic[1]; digits=6))mA , $(Int(round(1e4*data.Bz[1])))G )",
        marker=(:circle, 2, :white),
        markerstrokecolor=colores[idx],
    )
    plot!(fig,
        1000*data.Ic, data.F1[1],
        seriestype=:line,
        label= nothing,
        line=(:solid,0.3,colores[idx]),
        color = colores[idx],
        fillalpha=0.10,
    )

    # plot!(fig,
    #     1000*data.Ic, data.F2,
    #     label="",
    #     marker=(:circle, 2, :white),
    #     markerstrokecolor=colores[idx],
    #     line=(:dash,1,colores[idx]))

    # hline!(fig, [data.C0[1]], label="",line=(:dash,1,colores[idx]))

end
display(fig)
plot!(fig,
    xlims=(0,25),
    ylims=(8.83,8.90),
    legendfontsize=6,
    foreground_color_legend = nothing,
)
plot!(fig,
    xlims=(750,1010),
    ylims=(10.30,10.90),
    legendfontsize=6,
    foreground_color_legend = nothing,
)

JLD2_MyTools.show_exp_summary(kk_path, dir)
using Statistics
using StatsBase
using Plots



data_directories = ["20260220","20260225","20260226am","20260226pm","20260227","20260303"]
dir = data_directories[6]
colores = palette(:darkrainbow,no)

kk_path = joinpath(@__DIR__, "EXPDATA_ANALYSIS","summary", dir, dir * "_report_summary.jld2")
data = jldopen(kk_path, "r") do file
    ic = file["meta/Currents"]
    bz = file["meta/BzTesla"]

    dd = file[JLD2_MyTools.make_keypath_exp(dir,2,0.01)]
    return ( Ic=ic, Bz=bz, F1 = dd[:fw_F1_peak_pos_raw], F2 = dd[:fw_F2_peak_pos_raw], C0 = dd[:centroid_fw_mm] )
end
data.C0

data_centroid_fw  = 0.5 * (data.F1[1] + data.F2[1])
data_δcentroid_fw = round.(0.5 * sqrt.(data.F1[2].^2 + data.F2[2].^2) ; sigdigits=1)
post_threshold_mean(data_centroid_fw, data.Ic, data_δcentroid_fw;
                                 threshold=0.010,
                                 half_life=5,
                                 eps=1e-6,
                                 weighted=true)


MyExperimentalAnalysis.post_threshold_mean(data_centroid_fw, data.Ic, data_δcentroid_fw;
                                 threshold=0.010,
                                 half_life=5,
                                 eps=1e-6,
                                 weighted=false)





centroid_fw = Matrix{Float64}(undef, no, 2)
for (i,dir) in enumerate(data_directories)
    kk_path = joinpath(@__DIR__, "EXPDATA_ANALYSIS","summary", dir, dir * "_report_summary.jld2")

    data = jldopen(kk_path, "r") do file
        dd = file[JLD2_MyTools.make_keypath_exp(dir,2,0.01)]
    end

    centroid_fw[i,1] = data[:centroid_fw_mm][1]
    centroid_fw[i,2] = round(data[:centroid_fw_mm][2], digits=3)

end

plot(data_directories, centroid_fw[:,1],
label="Zero positions (mm)",
 color=:blue,
 marker=(:circle,:white,4),
 markerstrokecolor=:blue,
 line=(:solid,2,:blue),
 yerror = centroid_fw[:,2] )





