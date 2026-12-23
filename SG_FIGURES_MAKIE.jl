##################################################################################################
#  PREPARATION OF FIGURES FOR FINAL MANUSCRIPT
#  Kelvin Titimbo - California Institute of Technology - July 2026
##################################################################################################
#
#  ORGANISATION
#  ----------------------------------------------------------------------------------------------
#  §0  Environment, paths, physical constants, apparatus geometry, and ALL shared infrastructure
#      (saving, tick formatters, interpolation, JLD2 inspection, model colours/labels, theme).
#      DATASET_YEAR ("2025" / "2026") selects the geometry, field calibration and every input.
#  §1  Stern-Gerlach magnet geometry
#  §2  K-39 effective magnetic moment (Breit-Rabi) vs coil current
#  §3  Experimental patterns: F=1 / F=2 mean images with profiles
#  §4  Coil-current grid and the CQD induction-term run     (inputs for §5 and §6)
#  §5  Collapse time vs time of flight
#  §6  Model-experiment agreement vs current and vs collapse cycles
#  §7  Beam splitting: measured F=1 position vs CQD and QM
#  §8  Run manifest
#
#  Every section defines the functions it needs immediately above the figures that use them, and
#  each figure lives in its own `let ... end` block. After §0 has run, §1, §2, §3, §6 and §7 can
#  be evaluated independently; §5 needs §4, and §6 additionally needs `cqd_times` from §5 for the
#  collapse-cycle abscissa. Nothing else is shared between sections.
#
#  OPEN ITEMS
#  ----------------------------------------------------------------------------------------------
#   * §1: the ±3 mm `hspan!` band is not the slit (Z_SLIT = 0.3 mm). Name what it represents and
#     derive it from a constant (pole-gap half-height?) before writing the caption.
#   * §0: confirm the 2025 experiment file — 20260827 has the two-magnet (SG0 + SG1) layout of
#     the Aug–Sep 2026 runs; the single-magnet 2025-setup runs are the legacy files (20260220…).
#   * §0: ~15 packages are loaded but unused here; prune once the `include`d module files are
#     confirmed to carry their own `using` statements.
#
#  FIGURE SIZING FOR A ONE-COLUMN LETTER-PAPER MANUSCRIPT
#  ----------------------------------------------------------------------------------------------
#  CairoMakie's `size` is in points for vector output (`pt_per_unit = 1`), and 1 pt = 1/72 in, so
#  a figure is printed at its true size only when `size[1]` equals the LaTeX line width in points
#  and it is included WITHOUT scaling. US Letter with 1 in margins gives a 6.5 in text block:
#
#      \includegraphics[width=\linewidth]   → 6.5 in  = 468 pt
#      \includegraphics[width=0.9\linewidth] → 5.85 in = 421 pt
#      \includegraphics[width=0.8\linewidth] → 5.2 in  = 374 pt
#
#  Set the figure width to the number you will actually use and DO NOT scale in LaTeX; then the
#  theme's `fontsize` is the printed point size, so 9-10 pt keeps labels legible and consistent
#  with the body text. A figure authored at 800 pt and included at \linewidth is scaled by 0.59,
#  which turns 16 pt labels into 9.4 pt; authored at 1120 pt it is scaled by 0.42, turning the
#  same labels into 6.7 pt. That is why panels of different widths look typographically different
#  in the same paper. The sizes below are left as they are - see FIG_WIDTH_PT when standardising.
##################################################################################################
 
##################################################################################################
## §0  ENVIRONMENT, PATHS, CONSTANTS, APPARATUS GEOMETRY, SHARED INFRASTRUCTURE
##################################################################################################
 
# ── Plotting ────────────────────────────────────────────────────────────────────────────────────
using CairoMakie
using Colors, ColorSchemes
using LaTeXStrings, Printf, PrettyTables
using MathTeXEngine

SAVE_FIG        = true
SHOW_FIGS       = isinteractive()         # display the figures in the REPL; only save them when run as `julia script.jl`
FIG_EXTS        = ("png", "pdf", "svg")   # every figure is written in all of these
FIG_PX_PER_UNIT = 3                # raster resolution; ignored for pdf/svg

# ── Time-stamping ───────────────────────────────────────────────────────────────────────────────
using Dates
const T_START = Dates.now()

# ── Numerics ────────────────────────────────────────────────────────────────────────────────────
using LinearAlgebra, Roots, StatsBase
using Random, Statistics, NaNStatistics
using Interpolations, Loess, Optim, BSplineKit, Polynomials, DSP, LambertW, PolyLog, Alert
using DataStructures, Distributions, StaticArrays

# ── Data I/O ────────────────────────────────────────────────────────────────────────────────────
using OrderedCollections, JLD2
using Pkg
using DelimitedFiles, CSV, DataFrames   # REVIEW: unused in this file

# ── Threads ─────────────────────────────────────────────────────────────────────────────────────
using Base.Threads
LinearAlgebra.BLAS.set_num_threads(4)
@info "BLAS threads"  count = BLAS.get_num_threads()
@info "Julia threads" count = Threads.nthreads()

# ── Paths ───────────────────────────────────────────────────────────────────────────────────────
cd(@__DIR__)
const BASE_PATH = raw"F:\SternGerlachExperiments"
const STUDIES_DIR = joinpath(@__DIR__, "data_studies")

DATASET_YEAR = "2026"                     # ← THE data-set switch: "2025" or "2026"
KI_FIT     = 1.73e-6                    # ← optional hand-set kᵢ; leave unset (or `nothing`) to use
                                          #   fit/cqd/ki of the latest fit archive of the data set

const RUN_STAMP = Dates.format(T_START, "yyyymmddTHHMMSSsss")   # REVIEW: const + timestamp → not re-includable
# Every figure is written as OUTDIR/SG_<experiment_dir>_<name>.<ext>: the names in the section
# headers below are <name> (a leading "SG_" is not repeated), see `figure_filename`.
const OUTDIR    = joinpath(STUDIES_DIR, "FINAL_IMAGES_"* DATASET_YEAR  * "_" * RUN_STAMP)
isdir(OUTDIR) || mkpath(OUTDIR)
@info "Created output directory" OUTDIR

# ── Data set ────────────────────────────────────────────────────────────────────────────────────
# ONE switch selects everything that differs between the 2025 and the 2026 configuration: the
# setup-dependent apparatus distances, the magnetic-field calibration, and every input file. Set
# DATASET_YEAR above (ENV["SG_DATASET"], if set, overrides it). Changing it needs a fresh Julia
# session, because the values below are `const`.
#
#   calibration     : `set_magnetic_field!` mode the simulations and fits of that data set used
#                     (:manual = apparatus-manual B/G tables, :calibration = measured B/G tables)
#   experiment_dir  : folder in BASE_PATH/EXPERIMENTS whose data_processed.jld2 holds the images shown in §3
#   fit_prefix      : k_i-scale fit runs in STUDIES_DIR; the LATEST one (by its timestamp) is read
#                     by §6 and §7
#                     (its `fit/cqd/ki` is the kᵢ used by §4–§5, unless KI_FIT is set by hand above)
#   cqd_dir         : CQD simulation; `cqd_profiles` lists its kᵢ grid and the per-kᵢ screen files
#   image_current_A : coil currents [A] of the §3 image panels, one figure set per entry; every
#                     measured setting matching an entry is plotted (see `current_indices`)
const DATASETS = Dict(
    "2025" => (
        Y_FURNACETOSLIT = 224.0e-3,       # Furnace → slit                      [m]
        Y_SGTOSCREEN    = 320.0e-3,       # SG magnet → screen                  [m]
        Y_SGTOAPERTURE  = 42.0e-3,        # SG magnet → post-SG aperture        [m]
        calibration     = :manual,
        # REVIEW: 20260827 has the two-magnet (SG0 + SG1) layout and lies in the Aug–Sep 2026
        # data used by the 2026 fit; the single-magnet 2025-setup runs are the legacy files
        # (e.g. 20260220). Confirm which run belongs here.
        experiment_dir  = "20260220",
        fit_prefix      = "FIT2025_ki_scale_",
        cqd_dir         = joinpath(BASE_PATH, "SIMULATIONS", "2025_SETUP", "CQD_T205_7M"),
        cqd_profiles    = "cqd_7M_up_profiles.jld2",
        image_current_A = [0.0, 0.5, 1.0],
    ),
    "2026" => (
        Y_FURNACETOSLIT = 541.75e-3,
        Y_SGTOSCREEN    = 395.25e-3,
        Y_SGTOAPERTURE  = 1.0e-3,
        calibration     = :calibration,
        experiment_dir  = "20261112",
        fit_prefix      = "FIT2026_ki_scale_",
        cqd_dir         = joinpath(BASE_PATH, "SIMULATIONS", "2026Q2_SETUP", "CQD_T205_8M_Bexp"),
        cqd_profiles    = "cqd_8M_up_profiles.jld2",
        image_current_A = [0.0, 0.5, 1.0],
    ),
)
const DATASET = get(ENV, "SG_DATASET", DATASET_YEAR)
haskey(DATASETS, DATASET) ||
    error("Unknown data set \"$DATASET\". Valid options: $(join(sort(collect(keys(DATASETS))), ", ")).")
const DS = DATASETS[DATASET]

"""
    latest_fit_dir(prefix; archive = "SG_ki_scale_results.jld2") -> String

Newest run folder in `STUDIES_DIR` whose name starts with `prefix` and that contains `archive`.
Run folders end in a `yyyymmddTHHMMSSsss` stamp, so sorting the names sorts them in time; a
folder without the archive (a run that was interrupted) is skipped.
"""
function latest_fit_dir(prefix::AbstractString; archive::AbstractString = "SG_ki_scale_results.jld2")
    runs = sort(filter(d -> startswith(d, prefix) && isfile(joinpath(STUDIES_DIR, d, archive)),
                       readdir(STUDIES_DIR)))
    isempty(runs) && error("No fit run \"$(prefix)*\" with $archive in $STUDIES_DIR")
    return joinpath(STUDIES_DIR, last(runs))
end

# Input archives of the selected data set
const FIT_DIR         = latest_fit_dir(DS.fit_prefix)
const FIT_ARCHIVE     = joinpath(FIT_DIR, "SG_ki_scale_results.jld2")
const EXPERIMENT_FILE = joinpath(BASE_PATH, "EXPERIMENTS", DS.experiment_dir, "data_processed.jld2")
for p in (FIT_ARCHIVE, EXPERIMENT_FILE, joinpath(DS.cqd_dir, DS.cqd_profiles))
    isfile(p) || error("Input file for data set $DATASET not found: $p")
end
@info "Data set" DATASET calibration = DS.calibration experiment = EXPERIMENT_FILE fit = FIT_ARCHIVE cqd = DS.cqd_dir

const TEMP_DIR = joinpath(@__DIR__,"artifacts", "JuliaTemp")
isdir(TEMP_DIR) || mkpath(TEMP_DIR);
ENV["TMPDIR"] = ENV["TEMP"] = ENV["TMP"] = TEMP_DIR
@info "Temporary directory configured" TEMP_DIR

HOSTNAME = gethostname()
@info "Running on host" HOSTNAME

# ── RNG ─────────────────────────────────────────────────────────────────────────────────────────
base_seed_set = 145
rng_set = MersenneTwister(base_seed_set)   # REVIEW: unused in this file

# ── Custom modules ──────────────────────────────────────────────────────────────────────────────
include("./Modules/atoms.jl")
include("./Modules/samplings.jl")
include("./Modules/JLD2_MyTools.jl")
include("./Modules/MyExperimentalAnalysis.jl")
include("./Modules/TheoreticalSimulation.jl")
using .TheoreticalSimulation
# Field/gradient calibration of the selected data set: used by every BvsI/GvsI call below (§2, §5)
TheoreticalSimulation.set_magnetic_field!(DS.calibration)
TheoreticalSimulation.magnetic_field_mode() == DS.calibration ||
    error("Magnetic-field calibration is $(TheoreticalSimulation.magnetic_field_mode()), expected $(DS.calibration)")
TheoreticalSimulation.SAVE_FIG = SAVE_FIG
TheoreticalSimulation.FIG_EXT  = first(FIG_EXTS)
TheoreticalSimulation.OUTDIR   = OUTDIR

println("\n\t\tRunning process on:\t $(RUN_STAMP) \n")

# ── Math constants ──────────────────────────────────────────────────────────────────────────────
const TWOπ  = 2π 
const INV_E = exp(-1)

# ── Physical constants (CODATA 2022 via NIST) ───────────────────────────────────────────────────
const kb    = 1.380649e-23         # Boltzmann constant (J/K)
const ħ     = 6.62607015e-34 / 2π  # Reduced Planck constant (J s)
const μ₀    = 1.25663706127e-6     # Vacuum permeability (T m/A)
const μB    = 9.2740100657e-24     # Bohr magneton (J/T)
const γₑ    = -1.76085962784e11    # Electron gyromagnetic ratio (rad/(s T)), RSU 3.0e-10
const μₑ    = 9.2847646917e-24     # Electron magnetic moment (J/T), RSU 3.0e-10
const Sspin = 1/2                  # Electron spin
const gₑ    = -2.00231930436092    # Electron g-factor
# RSU : Relative Standard Uncertainty

# ── Atom ────────────────────────────────────────────────────────────────────────────────────────
atom            = "39K"
K39_params      = TheoreticalSimulation.AtomParams(atom)          # [R μn γn Ispin Ahfs M]
quantum_numbers = TheoreticalSimulation.fmf_levels(K39_params)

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

# ── Apparatus geometry that depends on the data set (DATASETS table in §0 Paths) ────────────────
const Y_FURNACETOSLIT = DS.Y_FURNACETOSLIT
const Y_SGTOSCREEN    = DS.Y_SGTOSCREEN
const Y_SGTOAPERTURE  = DS.Y_SGTOAPERTURE

effusion_params = BeamEffusionParams(X_FURNACE,Z_FURNACE,X_SLIT,Z_SLIT,Y_FURNACETOSLIT,T_K,K39_params);
println("""
***************************************************
SETUP FEATURES (data set $(DATASET), field calibration :$(DS.calibration))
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
## §0.1  SHARED FIGURE INFRASTRUCTURE
##       Everything below is used by more than one section, so it lives here rather than in
##       whichever section happened to need it first. Section-specific helpers stay in their
##       own section, immediately above the figures that use them.
##################################################################################################
 
# ── Figure metadata ─────────────────────────────────────────────────────────────────────────────
# Every file written by `savefig` is stamped with where it came from (script, git commit, data set,
# experiment, fit archive, kᵢ …), so a figure that travels on its own can still be traced:
#   PNG → iTXt chunks        (exiftool, most image viewers' "properties")
#   PDF → document info dict (Acrobat ▸ Document Properties, pdfinfo)
#   SVG → <title>/<desc>     (any text editor)
const FIG_AUTHOR = "Kelvin Titimbo"
const GIT_COMMIT = try
    dir   = @__DIR__
    hash  = readchomp(pipeline(`git -C $dir rev-parse --short HEAD`; stderr = devnull))
    dirty = !isempty(readchomp(pipeline(`git -C $dir status --porcelain --untracked-files=no`; stderr = devnull)))
    dirty ? hash * " (+ uncommitted changes)" : hash
catch
    "unknown"
end

"Ordered `key => value` strings describing the run that produced figure `name`."
function figure_metadata(name::AbstractString)
    md = OrderedDict{String,String}()
    md["Title"]         = name
    md["Author"]        = FIG_AUTHOR
    md["Software"]      = "SG_FIGURES_MAKIE.jl - Julia $(VERSION), CairoMakie $(pkgversion(CairoMakie))"
    md["Creation Time"] = Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS")
    md["Run stamp"]     = RUN_STAMP
    md["Script"]        = @__FILE__
    md["Git commit"]    = GIT_COMMIT
    md["Data set"]      = "$DATASET (field calibration: $(DS.calibration))"
    md["Experiment round"] = DS.experiment_dir
    md["Experiment"]    = EXPERIMENT_FILE
    md["Fit archive"]   = FIT_ARCHIVE
    @isdefined(cqd_ki_path) && (md["CQD screen"] = cqd_ki_path)
    @isdefined(KI_FIT_SOURCE) &&
        (md["ki fit"] = "$(KI_FIT) (source: $(KI_FIT_SOURCE); fit archive: $(KI_FIT_ARCHIVE))")
    return md
end

# PNG: iTXt (UTF-8) chunks inserted right after IHDR. CRC-32 as in the PNG spec (ISO 3309).
const _PNG_CRC = let t = Vector{UInt32}(undef, 256)
    for n in 0:255
        c = UInt32(n)
        for _ in 1:8
            c = isodd(c) ? 0xedb88320 ⊻ (c >> 1) : c >> 1
        end
        t[n+1] = c
    end
    t
end
_png_crc(bytes) = ~foldl((c, b) -> _PNG_CRC[((c ⊻ b) & 0xff) + 1] ⊻ (c >> 8), bytes; init = 0xffffffff)

function _png_chunk(type::String, data::Vector{UInt8})
    td = vcat(Vector{UInt8}(type), data)
    return vcat(reinterpret(UInt8, [hton(UInt32(length(data)))]), td, reinterpret(UInt8, [hton(_png_crc(td))]))
end

function stamp_png!(path, md)
    bytes = read(path)
    bytes[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] || error("not a PNG: $path")
    ihdr_end = 8 + 8 + 13 + 4                                   # signature + IHDR chunk
    chunks = UInt8[]
    for (k, v) in md                                            # keyword\0 flag method lang\0 tkey\0 text
        key = first(replace(k, r"[^\x20-\x7e]" => "_"), 79)
        append!(chunks, _png_chunk("iTXt", vcat(Vector{UInt8}(key), UInt8[0, 0, 0, 0, 0], Vector{UInt8}(v))))
    end
    write(path, vcat(bytes[1:ihdr_end], chunks, bytes[ihdr_end+1:end]))
end

# PDF: an incremental update appending a new info dictionary; the original bytes are untouched.
# ASCII → literal string (escaped); anything else → UTF-16BE hex string with BOM
_pdf_text(s) = isascii(s) ? "(" * replace(s, "\\" => "\\\\", "(" => "\\(", ")" => "\\)") * ")" :
    "<FEFF" * join(string(u; base = 16, pad = 4) for u in transcode(UInt16, s)) * ">"
_pdf_name(k) = "/" * replace(titlecase(k), r"[^A-Za-z0-9]" => "")

function stamp_pdf!(path, md)
    bytes = read(path); s = String(map(b -> b < 0x80 ? b : UInt8(0x3f), bytes))   # ASCII view, same offsets
    prev  = parse(Int, last(collect(eachmatch(r"startxref\s+(\d+)", s))).captures[1])
    root  = last(collect(eachmatch(r"/Root\s+(\d+\s+\d+)\s+R", s))).captures[1]
    size  = parse(Int, last(collect(eachmatch(r"/Size\s+(\d+)", s))).captures[1])
    std   = Dict("Title" => "Title", "Author" => "Author", "Software" => "Creator")
    info  = IOBuffer()
    print(info, "<< ")
    for (k, v) in md
        k == "Creation Time" && continue
        print(info, get(std, k, nothing) === nothing ? _pdf_name(k) : "/" * std[k], " ", _pdf_text(v), "\n   ")
    end
    print(info, "/Subject ", _pdf_text("Stern-Gerlach figure, data set $DATASET, experiment $(DS.experiment_dir)"),
          "\n   /Producer ", _pdf_text("cairo via CairoMakie"),
          "\n   /CreationDate (D:", Dates.format(Dates.now(), "yyyymmddHHMMSS"), ") >>")
    io = IOBuffer(); write(io, bytes)
    bytes[end] == UInt8('\n') || write(io, "\n")
    n = size; off_info = position(io)
    write(io, "$n 0 obj\n", String(take!(info)), "\nendobj\n")
    off_x = position(io)
    if bytes[prev+1:min(end, prev + 4)] == codeunits("xref")       # classic cross-reference table
        write(io, "xref\n$n 1\n", lpad(off_info, 10, '0'), " 00000 n\r\n",
              "trailer\n<< /Size $(n+1) /Root $root R /Info $n 0 R /Prev $prev >>\n")
    else                                                        # cross-reference stream (PDF ≥ 1.5)
        row(off) = vcat(UInt8[1], reinterpret(UInt8, [hton(UInt32(off))]), UInt8[0, 0])
        data = vcat(row(off_info), row(off_x))
        write(io, "$(n+1) 0 obj\n<< /Type /XRef /Size $(n+2) /Index [$n 2] /W [1 4 2] /Root $root R ",
              "/Info $n 0 R /Prev $prev /Length $(length(data)) >>\nstream\n")
        write(io, data, "\nendstream\nendobj\n")
    end
    write(io, "startxref\n$off_x\n%%EOF\n")
    write(path, take!(io))
end

# SVG: <title> and <desc> as the first children of the root <svg>.
_xml(s) = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
function stamp_svg!(path, md)
    s = read(path, String)
    r = findfirst(r"<svg\b[^>]*>", s); r === nothing && error("no <svg> tag in $path")
    desc = join(("$k: $v" for (k, v) in md), "\n")
    meta = "\n<title>$(_xml(md["Title"]))</title>\n<desc>\n$(_xml(desc))\n</desc>"
    write(path, s[1:last(r)] * meta * s[nextind(s, last(r)):end])
end

"Embed `figure_metadata(name)` in `path`; a failure only warns, the figure itself is kept."
function stamp_figure!(path, name)
    ext = lowercase(lstrip(splitext(path)[2], '.'))
    f = ext == "png" ? stamp_png! : ext == "pdf" ? stamp_pdf! : ext == "svg" ? stamp_svg! : nothing
    f === nothing && return nothing
    try
        f(path, figure_metadata(name))
    catch err
        @warn "Could not embed metadata" path exception = err
    end
    return nothing
end

"""
    figure_filename(name) -> String

File name (without extension) of figure `name`: `SG_<experiment_dir>_<rest>`, where `rest` is
`name` without a leading `SG_`, so every file of a run says which experiment it shows.
E.g. with experiment_dir = "20261112": "SG_img_f1_02" → "SG_20261112_img_f1_02",
"zF1_vs_gradient" → "SG_20261112_zF1_vs_gradient".
"""
figure_filename(name::AbstractString) = "SG_$(DS.experiment_dir)_" * chopprefix(name, "SG_")

"""
    savefig(fig, name; px_per_unit = FIG_PX_PER_UNIT, exts = FIG_EXTS)

Write `fig` to `OUTDIR/<figure_filename(name)>.<ext>` for every extension in `exts`. No-op when
`SAVE_FIG == false`. Each file is stamped with `figure_metadata` of its file name (PNG iTXt /
PDF info / SVG <desc>).

`px_per_unit` only affects raster formats; vector formats use `pt_per_unit` (CairoMakie default
1), so for PDF/SVG the figure's `size` is its size in points. Pass `exts` explicitly to skip a
format for one figure — e.g. `exts = ("png", "pdf")` for the §3 heatmaps, whose SVG would embed a
multi-megabyte raster for no gain.
"""
function savefig(fig, name::AbstractString; px_per_unit = FIG_PX_PER_UNIT, exts = FIG_EXTS)
    SAVE_FIG || return nothing
    file = figure_filename(name)
    for ext in exts
        path = joinpath(OUTDIR, "$file.$ext")
        save(path, fig; px_per_unit)
        stamp_figure!(path, file)                # embed run metadata (see above)
    end
    return nothing
end

# ── Tick formatting ─────────────────────────────────────────────────────────────────────────────
"Integer tick labels typeset by MathTeXEngine, e.g. `-2` → `L\"-2\"`."
latex_int(vs) = [L"%$(round(Int, v))" for v in vs]
 
"Decade ticks `(positions, labels)` for a log10 axis, e.g. `latex_log_ticks(-3:0)`."
latex_log_ticks(pows) = (exp10.(pows), [L"10^{%$p}" for p in pows])
 
"""
    decade_ticks(vs...) -> (positions, labels)
 
Decade tick positions and LaTeX labels spanning every finite positive value in `vs`, for a
`log10` axis. Built from the data, so a panel gets correct ticks without a hard-coded range.
"""
function decade_ticks(vs...)
    v = filter(x -> isfinite(x) && x > 0, vcat(vs...))
    return latex_log_ticks(floor(Int, log10(minimum(v))):ceil(Int, log10(maximum(v))))
end

"""
    snapped_ticks(vals...; step) -> Vector
 
Tick positions covering every value in `vals`, snapped outward to multiples of `step`, so a
linear axis ends on round numbers and the zero line always carries a tick.
"""
function snapped_ticks(vals...; step)
    all_v = filter(isfinite, vcat(vals...))
    lo = floor(minimum(all_v) / step) * step
    hi = ceil(maximum(all_v) / step) * step
    return round.(lo:step:hi, digits = 6)
end

# ── Interpolation ───────────────────────────────────────────────────────────────────────────────
"""
    interp_loglog(xq, x, y; logy = true) -> Vector
 
Piecewise-linear interpolation of `y(x)` evaluated at `xq`, performed in log10(x) and (when
`logy`) log10(y). Appropriate when both variables span decades — a power law becomes a straight
line in those coordinates, so the interpolation is exact for one and nearly so in general.
 
Returns `NaN` outside the range of `x`: a query grid should lie inside the simulated grid, and a
NaN here is a signal that it does not, rather than a silent extrapolation.
"""
function interp_loglog(xq, x, y; logy::Bool = true)
    p  = sortperm(x)
    lx = log10.(x[p])
    ys = logy ? log10.(y[p]) : float.(y[p])
 
    out = similar(float.(xq))
    for (k, q) in enumerate(log10.(xq))
        if q < lx[1] || q > lx[end]
            out[k] = NaN
        else
            j = min(searchsortedlast(lx, q), length(lx) - 1)
            t = (q - lx[j]) / (lx[j+1] - lx[j])
            v = ys[j] + t * (ys[j+1] - ys[j])
            out[k] = logy ? exp10(v) : v
        end
    end
    return out
end

# ── Terminal colouring and JLD2 inspection ──────────────────────────────────────────────────────
"""
    _ANSI
 
ANSI escape sequences keyed by style name. Colours: `:red`, `:green`, `:yellow`, `:blue`,
`:magenta`, `:cyan`, `:white`; attributes: `:bold`, `:underline`. `"\\e[0m"` (used by `cstr`)
resets every style.
"""
const _ANSI = Dict(
    :red => "\e[31m", :green => "\e[32m", :yellow => "\e[33m", :blue => "\e[34m",
    :magenta => "\e[35m", :cyan => "\e[36m", :white => "\e[37m",
    :bold => "\e[1m", :underline => "\e[4m",
)
 
"""
    cstr(s, styles...)
 
Return `string(s)` wrapped in the ANSI codes of the given `styles` (symbols from `_ANSI`, applied
together) and followed by a reset, so it prints in colour/bold when interpolated into `@info`,
`@warn`, `println`, …
 
# Examples
```julia
@info "kᵢ range: " * cstr("(1.0 – 4.1)×10⁻⁶", :yellow, :bold)
@info cstr("Selected configuration: nz = ", :cyan) * cstr(NZ_FIXED, :yellow, :bold)
```
"""
cstr(s, styles::Symbol...) = join(_ANSI[k] for k in styles) * string(s) * "\e[0m"
 
"""
    list_jld2_entries(path; io = stdout, show_type = true)
 
Print the full tree of groups and datasets stored in the JLD2 file `path` (names only, no values)
as a quick reference of *what* is in the archive and *where* to find it. Groups are printed in
bold blue, datasets in green; with `show_type = true` each dataset is annotated with its element
type and, for arrays, its size (e.g. `Vector{Float64} (47)`), so the layout can be checked
without loading anything into the workspace.
 
Returns the vector of full dataset paths (e.g. `"fit/cqd/ki"`), usable directly as keys:
`jldopen(path) do f; f["fit/cqd/ki"]; end`. Assign that result to its own name — assigning it
back onto the path variable replaces the path with a `Vector{String}`.
 
Note: `show_type` reads each dataset to query its type, so it materialises the archive. Pass
`show_type = false` for a fast listing of a large file.
"""
function list_jld2_entries(path::AbstractString; io::IO = stdout, show_type::Bool = true)
    isfile(path) || throw(ArgumentError("JLD2 file not found: $path"))
    paths = String[]
 
    # recursive walk: `g` is the file or a group, `prefix` its full path
    function _walk(g, prefix, depth)
        for k in keys(g)            # insertion (write) order, as stored by JLD2
            full = isempty(prefix) ? k : prefix * "/" * k
            v    = g[k]
            pad  = "  "^depth
            if v isa JLD2.Group
                println(io, pad, cstr(k * "/", :blue, :bold))
                _walk(v, full, depth + 1)
            else
                push!(paths, full)
                info = ""
                if show_type
                    info = v isa AbstractArray ?
                           "  " * cstr("$(typeof(v)) ($(join(size(v), "×")))", :white) :
                           "  " * cstr(string(typeof(v)), :white)
                end
                println(io, pad, cstr(k, :green), info)
            end
        end
    end
 
    println(io, cstr("Contents of ", :bold), cstr(path, :magenta))
    jldopen(path, "r") do f
        _walk(f, "", 1)
    end
    println(io, cstr("  $(length(paths)) datasets", :white))
    return paths
end


# ── Model identity, used by every comparison panel ──────────────────────────────────────────────
# One colour and one spelling per model across the whole manuscript: a reader tracking CQD from
# figure to figure must never have to check whether the colours were swapped.
const COLOR_CQD = :crimson
const COLOR_QM  = :royalblue
const LABEL_EXP = "Experiment"
const LABEL_QM  = "Existing models"
const LABEL_CQD = "Co-quantum dynamics"


# ── Typography ──────────────────────────────────────────────────────────────────────────────────
# Plain strings and LaTeXStrings are rendered by different engines, so without a shared font
# family an axis labelled `L"..."` and one labelled `"..."` disagree typographically. Loading the
# MathTeXEngine faces as the regular fonts makes every label Computer Modern, matching the
# manuscript body text.
const TEX_FONTS = (
    regular     = texfont(:regular),
    bold        = texfont(:bold),
    italic      = texfont(:italic),
    bold_italic = texfont(:bolditalic),
)

# When standardising figure widths (see the header), set FIG_WIDTH_PT to the LaTeX line width in
# points and raise `fontsize` to the printed size you want — 9–10 pt for a one-column letter page.
const FIG_WIDTH_PT = 468        # 6.5 in text block; unused until the sizes are standardised
 
const PUB_THEME = Theme(
    fonts    = TEX_FONTS,
    fontsize = 16,
    Axis = (
        xlabelsize = 20, ylabelsize = 20,
        xticklabelsize = 18, yticklabelsize = 18,

        # minor ticks on by default, both axes
        # xminorticksvisible = true, yminorticksvisible = true,
 
        # tick geometry: majors and minors point the same way, minors shorter
        xtickalign = 0.5, ytickalign = 0.5,
        xminortickalign = 0.5, yminortickalign = 0.5,
        xticksize = 8, yticksize = 8,
        xminorticksize = 4, yminorticksize = 4,
        xtickwidth = 1.2, ytickwidth = 1.2,
        xminortickwidth = 1.0, yminortickwidth = 1.0,
    ),
    Legend = (labelsize = 16, framevisible = false),
)
set_theme!(PUB_THEME)


# ── Run record ──────────────────────────────────────────────────────────────────────────────────
"""
    write_manifest(; extras...)
 
Write `OUTDIR/SG_<experiment_dir>_MANIFEST.txt` (named by `figure_filename`, like the figures)
recording what produced this set of figures: run stamp, host, Julia
version, the input archives, the environment status, and any `extras` passed as keywords
(selected indices, fitted parameters, …).
 
Without this the provenance of a figure set lives only in the current state of this script; with
it, "which simulation produced Figure 5?" is answerable months later from the output directory
alone.
"""
function write_manifest(; extras...)
    name = figure_filename("MANIFEST") * ".txt"
    open(joinpath(OUTDIR, name), "w") do io
        println(io, "Figure set : ", basename(OUTDIR))
        println(io, "Run stamp  : ", RUN_STAMP)
        println(io, "Finished   : ", Dates.now())
        println(io, "Elapsed    : ", Dates.canonicalize(Dates.now() - T_START))
        println(io, "Host       : ", HOSTNAME)
        println(io, "Julia      : ", VERSION, "  (", Threads.nthreads(), " threads)")
        println(io, "Script     : ", @__FILE__)
        println(io)
        println(io, "INPUTS")
        println(io, "  data set   : ", DATASET, "   (field calibration :", DS.calibration, ")")
        println(io, "  experiment : ", EXPERIMENT_FILE)
        println(io, "  fit archive: ", FIT_ARCHIVE)
        if @isdefined(cqd_ki_path)
            println(io, "  CQD screen : ", cqd_ki_path)
        end
        println(io)
        if !isempty(extras)
            println(io, "PARAMETERS")
            for (k, v) in pairs(extras)
                println(io, "  ", rpad(string(k), 11), ": ", v)
            end
            println(io)
        end
        println(io, "FIGURES")
        for f in sort(filter(!=(name), readdir(OUTDIR)))
            println(io, "  ", f)
        end
        println(io)
        println(io, "ENVIRONMENT")
        try
            Pkg.status(; io = io)
        catch err
            println(io, "  (Pkg.status unavailable: ", err, ")")
        end
    end
    @info "Manifest written" file = joinpath(OUTDIR, name)
    return nothing
end


##################################################################################################
## §1  STERN–GERLACH MAGNET GEOMETRY  →  SG_geometry
##################################################################################################
let
    x_line = range(-10e-3, 10e-3; length = 10_001)
    x_mm   = 1e3 .* x_line
    CLIP_MM = 10.0                       # polygons are closed at ±CLIP_MM, outside the axis limits
    blue, red = RGBf(10/255, 10/255, 200/255), RGBf(200/255, 10/255, 10/255)
 
    fig = Figure(figure_padding = 10)
    ax  = Axis(fig[1, 1];
        xlabel = L"x \ (\mathrm{mm})", 
        ylabel = L"z \ (\mathrm{mm})",
        limits = (-8, 8, -4, 7),
        xticks = -8:2:8, 
        yticks = -4:1:7,
        xtickformat = latex_int, ytickformat = latex_int,
        aspect = DataAspect(),
    )
 
    # Top magnet (rounded edge): fill from the edge profile up to +∞
    z_edge = 1e3 .* TheoreticalSimulation.z_magnet_edge.(x_line)
    poly!(ax, Point2f.(vcat(x_mm, reverse(x_mm)), vcat(z_edge, fill(CLIP_MM, length(x_mm))));
        color = (blue, 0.85), strokecolor = blue, strokewidth = 2)
 
    # Bottom magnet (trench): fill from −∞ up to the trench profile
    z_trench = 1e3 .* TheoreticalSimulation.z_magnet_trench.(x_line)
    poly!(ax, Point2f.(vcat(x_mm, reverse(x_mm)), vcat(fill(-CLIP_MM, length(x_mm)), reverse(z_trench)));
        color = (red, 0.85), strokecolor = red, strokewidth = 2)
 
    # REVIEW: ±3 mm is NOT the slit extent, it refers to the piece of metal where the slit is.
    hspan!(ax, -3.0, 3.0; color = (:gray36, 0.55))
 
    # Pre-SG slit, drawn on top of the band
    hw_x, hw_z = 1e3 * X_SLIT / 2, 1e3 * Z_SLIT / 2
    poly!(ax, Point2f.([-hw_x, -hw_x, hw_x, hw_x], [-hw_z, hw_z, hw_z, -hw_z]);
        color = :white, strokecolor = :black, strokewidth = 1.5)
 
    resize_to_layout!(fig)
    SHOW_FIGS && display(fig)
    savefig(fig, "SG_geometry"; px_per_unit = FIG_PX_PER_UNIT)
end
 
##################################################################################################
## §2  ³⁹K EFFECTIVE MAGNETIC MOMENT (BREIT–RABI) vs COIL CURRENT  →  SG_mm_effective
##################################################################################################
"Sample a `cgrad` through the given anchor colours at `n` evenly spaced positions."
anchored_cmap(anchors, n) = (g = cgrad(collect(anchors)); [g[t] for t in range(0, 1; length = n)])
 
let
    F_up, F_down = K39_params.Ispin + 0.5, K39_params.Ispin - 0.5
    mf_up   = F_up:-1.0:-F_up
    mf_down = -F_down:1.0:F_down
    colorsF = vcat(
        anchored_cmap((colorant"darkred", colorant"orangered", colorant"chocolate4"), length(mf_up)),
        anchored_cmap((colorant"navy", colorant"deepskyblue3"), length(mf_down)),
    )
    current_range = exp10.(range(log10(0.0009), log10(1.01); length = 600))
    LEGEND_LABEL_SIZE = 16
 
    # Common tick styling for both x axes
    ticks_kw = (xtickalign = 0.5, xminortickalign = 0.5, xticksize = 10, xminorticksize = 5,
                xscale = log10, xminorticksvisible = true, xminorticks = IntervalsBetween(9),
                xgridvisible = false, xminorgridvisible = false, backgroundcolor = :transparent)
 
    fig = Figure(size = (1120, 600))
 
    # Top axis (B_z) created first so it sits behind the data axis
    ax_top = Axis(fig[1, 1]; xlabel = L"Magnetic field $B_z\ (\mathrm{T})$",
        xaxisposition = :top, ticks_kw...)
    hideydecorations!(ax_top)
    hidespines!(ax_top, :l, :r, :b)
 
    # Bottom axis (current): data lives here
    ax = Axis(fig[1, 1];
        xlabel = L"SG current $(\mathrm{A})$", ylabel = L"$\mu_{F}/\mu_{B}$",
        xticks = latex_log_ticks(-3:0),               # explicit decades: no surprise minor labels
        ytickformat = ys -> [iszero(y) ? L"0" : L"%$(round(y, digits = 1))" for y in ys],
        ytickalign = 0.5, yminortickalign = 0.5, yticksize = 10, yminorticksize = 5,
        ticks_kw...)
 
    # Dash pattern in units of linewidth: [start, on, off] — 8 on, 2 off, period 10
    LONG_DASH = Linestyle([0.0, 8.0, 10.0])
 
    # Solid: F = I+½ manifold except its lowest m_F; dashed: the stretched m_F = −F and all F = I−½
    lines_to_plot = vcat(
        [(F_up, mf, :solid) for mf in mf_up[1:end-1]],
        [(F_up, mf_up[end], LONG_DASH)],
        [(F_down, mf, LONG_DASH) for mf in mf_down],
    )
    for ((f, mf, lstyle), color) in zip(lines_to_plot, colorsF)
        μ_vals = TheoreticalSimulation.μF_effective.(current_range, f, mf, Ref(K39_params)) ./ μB
        mf_str = mf > 0 ? "+$(Int(mf))" : "$(Int(mf))"
        lines!(ax, current_range, μ_vals; color, linestyle = lstyle, linewidth = 3,
            label = L"$F=%$(Int(f))$, $m_{F}=%$(mf_str)$")
    end
 
    # Field at which the F = I+½, m_F = −F moment crosses zero: μ_B B = A(I+½)·2πħ/(γn−γe)·...
    B_cross = 2π * K39_params.Ahfs * (K39_params.Ispin + 0.5) / (K39_params.γn - γₑ)
    I₀      = find_zero(I -> TheoreticalSimulation.BvsI(I) - B_cross, (0.001, 0.050))
    @info "Magnetic crossing point" I₀_mA = round(1e3 * I₀, digits = 3) ∂zBz_Tperm = round(TheoreticalSimulation.GvsI(I₀), digits = 2) Bz_mT = round(1e3 * TheoreticalSimulation.BvsI(I₀), digits = 3)
    vlines!(ax, [I₀]; color = :black, linestyle = :dot, linewidth = 2.5)
 
    axislegend(ax; position = :rc, backgroundcolor = :white, patchsize = (60, 2), labelsize = LEGEND_LABEL_SIZE)
    xlims!(ax, current_range[1], current_range[end])
    linkxaxes!(ax, ax_top)
 
    # Top-axis ticks: invert B(I) at pure decades of B. BvsI is monotone on this range, so the
    # bracket cannot fail; the try/catch only guards decades outside the current range.
    B_lo, B_hi = extrema(TheoreticalSimulation.BvsI.((current_range[1], current_range[end])))
    tick_I, tick_labels = Float64[], LaTeXString[]
    for d in floor(Int, log10(B_lo)):ceil(Int, log10(B_hi))
        b = 10.0^d
        try
            push!(tick_I, find_zero(I -> TheoreticalSimulation.BvsI(I) - b, (current_range[1], current_range[end])))
            push!(tick_labels, L"10^{%$d}")
        catch
            # decade outside the plotted current range
        end
    end
    ax_top.xticks = (tick_I, tick_labels)
 
    SHOW_FIGS && display(fig)
    savefig(fig, "SG_mm_effective")
end
 

## §2  ³⁹K EFFECTIVE MAGNETIC MOMENT (BREIT–RABI) vs COIL CURRENT  →  SG_mm_effective
##################################################################################################
"Sample a `cgrad` through the given anchor colours at `n` evenly spaced positions."
anchored_cmap(anchors, n) = (g = cgrad(collect(anchors)); [g[t] for t in range(0, 1; length = n)])
 
let
    F_up, F_down = K39_params.Ispin + 0.5, K39_params.Ispin - 0.5
    mf_up   = F_up:-1.0:-F_up
    mf_down = -F_down:1.0:F_down
    colorsF = vcat(
        anchored_cmap((colorant"darkred", colorant"orangered", colorant"chocolate4"), length(mf_up)),
        anchored_cmap((colorant"navy", colorant"deepskyblue3"), length(mf_down)),
    )
    current_range = exp10.(range(log10(0.0009), log10(1.01); length = 600))
    LEGEND_LABEL_SIZE = 16
 
    # Common tick styling for both x axes. IntervalsBetween(9) is only valid for the current axis;
    # the top axis overrides xminorticks below, because B(I) is not linear between decades of B.
    ticks_kw = (xtickalign = 0.5, xminortickalign = 0.5, xticksize = 10, xminorticksize = 5,
                xscale = log10, xminorticksvisible = true, xminorticks = IntervalsBetween(9),
                xgridvisible = false, xminorgridvisible = false, backgroundcolor = :transparent)
 
    fig = Figure(size = (1120, 600))
 
    # Top axis (B_z) created first so it sits behind the data axis
    ax_top = Axis(fig[1, 1]; xlabel = L"Magnetic field $B_z\ (\mathrm{T})$",
        xaxisposition = :top, ticks_kw...)
    hideydecorations!(ax_top)
    hidespines!(ax_top, :l, :r, :b)
 
    # Bottom axis (current): data lives here
    ax = Axis(fig[1, 1];
        xlabel = L"SG current $(\mathrm{A})$", ylabel = L"$\mu_{F,m_{F}}/\mu_{B}$",
        xticks = latex_log_ticks(-3:0),               # explicit decades: no surprise minor labels
        ytickformat = ys -> [iszero(y) ? L"0" : L"%$(round(y, digits = 1))" for y in ys],
        ytickalign = 0.5, yminortickalign = 0.5, yticksize = 10, yminorticksize = 5,
        ticks_kw...)
 
    # Dash pattern in units of linewidth: [start, on, off] — 8 on, 2 off, period 10
    LONG_DASH = Linestyle([0.0, 8.0, 10.0])
 
    # Solid: F = I+½ manifold except its lowest m_F; dashed: the stretched m_F = −F and all F = I−½
    lines_to_plot = vcat(
        [(F_up, mf, :solid) for mf in mf_up[1:end-1]],
        [(F_up, mf_up[end], LONG_DASH)],
        [(F_down, mf, LONG_DASH) for mf in mf_down],
    )
    for ((f, mf, lstyle), color) in zip(lines_to_plot, colorsF)
        μ_vals = TheoreticalSimulation.μF_effective.(current_range, f, mf, Ref(K39_params)) ./ μB
        mf_str = mf > 0 ? "+$(Int(mf))" : "$(Int(mf))"
        lines!(ax, current_range, μ_vals; color, linestyle = lstyle, linewidth = 3,
            label = L"$F=%$(Int(f))$, $m_{F}=%$(mf_str)$")
    end
 
    # Hyperfine field |x| = 1: B_hfs = 2π A_hfs (I+½)/(γₙ−γₑ), positive because γₑ < 0
    B_hfs = 2π * K39_params.Ahfs * (K39_params.Ispin + 0.5) / (K39_params.γn - γₑ)
    I₀    = find_zero(I -> TheoreticalSimulation.BvsI(I) - B_hfs, (0.001, 0.050))
    @info "Hyperfine crossover (|x| = 1)" I₀_mA = round(1e3 * I₀, digits = 3) ∂zBz_Tperm = round(TheoreticalSimulation.GvsI(I₀), digits = 2) Bz_mT = round(1e3 * TheoreticalSimulation.BvsI(I₀), digits = 3)
    vlines!(ax, [I₀]; color = :black, linestyle = :dot, linewidth = 2.5)
 
    axislegend(ax; position = :rc, backgroundcolor = :white, patchsize = (60, 2), labelsize = LEGEND_LABEL_SIZE)
    xlims!(ax, current_range[1], current_range[end])
    linkxaxes!(ax, ax_top)
 
    # Top-axis ticks: invert B(I) at k × 10^d T, k = 1 (major) and k = 2:9 (minor). BvsI is
    # monotone on this range, so every B inside [B_lo, B_hi] is bracketed by the current limits.
    I_lo, I_hi = current_range[1], current_range[end]
    B_lo, B_hi = TheoreticalSimulation.BvsI(I_lo), TheoreticalSimulation.BvsI(I_hi)
    I_of_B(b)  = find_zero(I -> TheoreticalSimulation.BvsI(I) - b, (I_lo, I_hi))
    decades    = floor(Int, log10(B_lo)):ceil(Int, log10(B_hi))
    major_d    = [d for d in decades if B_lo <= 10.0^d <= B_hi]
    minor_B    = [k * 10.0^d for d in decades for k in 2:9 if B_lo <= k * 10.0^d <= B_hi]
    ax_top.xticks      = ([I_of_B(10.0^d) for d in major_d], [L"10^{%$d}" for d in major_d])
    ax_top.xminorticks = I_of_B.(minor_B)

    SHOW_FIGS && display(fig)
    savefig(fig, "SG_mm_effective")
end

##################################################################################################
## §3  EXPERIMENTAL PATTERN: F=1 / F=2 IMAGES WITH PROFILES
##      →  SG_img_f1_NN, SG_img_f2_NN                  (image vertical, profile on the left + colorbar)
##      →  SG_img_profile_f1_NN, SG_img_profile_f2_NN  (image horizontal, profile on top)
##      →  SG_img_ftotal_NN                            (F1 + F2, background-subtracted, no axes)
##      NN = position of the current in DS.image_current_A (01, 02, …), with a, b, c, … appended
##      when that current was measured more than once (see IMAGE_SELECTION)
##################################################################################################
# The processed images are stored binned 4× along x (the non-dispersive direction); z (the
# Stern–Gerlach dispersive direction) is unbinned. Rather than rescale the data, the tick labels
# of the binned axis are multiplied by the binning factor (`y_scale`), so both panel styles are
# read in unbinned camera pixels while the arrays stay exactly as they come out of the pipeline.
#
# Array orientation differs between the two panel functions and is the caller's responsibility:
#   plot_heatmap_with_profile(img)    expects (x × z)  — image drawn with z vertical
#   plot_image_with_z_profile(img')   expects (z × x)  — image drawn with z horizontal
# In both cases the profile shown is the mean over x, i.e. the intensity distribution along z,
# which is the quantity the splitting is measured from. For the 2026 data set the horizontal
# panel (SG_img_profile_*) is mirrored left–right: the (z × x) array is reversed along z.

"""
    load_experiment(filepath) -> data

Load the processed Stern–Gerlach dataset from a JLD2 file and print the coil-current / field
table for the run.

Two file layouts are accepted:

- **Legacy**: a single `"data"` entry holding a `Dict{Symbol}` with `:Currents`,
  `:CurrentsError`, `:BzTesla`, `:F1ProcessedImages`, `:F2ProcessedImages`.
- **Meta**: flat group paths (`"meta/SG1currentInA"`, `"meta/SG0BfieldInTesla"`,
  `"meta/SG1BfieldInTesla"`, `"data/F1ProcessedImages"`, …). These are normalised into the
  legacy keys — `:Currents` ← SG1 current, `:BzTesla` ← SG1 field, `:CurrentsError` ← zeros
  (not recorded) — and every entry is also kept under its bare name (e.g. `:SG0BfieldInTesla`,
  `:TemperatureInCelsius`).

Either way the returned dictionary carries at least `:Currents`, `:CurrentsError`, `:BzTesla`
(one entry per coil-current setting) and the image stacks `:F1ProcessedImages`,
`:F2ProcessedImages`, each of shape (x × z × repetition × current). The printed columns are
checked for equal length so a truncated or mis-saved file is caught here rather than at
plotting time.
"""
function load_experiment(filepath::AbstractString)
    raw   = JLD2_MyTools.rehash_loaded(load(filepath))   # see load_cqd_run: stale OrderedDict hashes
    title = joinpath(splitpath(filepath)[end-1:end]...)

    if haskey(raw, "data")
        data = raw["data"]
        columns = (vec(data[:Currents]), vec(data[:CurrentsError]), 1e3 .* vec(data[:BzTesla]))
        labels  = [["I0 Current", "I0 CurrentError", "Bz field"], ["[A]", "[A]", "[mT]"]]
    else
        data = Dict{Symbol,Any}(Symbol(last(splitpath(k))) => v for (k, v) in raw)
        data[:Currents]      = vec(data[:SG1currentInA])
        data[:BzTesla]       = vec(data[:SG1BfieldInTesla])
        data[:CurrentsError] = zero(data[:Currents])
        columns = (data[:Currents], 1e3 .* vec(data[:SG0BfieldInTesla]), 1e3 .* data[:BzTesla])
        labels  = [["SG1 Current", "SG0 Bz field", "SG1 Bz field"], ["[A]", "[mT]", "[mT]"]]
    end

    lengths = length.(columns)
    all(==(lengths[1]), lengths) || throw(DimensionMismatch("Columns have different lengths: $lengths"))

    pretty_table(hcat(columns...);
        title         = title,
        formatters    = [fmt__printf("%8.4f", [1]), fmt__printf("%8.4f", [2]), fmt__printf("%8.4f", [3])],
        alignment     = :c,
        column_labels = labels,
        table_format  = TextTableFormat(borders = text_table_borders__unicode_rounded),
        style = TextTableStyle(
            first_line_column_label = crayon"yellow bold",
            column_label = crayon"yellow",
            table_border = crayon"blue bold",
            title        = crayon"bold red"),
        equal_data_column_widths = true,
        show_row_number_column = true, 
        row_number_column_label = "No.", 
        row_number_column_alignment = :c,
    )
    return data
end

"""
    mean_image(stack, idx) -> Matrix
 
Mean over the repetition axis (dim 3) of the (x × z × rep × current) image `stack` at
current index `idx`, returning the (x × z) mean frame.
 
NaN-safe: pixels masked out in some repetitions are averaged over the remaining ones, so a
single bad frame does not blank a pixel in the result. The `@view` avoids copying the slice.
"""
mean_image(stack, idx) = dropdims(nanmean(@view(stack[:, :, :, idx]); dims = 3); dims = 3)

"""
    plot_heatmap_with_profile(data; kwargs...) -> Figure
 
Vertical rendering of an (x × z) mean image: heatmap in the centre with z increasing downwards
(camera orientation), the x-averaged intensity profile along z on the left, and a colorbar on
the right. The three panels share the z axis, so a feature in the profile lines up with the
corresponding band in the image.
 
The profile's intensity axis is reversed (`xreversed = true`) so the curve grows toward the
image, and the heatmap's own z decorations are hidden because the profile axis already carries
that scale.
 
# Keyword arguments
- `colormap`, `colorrange`: colour mapping; the default range spans the finite data, i.e. the
  raw intensity scale (not normalised), which is what the colorbar then reports.
- `figsize`: figure size in points.
- `cb_label`, `profile_label`: colorbar and profile-axis labels.
- `aspect`: width:height of the heatmap panel; 0.5 makes the image twice as tall as wide.
  Also used as the column-width constraint, so the cell is exactly as wide as the axis needs.
"""
function plot_heatmap_with_profile(
        data;
        colormap    = :viridis,
        colorrange  = extrema(filter(isfinite, data)),
        figsize     = (600, 550),
        cb_label    = "Mean intensity",
        profile_label = "Intensity (arb. units)",
        aspect      = 0.5,   # width:height ratio, e.g. 0.5 → twice as tall as wide
)
    fig = Figure(; size=figsize, backgroundcolor=:white)
 
    layout = GridLayout(fig[1, 1])
 
    # data is (x × z): dim 1 → x (transverse), dim 2 → z (dispersive)
    x = axes(data, 1)
    y = axes(data, 2)
    xlims = (minimum(x), maximum(x))
    ylims = (minimum(y), maximum(y))
 
    mean_over_x = vec(nanmean(data, dims=1))   # profile vs y, shown on the left
 
    # ── Left panel: intensity profile along z ────────────────────────────────
    ax_right = Axis(
        layout[1, 1];
        ylabel = "z (pixels)",
        xlabel = profile_label,
        yreversed = true,      # z = 0 at the top, matching the camera frame
        xreversed=true,        # intensity grows toward the heatmap
        limits = (nothing, ylims),   # z limits fixed; intensity range left automatic
        xautolimitmargin = (0, 0),   # no padding, so the profile touches the panel edges
        yautolimitmargin = (0, 0),
        yticksmirrored = true,
    )
 
    # ── Centre panel: the mean image ─────────────────────────────────────────
    ax_heatmap = Axis(
        layout[1, 2];
        xlabel = "x (pixels)",
        aspect = AxisAspect(aspect),
        yreversed = true,      # same z direction as the profile axis
        limits = (xlims, ylims),
        xautolimitmargin = (0, 0),
        yautolimitmargin = (0, 0),
        yticksmirrored = true,
    )
 
    hm = heatmap!(
        ax_heatmap,
        x,
        y,
        data;
        colormap=colormap,
        colorrange=colorrange,
    )
 
    lines!(
        ax_right,
        mean_over_x,
        y;
        color=:darkorange,
        linewidth=2,
    )
 
    # Shared z axis: panning/limits stay consistent between profile and image
    linkyaxes!(ax_right, ax_heatmap)
 
    # heatmap is now in the middle: hide its z-axis label/ticklabels,
    # since ax_right (on the left) already carries the z-axis labels
    hideydecorations!(
        ax_heatmap;
        label = true,
        ticklabels = true,
        ticks = false,       # keep the tick marks as a visual scale
        grid = false,
        minorgrid = false,
        minorticks = false,
    )
 
    # Tie column 2's width to row 1's height via the aspect ratio, so the
    # cell is exactly as wide as the axis needs — no leftover whitespace.
    colsize!(layout, 1, Relative(0.25))
    colsize!(layout, 2, Aspect(1, aspect))
 
    Colorbar(
        layout[1, 3],
        hm;
        label = cb_label,
        vertical = true,
        flipaxis = true,     # ticks and label on the right-hand side of the bar
    )
 
    colgap!(layout, 1, 8)    # profile ↔ heatmap
    colgap!(layout, 2, 2)    # heatmap ↔ colorbar
 
    # Drop the unused layout space left by trimmed decorations
    Makie.trim!(layout)
 
    return fig
end

"""
    plot_image_with_z_profile(data; kwargs...) -> Figure
 
Horizontal rendering of a (z × x) mean image — pass the transpose of the (x × z) frame — with
the x-averaged intensity profile along z drawn directly above it, sharing the z axis.
 
Intended as the compact, full-width panel for the manuscript: z runs left to right along the
long side, so the split components are separated horizontally and the profile above reads as
their line shape. The image is clipped at zero and normalised to its maximum, so the colour
scale is 0–1 in arbitrary units (no colorbar is drawn); the profile is computed from the raw
data and keeps its own intensity scale.
 
# Keyword arguments
- `colormap`: colour map applied to the normalised image.
- `figsize`: figure size in points used to lay the panels out; the returned figure keeps the
  width but its height is trimmed to the panels (no empty bands above or below).
- `save_name`: base filename, used by the caller when saving.
- `profile_label`: y-axis label of the profile panel.
- `aspect`: width:height of the heatmap panel (4.75 ≈ the frame's z:x ratio once the 4× x
  binning is accounted for). Also sets the image row height via `Aspect(1, 1/aspect)`.
- `label_size`, `ticklabel_size`: font sizes for this panel.
- `y_scale`: x-axis binning factor of the stored images; tick labels on the binned axis are
  multiplied by it so they read as unbinned camera pixels. Pass `nothing` to label raw indices.
- `x_tick_step`: spacing of the shared z ticks, in stored pixels. Pass `nothing` for automatic.
  Both panels draw 3 minor ticks between consecutive z ticks.
"""
function plot_image_with_z_profile(data;
        colormap      = :viridis,
        figsize       = (800, 450),
        profile_label = L"Intensity ($\mathrm{a.u.}$)",
        aspect        = 4.75,
        label_size      = 20,
        ticklabel_size  = 16,
        y_scale         = 4, # binning
        x_tick_step     = 400,
        heatmap_raster  = 4, # px per figure unit of the heatmap bitmap in PDF/SVG; `nothing` = vector cells
)
    fig = Figure(; size=figsize, backgroundcolor=:white)
 
    layout = GridLayout(fig[1, 1])
 
    # data is (z × x) here — the caller passes the transposed frame — so dim 1 (named `x`
    # below, the plot's horizontal axis) is z, and dim 2 (`y`) is the binned x direction.
    x = axes(data, 1)
    y = axes(data, 2)
    xlims = (minimum(x), maximum(x))
    ylims = (minimum(y), maximum(y))
 
    # Clip negatives (background subtraction can undershoot) and normalise to peak → colour scale 0–1
    data_norm = (x -> max(x, 0)).(data) ./ maximum(filter(isfinite, max.(data, 0)))
 
    mean_over_y = vec(nanmean(data, dims=2))   # transverse profile vs x, shown on top
 
    # Tick label helpers: integers typeset by MathTeXEngine so they match the LaTeX axis labels
    _latexfmt(vs) = [L"%$(Int(round(Int, v)))" for v in vs]
    # …and the same, rescaled by the binning factor, for the binned axis
    _yfmt   = isnothing(y_scale) ? _latexfmt :
                  (vs -> [L"%$(Int(round(Int, y_scale * v)))" for v in vs])
    _xticks = isnothing(x_tick_step) ? Makie.automatic :
                  range(0, xlims[2]; step=x_tick_step)
 
    # Upper y-limit: ceil to the next multiple of the leading decade
    # e.g. 750 → 800 (decade=100),  32 → 40 (decade=10)
    # Keeps the top tick round and the profile from touching the panel edge.
    _y_max  = max(maximum(filter(isfinite, mean_over_y)), 1.0)
    _decade = 10.0^floor(log10(_y_max))
    y_upper = ceil(_y_max / _decade) * _decade
 
    # ── Top panel: intensity profile along z ─────────────────────────────────
    ax_top = Axis(
        layout[1, 1];
        ylabel         = profile_label,
        ylabelsize     = label_size,
        yticklabelsize = ticklabel_size,
        limits         = (xlims, (0, y_upper)),   # baseline pinned at zero
        xautolimitmargin = (0, 0),
        yautolimitmargin = (0, 0),
        xticksvisible  = true,
        xtickalign     = 0.5,      # ticks centred on the spine, pointing both ways
        xticks         = _xticks,  # same z ticks as the image below
        xminorticksvisible = true,
        xminorticks    = IntervalsBetween(4),   # 3 minor ticks between majors
        ytickformat    = _latexfmt,
    )
 
    # ── Bottom panel: the mean image ─────────────────────────────────────────
    ax_heatmap = Axis(
        layout[2, 1];
        xlabel         = L"$z$ pixel index",
        ylabel         = L"$x$ pixel index",
        xlabelsize     = label_size,
        ylabelsize     = label_size,
        xticklabelsize = ticklabel_size,
        yticklabelsize = ticklabel_size,
        aspect         = AxisAspect(aspect),
        yreversed      = false,
        limits         = (xlims, ylims),
        xautolimitmargin = (0, 0),
        yautolimitmargin = (0, 0),
        xtickalign     = 0.5,
        xticks         = _xticks,
        xminorticksvisible = true,
        xminorticks    = IntervalsBetween(4),   # 3 minor ticks between majors
        xtickformat    = _latexfmt,
        ytickformat    = _yfmt,    # ×y_scale → unbinned camera pixels
    )
 
    colorrange    = extrema(filter(isfinite, data_norm))
    # In PDF/SVG, CairoMakie otherwise writes one vector rectangle per cell (~1.4 M here:
    # ~9 MB PDF, ~300 MB SVG). `rasterize = k` draws only the heatmap as a bitmap with k px per
    # figure unit; axes, tick labels and the profile above stay vector. The heatmap axis is
    # ~710 × 150 units, so k = 4 gives ~2840 × 600 px: at least one bitmap pixel per camera
    # column (2560) and per binned row (540), ~900 dpi when the panel is printed 90 mm wide.
    # k = 3 gives ~680 dpi and a ~45 % smaller file. PNG output is unaffected.
    hm = heatmap!(
        ax_heatmap,
        x,
        y,
        data_norm;
        colormap=colormap,
        colorrange=colorrange,
        rasterize=something(heatmap_raster, false),
    )

    lines!(
        ax_top,
        x,
        mean_over_y;
        color=:red,
        linewidth=2,
    )
 
    # Shared z axis: profile and image columns stay registered
    linkxaxes!(ax_top, ax_heatmap)
 
    # profile sits above the heatmap: hide its x label and tick labels, which the
    # heatmap axis below already carries; the tick marks themselves stay visible
    hidexdecorations!(
        ax_top;
        label      = true,
        ticklabels = true,
        ticks      = false,    # keep ticks visible with xtickalign=0.5
        grid       = false,
        minorgrid  = false,
        minorticks = false,
    )
 
    rowsize!(layout, 1, Relative(0.35))        # profile height, fraction of the figure
    rowsize!(layout, 2, Aspect(1, 1/aspect))   # image row keeps the panel's z:x shape

    rowgap!(layout, 1, 12)

    # The aspect-locked image row and the profile row together are shorter than `figsize`, so the
    # layout leaves white bands above and below them. Freeze the panel width and profile height
    # the layout found at this width (the image row is set from the width and `aspect`, not read
    # back, since viewports are rounded to whole points), then shrink the canvas to fit: panels
    # and figure width stay the same, only the empty margins go.
    w_panel = ax_heatmap.scene.viewport[].widths[1]
    colsize!(layout, 1, Fixed(w_panel))
    rowsize!(layout, 1, Fixed(ax_top.scene.viewport[].widths[2]))
    rowsize!(layout, 2, Fixed(w_panel / aspect))
    resize_to_layout!(fig)

    return fig
end



exp_data = load_experiment(EXPERIMENT_FILE)

"""
    current_indices(currents, I_target; rtol = 5e-3, atol = 1e-4) -> Vector{Int}

Indices of every measured setting in `currents` [A] that matches `I_target` [A], i.e. lies within
`max(atol, rtol*|I_target|)` of it. A run can record the same nominal current several times
(e.g. 0 A three times, or 1 A as 1.00042, 0.99976, 0.99915), and all of them are returned. The
relative tolerance (0.5 %) is far below the spacing between neighbouring settings (≥ 5 % in the
2026 scan); the absolute floor separates 0 A from the smallest non-zero settings (~0.5 mA).

If nothing matches, the single closest setting is returned with a warning.
"""
function current_indices(currents, I_target; rtol = 5e-3, atol = 1e-4)
    tol = max(atol, rtol * abs(I_target))
    idx = findall(I -> abs(I - I_target) <= tol, currents)
    if isempty(idx)
        j = argmin(abs.(currents .- I_target))
        @warn "No measured current within tolerance; using the closest" I_target tol I_closest = currents[j]
        idx = [j]
    end
    return idx
end

# Measured settings shown in §3, chosen by current (DS.image_current_A) so they are the same
# settings in every experiment file. One (file suffix, current index) pair per figure set: the
# suffix is the entry's position in DS.image_current_A, zero-padded to two digits, followed by a
# letter when that current was measured more than once. E.g. [0.0, 0.5] with 0 A recorded three
# times → "01a", "01b", "01c", "02". Top-level so §8 can record it.
IMAGE_SELECTION = let sel = Tuple{String,Int}[]
    for (i, I_target) in enumerate(DS.image_current_A)
        idx = current_indices(exp_data[:Currents], I_target)
        for (k, j) in enumerate(idx)
            push!(sel, (lpad(i, 2, '0') * (length(idx) > 1 ? string('a' + k - 1) : ""), j))
        end
    end
    sel
end
@info "Image currents" target_A = DS.image_current_A selection = [(sfx, j, exp_data[:Currents][j]) for (sfx, j) in IMAGE_SELECTION]

let
    for (sfx, ni) in IMAGE_SELECTION
        I_sel = exp_data[:Currents][ni]
        @info "Experimental pattern" sfx ni I0_A = I_sel Bz_mT = 1e3 * exp_data[:BzTesla][ni]

        F1_mean = mean_image(exp_data[:F1ProcessedImages], ni)
        F2_mean = mean_image(exp_data[:F2ProcessedImages], ni)
        @info "Image ranges" sfx F1 = extrema(filter(isfinite, F1_mean)) F2 = extrema(filter(isfinite, F2_mean))

        for (img, tag) in ((F1_mean, "f1"), (F2_mean, "f2"))
            fig = plot_heatmap_with_profile(img)
            SHOW_FIGS && display(fig)
            savefig(fig, "SG_img_$(tag)_$sfx")

            # 2026 data set: mirrored left–right (reversed along z) relative to the 2025 orientation
            img_zx = DATASET == "2026" ? reverse(permutedims(img); dims = 1) : permutedims(img)
            fig = plot_image_with_z_profile(img_zx)
            SHOW_FIGS && display(fig)
            savefig(fig, "SG_img_profile_$(tag)_$sfx")
        end
    end
end
 



"""
    signal_window(F; frac = 0.2, pad = 40) -> (xr, zr)

Bounding box of the region where the background-subtracted signal exceeds `frac` of its
peak, found separately along x and z from the 1-D projections, padded by `pad` pixels.
"""
function signal_window(F; frac = 0.2, pad = 40)
    P  = replace(x -> isfinite(x) ? max(x, 0) : 0, F)   # positive signal only, NaN → 0
    px = vec(sum(P; dims = 2))                         # profile along x
    pz = vec(sum(P; dims = 1))                         # profile along z
    span(p) = let idx = findall(>=(frac * maximum(p)), p)
        max(first(idx) - pad, 1):min(last(idx) + pad, length(p))
    end
    return span(px), span(pz)
end

let
    for (sfx, ni) in IMAGE_SELECTION
        F1_mean = mean_image(exp_data[:F1ProcessedImages], ni)
        F2_mean = mean_image(exp_data[:F2ProcessedImages], ni)
        F_total = F1_mean .+ F2_mean

        # 1. Background: per-z median over a signal-free x band (right side of the image).
        #    Per-row handles any vertical gradient; median ignores stray hot/cold pixels.
        bg_cols = 350:size(F_total, 1)
        bg      = [median(filter(isfinite, @view F_total[bg_cols, j])) for j in axes(F_total, 2)]
        F_sub   = F_total .- bg'                    # bg' is 1×nz, broadcasts over x

        # 2. Window centred on the signal, and a robust colour range from that window only.
        xr, zr = signal_window(F_sub)
        vals   = filter(isfinite, @view F_sub[xr, zr])
        lo, hi = quantile(vals, (0.010, 0.9999))
        I_sel  = exp_data[:Currents][ni]
        @info "Scale" sfx ni I0_A = I_sel window = (xr, zr) raw = extrema(vals) shown = (lo, hi)

        fig = Figure(size = (600, 550))
        ax  = Axis(fig[1, 1];
            xlabel = L"x", ylabel = L"z",
            # title  = L"Signal   ($I = %$(round(I_sel, digits = 4)) \mathrm{A}$)"
            )

        hm = heatmap!(ax, F_sub; colormap = :viridis, colorrange = (lo, hi),
                      lowclip = :black, highclip = :white, nan_color = :transparent)
        limits!(ax, first(xr), last(xr), first(zr), last(zr))
        hidedecorations!(ax)

        # Colorbar(fig[1, 2], hm)

        colsize!(fig.layout, 1, Aspect(1, 0.75))    # keeps the colorbar next to the axis
        resize_to_layout!(fig)

        SHOW_FIGS && display(fig)
        savefig(fig, "SG_img_ftotal_$sfx")
    end
end
##################################################################################################
## §4  COIL CURRENTS AND CQD INDUCTION-TERM RUN (shared by §5 and §6)
##################################################################################################

"""
    load_cqd_run(sim_dir, profiles_file, ki_target; branch = "up") -> NamedTuple

Pick, from the kᵢ grid of the CQD simulation in `sim_dir`, the value closest to `ki_target`
and load its screen file. Works for both simulation layouts:

- 2026Q2 runs store the grid in SI as `meta/ki` (1e-8 … 1),
- 2025 runs store it in units of 1e-6 as `meta/induction_coeff` (1.0 … 5.0).

`meta/files` lists the `*_screen.jld2` file of every grid value, in the same order. The grid is
log-spaced, so "closest" is measured by ratio (log distance). The screen file is checked against
the grid: its stored kᵢ (when present) must equal the selected value.

Returns `(; ki_grid, files, j, ki_sim, path, currents, data, N)`, where `data[i]` holds one row
per atom reaching the screen at `currents[i]`, 11 columns (SI):
`x0, y0, z0 │ v0x, v0y, v0z │ θe, θn │ x_screen, z_screen │ v_z_exit`.
"""
function load_cqd_run(sim_dir::AbstractString, profiles_file::AbstractString, ki_target::Real;
                      branch::AbstractString = "up")
    ki_grid, files = jldopen(joinpath(sim_dir, profiles_file), "r") do f
        m = f["meta"]
        kis = haskey(m, "ki")              ? m["ki"] :
              haskey(m, "induction_coeff") ? 1e-6 .* m["induction_coeff"] :
              error("No kᵢ grid (meta/ki or meta/induction_coeff) in $profiles_file")
        (collect(Float64, kis), collect(String, m["files"]))
    end
    length(ki_grid) == length(files) || error("kᵢ grid and file list differ in length in $profiles_file")

    j      = argmin(abs.(log.(ki_grid) .- log(ki_target)))
    path   = joinpath(sim_dir, branch, files[j])
    isfile(path) || error("CQD screen file not found: $path")
    @info "Loading CQD screen data (large file, about a minute)" ki_target ki_sim = ki_grid[j] ratio = ki_grid[j] / ki_target file = files[j]

    # rehash_loaded: OrderedDicts saved before Julia 1.13 have stale hash slots (KeyError on d[k])
    screen = JLD2_MyTools.rehash_loaded(load(path, "screen"))
    if haskey(screen, :ki)
        isapprox(screen[:ki], ki_grid[j]; rtol = 1e-9) ||
            error("kᵢ stored in $(files[j]) ($(screen[:ki])) does not match the grid value $(ki_grid[j])")
    end
    haskey(screen, :Icoils) || error("No :Icoils in $(files[j]); cannot pair rows with currents")
    currents = collect(Float64, screen[:Icoils])
    data     = screen[:data]
    length(data) == length(currents) || error("$(files[j]): $(length(data)) data blocks for $(length(currents)) currents")

    return (; ki_grid, files, j, ki_sim = ki_grid[j], path, currents, data, N = get(screen, :N, missing))
end

# kᵢ used for τ_c (§5) and to pick the simulated kᵢ (§4): the hand-set KI_FIT of §0 if there is
# one, otherwise fit/cqd/ki of the latest fit archive (2025: 1.739e-6, 2026: 1.430e-6). A hand-set
# value more than 1 % away from the archive is flagged.
const KI_FIT_ARCHIVE = jldopen(f -> f["fit/cqd/ki"], FIT_ARCHIVE, "r")
const KI_FIT_SOURCE  = (@isdefined(KI_FIT) && KI_FIT !== nothing) ? :hand : :archive
if KI_FIT_SOURCE === :hand
    (KI_FIT isa Real && KI_FIT > 0) || error("KI_FIT must be a positive number or unset, got $(repr(KI_FIT))")
    isapprox(KI_FIT, KI_FIT_ARCHIVE; rtol = 0.01) ||
        @warn "Hand-set KI_FIT differs from the fit archive by more than 1 %" KI_FIT KI_FIT_ARCHIVE ratio = KI_FIT / KI_FIT_ARCHIVE
else
    KI_FIT = KI_FIT_ARCHIVE
end
@info "Fitted kᵢ" DATASET KI_FIT source = KI_FIT_SOURCE KI_FIT_ARCHIVE archive = basename(FIT_DIR)

cqd_run      = load_cqd_run(DS.cqd_dir, DS.cqd_profiles, KI_FIT)
cqd_ki_path  = cqd_run.path               # recorded by the manifest (§8)
cqd_ki       = cqd_run.data               # OrderedDict{Int, Matrix}: cqd_ki[i] ↔ CQD_currents[i]
CQD_currents = cqd_run.currents           # all simulated currents [A], including I = 0
I_POS        = findall(>(0), CQD_currents)   # I = 0 excluded: B → 0 and τ_c diverges there
Ic           = CQD_currents[I_POS]        # non-zero currents (log axes) [A]
@info "CQD run" DATASET KI_FIT ki_sim = cqd_run.ki_sim N = cqd_run.N n_currents = length(CQD_currents) atoms_per_current = extrema(size(cqd_ki[i], 1) for i in I_POS)

standard_error(x) = std(x; corrected = true) / sqrt(length(x))


##################################################################################################
## §5  COLLAPSE TIME vs TIME OF FLIGHT  →  collapse_time, time_flight, collapse_cycles
##################################################################################################
cqd_times = let
    # τ_c   = 1 / (k_i |γ_e| B_z(I)), with the kᵢ of §4 and the data set's field calibration.
    # Δt_SG = Y_SG / v_y per atom: v_y is not changed by the SG force, so v_y = v0y (column 5 of
    #         the screen array, see load_cqd_run). Only atoms reaching the screen are included.
    V_COL = 5
    collapse_time = inv.(KI_FIT * abs(γₑ) * TheoreticalSimulation.BvsI.(Ic))
    tof_samples   = [Y_SG ./ cqd_ki[i][:, V_COL] for i in I_POS]   # same order as Ic
    travel_times  = mean.(tof_samples)
    travel_std    = std.(tof_samples)               # spread of Δt_SG among the atoms (drawn as the band)
    travel_err    = standard_error.(tof_samples)    # uncertainty of the mean (returned, too thin to draw)
    n_collapses   = travel_times ./ collapse_time
    @info @sprintf("Time of flight in the SG region: %.1f μs at I = %.3g A → %.1f μs at I = %.3g A (atom-to-atom spread ≈ ±%.1f μs)",
        1e6 * first(travel_times), first(Ic), 1e6 * last(travel_times), last(Ic), 1e6 * median(travel_std))

    # ── common styling ──────────────────────────────────────────────────────────────────────────
    fig_size  = (800, 450)                                          # same as the other panels of the script
    COL_TAU, COL_TOF, COL_N = :darkgreen, :dodgerblue3, :red      # same colour for a quantity in every panel
    LW = 2
    # log axes: decade labels plus 2…9 minor ticks and grid
    logx(pows) = (xscale = log10, xticks = latex_log_ticks(pows),
                  xminorticksvisible = true, xminorticks = IntervalsBetween(9), xminorgridvisible = true)
    logy(ticks) = (yscale = log10, yticks = ticks,
                   yminorticksvisible = true, yminorticks = IntervalsBetween(9), yminorgridvisible = true)
    # y limits from the data (they differ between data sets): 30 % margin on a log axis
    padded(vs...) = (minimum(minimum, vs) / 1.3, maximum(maximum, vs) * 1.3)
    XLIM   = (1e-3, 1.0)
    XLIM_M = (XLIM[1] / 1.15, XLIM[2] * 1.15)    # extra room so edge markers are not cut by the frame

    τc_us    = 1e6 .* collapse_time
    tof, spr = 1e6 .* travel_times, 1e6 .* travel_std

    # ── collapse time ───────────────────────────────────────────────────────────────────
    fig = Figure(size = fig_size)
    τc_ms = 1e3 .* collapse_time
    ax  = Axis(fig[1, 1]; xlabel = "SG current (A)", ylabel = L"Collapse time $\tau_{c}$ (ms)",
        logx(-3:0)..., logy(decade_ticks(τc_ms))...)
    lines!(ax, Ic, τc_ms; color = COL_TAU, linewidth = LW)
    limits!(ax, XLIM, padded(τc_ms))
    SHOW_FIGS && display(fig)
    savefig(fig, "collapse_time")

    # ── time of flight ──────────────────────────────────────────────────────────────────
    fig = Figure(size = fig_size)
    ax  = Axis(fig[1, 1]; xlabel = "SG current (A)", ylabel = L"Time of flight $\Delta t_{\mathrm{SG}}$ (μs)",
        logx(-3:0)...)
    band!(ax, Ic, tof .- spr, tof .+ spr; color = (COL_TOF, 0.15), label = "±1 std among atoms")
    scatterlines!(ax, Ic, tof; color = COL_TOF, linewidth = LW, markercolor = :white,
        strokecolor = COL_TOF, strokewidth = 1, markersize = 6, label = "Mean")
    xlims!(ax, XLIM_M...)
    axislegend(ax; position = :lb)
    SHOW_FIGS && display(fig)
    savefig(fig, "time_flight")

    # ── both on one axis (display only) ─────────────────────────────────────────────────
    fig = Figure(size = fig_size)
    ax  = Axis(fig[1, 1]; xlabel = "SG current (A)", ylabel = "Time (μs)",
        logx(-3:0)..., logy(decade_ticks(tof, τc_us))...)
    band!(ax, Ic, tof .- spr, tof .+ spr; color = (COL_TOF, 0.15))
    lines!(ax, Ic, tof;   color = COL_TOF, linewidth = LW, label = L"Time of flight $\Delta t_{\mathrm{SG}}$")
    lines!(ax, Ic, τc_us; color = COL_TAU, linewidth = LW, label = L"Collapse time $\tau_{c}$")
    limits!(ax, XLIM, padded(tof .- spr, τc_us))
    axislegend(ax; position = :lb)
    SHOW_FIGS && display(fig)

    # ── number of collapse cycles Δt_SG / τ_c ───────────────────────────────────────────
    I_MIN    = 20e-3                                         # x range of this panel: 20 mA – 1 A
    shown    = Ic .>= I_MIN
    ylo, yhi = padded(n_collapses[shown], [1.0])             # keep N = 1 in view
    fig = Figure(size = fig_size, figure_padding = (16, 32, 16, 16))   # extra right room for the "1000" label
    # x ticks at positions in A, labelled in mA; minor ticks stay at 1…9 × 10ᵈ
    I_TICKS = ([0.020, 0.040, 0.080, 0.100, 0.200, 0.400, 0.800, 1.000],
               ["20", "40", "80", "100", "200", "400", "800", "1000"])
    x_axis  = merge(logx(-2:0), (xticks = I_TICKS, xminorticks = [k * 10.0^d for d in -3:0 for k in 1:9]))
    ax  = Axis(fig[1, 1]; xlabel = "SG current (mA)",
        ylabel = "Number of collapse cycles",
        x_axis..., logy(decade_ticks(n_collapses[shown], 1.0))...)
    hlines!(ax, 1; color = :black, linestyle = :dash, linewidth = 1.5)   # one collapse per transit
    lines!(ax, Ic, n_collapses; color = COL_N, linewidth = LW)
    limits!(ax, (I_MIN, XLIM[2]), (ylo, yhi))
    SHOW_FIGS && display(fig)
    savefig(fig, "collapse_cycles")

    (; collapse_time, travel_times, travel_std, travel_err, n_collapses)
end



##################################################################################################
## §6  MODEL–EXPERIMENT AGREEMENT vs COIL CURRENT AND vs COLLAPSE CYCLES
##      →  relerr_vs_current, pull_vs_current, relerr_vs_collapsecycles, pull_vs_collapsecycles
##################################################################################################
# Two complementary measures of the same disagreement, read from the fit archive rather than
# hard-coded, so the figures track whatever the analysis last wrote:
#
#   Fractional deviation : (z_model − z_exp) / z_exp   — normalised by the value, unit-free
#   Normalized residual  : (z_model − z_exp) / σ_exp   — normalised by the uncertainty, so
#                                                        |value| ≲ 1 means "agrees within errors"
#
# The collapse-cycle abscissa comes from §5: N(I) = Δt_SG(I)/τ_c(I) is known on the `Ic` grid and
# is interpolated (log–log) onto the archive's current grid. Both N and I span decades, so
# interpolating log N against log I is far more faithful than a linear interpolation would be.

"""
    read_stats(path) -> NamedTuple
 
Read the `statistical_analysis/` group of the k_i-scale fit archive and return
`(; I, relErr_QM, relErr_CQD, pull_QM, pull_CQD)`, sorted by increasing current.
 
All five datasets are read in a single `jldopen` so the file is opened once, and their lengths
are checked against each other: a mismatch means the archive was written from runs with
different current grids and any plot made from it would silently pair the wrong points.
"""
function read_stats(path::AbstractString)
    isfile(path) || throw(ArgumentError("JLD2 archive not found: $path"))
 
    I, relErr_QM, relErr_CQD, pull_QM, pull_CQD = jldopen(path, "r") do f
        (vec(f["statistical_analysis/Current_A"]),
         vec(f["statistical_analysis/relErr_QM"]),
         vec(f["statistical_analysis/relErr_CQD"]),
         vec(f["statistical_analysis/pull_QM"]),
         vec(f["statistical_analysis/pull_CQD"]))
    end
 
    lengths = length.((I, relErr_QM, relErr_CQD, pull_QM, pull_CQD))
    all(==(lengths[1]), lengths) ||
        throw(DimensionMismatch("statistical_analysis columns have different lengths: $lengths"))
 
    p = sortperm(I)   # guarantee monotone x for line plots regardless of write order
    return (; I = I[p], relErr_QM = relErr_QM[p], relErr_CQD = relErr_CQD[p],
              pull_QM = pull_QM[p], pull_CQD = pull_CQD[p])
end

# Axis labels shared by the current- and collapse-cycle versions of each panel, so the two
# abscissae never disagree about what the ordinate means.
const LABEL_RELERR = L"Fractional deviation, $(z_{\mathrm{model}}-z_{\mathrm{exp}})/z_{\mathrm{exp}}$"
const LABEL_PULL   = L"Normalized residual, $(z_{\mathrm{model}}-z_{\mathrm{exp}})/\sigma_{\mathrm{exp}}$"

list_jld2_entries(FIT_ARCHIVE);          # printed reference; keys are returned, not captured here
 
stats = read_stats(FIT_ARCHIVE);
@info "Fit archive" n_points = length(stats.I) I_range = extrema(stats.I)

# The pair reads as fractional deviation (normalized by the value) 
# and normalized residual (normalized by the uncertainty), which makes their relationship obvious at a glance.


# Axis styling shared by all four panels of this section: a log abscissa with nine minor
# intervals per decade, and a two-level grid — solid at the labelled ticks, dotted between them.
# Splatted into every Axis below, so the four panels cannot drift apart typographically.
const AX_COMMON = (
    xscale = log10,
    xminorticksvisible = true, xminorticks = IntervalsBetween(9),

    xgridvisible = true, ygridvisible = true,
    xgridcolor = (:black, 0.12), ygridcolor = (:black, 0.12),
    xgridwidth = 0.65, ygridwidth = 0.65,

    xminorgridvisible = true,
    xminorgridcolor = (:black, 0.10), yminorgridcolor = (:black, 0.10),
    xminorgridwidth = 0.5, yminorgridwidth = 0.5,
    xminorgridstyle = :dot, yminorgridstyle = :dot,
)

# Ordinate minor structure. The deviation panels subdivide each 0.05 step into fifths; the
# residual panels leave it off, because the integer-σ major gridlines already carry the reading.
const AX_YMINOR    = (yminorticksvisible = true,  yminorticks = IntervalsBetween(5),
                      yminorgridvisible = true)
const AX_NO_YMINOR = (yminorticksvisible = false, yminorgridvisible = false)

# `limits` is pinned to the outermost major ticks in every panel: IntervalsBetween only fills the
# gaps *between* visible major ticks, so a tick outside the limits leaves that side of the axis
# without minor ticks or minor gridlines.

# ── Fractional deviation vs coil current ────────────────────────────────────────────────────
let
    yt = snapped_ticks(stats.relErr_QM, stats.relErr_CQD; step = 0.05)

    fig = Figure(size = (800, 450))
    ax  = Axis(fig[1, 1];
        xlabel = "SG current (A)", ylabel = LABEL_RELERR,
        xticks = latex_log_ticks(-2:0), yticks = yt,
        limits = ((18e-3, 1.1), (first(yt), last(yt))),
        AX_COMMON..., AX_YMINOR...,
    )
    hlines!(ax, 0; color = (:black, 0.4), linestyle = :dash)
    scatterlines!(ax, stats.I, stats.relErr_QM;  color = COLOR_QM,  markersize = 8, label = LABEL_QM)
    scatterlines!(ax, stats.I, stats.relErr_CQD; color = COLOR_CQD, markersize = 8, label = LABEL_CQD)
    axislegend(ax; position = :rt)
    SHOW_FIGS && display(fig)
    savefig(fig, "relerr_vs_current")
end

# ── Normalized residual vs coil current ─────────────────────────────────────────────────────
let
    yt = snapped_ticks(stats.pull_QM, stats.pull_CQD; step = 1.0)

    fig = Figure(size = (800, 450))
    ax  = Axis(fig[1, 1];
        xlabel = "SG current (A)", ylabel = LABEL_PULL,
        xticks = latex_log_ticks(-2:0), yticks = yt,
        limits = ((18e-3, 1.1), (first(yt), last(yt))),
        AX_COMMON..., AX_NO_YMINOR...,
    )
    # ±1σ band: points inside it agree with the measurement within its uncertainty
    # hspan!(ax, -1, 1; color = (:black, 0.10))
    hlines!(ax, 0; color = (:black, 0.4), linestyle = :dash)
    scatterlines!(ax, stats.I, stats.pull_QM;  color = COLOR_QM,  markersize = 8, label = LABEL_QM)
    scatterlines!(ax, stats.I, stats.pull_CQD; color = COLOR_CQD, markersize = 8, label = LABEL_CQD)
    axislegend(ax; position = :lt)
    SHOW_FIGS && display(fig)
    savefig(fig, "pull_vs_current")
end

# ── Same quantities against the number of collapse cycles ───────────────────────────────────
# Requires `Ic` (§4) and `cqd_times.n_collapses` (§5).
let
    N_at_I = interp_loglog(stats.I, Ic, cqd_times.n_collapses)

    keep = .!isnan.(N_at_I)
    all(keep) || @warn "Currents outside the simulated grid were dropped" n_dropped = count(!, keep) I_sim = extrema(Ic)

    o  = sortperm(N_at_I[keep])          # monotone x so the connecting line does not double back
    dτ = N_at_I[keep][o]
    eQM, eCQD = stats.relErr_QM[keep][o], stats.relErr_CQD[keep][o]
    pQM, pCQD = stats.pull_QM[keep][o],   stats.pull_CQD[keep][o]

    pow_lo, pow_hi = floor(Int, log10(minimum(dτ))), ceil(Int, log10(maximum(dτ)))
    xt = latex_log_ticks(pow_lo:pow_hi)
    xmt = [k * exp10(p) for p in pow_lo:pow_hi for k in 2:9]
    dlo, dhi = extrema(dτ)
    dec_lo, dec_hi = exp10(floor(log10(dlo))), exp10(floor(log10(dhi)))
    xlo = floor(dlo / dec_lo) * dec_lo        # 0.82 → 0.8
    xhi = ceil( dhi / dec_hi) * dec_hi        # 32   → 40
    # Half a grid unit of breathing room, so the end ticks are inside the panel, not on its edge.
    # When the lower bound lands exactly on a decade, use the finer unit below it (1 → 0.95,
    # not 0.5, which on a log axis is half a decade of empty space).
    unit_lo = xlo ≈ dec_lo ? dec_lo / 10 : dec_lo
    xl = (xlo - unit_lo / 4, xhi + dec_hi / 4)   # 0.75 … 45

    # Fractional deviation vs collapse cycles
    yt = snapped_ticks(eQM, eCQD; step = 0.05)
    fig = Figure(size = (800, 450))
    ax  = Axis(fig[1, 1];
        xlabel = "Number of collapse cycles", ylabel = LABEL_RELERR,
        xticks = xt, yticks = yt,
        limits = (xl, (first(yt), last(yt))),
        AX_COMMON..., AX_YMINOR...,
    )
    hlines!(ax, 0; color = (:black, 0.4), linestyle = :dash)
    scatterlines!(ax, dτ, eQM;  color = COLOR_QM,  markersize = 8, label = LABEL_QM)
    scatterlines!(ax, dτ, eCQD; color = COLOR_CQD, markersize = 8, label = LABEL_CQD)
    axislegend(ax; position = :rt)
    SHOW_FIGS && display(fig)
    savefig(fig, "relerr_vs_collapsecycles")

    # Normalized residual vs collapse cycles
    yt = snapped_ticks(pQM, pCQD; step = 1.0)
    fig = Figure(size = (800, 450))
    ax  = Axis(fig[1, 1];
        xlabel = "Number of collapse cycles", ylabel = LABEL_PULL,
        xticks = xt, yticks = yt,
        limits = (xl, (first(yt), last(yt))),
        AX_COMMON..., AX_NO_YMINOR...,
    )
    # hspan!(ax, -1, 1; color = (:black, 0.10))
    hlines!(ax, 0; color = (:black, 0.4), linestyle = :dash)
    scatterlines!(ax, dτ, pQM;  color = COLOR_QM,  markersize = 8, label = LABEL_QM)
    scatterlines!(ax, dτ, pCQD; color = COLOR_CQD, markersize = 8, label = LABEL_CQD)
    axislegend(ax; position = :lt)
    SHOW_FIGS && display(fig)
    savefig(fig, "pull_vs_collapsecycles")
end


##################################################################################################
## §7  BEAM SPLITTING: MEASURED F=1 POSITION vs CQD AND QM PREDICTIONS
##      →  zF1_vs_current, zF1_vs_gradient
##################################################################################################
# The manuscript's main comparison. The measured centroid of the F = 1 component, z_F1, is shown
# with its uncertainty at each of the 26 measured settings; the CQD and QM predictions are drawn
# as continuous curves on the model's dense 801-point grid, so the models read as theory curves
# through data points rather than as another series of markers.
#
# The two panels show the same data against the two equivalent control variables: the coil
# current, which is what is actually set in the laboratory, and the field gradient ∂zBz, which is
# what the physics depends on. Since the gradient is obtained from the current through the magnet
# calibration, the panels are not independent evidence — the gradient axis is the physical one,
# the current axis the operational one.
 
"""
    read_comparison(path) -> (experiment, model)
 
Read the `experiment/` and `model/` groups of the k_i-scale archive and return two NamedTuples.
 
`experiment` carries `(; I, Ierr, G, Gerr, z, zerr, cqd, qm)` — the 26 measured settings with
their uncertainties and the model values evaluated at exactly those settings — and `model`
carries `(; I, G, cqd, qm)` on the dense grid used for the theory curves. Both are sorted by
increasing current, and the columns within each group are length-checked so a partially written
archive is caught here rather than producing silently mispaired points.
"""
function read_comparison(path::AbstractString)
    isfile(path) || throw(ArgumentError("JLD2 archive not found: $path"))
 
    e, m = jldopen(path, "r") do f
        exp_cols = (; I    = vec(f["experiment/Current_A"]),
                      Ierr = vec(f["experiment/CurrentErr_A"]),
                      G    = vec(f["experiment/Gradient_Tm"]),
                      Gerr = vec(f["experiment/GradientErr_Tm"]),
                      z    = vec(f["experiment/zF1_mm"]),
                      zerr = vec(f["experiment/zF1Err_mm"]),
                      cqd  = vec(f["experiment/CQD_up_mm"]),
                      qm   = vec(f["experiment/QM_zF1_mm"]))
        mod_cols = (; I   = vec(f["model/Current_A"]),
                      G   = vec(f["model/Gradient_Tm"]),
                      cqd = vec(f["model/CQD_up_mm"]),
                      qm  = vec(f["model/QM_zF1_mm"]))
        (exp_cols, mod_cols)
    end
 
    for (name, nt) in (("experiment", e), ("model", m))
        lengths = length.(values(nt))
        all(==(first(lengths)), lengths) ||
            throw(DimensionMismatch("$name columns have different lengths: $lengths"))
    end
 
    # Sort both grids by current so the theory curves are drawn monotonically and the
    # experimental markers are in a predictable order.
    pe, pm = sortperm(e.I), sortperm(m.I)
    e, m = map(v -> v[pe], e), map(v -> v[pm], m)
 
    # The gradient panel plots against G while the arrays are ordered by I; that is only a valid
    # ordering if the magnet calibration G(I) is monotone. Fail loudly rather than draw a curve
    # that doubles back on itself.
    issorted(m.G) || @warn "Model gradient is not monotone in current — check the calibration"
 
    return (e, m)
end
 
 
"""
    plot_splitting(x_exp, xerr, z, zerr, x_model, cqd, qm; kwargs...) -> Figure
 
Measured F = 1 position with error bars against `x_exp`, overlaid with the CQD and QM curves
evaluated on the dense model grid `x_model`.
 
Both coordinates of the measurement carry an uncertainty, so horizontal and vertical error bars
are drawn; the markers are open (white fill, coloured stroke) so that error bars and overlapping
theory curves stay visible underneath them. The model curves are drawn first and the data last,
so no curve hides a data point.
 
Both axes are logarithmic by default: the abscissa spans decades, and so does the splitting
itself, so a log–log frame shows the small-current behaviour that a linear ordinate compresses
into the bottom of the panel, and turns a power law into a straight line.
 
# Keyword arguments
- `xlabel`, `ylabel`: axis labels (LaTeX strings).
- `xscale`, `yscale`: `log10` by default. Points a log axis cannot represent (non-positive
  abscissa or ordinate) are dropped per series, with a warning naming how many.
- `figsize`: figure size in points.
- `exp_color`: colour of the measured points; CQD and QM use the section-wide constants.
- `legend_position`: passed to `axislegend`.
- `label_exp`, `label_qm`, `label_cqd`: legend entries, listed in that order regardless of the
  order in which the series are drawn.
- `legend_patchsize`: size of the legend's line/marker swatch, (width, height) in points — a
  wide patch makes the line styles easy to tell apart.
- `marker_fill`: fill of the measured markers, independent of their outline (`exp_color`).
  `:transparent` leaves the disc empty so a theory curve remains readable through it;
  `(:white, α)` masks the curve by the fraction `α`, which keeps dense clusters of points
  legible. Opaque `:white` hides whatever passes underneath.
"""
function plot_splitting(x_exp, xerr, z, zerr, x_model, cqd, qm;
        xlabel,
        ylabel          = L"${F=1}$ Peak position (mm)",
        xscale          = log10,
        yscale          = log10,
        figsize         = (800, 600),
        exp_color       = :black,
        legend_position = :lt,
        label_exp       = LABEL_EXP,
        label_qm        = LABEL_QM,
        label_cqd       = LABEL_CQD,
        legend_patchsize = (45, 12),
        marker_fill      = (:white, 0.45),
)
    # A log axis cannot show non-positive values (e.g. a zero-current reference point, or a
    # model prediction that crosses zero). Mask each series on its own, so one unplottable
    # point in a model curve does not remove the other curve or the data.
    _mask(v, scale) = scale === log10 ? v .> 0 : trues(length(v))
    _report(m, what) = all(m) || @warn "Points dropped: not representable on a log axis" series = what n = count(!, m)
 
    keep_e   = _mask(x_exp, xscale)   .& _mask(z,   yscale)
    keep_qm  = _mask(x_model, xscale) .& _mask(qm,  yscale)
    keep_cqd = _mask(x_model, xscale) .& _mask(cqd, yscale)
    _report(keep_e,   "experiment")
    _report(keep_qm,  "QM")
    _report(keep_cqd, "CQD")
 
    fig = Figure(size = figsize)
    ax  = Axis(fig[1, 1];
        xlabel, ylabel,
        xscale, yscale,
        xticks = decade_ticks(x_exp[keep_e], x_model[keep_qm]),
        yticks = decade_ticks(z[keep_e], qm[keep_qm], cqd[keep_cqd]),
        xminorticksvisible = true, xminorticks = IntervalsBetween(9),
        yminorticksvisible = true, yminorticks = IntervalsBetween(9),
        # xticklabelsize = 18, yticklabelsize = 18,

        # major grid at the decades
        xgridvisible = true, ygridvisible = true,
        xgridcolor = (:black, 0.15), ygridcolor = (:black, 0.15),
        xgridwidth = 0.65, ygridwidth = 0.65,

        # minor grid at 2…9 × each decade
        xminorgridvisible = true, yminorgridvisible = true,
        xminorgridcolor = (:black, 0.12), yminorgridcolor = (:black, 0.12),
        xminorgridwidth = 0.5, yminorgridwidth = 0.5,
        xminorgridstyle = :dot, yminorgridstyle = :dot,
    )
 
    # Theory first, so the measurements sit on top of the curves. The plot handles are kept so
    # the legend can be ordered independently of this drawing order (see axislegend below).
    p_qm  = lines!(ax, x_model[keep_qm],  qm[keep_qm];   color = COLOR_QM,  linewidth = 2.5)
    p_cqd = lines!(ax, x_model[keep_cqd], cqd[keep_cqd]; color = COLOR_CQD, linewidth = 2.5)
 
    # Measurement: both error bars, then open markers.
    # On a log ordinate a symmetric bar would reach z - zerr ≤ 0 when the error is comparable to
    # the value; the lower whisker is clipped just inside the axis so the bar stays drawable.
    zlo = yscale === log10 ? min.(zerr[keep_e], z[keep_e] .* 0.999) : zerr[keep_e]
    p_err = errorbars!(ax, x_exp[keep_e], z[keep_e], zlo, zerr[keep_e];
                       color = exp_color, whiskerwidth = 6)
 
    xlo = xscale === log10 ? min.(xerr[keep_e], x_exp[keep_e] .* 0.999) : xerr[keep_e]
    errorbars!(ax, x_exp[keep_e], z[keep_e], xlo, xerr[keep_e]; color = exp_color, whiskerwidth = 6,
               direction = :x)
 
    # `color` is the disc fill, `strokecolor` the outline: a semi-transparent fill lets the
    # theory curves stay visible through the markers without losing the point outlines.
    p_exp = scatter!(ax, x_exp[keep_e], z[keep_e];
        color = marker_fill, strokecolor = exp_color, strokewidth = 1.5, markersize = 9)
 
    # Explicit entries: the legend reads Experiment → QM → CQD whatever the draw order, and the
    # first entry combines the error bar with the marker so the swatch matches what is plotted.
    axislegend(ax,
        [[p_err, p_exp], p_qm, p_cqd],
        [label_exp, label_qm, label_cqd];
        position     = legend_position,
        framevisible = false,              # no box around the legend
        patchsize    = legend_patchsize,   # longer line swatches
    )
    return fig
end
 
experiment, model = read_comparison(FIT_ARCHIVE);
@info "Splitting comparison" n_exp = length(experiment.I) n_model = length(model.I) I_range = extrema(experiment.I) G_range = extrema(experiment.G)
 
# ── z_F1 vs coil current (the operational control variable) ─────────────────────────────────
let
    fig = plot_splitting(experiment.I, experiment.Ierr, experiment.z, experiment.zerr,
                         model.I, model.cqd, model.qm;
                         xlabel = "SG current (A)")
    SHOW_FIGS && display(fig)
    savefig(fig, "zF1_vs_current")
end
 
# ── z_F1 vs field gradient (the physical control variable) ──────────────────────────────────
let
    fig = plot_splitting(experiment.G, experiment.Gerr, experiment.z, experiment.zerr,
                         model.G, model.cqd, model.qm;
                         xlabel = "SG magnetic field gradient (T/m)")
    SHOW_FIGS && display(fig)
    savefig(fig, "zF1_vs_gradient")
end


##################################################################################################
## §8  RUN MANIFEST
##################################################################################################
# Written last so the figure listing is complete. Parameters are passed only if their section was
# evaluated, which keeps every section independently runnable.
let
    extras = Dict{Symbol,Any}()
    extras[:dataset] = DATASET
    @isdefined(KI_FIT_SOURCE) && (extras[:ki_fit] = KI_FIT; extras[:ki_fit_source] = KI_FIT_SOURCE)
    @isdefined(cqd_run) && (extras[:ki_sim]  = cqd_run.ki_sim; extras[:ki_index] = cqd_run.j)
    @isdefined(IMAGE_SELECTION) && (extras[:image_current_index] =
        join(["$sfx → $ni ($(exp_data[:Currents][ni]) A)" for (sfx, ni) in IMAGE_SELECTION], ", "))
    @isdefined(T_K)     && (extras[:furnace_K] = T_K)
    write_manifest(; extras...)
end
 
@info "Figures written to" OUTDIR elapsed = Dates.canonicalize(Dates.now() - T_START)