# Plot the F=1 peak position vs SG current, vs magnetic-field gradient and vs magnetic
# field, data + calibrated models, for every directory stored in an SG_fit_export.jld2
# file written by SG2026Q2_fit_ki_expest_dirs.jl (per-directory EXPEST tables,
# model s·(z_init + m)), plus summary figures of all
# directories together.
#
# Units in the file: current A, field T, gradient T/m, positions mm, ki ×1e-6.
# Figures are saved in <run folder>/plots/, once per format in FIG_EXTS (<ext> = png, pdf, svg): — [n] = section number below
#   [1]  <run folder>/plots/<dir>/<dir>_vsI.<ext>          vs current: data, existing models, CQD
#   [2]  <run folder>/plots/<dir>/<dir>_vsI_noCQD.<ext>    vs current: data and existing models only
#   [3]  <run folder>/plots/<dir>/<dir>_vsG.<ext>          vs field gradient
#   [4]  <run folder>/plots/<dir>/<dir>_vsB.<ext>          vs magnetic field
#   [5]  <run folder>/plots/<dir>/<dir>_relerr.<ext>       relative error (model − exp)/exp (%) vs current, QM and CQD
#   [6]  <run folder>/plots/<dir>/<dir>_pull.<ext>         pulls (model − exp)/δz vs current, QM and CQD, ±1/±2 bands
#   [7]  <run folder>/plots/<dir>/<dir>_relerr_pull.<ext>  relative error (top) and pulls (bottom), shared current axis
#   [8]  <run folder>/plots/<dir>/<dir>_vsI_ki.<ext>     as [1], with an inset: kᵢ of all runs, mean ± standard deviation of the mean
#   [9]  <run folder>/plots/<dir>/<dir>_vsI_ki_below.<ext>  as [8], with the kᵢ in a panel below instead of an inset
#   [10] <run folder>/plots/<dir>/<dir>_collapse_cycles.<ext> number of collapse cycles Δt_SG/τ_c vs current, own kᵢ
#   [11] <run folder>/plots/<dir>/<dir>_relerr_cycles.<ext> relative error (top) and collapse cycles (bottom), shared current axis
#   [12] <run folder>/plots/summary_all.<ext>                 every point of every directory + CQD (median fit parameters)
#   [13] <run folder>/plots/summary_points_mean.<ext>         mean ± std of the points per current
#   [13] <run folder>/plots/summary_points_median.<ext>       median ± NMAD of the points per current
#   [14] <run folder>/plots/summary_stacked_fitmedian.<ext>   one 3:1 panel per directory, CQD with the median fit parameters
#   [14] <run folder>/plots/summary_stacked_fitmean.<ext>     the same, CQD with the mean fit parameters
#   [15] <run folder>/plots/summary_relerr.<ext>              relative error of every directory in one figure: colour = model, symbol = directory

using JLD2
using CairoMakie
using Statistics          # mean, median, std for the points mean / median summaries
include(joinpath(@__DIR__, "Modules", "JLD2_MyTools.jl"))   # rehash_loaded, for the CQD screen files of section [10]

# ---- settings -------------------------------------------------------------------
# Run to plot: a folder data_studies/FIT2026_EXPEST_nz<nz>_lam<λ0>_<TIMESTAMP>/ (TIMESTAMP = yyyymmddTHHMMSSsss),
# written by SG2026Q2_fit_ki_expest_dirs.jl. The figures go into that folder (plots/).
#   RUN_FOLDER = nothing  (default: RUN_NZ = 1, RUN_LAM = 0.01) → the most recent run with nz = 1, λ0 = 0.01
#   RUN_FOLDER = nothing, RUN_NZ = nothing, RUN_LAM = nothing   → the most recent run of any nz, λ0
#   RUN_FOLDER = "FIT2026_EXPEST_nz1_lam0.1_20261220T233000185" → that run
# Command line: julia SG2026Q2_plot_fit_ki_expest_dirs.jl [run folder]   or   [nz λ0]
RUN_FOLDER  = length(ARGS) == 1 ? ARGS[1] : nothing
RUN_NZ      = length(ARGS) == 2 ? parse(Int, ARGS[1])     : 1      # nothing → any nz
RUN_LAM     = length(ARGS) == 2 ? parse(Float64, ARGS[2]) : 0.02   # nothing → any λ0
RUN_PREFIX  = "FIT2026_EXPEST_"
# Directories to plot (from the run): nothing → all; N (integer) → the last N (6 = the November
# dates, as in the original script); or a list, e.g. ["20261105", "20261118"]
PLOT_DIRS   = 6
FIG_EXTS    = ["png", "pdf", "svg"]   # every figure is saved once in each of these formats
SHOW_FIGS   = isinteractive()         # display the figures in the REPL; only save them when run as `julia script.jl`
I_LINE_FRAC = 0.98                    # model curves start at I_LINE_FRAC · I_THRESHOLD
Z_LIMS      = (0.02, 2.5)             # (mm) y range of every peak-position axis, the same for every directory and figure
G_LIMS      = (4, 300)                # (T/m) x range of the plots vs field gradient
B_LIMS      = (0.01, 0.8)             # (T)   x range of the plots vs magnetic field
QM_CURVE_LEGEND = "Existing model"     # legend name of the QM curve in every figure (change it only here)
# I_LIMS (x range of every plot vs current) is set below from I_THRESHOLD: 0.95·I_THRESHOLD … 1.05 A
SHOW_DIR_LABEL  = false               # true → directory code name (bold) in the bottom-right corner of every per-directory plot
DIR_LABEL_COLOR = :gray65             # its colour (light gray; lower number = darker)
DIR_LABEL_SIZE  = 18                  # its font size
# model curves: colour, line width and style
QM_LINE      = (color = :blue, linewidth = 1.75, linestyle = :dash)    # existing models (QM), per directory
CQD_LINE     = (color = :red,  linewidth = 2)                          # CQD fit, per directory
CQD_SUM_LINE = (color = :red,  linewidth = 2.5)                        # CQD with the median fit parameters, summary figures
GLOBAL_LINE  = (color = :dodgerblue, linewidth = 2.5)                  # CQD with the median / mean fit parameters, stacked figures
OWN_LINE     = (color = :red, linewidth = 4, linestyle = :dot)         # the directory's own CQD fit, stacked figures
CYCLES_LINE  = (color = :black, linewidth = 2)                         # number of collapse cycles, section [10]: neutral, not the CQD red
# sections [8] (inset) and [9] (panel below): kᵢ of all runs
KI_ERR       = "ki_ErrTot"            # error bars of the single kᵢ: "ki_ErrTot" (stat ⊕ tail choice, 1σ), "ki_SE" (stat, 1σ) or "ki_ErrSys" (tail choice only, 1σ)
KI_YLIMS     = nothing                # y range of the kᵢ axis (×1e-6): nothing → whole error bars; e.g. (1.5, 2.5) → zoom on the band, longer bars are cut
KI_MEAN_LINE = (color = "#ffe066", linewidth = 2.5, linestyle = :dash)   # mean kᵢ: light yellow dashed line ...
KI_BAND      = (color = "#2a8c85",)                   # ... on the darker band (teal: red and blue are the model curves), ± standard deviation of the mean
KI_OWN       = (marker = :diamond, markersize = 16, color = (:gray85, 0.7))   # kᵢ of the run shown in the main panel; the other runs are white circles
# section [10], collapse cycles: time of flight from the CQD simulation screen files
DIR_PRINT_COLORS = [:cyan, :magenta, :yellow, :green, :light_blue, :light_red]   # directory names in the screen output of section [10], cycled
N_YMAX       = 40                     # upper y limit of every collapse-cycles plot, section [10]
PLOT_COLLAPSE_CYCLES = true           # false → skip section [10] (it loads one ≈16 GB screen file per simulated kᵢ, ≈1 min each)
CQD_SIM_DIR  = raw"F:\SternGerlachExperiments\SIMULATIONS\2026Q2_SETUP\CQD_T205_8M_Bexp"
CQD_PROFILES = "cqd_8M_up_profiles.jld2"  # in CQD_SIM_DIR: kᵢ grid (meta/ki), branch and screen-file list (meta/files)
Y_SG         = 7.0e-2                 # (m) SG magnet length: Δt_SG = Y_SG / v_y
γₑ           = -1.76085962784e11      # (s⁻¹ T⁻¹) electron gyromagnetic ratio: τ_c = 1 / (kᵢ |γₑ| B)

# ---- export file, threshold and output folder ------------------------------------
# Folder names: FIT2026_EXPEST_nz<nz>_lam<λ0>_<TIMESTAMP>. The newest run is the largest
# TIMESTAMP (fixed width), not the alphabetical maximum of the whole name (nz, λ0 come first).
run_match(d) = match(r"^FIT2026_EXPEST_nz(\d+)_lam([0-9.eE+-]+)_(\d{8}T\d{9})$", d)
run_folders = filter(readdir(joinpath(@__DIR__, "data_studies"))) do d
    m = run_match(d)
    m === nothing && return false
    isfile(joinpath(@__DIR__, "data_studies", d, "SG_fit_export.jld2")) || return false
    (RUN_NZ  === nothing || parse(Int, m[1]) == RUN_NZ) &&
    (RUN_LAM === nothing || parse(Float64, m[2]) == RUN_LAM)
end
RUN_FOLDER === nothing && isempty(run_folders) &&
    error("No $(RUN_PREFIX)nz$(something(RUN_NZ, "*"))_lam$(something(RUN_LAM, "*"))_<TIMESTAMP> folder with SG_fit_export.jld2 in data_studies")
RUN_DIR     = RUN_FOLDER !== nothing ? (isabspath(RUN_FOLDER) ? RUN_FOLDER : joinpath(@__DIR__, "data_studies", RUN_FOLDER)) :
              joinpath(@__DIR__, "data_studies", run_folders[argmax([run_match(d)[3] for d in run_folders])])
isfile(joinpath(RUN_DIR, "SG_fit_export.jld2")) || error("No SG_fit_export.jld2 in $RUN_DIR")
EXPORT_PATH = joinpath(RUN_DIR, "SG_fit_export.jld2")
printstyled("\nusing "; color = :cyan, bold = true)
printstyled(EXPORT_PATH, "\n"; color = :cyan)
PLOT_DIR    = joinpath(RUN_DIR, "plots")          # every figure of this script goes here (summaries) or in plots/<dir>/
mkpath(PLOT_DIR)

f = jldopen(EXPORT_PATH, "r")
all_dirs    = f["meta/directories"]
directories = PLOT_DIRS === nothing ? all_dirs :
              PLOT_DIRS isa Integer ? all_dirs[max(1, end - PLOT_DIRS + 1):end] :
              [d for d in all_dirs if d in PLOT_DIRS]
isempty(directories) && error("None of PLOT_DIRS = $(PLOT_DIRS) is in the run: $(all_dirs)")
printstyled("\nplotting ", length(directories), " of ", length(all_dirs), " directories: "; color = :green, bold = true)
printstyled(join(directories, ", "), "\n\n"; color = :green)
I_THRESHOLD = f["settings/I_threshold_A"]          # (A) lowest current used in the fits, as stored by the fitting script
I_LINE_LO   = I_LINE_FRAC * I_THRESHOLD            # model curves start here
I_LIMS      = (0.95 * I_THRESHOLD, 1.05)           # (A) x range of every plot vs current
# current axis of every plot vs current: ticks labelled in mA, minor ticks at 1…9 × 10ⁿ A
# (IntervalsBetween would split the custom major ticks unevenly)
I_TICKS       = ([0.020, 0.040, 0.080, 0.100, 0.200, 0.400, 0.800, 1.000], ["20", "40", "80", "100", "200", "400", "800", "1000"])
MINOR_DECADE_TICKS = vcat((1:9) .* 1e-3, (1:9) .* 1e-2, (1:9) .* 1e-1, [1.0])   # also used for the field axis (T)

CairoMakie.activate!(type = "png", px_per_unit = 3)
set_theme!(theme_latexfonts())

## ---- [1] per directory: vs SG current (<dir>_vsI) --------------------------------------

for d in directories
    g = "directories/" * d * "/"

    # measured points
    I  = f[g * "current"]
    δI = f[g * "current_Err"]
    z  = f[g * "zf1_position"]
    δz = f[g * "zf1_position_Err"]

    # calibrated model curves (dense grid); keep only I ≥ I_LINE_LO and z > 0 (log axes)
    I_qm  = f[g * "qm/current"];  z_qm  = f[g * "qm/zf1_position"]
    I_cqd = f[g * "cqd/current"]; z_cqd = f[g * "cqd/zf1_position"]
    keep_qm  = (I_qm  .>= I_LINE_LO) .& (z_qm  .> 0)
    keep_cqd = (I_cqd .>= I_LINE_LO) .& (z_cqd .> 0)

    fig = Figure(size = (1200, 600))
    ax  = Axis(fig[1, 1];
        xscale = log10, yscale = log10,
        xlabel = "SG current (mA)", ylabel = L"Peak position $(\mathrm{mm})$",
        xticks = I_TICKS,
        yticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
        xminorticks = MINOR_DECADE_TICKS,
        yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

    # error bars: the lower half is clipped so it stays > 0 on the log axes
    errorbars!(ax, I, z, min.(δz, 0.999 .* z), δz; color = :black, whiskerwidth = 5, linewidth = 1)
    errorbars!(ax, I, z, min.(δI, 0.999 .* I), δI; direction = :x, color = :black, whiskerwidth = 5, linewidth = 1)
    scatter!(ax, I, z; marker = :circle, markersize = 11, color = :white,
        strokecolor = :black, strokewidth = 1.5, label = "Experiment")   # strokewidth: marker outline thickness

    lines!(ax, I_qm[keep_qm], z_qm[keep_qm]; QM_LINE...,
        label = QM_CURVE_LEGEND)
    lines!(ax, I_cqd[keep_cqd], z_cqd[keep_cqd]; CQD_LINE...,
        label = "Coquantum dynamics")

    xlims!(ax, I_LIMS...)
    ylims!(ax, Z_LIMS...)              # fixed y range (mm): Z_LIMS in settings
    SHOW_DIR_LABEL && text!(ax, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
    axislegend(ax; position = :lt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_vsI.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_vsI.$(ext)"))
    end
end

## ---- [2] per directory: vs SG current without the CQD curve (<dir>_vsI_noCQD) ---------
for d in directories
    g = "directories/" * d * "/"

    # measured points
    I  = f[g * "current"]
    δI = f[g * "current_Err"]
    z  = f[g * "zf1_position"]
    δz = f[g * "zf1_position_Err"]

    # calibrated QM curve (dense grid); keep only I ≥ I_LINE_LO and z > 0 (log axes)
    I_qm  = f[g * "qm/current"];  z_qm  = f[g * "qm/zf1_position"]
    keep_qm  = (I_qm  .>= I_LINE_LO) .& (z_qm  .> 0)

    fig = Figure(size = (1200, 600))
    ax  = Axis(fig[1, 1];
        xscale = log10, yscale = log10,
        xlabel = "SG current (mA)", ylabel = L"Peak position $(\mathrm{mm})$",
        xticks = I_TICKS,
        yticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
        xminorticks = MINOR_DECADE_TICKS,
        yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

    # error bars: the lower half is clipped so it stays > 0 on the log axes
    errorbars!(ax, I, z, min.(δz, 0.999 .* z), δz; color = :black, whiskerwidth = 5, linewidth = 1)
    errorbars!(ax, I, z, min.(δI, 0.999 .* I), δI; direction = :x, color = :black, whiskerwidth = 5, linewidth = 1)
    scatter!(ax, I, z; marker = :circle, markersize = 11, color = :white,
        strokecolor = :black, strokewidth = 1.5, label = "Experiment")   # strokewidth: marker outline thickness

    lines!(ax, I_qm[keep_qm], z_qm[keep_qm]; QM_LINE...,
        label = QM_CURVE_LEGEND)

    xlims!(ax, I_LIMS...)
    ylims!(ax, Z_LIMS...)              # fixed y range (mm): Z_LIMS in settings
    SHOW_DIR_LABEL && text!(ax, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
    axislegend(ax; position = :lt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_vsI_noCQD.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_vsI_noCQD.$(ext)"))
    end
end

## ---- [3] per directory: vs magnetic-field gradient (<dir>_vsG) ---------------------------
for d in directories
    g = "directories/" * d * "/"

    # measured points
    G  = f[g * "gradient"]
    δG = f[g * "gradient_Err"]
    z  = f[g * "zf1_position"]
    δz = f[g * "zf1_position_Err"]

    # calibrated model curves on the same grid as the current plot, converted to gradient
    I_qm  = f[g * "qm/current"];  G_qm  = f[g * "qm/gradient"];  z_qm  = f[g * "qm/zf1_position"]
    I_cqd = f[g * "cqd/current"]; G_cqd = f[g * "cqd/gradient"]; z_cqd = f[g * "cqd/zf1_position"]
    keep_qm  = (I_qm  .>= I_LINE_LO) .& (z_qm  .> 0)
    keep_cqd = (I_cqd .>= I_LINE_LO) .& (z_cqd .> 0)

    fig = Figure(size = (1200, 600))
    ax  = Axis(fig[1, 1];
        xscale = log10, yscale = log10,
        xlabel = "Magnetic field gradient (T/m)", ylabel = L"Peak position $(\mathrm{mm})$",
        xticks = ([4, 5, 10, 20, 50, 100, 200, 300], ["4", "5", "10", "20", "50", "100", "200", "300"]),
        yticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
        xminorticks = vcat((1:9) .* 1e-1, (1:9) .* 1e0, (1:9) .* 1e1, (1:9) .* 1e2,  [1.0]),
        yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

    # error bars: the lower half is clipped so it stays > 0 on the log axes
    errorbars!(ax, G, z, min.(δz, 0.999 .* z), δz; color = :black, whiskerwidth = 5, linewidth = 1)
    errorbars!(ax, G, z, min.(δG, 0.999 .* G), δG; direction = :x, color = :black, whiskerwidth = 5, linewidth = 1)
    scatter!(ax, G, z; marker = :circle, markersize = 11, color = :white,
        strokecolor = :black, strokewidth = 1.5, label = "Experiment")   # strokewidth: marker outline thickness

    lines!(ax, G_qm[keep_qm], z_qm[keep_qm]; QM_LINE...,
        label = QM_CURVE_LEGEND)
    lines!(ax, G_cqd[keep_cqd], z_cqd[keep_cqd]; CQD_LINE...,
        label = "Coquantum dynamics")

    xlims!(ax, G_LIMS...)
    ylims!(ax, Z_LIMS...)              # fixed y range (mm): Z_LIMS in settings
    SHOW_DIR_LABEL && text!(ax, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
    axislegend(ax; position = :lt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_vsG.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_vsG.$(ext)"))
    end
end

## ---- [4] per directory: vs magnetic field (<dir>_vsB) ------------------------------------
for d in directories
    g = "directories/" * d * "/"

    # measured points
    B  = f[g * "magnetic_field"]
    δB = f[g * "magnetic_field_Err"]
    z  = f[g * "zf1_position"]
    δz = f[g * "zf1_position_Err"]

    # calibrated model curves on the same grid as the current plot, converted to field
    I_qm  = f[g * "qm/current"];  B_qm  = f[g * "qm/magnetic_field"];  z_qm  = f[g * "qm/zf1_position"]
    I_cqd = f[g * "cqd/current"]; B_cqd = f[g * "cqd/magnetic_field"]; z_cqd = f[g * "cqd/zf1_position"]
    keep_qm  = (I_qm  .>= I_LINE_LO) .& (z_qm  .> 0)
    keep_cqd = (I_cqd .>= I_LINE_LO) .& (z_cqd .> 0)

    fig = Figure(size = (1200, 600))
    ax  = Axis(fig[1, 1];
        xscale = log10, yscale = log10,
        xlabel = "Magnetic field (T)", ylabel = L"Peak position $(\mathrm{mm})$",
        xticks = ([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "0.8"]),
        yticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
        xminorticks = MINOR_DECADE_TICKS,
        yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

    # error bars: the lower half is clipped so it stays > 0 on the log axes
    errorbars!(ax, B, z, min.(δz, 0.999 .* z), δz; color = :black, whiskerwidth = 5, linewidth = 1)
    errorbars!(ax, B, z, min.(δB, 0.999 .* B), δB; direction = :x, color = :black, whiskerwidth = 5, linewidth = 1)
    scatter!(ax, B, z; marker = :circle, markersize = 11, color = :white,
        strokecolor = :black, strokewidth = 1.5, label = "Experiment")   # strokewidth: marker outline thickness

    lines!(ax, B_qm[keep_qm], z_qm[keep_qm]; QM_LINE...,
        label = QM_CURVE_LEGEND)
    lines!(ax, B_cqd[keep_cqd], z_cqd[keep_cqd]; CQD_LINE...,
        label = "Coquantum dynamics")

    xlims!(ax, B_LIMS...)
    ylims!(ax, Z_LIMS...)              # fixed y range (mm): Z_LIMS in settings
    SHOW_DIR_LABEL && text!(ax, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
    axislegend(ax; position = :lt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_vsB.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_vsB.$(ext)"))
    end
end

## ---- [5] per directory: relative error vs SG current (<dir>_relerr) ------------------------
# relative error (model − exp)/exp at the measured points, as stored by the fitting script
# (relerr_qm / relerr_cqd, dimensionless; plotted in %)
for d in directories
    g = "directories/" * d * "/"

    I      = f[g * "current"]
    re_qm  = f[g * "relerr_qm"]
    re_cqd = f[g * "relerr_cqd"]

    fig = Figure(size = (1200, 600))
    ax  = Axis(fig[1, 1];
        xscale = log10,
        xlabel = "SG current (mA)", 
        # ylabel = L"(\mathrm{model}-\mathrm{exp})/\mathrm{exp}\ (\%)",
        ylabel = L"Fractional deviation $\left(z_{\mathrm{model}} - z_{\mathrm{exp}}\right)/z_{\mathrm{exp}}$",
        yticks = round.(-5:0.1:5; digits = 1),       # major y ticks every 0.1, every directory
        xticks = I_TICKS,
        xminorticks = MINOR_DECADE_TICKS,
        yminorticks = IntervalsBetween(5),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

    hlines!(ax, 0; color = :black, linewidth = 1, linestyle = :dash)    # model = experiment
    # solid lines, empty markers (white fill, outlined in the line colour)
    scatterlines!(ax, I, re_qm; color = QM_LINE.color, linewidth = 1.5,
        marker = :rect, markersize = 10, markercolor = :white,
        strokecolor = QM_LINE.color, strokewidth = 1.5, label = QM_CURVE_LEGEND)
    scatterlines!(ax, I, re_cqd; color = CQD_LINE.color, linewidth = 1.5,
        marker = :circle, markersize = 10, markercolor = :white,
        strokecolor = CQD_LINE.color, strokewidth = 1.5, label = "Coquantum dynamics")

    xlims!(ax, I_LIMS...)
    SHOW_DIR_LABEL && text!(ax, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
    axislegend(ax; position = :rt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_relerr.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_relerr.$(ext)"))
    end
end

## ---- [6] per directory: pulls vs SG current (<dir>_pull) ---------------------------------
# pull (model − exp)/δz at the measured points, as stored by the fitting script (pull_qm / pull_cqd);
# grey bands at ±1 and ±2, as in fig003 of the fitting script; χ²_red of each fit in the legend
for d in directories
    g = "directories/" * d * "/"

    I        = f[g * "current"]
    pull_qm  = f[g * "pull_qm"]
    pull_cqd = f[g * "pull_cqd"]
    c2_qm    = round(f[g * "chi2red_qm"];  digits = 2)
    c2_cqd   = round(f[g * "chi2red_cqd"]; digits = 2)

    fig = Figure(size = (1200, 600))
    ax  = Axis(fig[1, 1];
        xscale = log10,
        xlabel = "SG current (mA)", 
        # ylabel = L"(\mathrm{model}-\mathrm{exp})/\delta z",
        ylabel = L"Normalized residual $\left(z_{\mathrm{model}} - z_{\mathrm{exp}}\right)/\sigma_{z,\mathrm{exp}}$",
        xticks = I_TICKS,
        xminorticks = MINOR_DECADE_TICKS,
        yminorticks = IntervalsBetween(5),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

    # hspan!(ax, -2, 2; color = (:gray, 0.08))                            # ±2
    # hspan!(ax, -1, 1; color = (:gray, 0.15))                            # ±1
    hlines!(ax, 0; color = :black, linewidth = 1, linestyle = :dash)    # model = experiment
    # solid lines, empty markers (white fill, outlined in the line colour)
    scatterlines!(ax, I, pull_qm; color = QM_LINE.color, linewidth = 1.5,
        marker = :rect, markersize = 10, markercolor = :white,
        strokecolor = QM_LINE.color, strokewidth = 1.5, label = L"%$(QM_CURVE_LEGEND) ($\chi^2_{\mathrm{red}} = %$(c2_qm)$)")
    scatterlines!(ax, I, pull_cqd; color = CQD_LINE.color, linewidth = 1.5,
        marker = :circle, markersize = 10, markercolor = :white,
        strokecolor = CQD_LINE.color, strokewidth = 1.5, label = L"Coquantum dynamics ($\chi^2_{\mathrm{red}} = %$(c2_cqd)$)")

    xlims!(ax, I_LIMS...)
    SHOW_DIR_LABEL && text!(ax, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
    axislegend(ax; position = :rt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_pull.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_pull.$(ext)"))
    end
end

## ---- [7] per directory: relative error and pulls stacked, shared current axis (<dir>_relerr_pull) ----
# top: fractional deviation (relerr_qm / relerr_cqd), bottom: normalized residual (pull_qm / pull_cqd);
# the same data and styles as <dir>_relerr and <dir>_pull, x tick labels only on the bottom panel
for d in directories
    g = "directories/" * d * "/"

    I        = f[g * "current"]
    re_qm    = f[g * "relerr_qm"]
    re_cqd   = f[g * "relerr_cqd"]
    pull_qm  = f[g * "pull_qm"]
    pull_cqd = f[g * "pull_cqd"]
    c2_qm    = round(f[g * "chi2red_qm"];  digits = 2)
    c2_cqd   = round(f[g * "chi2red_cqd"]; digits = 2)

    fig = Figure(size = (1200, 1000))
    axis_kw = (xscale = log10,
        xticks = I_TICKS,
        xminorticks = MINOR_DECADE_TICKS,
        yminorticks = IntervalsBetween(5),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)
    ax_re   = Axis(fig[1, 1]; axis_kw...,
        xtickalign = 1, xminortickalign = 1,        # x ticks point inside: no room left for them between the panels
        ylabel = L"Fractional deviation $\left(z_{\mathrm{model}} - z_{\mathrm{exp}}\right)/z_{\mathrm{exp}}$")
    ax_pull = Axis(fig[2, 1]; axis_kw...,
        xlabel = "SG current (mA)",
        ylabel = L"Normalized residual $\left(z_{\mathrm{model}} - z_{\mathrm{exp}}\right)/\sigma_{z,\mathrm{exp}}$")

    for (ax, yq, yc) in ((ax_re, re_qm, re_cqd), (ax_pull, pull_qm, pull_cqd))
        hlines!(ax, 0; color = :black, linewidth = 1, linestyle = :dash)   # model = experiment
        # solid lines, empty markers (white fill, outlined in the line colour)
        scatterlines!(ax, I, yq; color = QM_LINE.color, linewidth = 1.5,
            marker = :rect, markersize = 10, markercolor = :white,
            strokecolor = QM_LINE.color, strokewidth = 1.5, label = QM_CURVE_LEGEND)
        scatterlines!(ax, I, yc; color = CQD_LINE.color, linewidth = 1.5,
            marker = :circle, markersize = 10, markercolor = :white,
            strokecolor = CQD_LINE.color, strokewidth = 1.5, label = "Coquantum dynamics")
    end

    linkxaxes!(ax_re, ax_pull)                                          # shared current axis
    hidexdecorations!(ax_re; grid = false, minorgrid = false, ticks = false, minorticks = false)
    xlims!(ax_pull, I_LIMS...)
    rowgap!(fig.layout, 5)                                              # panels touch: no space between them
    yspace = maximum(tight_yticklabel_spacing!, (ax_re, ax_pull))      # same left margin → y labels aligned
    ax_re.yticklabelspace = yspace; ax_pull.yticklabelspace = yspace

    axislegend(ax_re; position = :rt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples
    # text!(ax_pull, 0.985, 0.95; text = L"$\chi^2_{\mathrm{red}}$:  %$(QM_CURVE_LEGEND) $%$(c2_qm)$,  Coquantum dynamics $%$(c2_cqd)$",
    #     space = :relative, align = (:right, :top), fontsize = 16)
    SHOW_DIR_LABEL && text!(ax_pull, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_relerr_pull.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_relerr_pull.$(ext)"))
    end
end

## ---- [8] per directory: vs SG current with the kᵢ of all runs as an inset (<dir>_vsI_ki) ----
# main axis: as in section [1]; inset (bottom right): fitted kᵢ of every plotted directory (PLOT_DIRS),
# with their unweighted mean (line) and ± the standard deviation of the mean, std/√n (band).
# Error bars of the single kᵢ: KI_ERR; they do not enter the mean or the band. Runs are numbered I, II, III, …
# in the order of `directories` (the correspondence is printed below).
"Roman numeral of the integer n ≥ 1."
function roman(n::Integer)
    out = ""
    for (v, r) in ((100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))
        while n >= v
            out *= r
            n   -= v
        end
    end
    return out
end
ki_runs = [f["directories/" * d * "/ki"] for d in directories]      # ×1e-6
ki_errs = [f["directories/" * d * "/" * KI_ERR] for d in directories]   # ×1e-6
n_runs  = length(ki_runs)
run_labels = roman.(1:n_runs)
printstyled("\nruns: "; color = :yellow, bold = true)
printstyled(join(run_labels .* " = " .* directories, ", "), "\n"; color = :yellow)
ki_mean = mean(ki_runs)
ki_sdom = n_runs > 1 ? std(ki_runs) / sqrt(n_runs) : 0.0            # standard deviation of the mean
printstyled("\nkᵢ mean ± sdom over $(n_runs) directories: (", round(ki_mean; digits = 1), " ± ", round(ki_sdom; digits = 1), ")e-6\n\n";
    color = :magenta, bold = true)

for d in directories
    g = "directories/" * d * "/"

    # measured points
    I  = f[g * "current"]
    δI = f[g * "current_Err"]
    z  = f[g * "zf1_position"]
    δz = f[g * "zf1_position_Err"]

    # calibrated model curves (dense grid); keep only I ≥ I_LINE_LO and z > 0 (log axes)
    I_qm  = f[g * "qm/current"];  z_qm  = f[g * "qm/zf1_position"]
    I_cqd = f[g * "cqd/current"]; z_cqd = f[g * "cqd/zf1_position"]
    keep_qm  = (I_qm  .>= I_LINE_LO) .& (z_qm  .> 0)
    keep_cqd = (I_cqd .>= I_LINE_LO) .& (z_cqd .> 0)

    fig = Figure(size = (1200, 600))
    ax  = Axis(fig[1, 1];
        xscale = log10, yscale = log10,
        xlabel = "SG current (mA)", ylabel = L"Peak position $(\mathrm{mm})$",
        xticks = I_TICKS,
        yticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
        xminorticks = MINOR_DECADE_TICKS,
        yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

    # error bars: the lower half is clipped so it stays > 0 on the log axes
    errorbars!(ax, I, z, min.(δz, 0.999 .* z), δz; color = :black, whiskerwidth = 5, linewidth = 1)
    errorbars!(ax, I, z, min.(δI, 0.999 .* I), δI; direction = :x, color = :black, whiskerwidth = 5, linewidth = 1)
    scatter!(ax, I, z; marker = :circle, markersize = 11, color = :white,
        strokecolor = :black, strokewidth = 1.5, label = "Experiment")   # strokewidth: marker outline thickness

    lines!(ax, I_qm[keep_qm], z_qm[keep_qm]; QM_LINE...,
        label = QM_CURVE_LEGEND)
    lines!(ax, I_cqd[keep_cqd], z_cqd[keep_cqd]; CQD_LINE...,
        label = "Coquantum dynamics")

    xlims!(ax, I_LIMS...)
    ylims!(ax, Z_LIMS...)              # fixed y range (mm): Z_LIMS in settings
    SHOW_DIR_LABEL && text!(ax, 0.985, 0.53; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, above the inset
    axislegend(ax; position = :lt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples

    # inset: kᵢ of every run, mean and standard deviation of the mean
    ax_ki = Axis(fig[1, 1];
        width = Relative(0.52), height = Relative(0.36), halign = 0.98, valign = 0.17,
        xlabel = "Run", ylabel = L"$k_i \; (\times 10^{-6})$",
        xticks = (1:n_runs, run_labels),
        xgridvisible = false, backgroundcolor = :white,
        xlabelsize = 14, ylabelsize = 14, xticklabelsize = 12, yticklabelsize = 12)
    translate!(ax_ki.blockscene, 0, 0, 150)      # inset drawn above the main axis
    hspan!(ax_ki, ki_mean - ki_sdom, ki_mean + ki_sdom; KI_BAND...)
    hlines!(ax_ki, ki_mean; KI_MEAN_LINE...)
    errorbars!(ax_ki, 1:n_runs, ki_runs, ki_errs; color = :black, whiskerwidth = 6, linewidth = 1)
    own = directories .== d                      # the run of the main panel
    scatter!(ax_ki, (1:n_runs)[.!own], ki_runs[.!own]; marker = :circle, markersize = 10, color = :white,
        strokecolor = :black, strokewidth = 1.5)
    scatter!(ax_ki, (1:n_runs)[own], ki_runs[own]; KI_OWN..., strokecolor = :black, strokewidth = 1.5)
    xlims!(ax_ki, 0.5, n_runs + 0.5)
    KI_YLIMS === nothing || ylims!(ax_ki, KI_YLIMS...)
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_vsI_ki.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_vsI_ki.$(ext)"))
    end
end

## ---- [9] per directory: vs SG current (top) and the kᵢ of all runs (bottom) (<dir>_vsI_ki_below) ----
# same content as section [8], with the kᵢ in a panel below the main one instead of an inset.
# Uses ki_runs, ki_errs, ki_mean, ki_sdom, n_runs and run_labels of section [8]; the two x axes are independent.
for d in directories
    g = "directories/" * d * "/"

    # measured points
    I  = f[g * "current"]
    δI = f[g * "current_Err"]
    z  = f[g * "zf1_position"]
    δz = f[g * "zf1_position_Err"]

    # calibrated model curves (dense grid); keep only I ≥ I_LINE_LO and z > 0 (log axes)
    I_qm  = f[g * "qm/current"];  z_qm  = f[g * "qm/zf1_position"]
    I_cqd = f[g * "cqd/current"]; z_cqd = f[g * "cqd/zf1_position"]
    keep_qm  = (I_qm  .>= I_LINE_LO) .& (z_qm  .> 0)
    keep_cqd = (I_cqd .>= I_LINE_LO) .& (z_cqd .> 0)

    fig = Figure(size = (1200, 900))
    ax  = Axis(fig[1, 1];
        xscale = log10, yscale = log10,
        xlabel = "SG current (mA)", ylabel = L"Peak position $(\mathrm{mm})$",
        xticks = I_TICKS,
        yticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
        xminorticks = MINOR_DECADE_TICKS,
        yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

    # error bars: the lower half is clipped so it stays > 0 on the log axes
    errorbars!(ax, I, z, min.(δz, 0.999 .* z), δz; color = :black, whiskerwidth = 5, linewidth = 1)
    errorbars!(ax, I, z, min.(δI, 0.999 .* I), δI; direction = :x, color = :black, whiskerwidth = 5, linewidth = 1)
    scatter!(ax, I, z; marker = :circle, markersize = 11, color = :white,
        strokecolor = :black, strokewidth = 1.5, label = "Experiment")   # strokewidth: marker outline thickness

    lines!(ax, I_qm[keep_qm], z_qm[keep_qm]; QM_LINE...,
        label = QM_CURVE_LEGEND)
    lines!(ax, I_cqd[keep_cqd], z_cqd[keep_cqd]; CQD_LINE...,
        label = "Coquantum dynamics")

    xlims!(ax, I_LIMS...)
    ylims!(ax, Z_LIMS...)              # fixed y range (mm): Z_LIMS in settings
    SHOW_DIR_LABEL && text!(ax, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
    axislegend(ax; position = :lt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples

    # bottom: kᵢ of every run, mean and standard deviation of the mean
    ax_ki = Axis(fig[2, 1];
        xlabel = "Run", ylabel = L"$k_i \; (\times 10^{-6})$",
        xticks = (1:n_runs, run_labels),
        xgridvisible = false, backgroundcolor = :white,
        xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)
    hspan!(ax_ki, ki_mean - ki_sdom, ki_mean + ki_sdom; KI_BAND...)
    hlines!(ax_ki, ki_mean; KI_MEAN_LINE...)
    errorbars!(ax_ki, 1:n_runs, ki_runs, ki_errs; color = :black, whiskerwidth = 6, linewidth = 1)
    own = directories .== d                      # the run of the main panel
    scatter!(ax_ki, (1:n_runs)[.!own], ki_runs[.!own]; marker = :circle, markersize = 10, color = :white,
        strokecolor = :black, strokewidth = 1.5)
    scatter!(ax_ki, (1:n_runs)[own], ki_runs[own]; KI_OWN..., strokecolor = :black, strokewidth = 1.5)
    xlims!(ax_ki, 0.5, n_runs + 0.5)
    KI_YLIMS === nothing || ylims!(ax_ki, KI_YLIMS...)
    rowsize!(fig.layout, 2, Relative(0.32))      # height of the kᵢ panel
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_vsI_ki_below.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_vsI_ki_below.$(ext)"))
    end
end

## ---- [10] per directory: number of collapse cycles Δt_SG / τ_c vs SG current (<dir>_collapse_cycles) ----
# N(I) = Δt_SG(I) / τ_c(I), one figure per directory, with
#   τ_c   = 1 / (kᵢ |γₑ| B(I))   kᵢ of the directory's own CQD fit (directories/<dir>/ki, ×1e-6);
#                                B(I) the field calibration stored in the export (cqd/current → cqd/magnetic_field)
#   Δt_SG = Y_SG / v_y per atom, averaged over the atoms reaching the screen in the CQD simulation whose
#           kᵢ is the closest to the directory's (log distance); v_y = v0y (column 5 of the screen array),
#           not changed by the SG force. Evaluated at the simulated currents (I > 0).
# Each simulated kᵢ is loaded once (≈16 GB, about a minute) and only its ⟨Δt_SG⟩(I) is kept.
# PLOT_COLLAPSE_CYCLES = false in settings skips this section.

"Linear interpolation of the table (xs ascending, ys) at the points xq."
function interp_lin(xq, xs, ys)
    map(xq) do x
        k = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
        ys[k] + (x - xs[k]) / (xs[k+1] - xs[k]) * (ys[k+1] - ys[k])
    end
end

"⟨Δt_SG⟩ = mean(Y_SG / v0y) over the atoms reaching the screen, for every simulated current I > 0."
function tof_from_screen(path, y_sg; v_col = 5)
    # rehash_loaded: OrderedDicts saved under another Julia version have stale hash slots (KeyError on d[k])
    screen   = JLD2_MyTools.rehash_loaded(jldopen(fh -> fh["screen"], path, "r"))
    currents = collect(Float64, screen[:Icoils])
    data     = screen[:data]                            # data[i]: one row per atom at currents[i]
    length(data) == length(currents) || error("$(basename(path)): $(length(data)) data blocks for $(length(currents)) currents")
    pos = findall(>(0), currents)                       # I = 0 excluded: B → 0 and τ_c diverges there
    return (I = currents[pos], tof = [mean(y_sg ./ @view(data[i][:, v_col])) for i in pos])
end

"Print `<dir>: ` in bold, in the directory's own colour (DIR_PRINT_COLORS, by position in `directories`)."
print_dir(d) = printstyled(d, ": "; bold = true,
    color = DIR_PRINT_COLORS[mod1(findfirst(==(d), directories), length(DIR_PRINT_COLORS))])

cycles = Dict{String, NamedTuple}()    # per directory: I, N and the y range of the plot, used again in section [11]
if PLOT_COLLAPSE_CYCLES
    # kᵢ grid of the simulation and its screen files
    sim_branch, sim_ki, sim_files = jldopen(joinpath(CQD_SIM_DIR, CQD_PROFILES), "r") do fh
        m = fh["meta"]
        kis = haskey(m, "ki")              ? m["ki"] :
              haskey(m, "induction_coeff") ? 1e-6 .* m["induction_coeff"] :
              error("No kᵢ grid (meta/ki or meta/induction_coeff) in $(CQD_PROFILES)")
        (String(m["branch"]), collect(Float64, kis), collect(String, m["files"]))
    end
    length(sim_ki) == length(sim_files) || error("kᵢ grid and file list differ in length in $(CQD_PROFILES)")

    # kᵢ of every directory and the closest simulated kᵢ
    ki_dir  = Dict(d => 1e-6 * f["directories/" * d * "/ki"] for d in directories)
    sim_idx = Dict(d => argmin(abs.(log.(sim_ki) .- log(ki_dir[d]))) for d in directories)

    # ⟨Δt_SG⟩(I): each needed simulated kᵢ loaded once, its screen data dropped right after
    tof_sim = Dict{Int, NamedTuple}()
    for j in sort(unique(values(sim_idx)))
        path = joinpath(CQD_SIM_DIR, sim_branch, sim_files[j])
        isfile(path) || error("CQD screen file not found: $path")
        println("loading CQD screen data for kᵢ = ", sim_ki[j], " (", sim_files[j], ", large file, about a minute)")
        tof_sim[j] = tof_from_screen(path, Y_SG)
        GC.gc()
    end

    for d in directories
        g  = "directories/" * d * "/"
        ki = ki_dir[d]
        j  = sim_idx[d]
        I  = tof_sim[j].I
        Δt = tof_sim[j].tof

        # field at the simulated currents, from the calibration grid of the export
        I_B = f[g * "cqd/current"]; B_B = f[g * "cqd/magnetic_field"]
        ok  = I .>= first(I_B)                          # stay inside the calibration grid
        I, Δt = I[ok], Δt[ok]
        τc  = inv.(ki * abs(γₑ) .* interp_lin(I, I_B, B_B))
        N   = Δt ./ τc                                  # markers: the simulated currents
        # continuous line on the dense calibration grid (between the first and last simulated current):
        # B (hence τ_c) taken directly, ⟨Δt_SG⟩ interpolated in log I – log Δt between the simulated currents
        dense = (I_B .>= first(I)) .& (I_B .<= last(I))
        I_l   = I_B[dense]
        N_l   = exp.(interp_lin(log.(I_l), log.(I), log.(Δt))) .* (ki * abs(γₑ) .* B_B[dense])
        println("\n")
        print_dir(d)
        println("kᵢ = ", round(1e6 * ki; digits = 3), "e-6 (simulated kᵢ for Δt_SG: ", sim_ki[j],
            ");  ⟨Δt_SG⟩ = ", round(1e6 * first(Δt); digits = 1), " μs at ", round(1e3 * first(I); digits = 2),
            " mA → ", round(1e6 * last(Δt); digits = 1), " μs at ", round(1e3 * last(I); digits = 2), " mA")

        # current where N crosses 1 (one collapse per transit): first sign change of N − 1,
        # interpolated linearly in log I – log N between the two simulated currents around it
        k1 = findfirst(k -> (N[k] - 1) * (N[k+1] - 1) <= 0, 1:length(N)-1)
        if k1 === nothing
            print_dir(d)
            println("N = Δt_SG/τ_c does not cross 1 between ", round(1e3 * first(I); digits = 2),
                " and ", round(1e3 * last(I); digits = 2), " mA")
        else
            t   = -log(N[k1]) / (log(N[k1+1]) - log(N[k1]))
            I_1 = exp(log(I[k1]) + t * (log(I[k1+1]) - log(I[k1])))
            print_dir(d)
            println("N = Δt_SG/τ_c = 1 at I = ", round(1e3 * I_1; digits = 2), " mA")
        end

        # y range: lower limit from the points inside I_LIMS (30 % margin on the log axis, N = 1 kept
        # in view), upper limit fixed at N_YMAX for every directory
        shown    = (I .>= I_LIMS[1]) .& (I .<= I_LIMS[2])
        ylo, yhi = min(minimum(N[shown]), 1.0) / 1.3, N_YMAX
        decs     = floor(Int, log10(ylo)):ceil(Int, log10(yhi))
        cycles[d] = (; I, N, I_l, N_l, ylo, yhi, decs)  # kept for the stacked figure of section [11]

        fig = Figure(size = (1200, 600))
        ax  = Axis(fig[1, 1];
            xscale = log10, yscale = log10,
            xlabel = "SG current (mA)", ylabel = L"Flight time $\Delta t_{\mathrm{SG}}$ / collapse time $\tau_{c}$",
            xticks = I_TICKS,
            yticks = (exp10.(decs), [p >= 0 ? string(10^p) : string(exp10(p)) for p in decs]),   # plain numbers: 0.1, 1, 10
            xminorticks = MINOR_DECADE_TICKS,
            yminorticks = IntervalsBetween(9),
            xminorticksvisible = true, yminorticksvisible = true,
            xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
            xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
            xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

        hlines!(ax, 1; color = :gray50, linestyle = :dash, linewidth = 2.5)  # one collapse per transit (gray: apart from the black curve)
        lines!(ax, I_l, N_l; CYCLES_LINE...,             # interpolated, continuous
            # label = L"$k_i = %$(round(1e6 * ki; digits = 4)) \times 10^{-6}$"
            )
        scatter!(ax, I, N; marker = :circle, markersize = 11, color = :white,   # simulated currents: empty circles
            strokecolor = CYCLES_LINE.color, strokewidth = 1.5)

        xlims!(ax, I_LIMS...)
        ylims!(ax, ylo, yhi)
        SHOW_DIR_LABEL && text!(ax, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
            font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
        # axislegend(ax; position = :lt, labelsize = 16,
        #     framevisible = false, backgroundcolor = :transparent,
        #     patchsize = (45, 12)          # (width, height) of the legend symbols: longer line samples
        # )
        SHOW_FIGS && display(fig)

        outdir = joinpath(PLOT_DIR, d)
        mkpath(outdir)
        for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
            save(joinpath(outdir, "$(d)_collapse_cycles.$(ext)"), fig)
            println("saved ", joinpath(outdir, "$(d)_collapse_cycles.$(ext)"))
        end
    end
end

## ---- [11] per directory: relative error and collapse cycles stacked, shared current axis (<dir>_relerr_cycles) ----
# top: fractional deviation (relerr_qm / relerr_cqd), as in section [5];
# bottom: number of collapse cycles Δt_SG / τ_c, as in section [10] (same N(I) and y range, kept in `cycles`);
# x tick labels only on the bottom panel. Needs section [10]: skipped when PLOT_COLLAPSE_CYCLES = false.
for d in directories
    haskey(cycles, d) || continue
    g = "directories/" * d * "/"

    I      = f[g * "current"]
    re_qm  = f[g * "relerr_qm"]
    re_cqd = f[g * "relerr_cqd"]
    c      = cycles[d]                                  # I, N, ylo, yhi, decs of section [10]

    fig = Figure(size = (1200, 1000))
    axis_kw = (xscale = log10,
        xticks = I_TICKS,
        xminorticks = MINOR_DECADE_TICKS,
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
        xlabelsize = 24, ylabelsize = 24, xticklabelsize = 22, yticklabelsize = 22)
    ax_re  = Axis(fig[1, 1]; axis_kw...,
        yticks = round.(-1:0.1:1; digits = 1),       # major y ticks every 0.1, every directory
        yminorticks = IntervalsBetween(5),
        xtickalign = 1, xminortickalign = 1,        # x ticks point inside: no room left for them between the panels
        # ylabel = L"Fractional deviation $\left(\delta z_{-,\mathrm{model}} - \delta z_{-,\mathrm{exp}}\right)/z_{-,\mathrm{exp}}$"
        ylabel = "Fractional deviation"
    )
    ax_cyc = Axis(fig[2, 1]; axis_kw...,
        yscale = log10,
        yticks = (exp10.(c.decs), [p >= 0 ? string(10^p) : string(exp10(p)) for p in c.decs]),   # plain numbers: 0.1, 1, 10
        yminorticks = IntervalsBetween(9),
        xlabel = "SG current (mA)",
        ylabel = L"Flight time $\Delta t^{\mathrm{char}}_{\mathrm{SG}}$ / Collapse time $\tau_{\mathrm{CQD}}$")

    # top: relative error, as in section [5]
    hlines!(ax_re, 0; color = :black, linewidth = 1.5, linestyle = :dash)    # model = experiment
    scatterlines!(ax_re, I, re_qm; color = QM_LINE.color, linewidth = 1.5,
        marker = :rect, markersize = 10, markercolor = :white,
        strokecolor = QM_LINE.color, strokewidth = 1.5, label = QM_CURVE_LEGEND)
    scatterlines!(ax_re, I, re_cqd; color = CQD_LINE.color, linewidth = 1.5,
        marker = :circle, markersize = 10, markercolor = :white,
        strokecolor = CQD_LINE.color, strokewidth = 1.5, label = "Coquantum dynamics")

    # bottom: collapse cycles, as in section [10]
    hlines!(ax_cyc, 1; color = :gray50, linestyle = :dash, linewidth = 2.5)  # one collapse per transit
    lines!(ax_cyc, c.I_l, c.N_l; CYCLES_LINE...)                       # interpolated, continuous
    scatter!(ax_cyc, c.I, c.N; marker = :circle, markersize = 11, color = :white,   # simulated currents: empty circles
        strokecolor = CYCLES_LINE.color, strokewidth = 1.5)
    ylims!(ax_cyc, c.ylo, c.yhi)
    ylims!(ax_re, low = -0.11)                                          # top panel: lower y limit fixed, upper automatic

    linkxaxes!(ax_re, ax_cyc)                                           # shared current axis
    hidexdecorations!(ax_re; grid = false, minorgrid = false, ticks = false, minorticks = false)
    xlims!(ax_cyc, I_LIMS...)
    rowgap!(fig.layout, 5)                                              # panels (almost) touch
    yspace = maximum(tight_yticklabel_spacing!, (ax_re, ax_cyc))       # same left margin → y labels aligned
    ax_re.yticklabelspace = yspace; ax_cyc.yticklabelspace = yspace

    axislegend(ax_re; position = :rt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))          # (width, height) of the legend symbols: longer line samples
    SHOW_DIR_LABEL && text!(ax_cyc, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
        font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
    SHOW_FIGS && display(fig)

    outdir = joinpath(PLOT_DIR, d)
    mkpath(outdir)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(outdir, "$(d)_relerr_cycles.$(ext)"), fig)
        println("saved ", joinpath(outdir, "$(d)_relerr_cycles.$(ext)"))
    end
end

## ---- [12] summary_all: all directories + CQD with the median fit values (vs SG current) ----
# one colour (viridis, without its pale-yellow end) and one marker shape per directory
n_dirs     = length(directories)
colors_dir = [get(cgrad(:viridis), t) for t in range(0.0, 0.85; length = max(n_dirs, 2))]
shapes_dir = [:circle, :rect, :diamond, :utriangle, :dtriangle, :pentagon, :hexagon, :star5, :ltriangle, :rtriangle]

# CQD curve with the medians of the fit parameters over the directories (global/median/cqd)
I_med   = f["global/median/cqd/current"]
z_med   = f["global/median/cqd/zf1_position"]
keep_med = (I_med .>= I_LINE_LO) .& (z_med .> 0)

fig = Figure(size = (1700, 900))
ax  = Axis(fig[1, 1];
    xscale = log10, yscale = log10,
    xlabel = "SG current (mA)", ylabel = L"Peak position $(\mathrm{mm})$",
    xticks = I_TICKS,
    yticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    xminorticks = MINOR_DECADE_TICKS,
    yminorticks = IntervalsBetween(9),
    xminorticksvisible = true, yminorticksvisible = true,
    xminorgridvisible = true, yminorgridvisible = true,
    xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),
    xlabelsize = 22, ylabelsize = 22, xticklabelsize = 17, yticklabelsize = 17)

for (j, d) in enumerate(directories)
    g  = "directories/" * d * "/"
    I  = f[g * "current"]
    z  = f[g * "zf1_position"]
    δz = f[g * "zf1_position_Err"]
    errorbars!(ax, I, z, min.(δz, 0.999 .* z), δz; color = (colors_dir[j], 0.8), whiskerwidth = 5, linewidth = 1)
    # open markers: transparent fill, the directory is told apart by stroke colour and shape
    scatter!(ax, I, z; marker = shapes_dir[mod1(j, length(shapes_dir))], markersize = 14,
        color = :transparent, strokecolor = colors_dir[j], strokewidth = 1.5, label = d)
end

lines!(ax, I_med[keep_med], z_med[keep_med]; CQD_SUM_LINE..., label = "Coquantum dynamics")

xlims!(ax, I_LIMS...)
ylims!(ax, Z_LIMS...)                  # fixed y range (mm): Z_LIMS in settings
axislegend(ax; position = :lt, labelsize = 16,
    framevisible = false, backgroundcolor = :transparent,
    patchsize = (45, 12))
SHOW_FIGS && display(fig)

for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
    save(joinpath(PLOT_DIR, "summary_all.$(ext)"), fig)
    println("saved ", joinpath(PLOT_DIR, "summary_all.$(ext)"))
end

## ---- [13] summary_points_mean (mean ± std) and summary_points_median (median ± NMAD) of the points ----
# The directories are measured at almost, but not exactly, the same currents, so the points
# of all directories are sorted by current and grouped: a new group starts when the current
# is more than GROUP_TOL above the first current of the current group.
GROUP_TOL = 1.03                    # currents within 3 % are taken as the same set point

all_I = Float64[]; all_z = Float64[]
for d in directories
    append!(all_I, f["directories/" * d * "/current"])
    append!(all_z, f["directories/" * d * "/zf1_position"])
end
order = sortperm(all_I)
all_I = all_I[order]; all_z = all_z[order]

groups = Vector{Vector{Int}}()
for k in eachindex(all_I)
    if isempty(groups) || all_I[k] > GROUP_TOL * all_I[first(last(groups))]
        push!(groups, [k])
    else
        push!(last(groups), k)
    end
end

I_grp    = [mean(all_I[g]) for g in groups]               # mean current of the group
z_mean   = [mean(all_z[g]) for g in groups]
z_std    = [length(g) > 1 ? std(all_z[g]) : 0.0 for g in groups]
z_median = [median(all_z[g]) for g in groups]
z_nmad   = [1.4826 * median(abs.(all_z[g] .- median(all_z[g]))) for g in groups]   # robust spread
z_min    = [minimum(all_z[g]) for g in groups]
z_max    = [maximum(all_z[g]) for g in groups]

# one figure per statistic: (centre, spread, legend label, file name)
for (z_c, z_s, lbl, fname) in ((z_mean,   z_std,  "mean ± std over $(n_dirs) directories",    "summary_points_mean"),
                               (z_median, z_nmad, "median ± NMAD over $(n_dirs) directories", "summary_points_median"))
    local fig = Figure(size = (1700, 900))      # local: a global `fig` already exists
    local ax  = Axis(fig[1, 1];
        xscale = log10, yscale = log10,
        xlabel = "SG current (mA)", ylabel = L"Peak position $(\mathrm{mm})$",
        xticks = I_TICKS,
        yticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
        xminorticks = MINOR_DECADE_TICKS,
        yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),
        xlabelsize = 22, ylabelsize = 22, xticklabelsize = 17, yticklabelsize = 17)

    band!(ax, I_grp, z_min, z_max; color = (:darkgreen, 0.25), label = "min–max over the directories")   # (colour, opacity)
    errorbars!(ax, I_grp, z_c, min.(z_s, 0.999 .* z_c), z_s; color = :black, whiskerwidth = 6, linewidth = 1.2)
    scatter!(ax, I_grp, z_c; marker = :circle, markersize = 12, color = :white,
        strokecolor = :black, strokewidth = 1.5, label = lbl)
    lines!(ax, I_med[keep_med], z_med[keep_med]; CQD_SUM_LINE..., label = "Coquantum dynamics")

    xlims!(ax, I_LIMS...)
    ylims!(ax, Z_LIMS...)              # fixed y range (mm): Z_LIMS in settings
    axislegend(ax; position = :lt, labelsize = 16,
        framevisible = false, backgroundcolor = :transparent,
        patchsize = (45, 12))
    SHOW_FIGS && display(fig)

    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(PLOT_DIR, fname * ".$(ext)"), fig)
        println("saved ", joinpath(PLOT_DIR, fname * ".$(ext)"))
    end
end

## ---- [14] summary_stacked_fitmedian / _fitmean: one panel per directory in a single column ----
# Shared current axis (tick labels only on the bottom panel), same y range in every
# panel, each panel 3:1 (width:height). Two figures, made by the same loop:
#   summary_stacked_fitmedian   CQD curve with the MEDIAN fit parameters (global/median/cqd)
#   summary_stacked_fitmean     CQD curve with the MEAN   fit parameters (global/mean/cqd)
# In both: the data of every directory as black open circles, the global CQD curve in
# solid blue, and the directory's own CQD fit (its kᵢ, z_init, scale) in dotted red.
PANEL_W = 1050                      # panel width (px); height = PANEL_W/3
for (stat, fname) in (("median", "summary_stacked_fitmedian"),
                      ("mean",   "summary_stacked_fitmean"))
    # CQD curve with the median or mean fit parameters over the directories
    I_glob    = f["global/$(stat)/cqd/current"]
    z_glob    = f["global/$(stat)/cqd/zf1_position"]
    keep_glob = (I_glob .>= I_LINE_LO) .& (z_glob .> 0)

    local fig = Figure(size = (1500, 420 * n_dirs))     # trimmed to the panels by resize_to_layout! below
    local axs = Axis[]
    for (j, d) in enumerate(directories)
        g  = "directories/" * d * "/"
        I  = f[g * "current"]
        z  = f[g * "zf1_position"]
        δz = f[g * "zf1_position_Err"]
        local ax = Axis(fig[j, 1];                  # local: a global `ax` already exists
            width = PANEL_W, height = PANEL_W / 3,      # panel width : height = 3 : 1
            xscale = log10, yscale = log10,
            xlabel = j == n_dirs ? "SG current (mA)" : "",
            xticks = I_TICKS,
            yticks = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
            xminorticks = MINOR_DECADE_TICKS,
            yminorticks = IntervalsBetween(9),
            xminorticksvisible = true, yminorticksvisible = true,
            xminorgridvisible = true, yminorgridvisible = true,
            xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),
            xtickalign = 1, xminortickalign = 1,        # x ticks point inside: no room left for them between the panels
            xlabelsize = 22, xticklabelsize = 17, yticklabelsize = 17)
        # data: black open circles (the same in every panel)
        errorbars!(ax, I, z, min.(δz, 0.999 .* z), δz; color = :black, whiskerwidth = 5, linewidth = 1)
        scatter!(ax, I, z; marker = :circle, markersize = 14,
            color = :transparent, strokecolor = :black, strokewidth = 1.5)
        # CQD with the median / mean fit parameters: solid blue
        lines!(ax, I_glob[keep_glob], z_glob[keep_glob]; GLOBAL_LINE...)
        # this directory's own CQD fit, as reference: dotted red
        I_dir = f[g * "cqd/current"]
        z_dir = f[g * "cqd/zf1_position"]
        keep_dir = (I_dir .>= I_LINE_LO) .& (z_dir .> 0)
        lines!(ax, I_dir[keep_dir], z_dir[keep_dir]; OWN_LINE...)
        SHOW_DIR_LABEL && text!(ax, 0.985, 0.03; text = d, space = :relative, align = (:right, :bottom),
            font = :bold, color = DIR_LABEL_COLOR, fontsize = DIR_LABEL_SIZE)   # directory code name, bottom right
        push!(axs, ax)
    end
    linkaxes!(axs...)                                   # same x and y range in every panel
    for a in axs[1:end-1]                               # x tick labels only on the bottom panel
        hidexdecorations!(a; grid = false, minorgrid = false, ticks = false, minorticks = false)
    end
    xlims!(axs[end], I_LIMS...)
    ylims!(axs[end], Z_LIMS...)                         # fixed y range (mm): Z_LIMS in settings (linked: every panel)
    Label(fig[1:n_dirs, 0], L"Peak position $(\mathrm{mm})$"; rotation = π / 2, fontsize = 22)   # one y label for all panels
    rowgap!(fig.layout, 0)                              # panels touch: no space between them
    resize_to_layout!(fig)                              # figure size = panels + labels, no empty space
    SHOW_FIGS && display(fig)
    for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
        save(joinpath(PLOT_DIR, fname * ".$(ext)"), fig)
        println("saved ", joinpath(PLOT_DIR, fname * ".$(ext)"))
    end
end

## ---- [15] summary_relerr: relative error of all directories in one figure (vs SG current) ----
# relative error (model − exp)/exp of QM and CQD, each directory with its own fits, as in
# section [5] (same size and axes). Colour = model (as in every figure), symbol = directory
# (shapes_dir of section [12]), named I, II, III, … in the order of `directories` (by date);
# the lines joining the points of a directory are lighter.
roman(n) = (n >= 10 ? "X"^(n ÷ 10) : "") * ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"][n % 10 + 1]   # 1 … 39
run_labels = roman.(eachindex(directories))
println("runs in summary_relerr: ", join(run_labels .* " = " .* directories, ", "))
fig = Figure(size = (1200, 600))
ax  = Axis(fig[1, 1];
    xscale = log10,
    xlabel = "SG current (mA)",
    ylabel = "Fractional deviation",               # (model − exp)/exp
    yticks = round.(-5:0.1:5; digits = 1),       # major y ticks every 0.1
    xticks = I_TICKS,
    xminorticks = MINOR_DECADE_TICKS,
    yminorticks = IntervalsBetween(5),
    xminorticksvisible = true, yminorticksvisible = true,
    xminorgridvisible = true, yminorgridvisible = true,              # minor grid lines
    xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),   # lighter than the major grid
    xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)

hlines!(ax, 0; color = :black, linewidth = 1, linestyle = :dash)    # model = experiment
for (key, col) in (("relerr_qm", QM_LINE.color), ("relerr_cqd", CQD_LINE.color))
    for (j, d) in enumerate(directories)
        I  = f["directories/" * d * "/current"]
        re = f["directories/" * d * "/" * key]
        lines!(ax, I, re; color = (col, 0.35), linewidth = 1.5)
        scatter!(ax, I, re; marker = shapes_dir[mod1(j, length(shapes_dir))], markersize = 11,
            color = :white, strokecolor = col, strokewidth = 1.5)
    end
end

xlims!(ax, I_LIMS...)
# legend: the models by colour, the directories by symbol (gray: the symbol is the same for both models)
axislegend(ax,
    [[LineElement(color = c, linewidth = 2.5) for c in (QM_LINE.color, CQD_LINE.color)],
     [MarkerElement(marker = shapes_dir[mod1(j, length(shapes_dir))], markersize = 12,
        color = :white, strokecolor = :gray30, strokewidth = 1.5) for j in eachindex(directories)]],
    [[QM_CURVE_LEGEND, "Coquantum dynamics"], run_labels],
    ["Model", "Run"];
    position = :rt, labelsize = 16, titlesize = 16, orientation = :horizontal, nbanks = 3,
    titleposition = :top, titlehalign = :left, gridshalign = :left, gridsvalign = :top,
    framevisible = false, backgroundcolor = :transparent,
    patchsize = (30, 12))
SHOW_FIGS && display(fig)

for ext in FIG_EXTS                 # png, pdf and svg (FIG_EXTS in settings)
    save(joinpath(PLOT_DIR, "summary_relerr.$(ext)"), fig)
    println("saved ", joinpath(PLOT_DIR, "summary_relerr.$(ext)"))
end

## ---- end: close the export file ----
close(f)
