# =============================================================================
#  SG2026Q2_fit_ki_expest_dirs.jl — copy of SG2026Q2_fit_ki_scale_z0_dirs.jl that fits
#  each directory against ITS OWN simulation tables, built by
#  SG2026Q2_sim_tables_exp_estimator.jl (experimental estimator, the directory's own
#  background B/A(I), σ_b of its group). Differences from the original:
#    • the tables are not set by hand: the newest data_studies/SIMTABLES_EXPEST_<stamp>/
#      (or TABLE_RUN) is read from its tables_summary.jld2 → per-date QM/CQD paths and σw;
#    • NZ_FIXED = NZ_EXP and λ0_FIXED = λ0_EXP (same estimator for data and simulation);
#      both can be given on the command line:  julia SG2026Q2_fit_ki_expest_dirs.jl 1 0.1
#    • sections 1–2 run once per directory (load_tables); use_tables!(dir) makes that
#      directory's zqm, ki_itp, z_up_ki, σW_FIXED the current ones before its fit;
#    • fig_ki_slices / fig_fit_surface are written to <dir>/tables/;
#    • the median/mean curves of the summary figure and of SG_fit_export.jld2
#      global/ use the tables of REF_TABLE_DIR (σ_b closest to the median σ_b);
#    • SG_fit_export.jld2 directories/<dir>/ also holds sigma_b_um, sigma_w_mm,
#      sigma_b_source and the two table paths; ki_all_directories.csv has sigma_b_um.
#    • the scale MULTIPLIES the model: z_model = s·(z_init + m)  (the original divided:
#      (z_init + m)/s_old, so s = 1/s_old; scale_inv keeps the old value). z_init is still
#      in model units (data units: s·z_init).
#  Output: data_studies/FIT2026_EXPEST_nz<nz>_lam<λ0>_<stamp>/
# =============================================================================
#
# =============================================================================
#  Stern–Gerlach experiment — fitting the CQD induction coefficient kᵢ
#  from the per-directory summary JLD2s (loop over DATA_DIRECTORIES)
#  — WITH A VERTICAL OFFSET z_init IN THE MODEL  (v01, from SG2026Q2_fit_ki_scale_dirs.jl v02)
# -----------------------------------------------------------------------------
#  Kelvin Titimbo — California Institute of Technology — November 2026
#
#  WHAT IS NEW WITH RESPECT TO SG2026Q2_fit_ki_scale_dirs.jl
#  ------------------------------------------------------------------
#  Both calibrated models get one extra free parameter, a vertical shift:
#
#      z_model(I) = s·(z_init + m(I))     m = CQD ki_itp(I, kᵢ)  or  QM zqm(I)
#
#  z_init (mm) absorbs an origin that is not the true zero-deflection position,
#  e.g. the deflection already present at the lowest (non-zero) current where
#  the origin is set (zero-current midpoint), or a residual camera
#  offset. It is fitted separately for CQD and QM (same freedom for both):
#    • s(kᵢ, z_init) closed form on the tail with the shifted model  s·(z_init + m) ≈ z;
#    • z_init and kᵢ minimise the log10 loss on the fit subset (nested Brent);
#    • QM: z_init from the fit subset, then s on the tail (shifted model).
#  Settings: FIT_ZINIT, ZINIT_BOUNDS (default) and ZINIT_BOUNDS_DIR (per-directory
#  brackets). FIT_ZINIT = false reproduces the
#  no-offset script. Parameter counts in χ²_red/AIC/BIC: CQD 3, QM 2.
#  z_init is added to fig002 (scan), the figures' labels, the tables, the
#  archives and the combined table/figure.
#  All figures are drawn with CairoMakie (not Plots/GR): PNG at PX_PER_UNIT
#  pixels per unit, LaTeX labels via MathTeXEngine, theme set in section 0.
#
#  PURPOSE
#  -------
#  Same methodology as `SG2026Q2_fitting_ki_independent.jl`, but the
#  experimental curve is NOT the combined/averaged one (`data_averaged_*.jld2`).
#  Instead the F=1 peak position z(I) is read directly from the analysis
#  report of one experiment directory,
#
#      EXPDATA_ANALYSIS/summary/<DATA_DIR>/<DATA_DIR>_report_summary.jld2
#
#  for a chosen profile-extraction configuration (NZ_EXP, λ0_EXP), stored under
#  the key  "<DATA_DIR>/nz=<NZ_EXP>/λ0=<λ0_EXP>"  (see JLD2_MyTools.make_keypath_exp).
#
#  The analysis is repeated for every directory in DATA_DIRECTORIES (function
#  `analyze_directory`, one sub-folder of results per directory); a directory
#  that fails is reported and skipped. The simulation grids and the (I, kᵢ)
#  interpolant are built once. Finally all kᵢ and scale factors are collected
#  in one table with their inverse-variance weighted mean (section ALL).
#
#  CQD predictions exist only on a discrete grid of (current, kᵢ). The script
#  builds a smooth 2D interpolant over that grid, fits (kᵢ, s) to the measured
#  points — s being a global calibration (magnification) factor fixed on the
#  high-current tail — and fits the same kind of s for QM.
#
#  CALIBRATION CONVENTION (used everywhere below)
#  ----------------------------------------------
#      s · model(I)  ≈  experiment(I)
#  The experimental data are never rescaled; each model is MULTIPLIED by its own
#  tail-fitted factor:  s_CQD (from `fit_cqd_ki_scale*`) and s_QM (from
#  `fit_qm_scale*`). `scale_inv = 1/s` is the divisor of SG2026Q2_fit_ki_scale_z0_dirs.jl
#  (model/s_old ≈ data, s_old = 1/s), kept for comparison with older runs.
#
#  FROM THE SUMMARY FILE TO z(I)
#  -----------------------------
#  (identical to the per-directory treatment in SG2026Q2_experiment_summary.jl)
#    1. raw F=1 / F=2 peak positions x ± δx (camera frame, `PEAK_KEY_F1/F2`)
#       are converted to mm with the magnification M ± δM of the directory:
#           z = x/M,   δz² = (δx/M)² + (x·δM/M²)²
#    2. origin z0 = mean F1/F2 midpoint of the repeats at I = 0 (lowest current
#       if there is none), as in SG2026Q2_experiment_summary.jl; error = larger
#       of the propagated √(Σδ²)/n and the scatter std/√n of the repeats.
#       The file's `centroid_fw_mm` (midpoint averaged over I ≥ 20 mA) is not used.
#    3. F=1 deflection  z_F1 = −(z_F1,raw − z0),  δz² = δz_F1² (+ δz0² only if FIT_ZINIT = false:
#       the origin error is a common offset that the fitted z_init already absorbs)
#    4. sorted by current, cut at I ≥ I_THRESHOLD, non-positive z removed
#    5. δI from the file (`ErrorCurrentsPhys`, δI_MODE = :phys) or a fraction of
#       I (δI_MODE = :frac, as in the averaged-curve script), and propagated:
#           δz_total² = δz² + (dz/dI · δI)²
#       with dz/dI from a weighted log–log smoothing spline of the points.
#  Unlike the averaged-curve script there is no dense "continuous" curve: the
#  same table of measured points is used for every fit and figure.
#
#  WORKFLOW (run top-to-bottom in one Julia session)
#  --------------------------------------------------
#    0. Setup: packages, output directory, local modules, helper functions.
#    1. Load simulation grids
#         • QM  : z_max(I) for one analysis configuration (nz, σw, λ0).
#         • CQD : z_max(I, kᵢ) for every available kᵢ, same configuration.
#    2. Build interpolants (once, common to all directories)
#         • zqm(I)        : 1D cubic spline of the QM curve.
#         • ki_itp(I, kᵢ) : 2D cubic spline of the CQD grid → fit surface.
#       Sanity figures fig_ki_slices, fig_fit_surface.
#    LOOP over DATA_DIRECTORIES → analyze_directory(dir), sections 3–A:
#    3. Load the experimental points z(I) ± δz from the summary JLD2; fig001.
#    4. Tail-convergence study: (kᵢ, s_CQD) and s_QM vs tail length; spread
#       over the plateau quoted as tail-choice systematic.           fig002
#    5. Final fits with formal uncertainties at the chosen `N_TAIL`
#       (`fit_cqd_ki_scale_with_error`, `fit_qm_scale_with_error`).
#    6. Diagnostics: data + models, relative error, pulls, log residuals and their
#       histogram, with every fitted parameter, its uncertainty, the tail and the settings (fig003).
#    7. Publication figures vs current (fig004) and vs gradient (fig005),
#       goodness-of-fit table (χ², AIC/BIC, …).
#    S/A. Summary and per-directory archive.
#    ALL. Combined table of kᵢ and s over the directories, weighted mean of kᵢ,
#         fig_ki_all_directories, fig_summary_all_directories (all data + median curves).
#
#  INPUTS  (external — this script does not create them)
#  ----------------------------------------------------
#    Local modules (./Modules/):
#         TheoreticalSimulation.jl   — physics helpers (GvsI gradient map)
#         DataReading.jl             — experimental analysis report locator
#         MyExperimentalAnalysis.jl  — magnification factors per dataset
#         JLD2_MyTools.jl            — JLD2 key/keypath helpers for QM, CQD, EXP
#    Data files (under BASE_PATH):
#         SIMULATIONS/2026Q2_SETUP/QM_T205_8M_Bexp/qm_screen_profiles_f1_table.jld2
#         SIMULATIONS/2026Q2_SETUP/CQD_T205_8M_Bexp/cqd_8M_up_profiles.jld2
#         EXPDATA_ANALYSIS/summary/<DATA_DIR>/<DATA_DIR>_report_summary.jld2
#
#  OUTPUTS  (RUN_OUTDIR = ./data_studies/FIT2026_per_round_fit_<timestamp>/)
#  ------------------------------------------------------------------
#    In RUN_OUTDIR (once):
#      fig_ki_slices    CQD z_max(kᵢ) slices vs QM at selected currents
#      fig_fit_surface  interpolated (I, kᵢ) surface and contour
#      fig_ki_all_directories       kᵢ, s and z_init per directory, weighted mean of kᵢ
#      fig_summary_all_directories  all directories' data + CQD/QM curves at the median kᵢ, z_init, s
#      ki_all_directories.csv       one row per directory (kᵢ, s, errors, χ², ΔAIC, …)
#      final_table.txt              kᵢ, s, z_init per directory (value ± stat ± sys) + weighted means
#      SG_fit_export.jld2           per directory: fit values ± errors, z0, measured points
#                                   (I, B, G, z_F1) and dense calibrated QM/CQD curves; under
#                                   global/median, global/wmean, global/mean the parameters
#                                   over the directories and their QM/CQD curves
#    In RUN_OUTDIR/<DATA_DIR>/ (per directory; figures .<FIG_EXT>, default png):
#      fig001  CQD family + QM + experiment (log–log)
#      fig002_tail_convergence  kᵢ, s, z_init and R² vs calibration-tail length
#      fig003  data + models, relative error, pulls, log residuals + histogram, both models
#      fig004_single_SG_comparison(.FIG_EXT|.svg) points vs current (2:1, publication)
#      fig005_single_SG_comparison_vsg(.FIG_EXT|.svg) points vs field gradient (2:1, publication)
#      (numbered in the order the figures are made and displayed)
#    Tables (.csv)
#      tail_convergence_cqd.csv   scan of (kᵢ, s_CQD, tail RMSE, R²) vs n_tail
#      tail_convergence_qm.csv    scan of (s_QM, tail RMSE, R²) vs n_tail
#      model_residuals_scaled.csv data, both calibrated models, relative
#                                 errors and pulls
#      data_exp.csv               experiment (I, δI, G, δG, z, δz)
#      data_sim.csv               calibrated model curves on the dense scan
#      goodness_of_fit.csv        metric table of section 7
#      model_data.csv             data and calibrated models at the measured currents
#    Archive: SG_ki_scale_results.jld2 (same layout as the averaged-curve script,
#             plus meta/data_dir, settings/nz_exp, settings/λ0_exp, …)
#
#  CONVENTIONS
#  -----------
#    • kᵢ is stored in "micro-units": physical value = (reported kᵢ) × 10⁻⁶.
#    • Experimental data matrices are N×4 with columns [I, δI, z, δz]
#      (I in A, z in mm), sorted by increasing I.
#    • All kᵢ fits minimise a residual in log10(z). "Errors" are documented
#      per function: `ki_err`/`scale_err` are Student-t half-widths from the
#      `_with_error` fitters; `tail_rmse`/`ki_err` of the plain fitters are
#      goodness-of-fit RMSEs in mm, not error bars.
#    • Residual sign convention everywhere: model − experiment.
#    • Tail lengths (N_TAIL, NTAIL_LIST) and fit windows (N_FRONT, N_BACK) are
#      counted in measured POINTS (≈ 25 above 20 mA), not in dense-grid rows.
# =============================================================================

# -----------------------------------------------------------------------------
# 0) Packages
# -----------------------------------------------------------------------------
# Figures: CairoMakie (vector-quality PNG/PDF/SVG). LaTeX labels (L"...") are
# rendered by MathTeXEngine; theme_latexfonts() gives Computer Modern text.
using CairoMakie
# Aesthetics and output formatting
using Colors, ColorSchemes
using LaTeXStrings, Printf, PrettyTables
# Time-stamping / logging
using Dates
const T_START = Dates.now();
# Numerical tools
using LinearAlgebra
using Dierckx                                  # Spline1D / Spline2D
using Optim                                    # Brent 1D bounded minimisation
using Statistics, StatsBase, Distributions     # mean/median/var, TDist, Chisq
# Data handling
using OrderedCollections
using CSV, DataFrames, JLD2
# BLAS threads (the script itself is single-threaded)
LinearAlgebra.BLAS.set_num_threads(2)
@info "BLAS threads"  count = BLAS.get_num_threads()
@info "Julia threads" count = Threads.nthreads()
cd(@__DIR__);


##################################################################################################
#  SETTINGS — every user-adjustable choice of the analysis, in one place
##################################################################################################

# ---- (a) Paths ------------------------------------------------------------------
const BASE_PATH = raw"F:\SternGerlachExperiments";
summary_path(dir) = joinpath(BASE_PATH, "EXPDATA_ANALYSIS", "summary", dir, dir * "_report_summary.jld2")

# Simulation tables: one QM + one CQD table PER DIRECTORY, written by
# SG2026Q2_sim_tables_exp_estimator.jl (experimental estimator, the directory's own
# background, σ_b of its group). The run is read from its tables_summary.jld2, which
# gives each date's table paths and σw (= σ_b, in the table keys) — nothing to set by hand.
#   TABLE_RUN = nothing                                → newest data_studies/SIMTABLES_EXPEST_<stamp>/
#   TABLE_RUN = "SIMTABLES_EXPEST_20261220T223438022"  → that run (folder name in data_studies, or a full path)
const TABLE_RUN = nothing

# ---- (b) Experimental data ------------------------------------------------------
# Each directory is analysed on its own (sections 3–A), then all results are
# collected in one table (section ALL).
#   EXPDATA_ANALYSIS/summary/<dir>/<dir>_report_summary.jld2
const DATA_DIRECTORIES = [
                          "20260819",
                          "20260821", "20260826", "20260827", "20260831", "20260902",
                          "20260903",
                          "20261105",
                          "20261111", "20261112",
                          "20261113", "20261116", "20261118"
                        ]
# nz and λ0 are the SAME for data and simulation (the tables use the experimental estimator).
# Command line overrides: julia SG2026Q2_fit_ki_expest_dirs.jl [nz] [λ0]
const NZ_EXP      = length(ARGS) ≥ 1 ? parse(Int, ARGS[1])     : 1      # z-bins          (file: meta/nz)
const λ0_EXP      = length(ARGS) ≥ 2 ? parse(Float64, ARGS[2]) : 0.01   # spline smoothing (file: meta/λ0)
const PEAK_KEY_F1 = :fw_F1_peak_pos_raw   # raw F=1 peak position (camera frame) and its error
const PEAK_KEY_F2 = :fw_F2_peak_pos_raw   # raw F=2 peak position (used for the origin)
const I_THRESHOLD = 0.020                 # (A) lowest current kept for all fits
const δI_MODE     = :frac                 # :frac → δI = δI_FRAC·I | :phys → δI = ErrorCurrentsPhys from the file
const δI_FRAC     = 0.001                 # δI placeholder used when δI_MODE = :frac

# ---- (c) Simulation tables (configuration shared by the QM and CQD tables) ------
const NX_FIXED  = 128       # x-bins (bookkeeping only)
const NZ_FIXED  = NZ_EXP    # z-bins of the simulation tables  (= data)
const λ0_FIXED  = λ0_EXP    # spline smoothing of the simulation tables (= data)
# σW_FIXED (σ_b in mm, part of the table keys) is NOT set here: it comes per directory from
# the table run (TABLE_INFO below) and is switched together with the tables (use_tables!).
const λ0_SPLINE = 0.001     # spline smoothing parameter (bookkeeping only)
const KI_START, KI_STOP = 1, 30   # kᵢ grid indices of the 2D interpolant / Brent bracket (KI_STOP ≤ number of kᵢ in the table)

# ---- (d) Fit --------------------------------------------------------------------
# kᵢ-loss subset (counted in points; capped at the number of points of each directory)
const FIT_KI_MODE   = :full # :full | :low | :high | :low_high
const N_FRONT_PTS   = 12    # points in the low-current window
const N_BACK_PTS    = 8     # points in the high-current window
# Calibration tail
const TAIL_SCALE_MODE = :log     # :linear | :log | :legacy — same for CQD and QM
const I_PLATEAU       = 0.650    # (A) plateau = tails confined to I_min ≥ I_PLATEAU;
                                 #     the final tail = all points with I ≥ I_PLATEAU

# ---- (e) Vertical offset of the models:  z_model(I) = s·(z_init + m(I)) ---------
const FIT_ZINIT    = true             # false → z_init ≡ 0 (reproduces the no-offset script)
const ZINIT_BOUNDS = (-0.065, 0.065)  # (mm) DEFAULT search bracket of z_init; the lower side is
                                      #      also limited by z_init + m > 0 on the fit points
# Per-directory z_init brackets (mm). Each entry is either
#   A          → symmetric bracket (−A, A)       e.g. "20260903" => 0.009
#   (lo, hi)   → asymmetric bracket              e.g. "20260903" => (-0.012, 0.005)
# A directory not listed here uses ZINIT_BOUNDS.
# const ZINIT_BOUNDS_DIR = Dict{String, Union{Float64, Tuple{Float64, Float64}}}(
#     "20260819" => 0.009,
#     "20260821" => 0.007,
#     "20260826" => 0.007,
#     "20260827" => 0.009,
#     "20260831" => 0.008,
#     "20260902" => 0.007,
#     "20260903" => 0.0065,
#     "20261105" => 0.007,
#     "20261111" => 0.009,
#     "20261112" => 0.008,
#     "20261113" => 0.008,
#     "20261116" => 0.008,
#     "20261118" => 0.009,
# )

const ZINIT_BOUNDS_DIR = Dict{String, Union{Float64, Tuple{Float64, Float64}}}(
    "20260819" => 0.009,

    "20260821" => 0.007,
    "20260826" => 0.007,
    "20260827" => 0.009,
    "20260831" => 0.008,
    "20260902" => 0.007,

    "20260903" => 0.0065,

    "20261105" => 0.008,
    "20261111" => 0.009,
    "20261112" => 0.008,
    "20261113" => 0.008,
    "20261116" => 0.008,
    "20261118" => 0.008,
)


# ---- (f) Figures ----------------------------------------------------------------
const FIG_EXT        = "png"   # extension of the saved figures: "png" | "pdf" | "svg"
const PX_PER_UNIT    = 3       # PNG resolution: pixels per figure unit (size=(900,800) → 2700×2400 px)
const SHOW_FIGS      = false    # display every figure (false: only save them — faster for many directories)
const SHOW_DIR_LABEL = true    # true → directory code name in the lower-right corner of fig004 and fig005
const QM_CURVE_LEGEND = "Existing model"   # legend name of the QM curve in every figure (change it only here)
# fig_ki_slices: currents (A) of the three panels — top (linear, μm) | middle (log) | bottom (log)
const I_compared  = [[0.0], [0.001, 0.005, 0.010, 0.015], [0.850, 0.900, 0.950, 1.000]];
# fig_fit_surface: colour range of the surface/contour (mm) and top of the kᵢ axis of the contour (×10⁻⁶)
const Z_CRANGE    = (1e-3, 5.0);
const KI_MAX_PLOT = 100.0;
# fig_summary_all_directories: marker size of the data points (also in the legend) and legend font size
const ms_dir     = 14
const fs_leg_dir = 16

# ---- (g) Outputs ----------------------------------------------------------------
const EXPORT_N_DENSE = 2000    # points of the dense current grid (0, 1] A in SG_fit_export.jld2
const RUN_STAMP  = Dates.format(T_START, "yyyymmddTHHMMSSsss");
const RUN_OUTDIR = joinpath(@__DIR__, "data_studies",
                            "FIT2026_EXPEST_nz$(NZ_EXP)_lam$(λ0_EXP)_" * RUN_STAMP);

##################################################################################################
#  END OF SETTINGS
##################################################################################################

# ---- Simulation tables of every directory, from the table run's tables_summary.jld2 ----------
const TABLE_RUN_DIR = let root = joinpath(@__DIR__, "data_studies")
    if TABLE_RUN === nothing
        runs = sort(filter(d -> startswith(d, "SIMTABLES_EXPEST_") && isfile(joinpath(root, d, "tables_summary.jld2")),
                           readdir(root)))
        isempty(runs) && error("No data_studies/SIMTABLES_EXPEST_* run with tables_summary.jld2: run SG2026Q2_sim_tables_exp_estimator.jl first")
        joinpath(root, last(runs))
    else
        isabspath(TABLE_RUN) ? TABLE_RUN : joinpath(root, TABLE_RUN)
    end
end
const TABLE_INFO = jldopen(joinpath(TABLE_RUN_DIR, "tables_summary.jld2"), "r") do f
    Dict(d => (qm = f["table_qm_path"][i], cqd = f["table_cqd_path"][i], σw = f["sigmaW_FIXED_mm"][i],
               sigma_b_um = f["sigma_b_used_um"][i], source = f["sigma_b_source"][i])
         for (i, d) in enumerate(f["dates"]))
end
let missing_tables = setdiff(DATA_DIRECTORIES, keys(TABLE_INFO))
    isempty(missing_tables) ||
        @warn "No tables in $(basename(TABLE_RUN_DIR)) for these directories: they are skipped" missing_tables
end

# z_init bracket of a directory, from ZINIT_BOUNDS_DIR (A or (lo, hi)) or the default ZINIT_BOUNDS
_as_bracket(A::Real)  = (-abs(Float64(A)), abs(Float64(A)))
_as_bracket(b::Tuple) = (Float64(b[1]), Float64(b[2]))
zinit_bounds(dir::AbstractString) = _as_bracket(get(ZINIT_BOUNDS_DIR, dir, ZINIT_BOUNDS))
let (lo, hi) = _as_bracket(ZINIT_BOUNDS)
    lo < hi || error("ZINIT_BOUNDS gives ($lo, $hi): need lower < upper (and A ≠ 0)")
end
for d in keys(ZINIT_BOUNDS_DIR)
    lo, hi = zinit_bounds(d)
    lo < hi || error("ZINIT_BOUNDS_DIR[\"$d\"] gives ($lo, $hi): need lower < upper (and A ≠ 0)")
end
const N_PAR_CQD = FIT_ZINIT ? 3 : 2   # free parameters (kᵢ, s, z_init) for χ²_red, AIC, BIC
const N_PAR_QM  = FIT_ZINIT ? 2 : 1   # (s, z_init)

# Figure backend and theme
CairoMakie.activate!(type = "png", px_per_unit = PX_PER_UNIT)
set_theme!(merge(Theme(
    fontsize = 15,
    Axis = (
        xgridvisible = true, ygridvisible = true,
        xminorgridvisible = true, yminorgridvisible = true,
        xminorticksvisible = true, yminorticksvisible = true,
        xgridcolor = (:black, 0.12), ygridcolor = (:black, 0.12),
        xminorgridcolor = (:black, 0.05), yminorgridcolor = (:black, 0.05),
        titlefont = :regular,
    ),
    Axis3 = (titlefont = :regular,),
    Legend = (framevisible = true, framecolor = :transparent,
              backgroundcolor = (:white, 0.85), titlefont = :regular,
              patchsize = (22, 12), rowgap = 0),
    Colorbar = (minorticksvisible = false,),
), theme_latexfonts()))

# Output directory
isdir(RUN_OUTDIR) || mkpath(RUN_OUTDIR);
@info "Created output directory" RUN_OUTDIR
@info "Running on host" hostname = gethostname()

# Local modules (see INPUTS in the header)
include("./Modules/TheoreticalSimulation.jl");
TheoreticalSimulation.set_magnetic_field!(:calibration)       # back to the default (apparatus manual)
@info "Magnetic-field model" mode = TheoreticalSimulation.magnetic_field_mode()              # which one is active
include("./Modules/DataReading.jl");
include("./Modules/MyExperimentalAnalysis.jl");
include("./Modules/JLD2_MyTools.jl");


##################################################################################################
JLD2_MyTools.save_script_copy(RUN_OUTDIR; script_path=@__FILE__, timestamp=RUN_STAMP)
##################################################################################################

missing_dirs = [d for d in DATA_DIRECTORIES if !isfile(summary_path(d))]
isempty(missing_dirs) || @warn "Summary file missing — these directories will be skipped" missing_dirs

# =============================================================================
# 0a) Small numerical helpers
# =============================================================================

"""
    logspace10(lo, hi; n=50)
 
Return `n` points logarithmically spaced (base 10) between `lo` and `hi`,
inclusive. Used for dense current scans on log axes.
"""
logspace10(lo, hi; n=50) = 10.0 .^ range(log10(lo), log10(hi); length=n)
 
"""
    log_mask(x, y)
 
Boolean mask selecting entries safe for log–log plotting/fitting: both `x` and
`y` strictly positive and finite. Applied element-wise.
"""
log_mask(x, y) = (x .> 0) .& (y .> 0) .& isfinite.(x) .& isfinite.(y)
 
"""
    relerr(model, exp)
 
Dimensionless relative (fractional) error `(model - exp) / exp`, element-wise.
Positive = model above experiment. Measures the *size* of a discrepancy.
"""
relerr(model, exp) = (model .- exp) ./ exp
 
"""
    pull(model, exp, σ_exp; σ_model=nothing)
 
Normalised residual `(model - exp) / σ_tot`, element-wise, with
`σ_tot = sqrt(σ_exp² + σ_model²)` (`σ_model` may be a scalar, a vector, or
`nothing`). Same sign convention as `relerr`. Measures the *significance* of
a discrepancy: for a correct model and correct errors the pulls have zero
mean, unit width and no structure vs the independent variable;
`mean(pull.^2)` is the reduced χ² (only if the points are independent).
"""
function pull(model, exp, σ_exp; σ_model = nothing)
    σ_tot = σ_model === nothing ? σ_exp : sqrt.(σ_exp .^ 2 .+ σ_model .^ 2)
    (model .- exp) ./ σ_tot
end
 
"""
    fmt(v, d)
 
Round `v` to `d` significant digits (for figure labels).
"""
fmt(v, d) = round(v, sigdigits = d)


# =============================================================================
# 0b) Fitting routines — models with a vertical offset z_init
#
#   Every model curve enters the fits as
#
#       z_model(I) = s · (z_init + m(I))      m = CQD ki_itp(I, kᵢ)  or  QM zqm(I)
#
#   i.e. the offset is added to the SIMULATED curve before the calibration
#   factor is applied (z ≈ s·(z_init + m)). In data units the shift is s·z_init.
#   z_init (mm, model units) is a rigid vertical shift of the F=1 deflection. It
#   absorbs an origin z0 that is not the true zero-deflection position — e.g.
#   if a directory has no I = 0 point the origin is taken at the lowest
#   *non-zero* current, where the beam is already (slightly) deflected — or any
#   residual offset of the camera frame. It is relevant at low currents only
#   (z of a few |z_init|); at high current it is negligible next to m.
#
#   fit_cqd_ki_scale            — (kᵢ, z_init, s_CQD), point estimates only (fast; used in the scan)
#   fit_qm_scale                — (z_init, s_QM),      point estimates only (fast; used in the scan)
#   fit_cqd_ki_scale_with_error — (kᵢ, z_init, s_CQD) with t- and profile intervals
#   fit_qm_scale_with_error     — (z_init, s_QM)      with t- and profile intervals
#
# Common ingredients:
#   • tail       = last `n_tail` rows of the full data matrix (high currents).
#                  For a given z_init, s is closed form on the tail with the
#                  SHIFTED MODEL  m' = s·(z_init + m) ≈ z  (data unchanged;
#                  scale_mode, identical for CQD and QM):
#         :log     log10 s = ⟨log10 m' − log10 z⟩
#         :linear  s = ⟨m',m'⟩/⟨z, m'⟩
#         :legacy  s = ⟨m', z⟩/⟨z, z⟩
#   • loss       = log10-space (weighted) residual of  s·(z_init + m)  vs z on the
#                  selected fit subset; a non-positive prediction → loss = Inf.
#   • s is profiled out (closed form), z_init by an inner bounded Brent search
#     in `zinit_bounds`, kᵢ by the outer Brent search: the joint
#     (kᵢ, z_init, s) problem is a nested pair of 1D searches.
#   • z_init has to be fixed by the LOW-current points (it is invisible on the
#     tail), so the QM fit now also uses the fit subset, not only the tail.
#   • `zinit_bounds = nothing` → z_init ≡ 0: the fitters then reproduce the
#     no-offset script (SG2026Q2_fit_ki_scale_dirs.jl) exactly.
# =============================================================================

"""
    _scale_from_tail(m, z; scale_mode, w=nothing) -> (s, var_log10_s)

Closed-form calibration factor `s` such that `s·m ≈ z` on the tail points
(`m` model — already shifted, `z_init + m` —, `z` raw data), and the conditional
variance of `u = log10 s` from the scatter of the tail.

- `:log`    → `u = ⟨log10 z − log10 m⟩` (weighted by `w` if given); `Var(u) = var(d)/n` or `1/Σw`.
- `:linear` → `z ≈ s·m` (least squares in z); `Var(s)` from the regression residuals.
- `:legacy` → `m ≈ b·z`, `s = 1/b` (least squares in m, as the old script); `Var(b)` from the residuals.
`w` is used by `:log` only. With a single point the variance is `NaN`.
(The scale MULTIPLIES the model here; the original script divided by it, s_here = 1/s_original.)
"""
function _scale_from_tail(m, z; scale_mode::Symbol, w = nothing)
    ln10 = log(10.0)
    n    = length(m)
    if scale_mode === :log
        d = log10.(z) .- log10.(m)
        if w === nothing
            u = mean(d);               var_u = n > 1 ? var(d) / n : NaN
        else
            u = sum(w .* d) / sum(w);  var_u = 1 / sum(w)
        end
        return (10.0^u, var_u)
    elseif scale_mode === :linear                  # z ≈ s·m
        s     = dot(z, m) / dot(m, m)
        var_s = n > 1 ? sum(abs2, z .- s .* m) / (n - 1) / dot(m, m) : NaN
        return (s, var_s / (s * ln10)^2)
    elseif scale_mode === :legacy                  # m ≈ b·z , s = 1/b
        b     = dot(m, z) / dot(z, z)
        var_b = n > 1 ? sum(abs2, m .- b .* z) / (n - 1) / dot(z, z) : NaN
        return (1 / b, var_b / (b * ln10)^2)
    else
        error("scale_mode must be :log, :linear or :legacy, got $scale_mode")
    end
end

"""
    _minimize_1d(f, lo, hi) -> (x̂, f(x̂), result)

Bounded Brent minimisation of a scalar function on `[lo, hi]`.
"""
function _minimize_1d(f, lo, hi)
    r = optimize(f, float(lo), float(hi), Brent())
    return (Optim.minimizer(r), Optim.minimum(r), r)
end

"""
    _zinit_step(ẑ, Z)

Central-difference step for z_init (mm): `cbrt(eps)·max(|ẑ|, min Z)`. Not
clipped to `zinit_bounds` (the model is defined outside them).
"""
_zinit_step(ẑ, Z) = cbrt(eps(Float64)) * max(abs(ẑ), minimum(Z))

"""
    fit_cqd_ki_scale(data_org, selected_points, ki_list, ki_range;
                     n_tail, itp=ki_itp, scale_mode=:linear, zinit_bounds=nothing)

Three-parameter fit of the induction coefficient `kᵢ`, the vertical offset
`z_init` (mm) and the calibration factor `s`, so that the **calibrated CQD
model** `s·(z_init + m)` matches the raw experiment `z`.

For candidate `(kᵢ, z_init)`, `s(kᵢ, z_init)` is the closed-form factor that
makes `s·(z_init + itp(I,kᵢ))` agree with the tail `z` (last `n_tail` rows of
`data_org`); `(kᵢ, z_init)` then minimise the log10-space MSE between
`z` and `s·(z_init + itp(I,kᵢ))` on `selected_points` — z_init by an inner Brent
search in `zinit_bounds`, kᵢ by the outer one. `zinit_bounds = nothing` fixes
`z_init = 0` (no-offset fit).

# Returns
NamedTuple: `ki`, `z_init`, `scale`, `scale_inv`, `ki_err` (linear-space RMSE in
mm on `selected_points`, goodness of fit — **not** an error bar), `tail_rmse`
(mm), `r2_coeff` (linear R² on the full `data_org`), `loss_log`, `tail_range`,
`converged`, `result`.
"""
function fit_cqd_ki_scale(data_org, selected_points, ki_list, ki_range;
                          n_tail::Int,
                          itp = ki_itp,
                          scale_mode::Symbol = :linear,
                          zinit_bounds = nothing)

    ki_start, ki_stop = ki_range
    N = size(data_org, 1)
    @assert 1 ≤ n_tail ≤ N "n_tail must be between 1 and size(data_org,1) = $N"
    fitz = zinit_bounds !== nothing

    # tail used for the calibration (last n_tail rows of the full data)
    I_tail = data_org[end-n_tail+1:end, 1]
    z_tail = data_org[end-n_tail+1:end, 3]

    # subset used for the (kᵢ, z_init) loss
    I_fit = selected_points[:, 1]
    z_fit = selected_points[:, 3]

    # closed-form scale s(kᵢ, z_init):  s·(z_init + model_tail) ≈ z_tail
    function scale_for(ki, zi)
        m  = zi .+ itp.(I_tail, Ref(ki))
        ok = isfinite.(m) .& (m .> 0) .& (z_tail .> 0)
        any(ok) || return NaN
        first(_scale_from_tail(m[ok], z_tail[ok]; scale_mode = scale_mode))
    end

    # composite objective: log-space MSE of s·(z_init + m) on the fit subset
    function loss(ki, zi)
        s = scale_for(ki, zi)
        (isfinite(s) && s > 0) || return Inf
        m  = itp.(I_fit, Ref(ki))
        ok = isfinite.(m)
        any(ok) || return Inf
        p = (zi .+ m[ok]) .* s
        all(>(0), p) || return Inf
        mean(abs2, log10.(p) .- log10.(z_fit[ok]))
    end

    # z_init profiled out for every kᵢ (inner search), then the outer search over kᵢ
    best_zi(ki) = fitz ? _minimize_1d(zi -> loss(ki, zi), zinit_bounds[1], zinit_bounds[2])[1:2] :
                         (0.0, loss(ki, 0.0))

    res    = optimize(ki -> best_zi(ki)[2], ki_list[ki_start], ki_list[ki_stop], Brent())
    k_fit  = Optim.minimizer(res)
    zi_fit = best_zi(k_fit)[1]
    s_fit  = scale_for(k_fit, zi_fit)
    model(Ivec) = (zi_fit .+ itp.(Ivec, Ref(k_fit))) .* s_fit

    # diagnostics: calibrated model vs raw data
    rmse_fit  = sqrt(mean(abs2, model(I_fit)  .- z_fit))          # mm
    rmse_tail = sqrt(mean(abs2, model(I_tail) .- z_tail))         # mm

    z_all = data_org[:, 3]
    p_all = model(data_org[:, 1])
    r2    = 1 - sum(abs2, p_all .- z_all) / sum(abs2, z_all .- mean(z_all))

    return (
        ki         = k_fit,
        z_init     = zi_fit,
        scale      = s_fit,
        scale_inv  = 1 / s_fit,
        ki_err     = rmse_fit,
        tail_rmse  = rmse_tail,
        r2_coeff   = r2,
        loss_log   = Optim.minimum(res),
        tail_range = (first(I_tail), last(I_tail)),
        converged  = Optim.converged(res),
        result     = res,
    )
end

"""
    fit_qm_scale(data_org, selected_points, zqm; n_tail, scale_mode=:linear, zinit_bounds=nothing)

Offset `z_init` and calibration factor `s` such that the **calibrated QM
model** `s·(z_init + zqm(I))` matches the raw experiment. `s(z_init)` comes from
the tail with the shifted model (last `n_tail` rows of `data_org`), `z_init` minimises the
log10-space MSE on `selected_points` (Brent in `zinit_bounds`).
`zinit_bounds = nothing` → `z_init = 0` and `s` from the tail alone (as in the
no-offset script).

Returns `(z_init, scale, scale_inv, tail_rmse, r2_coeff, loss_log, tail_range)`.
"""
function fit_qm_scale(data_org, selected_points, zqm;
                      n_tail::Int, scale_mode::Symbol = :linear, zinit_bounds = nothing)
    N = size(data_org, 1)
    @assert 1 ≤ n_tail ≤ N "n_tail must be between 1 and size(data_org,1) = $N"
    fitz = zinit_bounds !== nothing

    I_tail = data_org[end-n_tail+1:end, 1]
    z_tail = data_org[end-n_tail+1:end, 3]
    m_tail = zqm.(I_tail)
    I_fit  = selected_points[:, 1]
    z_fit  = selected_points[:, 3]
    m_fit  = zqm.(I_fit)
    okf    = isfinite.(m_fit)

    function scale_for(zi)
        mt = zi .+ m_tail
        ok = isfinite.(mt) .& (mt .> 0) .& (z_tail .> 0)
        any(ok) || return NaN
        first(_scale_from_tail(mt[ok], z_tail[ok]; scale_mode = scale_mode))
    end
    function loss(zi)
        s = scale_for(zi)
        (isfinite(s) && s > 0 && any(okf)) || return Inf
        p = (zi .+ m_fit[okf]) .* s
        all(>(0), p) || return Inf
        mean(abs2, log10.(p) .- log10.(z_fit[okf]))
    end

    zi = fitz ? _minimize_1d(loss, zinit_bounds[1], zinit_bounds[2])[1] : 0.0
    s  = scale_for(zi)
    model(Ivec) = (zi .+ zqm.(Ivec)) .* s

    rmse_tail = sqrt(mean(abs2, model(I_tail) .- z_tail))
    z_all = data_org[:, 3]
    p_all = model(data_org[:, 1])
    r2    = 1 - sum(abs2, p_all .- z_all) / sum(abs2, z_all .- mean(z_all))

    return (z_init = zi, scale = s, scale_inv = 1/s, tail_rmse = rmse_tail,
            r2_coeff = r2, loss_log = loss(zi), tail_range = (first(I_tail), last(I_tail)))
end

# -----------------------------------------------------------------------------
# Shared building blocks of the two `_with_error` fitters
# -----------------------------------------------------------------------------

"""
    _fd_step(k, lo, hi; rel=cbrt(eps()), absmin=1e-12)

Central-difference step for a parameter `k` inside `[lo, hi]`: relative step
`rel·max(|k|,1)`, never larger than half the distance to the nearest bound.
"""
function _fd_step(k, lo, hi; rel = cbrt(eps(Float64)), absmin = 1e-12)
    hh   = max(absmin, rel * max(abs(k), 1.0))
    room = min(k - lo, hi - k)
    room > 0 ? min(hh, 0.5 * room) : absmin
end

"""
    _profile_interval(loss, x̂, xmin, xmax, target; grid=400)

Likelihood-profile interval of a 1-parameter loss: starting from the optimum
`x̂`, walk towards each bound on a grid of `grid` points until `loss` first
exceeds `target`, then locate the crossing by bisection. If no crossing is
found on a side, that side returns the bound itself.

Returns `(x_lo, x_hi)`.
"""
function _profile_interval(loss, x̂, xmin, xmax, target; grid::Int = 400)
    function bracket_side(dir::Int)
        g     = range(x̂, dir > 0 ? xmax : xmin; length = grid)
        prevx = first(g)
        prevL = loss(prevx)
        for x in Iterators.drop(g, 1)
            L = loss(x)
            if isfinite(L) && (L > target) && isfinite(prevL) && (prevL <= target)
                return (prevx, x)
            end
            prevx, prevL = x, L
        end
        return nothing
    end
    function bisect_cross(a, b; maxiter = 80, tol = 1e-10)
        lo, hi = a, b
        for _ in 1:maxiter
            mid  = (lo + hi) / 2
            fmid = loss(mid) - target
            if !isfinite(fmid)
                hi = mid
                continue
            end
            fmid > 0 ? (hi = mid) : (lo = mid)
            abs(hi - lo) <= tol * max(1.0, abs(mid)) && return (lo + hi) / 2
        end
        return (lo + hi) / 2
    end
    left_br  = bracket_side(-1)
    right_br = bracket_side(+1)
    x_lo = left_br  === nothing ? xmin : bisect_cross(left_br[1],  left_br[2])
    x_hi = right_br === nothing ? xmax : bisect_cross(right_br[1], right_br[2])
    return (x_lo, x_hi)
end

"""
    fit_cqd_ki_scale_with_error(itp, data_org, selected_points;
                                n_tail, bounds, zinit_bounds=nothing, scale_mode=:log,
                                conf=0.95, use_Zse=false, profile=true, profile_grid=400)

Uncertainty-aware companion of `fit_cqd_ki_scale`: fits `kᵢ`, the offset
`z_init` and the calibration factor `s` (calibrated model `s·(z_init + m)` ≈ raw
data `z`) and returns formal uncertainties on all three.

Model. For candidate `(kᵢ, z_init)` the scale `s(kᵢ, z_init)` is fixed by the
tail with the shifted model `s·(z_init + m) ≈ z` (closed form, see `scale_mode`). `(kᵢ, z_init)`
minimise the (optionally weighted) log10-space RSS on `selected_points`,
`RSS = Σ wᵢ (log10[s·(z_init + itp(Iᵢ,kᵢ))] − log10 Zᵢ)²` (nested Brent
searches). With `use_Zse=true`, `wᵢ = (Zᵢ ln10 / σZᵢ)²`; otherwise all 1.

Uncertainties (composite residuals, so the Jacobian includes ∂s/∂kᵢ and ∂s/∂z_init):
- covariance of `(kᵢ, z_init)`: `σ² (JᵀWJ)⁻¹`, Jacobian `J = [∂r/∂kᵢ ∂r/∂z_init]`
  by central finite differences; Student-t intervals `ci_t`, `z_init_ci_t`.
  Degrees of freedom `dof = n − p − p_s`: `p = 2` (kᵢ, z_init; 1 if z_init is
  fixed) and `p_s = 1` when the calibration tail lies inside the fit subset
  (`n_overlap > 0`, e.g. FIT_KI_MODE = :full), since s is then fitted on the
  same points; `p_s = 0` for a disjoint tail. `n_params = p + p_s`;
- profile intervals `ci_profile` (kᵢ, z_init re-minimised) and
  `z_init_ci_profile` (z_init, kᵢ re-minimised) where `RSS` rises by
  `χ²₁(conf)` (× `σ²` if unweighted);
- scale, in `u = log10 s`: `Var(u) = Var(u | kᵢ, z_init)_tail + gᵀ Cov g`, with
  `g = (∂u/∂kᵢ, ∂u/∂z_init)`.

# Returns
NamedTuple with
- kᵢ block     : `ki`, `ki_err` (= t × `se`), `se`, `ci_t`, `ci_profile`,
                 `delta_target`, `delta_rss`, `profile_note`, `rss`, `sigma2`,
                 `dof`, `n_params`, `n_used`, `r2_coeff` (weighted R² in log10
                 space), `converged`, `result`;
- z_init block : `z_init`, `z_init_err` (= t × `z_init_se`), `z_init_se`,
                 `z_init_ci_t`, `z_init_ci_profile`, `corr_ki_zinit`, `cov`;
- scale block  : `scale`, `scale_inv`, `scale_err`, `scale_se`, `scale_ci_t`,
                 `scale_ci_from_profile`, `se_log10_scale`, `dlog10s_dki`,
                 `dlog10s_dzinit`, `corr_ki_scale`, `corr_zinit_scale`,
                 `tail_rmse` (mm), `tail_range`, `n_tail_used`, `n_overlap`.
"""
function fit_cqd_ki_scale_with_error(itp, data_org, selected_points;
    n_tail::Int,
    bounds::Tuple{<:Real,<:Real},
    zinit_bounds = nothing,
    scale_mode::Symbol = :log,
    conf::Real = 0.95,
    use_Zse::Bool = false,
    profile::Bool = true,
    profile_grid::Int = 400)

    ln10 = log(10.0)
    N = size(data_org, 1)
    @assert 1 ≤ n_tail ≤ N "n_tail must be between 1 and size(data_org,1) = $N"
    fitz     = zinit_bounds !== nothing
    zlo, zhi = fitz ? (float(zinit_bounds[1]), float(zinit_bounds[2])) : (0.0, 0.0)

    # ---- tail (calibration) --------------------------------------------------
    I_t  = collect(Float64, data_org[end-n_tail+1:end, 1])
    Z_t  = collect(Float64, data_org[end-n_tail+1:end, 3])
    σZ_t = collect(Float64, data_org[end-n_tail+1:end, 4])
    mt = isfinite.(I_t) .& isfinite.(Z_t) .& (Z_t .> 0)
    use_Zse && (mt .&= isfinite.(σZ_t) .& (σZ_t .> 0))
    I_t, Z_t, σZ_t = I_t[mt], Z_t[mt], σZ_t[mt]
    @assert length(I_t) ≥ 2 "Need at least 2 valid tail points"

    # ---- fit subset (kᵢ, z_init loss) ---------------------------------------
    I  = collect(Float64, selected_points[:, 1])
    Z  = collect(Float64, selected_points[:, 3])
    σZ = collect(Float64, selected_points[:, 4])
    m0 = isfinite.(I) .& isfinite.(Z) .& (Z .> 0)
    use_Zse && (m0 .&= isfinite.(σZ) .& (σZ .> 0))
    I, Z, σZ = I[m0], Z[m0], σZ[m0]
    w = use_Zse ? ((Z .* ln10) ./ σZ) .^ 2 : ones(length(I))

    ki_min, ki_max = float(bounds[1]), float(bounds[2])

    # ---- scale s(kᵢ, z_init) and Var(log10 s | kᵢ, z_init) on the tail:
    #      shifted model s·(z_init + m) ≈ Z (data unchanged)
    function scale_for(ki, zi)
        m  = zi .+ itp.(I_t, Ref(ki))
        ok = isfinite.(m) .& (m .> 0)
        count(ok) ≥ 2 || return (NaN, NaN)
        wt = use_Zse ? ((Z_t[ok] .* ln10) ./ σZ_t[ok]) .^ 2 : nothing     # 1/σ²(log10 Z)
        _scale_from_tail(m[ok], Z_t[ok]; scale_mode = scale_mode, w = wt)
    end

    # ---- composite residuals on the fit subset -------------------------------
    function residuals_for(ki, zi)
        s, _ = scale_for(ki, zi)
        (isfinite(s) && s > 0) || return nothing
        mI = itp.(I, Ref(ki))
        m  = isfinite.(mI)
        any(m) || return nothing
        zpred = (zi .+ mI[m]) .* s
        all(>(0), zpred) || return nothing
        r = log10.(zpred) .- log10.(Z[m])
        return (r = r, w = w[m], m = m, s = s)
    end
    function loss(ki, zi)
        o = residuals_for(ki, zi)
        o === nothing && return Inf
        sum(o.w .* (o.r .^ 2))
    end

    # profile losses: one parameter fixed, the other re-minimised
    best_zi(ki) = fitz ? _minimize_1d(zi -> loss(ki, zi), zlo, zhi)[1:2] : (0.0, loss(ki, 0.0))
    best_ki(zi) = _minimize_1d(ki -> loss(ki, zi), ki_min, ki_max)[1:2]
    loss_ki(ki) = best_zi(ki)[2]
    loss_zi(zi) = best_ki(zi)[2]

    # ---- optimise (kᵢ, z_init) ------------------------------------------------
    res = optimize(loss_ki, ki_min, ki_max, Brent())
    k̂  = Optim.minimizer(res)
    ẑ  = best_zi(k̂)[1]

    out0 = residuals_for(k̂, ẑ)
    out0 === nothing && error("Residuals invalid at the optimum (kᵢ, z_init)")
    r0, w0, mfit0 = out0.r, out0.w, out0.m

    # Parameters estimated from the points entering the RSS: kᵢ (+ z_init), and
    # also s when the calibration tail lies inside the fit subset (e.g.
    # FIT_KI_MODE = :full) — then the residuals have lost one more degree of
    # freedom. With a disjoint tail (:low) s comes from independent points.
    n_overlap = count(I .>= first(I_t))        # fit points that also lie in the tail
    p   = fitz ? 2 : 1                         # parameters in the Jacobian (kᵢ, z_init)
    p_s = n_overlap > 0 ? 1 : 0                # s, if fitted on these same points
    n = length(r0)
    @assert n > p + p_s "Not enough valid points to estimate uncertainty"
    RSS0 = sum(w0 .* (r0 .^ 2))
    dof  = n - p - p_s
    σ²   = RSS0 / dof

    # ---- finite-difference Jacobian [∂r/∂kᵢ  ∂r/∂z_init] (composite) ----------
    h₀ = _fd_step(k̂, ki_min, ki_max)
    hz = _zinit_step(ẑ, Z)
    shifts = fitz ? [(h₀, 0.0), (-h₀, 0.0), (0.0, hz), (0.0, -hz)] : [(h₀, 0.0), (-h₀, 0.0)]
    outs   = [residuals_for(k̂ + dk, ẑ + dz) for (dk, dz) in shifts]
    any(isnothing, outs) &&
        error("Derivative evaluation failed near the optimum; widen bounds or check model positivity")
    mJ = mfit0
    for o in outs
        mJ = mJ .& o.m
    end
    @assert count(mJ) > p "Not enough common points to compute the derivative"

    function r_on_mask(ki, zi, mask)
        s, _ = scale_for(ki, zi)
        zpred = (zi .+ itp.(I[mask], Ref(ki))) .* s
        log10.(zpred) .- log10.(Z[mask])
    end
    rJ   = r_on_mask(k̂, ẑ, mJ)
    wJ   = w[mJ]
    drdk = (r_on_mask(k̂ + h₀, ẑ, mJ) .- r_on_mask(k̂ - h₀, ẑ, mJ)) ./ (2h₀)
    J    = if fitz
        drdz = (r_on_mask(k̂, ẑ + hz, mJ) .- r_on_mask(k̂, ẑ - hz, mJ)) ./ (2hz)
        hcat(drdk, drdz)
    else
        reshape(drdk, :, 1)
    end
    F   = J' * (wJ .* J)
    Cov = σ² .* inv(F)
    se      = sqrt(Cov[1, 1])
    se_z    = fitz ? sqrt(Cov[2, 2]) : 0.0
    corr_kz = fitz ? Cov[1, 2] / (se * se_z) : NaN

    tcrit  = quantile(TDist(dof), 0.5 + conf/2)
    k_err  = tcrit * se
    ci_t   = (k̂ - k_err, k̂ + k_err)
    z_err  = tcrit * se_z
    z_ci_t = (ẑ - z_err, ẑ + z_err)

    # weighted R² in log10 space on mJ
    y   = log10.(Z[mJ])
    ŷ   = y .+ rJ
    ȳw  = sum(wJ .* y) / sum(wJ)
    TSS = sum(wJ .* (y .- ȳw) .^ 2)
    R2  = TSS > 0 ? 1 - sum(wJ .* (y .- ŷ) .^ 2) / TSS : NaN

    # ---- profile intervals for kᵢ and z_init ----------------------------------
    ci_profile   = nothing
    z_ci_profile = nothing
    Δtarget      = profile ? quantile(Chisq(1), conf) : nothing
    Δrss         = nothing
    profile_note = nothing
    if profile
        if use_Zse
            Δrss = Δtarget
        else
            profile_note = :profile_interval_scaled_for_unweighted
            Δrss = σ² * Δtarget
        end
        ci_profile = _profile_interval(loss_ki, k̂, ki_min, ki_max, RSS0 + Δrss; grid = profile_grid)
        fitz && (z_ci_profile = _profile_interval(loss_zi, ẑ, zlo, zhi, RSS0 + Δrss; grid = profile_grid))
    end

    # ---- scale and its uncertainty ------------------------------------------
    ŝ, var_u_tail = scale_for(k̂, ẑ)
    u_at(ki, zi) = log10(scale_for(ki, zi)[1])
    dudk = (u_at(k̂ + h₀, ẑ) - u_at(k̂ - h₀, ẑ)) / (2h₀)
    dudz = fitz ? (u_at(k̂, ẑ + hz) - u_at(k̂, ẑ - hz)) / (2hz) : 0.0
    g    = fitz ? [dudk, dudz] : [dudk]
    Cg   = Cov * g

    var_u      = var_u_tail + dot(g, Cg)           # tail scatter ⊕ propagated (kᵢ, z_init)
    se_u       = sqrt(var_u)
    scale_se   = ŝ * ln10 * se_u                   # delta method, in units of s
    scale_err  = tcrit * scale_se
    scale_ci_t = (ŝ * 10.0^(-tcrit * se_u), ŝ * 10.0^(tcrit * se_u))
    corr_ks    = se_u > 0 ? Cg[1] / (se * se_u) : NaN
    corr_zs    = (fitz && se_u > 0) ? Cg[2] / (se_z * se_u) : NaN

    scale_ci_from_profile = ci_profile === nothing ? nothing :
        extrema((scale_for(ci_profile[1], best_zi(ci_profile[1])[1])[1],
                 scale_for(ci_profile[2], best_zi(ci_profile[2])[1])[1]))

    m_tail    = (ẑ .+ itp.(I_t, Ref(k̂))) ./ ŝ
    okt       = isfinite.(m_tail)
    tail_rmse = sqrt(mean(abs2, m_tail[okt] .- Z_t[okt]))

    return (
        # --- kᵢ ---
        ki           = k̂,
        ki_err       = k_err,
        se           = se,
        ci_t         = ci_t,
        ci_profile   = ci_profile,
        delta_target = Δtarget,
        delta_rss    = Δrss,
        profile_note = profile_note,
        rss          = RSS0,
        sigma2       = σ²,
        dof          = dof,
        n_params     = p + p_s,          # parameters subtracted from the dof (kᵢ, z_init, s)
        n_used       = length(rJ),
        r2_coeff     = R2,
        converged    = Optim.converged(res),
        result       = res,
        # --- z_init ---
        z_init            = ẑ,
        z_init_err        = z_err,
        z_init_se         = se_z,
        z_init_ci_t       = z_ci_t,
        z_init_ci_profile = z_ci_profile,
        corr_ki_zinit     = corr_kz,
        cov               = Cov,
        # --- scale ---
        scale                 = ŝ,
        scale_inv             = 1 / ŝ,
        scale_err             = scale_err,
        scale_se              = scale_se,
        scale_ci_t            = scale_ci_t,
        scale_ci_from_profile = scale_ci_from_profile,
        se_log10_scale        = se_u,
        dlog10s_dki           = dudk,
        dlog10s_dzinit        = dudz,
        corr_ki_scale         = corr_ks,
        corr_zinit_scale      = corr_zs,
        tail_rmse             = tail_rmse,
        tail_range            = (first(I_t), last(I_t)),
        n_tail_used           = length(I_t),
        n_overlap             = n_overlap,
    )
end

"""
    fit_qm_scale_with_error(zqm, data_org, selected_points;
                            n_tail, zinit_bounds=nothing, scale_mode=:log, conf=0.95,
                            use_Zse=false, profile=true, profile_grid=400)

Uncertainty-aware companion of `fit_qm_scale`: offset `z_init` and calibration
factor `s` such that the **calibrated QM model** `s·(z_init + zqm(I))` matches the
raw experiment, with formal uncertainties on both.

- `z_init` minimises the log10-space RSS on `selected_points` (s(z_init) from
  the tail, shifted model s·(z_init + zqm) ≈ z); linearised SE from `∂r/∂z_init` (central differences),
  Student-t interval `z_init_ci_t` and profile interval `z_init_ci_profile`,
  with `z_init_dof = n − 1 − p_s` (`p_s = 1` when the tail lies inside the fit
  subset, as in the CQD fitter).
- `s` is estimated on the tail at `ẑ` exactly as in the no-offset script, and
  its variance gains the part propagated from z_init:
  `Var(u) = Var(u | z_init)_tail + (∂u/∂z_init)² Var(ẑ)`, `u = log10 s`.
  `scale_ci_profile` is the profile in `u` at fixed `ẑ` (consistency check).

With `zinit_bounds = nothing` → `z_init = 0` and the result equals the
no-offset `fit_qm_scale_with_error`.

# Returns
NamedTuple: `z_init`, `z_init_err`, `z_init_se`, `z_init_ci_t`,
`z_init_ci_profile`, `z_init_rss`, `z_init_dof`, `scale`, `scale_inv`,
`scale_err`, `scale_se`, `scale_ci_t`, `scale_ci_profile`, `log10_scale`,
`se_log10_scale`, `dlog10s_dzinit`, `corr_zinit_scale`, `delta_target`,
`delta_rss`, `profile_note`, `rss`, `sigma2`, `dof` (tail fit in `u`),
`n_params`, `n_tail_used`, `tail_rmse` (mm), `tail_range`, `r2_coeff`
(linear-space R² on the full `data_org`).
"""
function fit_qm_scale_with_error(zqm, data_org, selected_points;
    n_tail::Int,
    zinit_bounds = nothing,
    scale_mode::Symbol = :log,
    conf::Real = 0.95,
    use_Zse::Bool = false,
    profile::Bool = true,
    profile_grid::Int = 400)

    ln10 = log(10.0)
    N = size(data_org, 1)
    @assert 1 ≤ n_tail ≤ N "n_tail must be between 1 and size(data_org,1) = $N"
    fitz     = zinit_bounds !== nothing
    zlo, zhi = fitz ? (float(zinit_bounds[1]), float(zinit_bounds[2])) : (0.0, 0.0)

    # ---- tail (calibration) --------------------------------------------------
    I_t  = collect(Float64, data_org[end-n_tail+1:end, 1])
    Z_t  = collect(Float64, data_org[end-n_tail+1:end, 3])
    σZ_t = collect(Float64, data_org[end-n_tail+1:end, 4])
    m_t  = zqm.(I_t)
    mt = isfinite.(I_t) .& isfinite.(Z_t) .& (Z_t .> 0) .& isfinite.(m_t) .& (m_t .> 0)
    use_Zse && (mt .&= isfinite.(σZ_t) .& (σZ_t .> 0))
    I_t, Z_t, σZ_t, m_t = I_t[mt], Z_t[mt], σZ_t[mt], m_t[mt]
    n = length(I_t)
    @assert n ≥ 2 "Need at least 2 valid tail points"

    # ---- fit subset (z_init loss) --------------------------------------------
    I   = collect(Float64, selected_points[:, 1])
    Z   = collect(Float64, selected_points[:, 3])
    σZ  = collect(Float64, selected_points[:, 4])
    m_f = zqm.(I)
    mf  = isfinite.(I) .& isfinite.(Z) .& (Z .> 0) .& isfinite.(m_f) .& (m_f .> 0)
    use_Zse && (mf .&= isfinite.(σZ) .& (σZ .> 0))
    I, Z, σZ, m_f = I[mf], Z[mf], σZ[mf], m_f[mf]
    w = use_Zse ? ((Z .* ln10) ./ σZ) .^ 2 : ones(length(I))

    # tail: shifted model s·(z_init + m) ≈ Z (data unchanged); log10-space weights 1/σ²(log10 Z)
    w_tail = use_Zse ? ((Z_t .* ln10) ./ σZ_t) .^ 2 : nothing
    function scale_for(zi)
        mt = zi .+ m_t
        all(>(0), mt) || return (NaN, NaN)
        _scale_from_tail(mt, Z_t; scale_mode = scale_mode, w = w_tail)
    end
    function residuals_for(zi)
        s, _ = scale_for(zi)
        (isfinite(s) && s > 0) || return nothing
        zpred = (zi .+ m_f) .* s
        all(>(0), zpred) || return nothing
        log10.(zpred) .- log10.(Z)
    end
    function loss_zi(zi)
        r = residuals_for(zi)
        r === nothing ? Inf : sum(w .* r .^ 2)
    end

    # ---- z_init and its uncertainty -----------------------------------------
    ẑ      = fitz ? _minimize_1d(loss_zi, zlo, zhi)[1] : 0.0
    z_rss  = loss_zi(ẑ)
    # dof of the fit-subset residuals: minus z_init, and minus s when the tail
    # lies inside the fit subset (same rule as the CQD fitter)
    n_overlap = count(I .>= first(I_t))
    z_dof  = length(Z) - (fitz ? 1 : 0) - (n_overlap > 0 ? 1 : 0)
    hz     = _zinit_step(ẑ, Z)
    z_se, z_err, z_ci_t, z_ci_profile = 0.0, 0.0, (ẑ, ẑ), nothing
    if fitz
        @assert z_dof ≥ 1 "Not enough valid points to estimate the z_init uncertainty"
        rp = residuals_for(ẑ + hz)
        rm = residuals_for(ẑ - hz)
        (rp === nothing || rm === nothing) &&
            error("Derivative evaluation failed near the optimum z_init; check model positivity")
        drdz   = (rp .- rm) ./ (2hz)
        σ²_z   = z_rss / z_dof
        z_se   = sqrt(σ²_z / sum(w .* drdz .^ 2))
        z_err  = quantile(TDist(z_dof), 0.5 + conf/2) * z_se
        z_ci_t = (ẑ - z_err, ẑ + z_err)
        if profile
            Δz = quantile(Chisq(1), conf) * (use_Zse ? 1.0 : σ²_z)
            z_ci_profile = _profile_interval(loss_zi, ẑ, zlo, zhi, z_rss + Δz; grid = profile_grid)
        end
    end

    # ---- scale at ẑ: tail estimator ⊕ part propagated from z_init -----------
    w_t = use_Zse ? w_tail : ones(n)
    d   = log10.(Z_t) .- log10.(ẑ .+ m_t)    # log10 ratios data/(z_init + model) on the tail
    ŝ, var_u_tail = scale_for(ẑ)
    û    = log10(ŝ)
    dudz = fitz ? (log10(scale_for(ẑ + hz)[1]) - log10(scale_for(ẑ - hz)[1])) / (2hz) : 0.0
    var_u   = var_u_tail + dudz^2 * z_se^2
    se_u    = sqrt(var_u)
    corr_zs = (fitz && se_u > 0) ? dudz * z_se / se_u : NaN

    # ---- log10-space RSS in u (σ², dof, profile) — conditional on ẑ ----------
    loss(u) = sum(w_t .* (d .- u) .^ 2)
    RSS0 = loss(û)
    dof  = n - 1
    σ²   = RSS0 / dof

    tcrit      = quantile(TDist(dof), 0.5 + conf/2)
    scale_se   = ŝ * ln10 * se_u
    scale_err  = tcrit * scale_se
    scale_ci_t = (ŝ * 10.0^(-tcrit * se_u), ŝ * 10.0^(tcrit * se_u))

    scale_ci_profile = nothing
    Δtarget      = profile ? quantile(Chisq(1), conf) : nothing
    Δrss         = nothing
    profile_note = nothing
    if profile
        if use_Zse
            Δrss = Δtarget
        else
            profile_note = :profile_interval_scaled_for_unweighted
            Δrss = σ² * Δtarget
        end
        halfw = max(10 * tcrit * se_u, 1e-6)      # generous search window
        u_lo, u_hi = _profile_interval(loss, û, û - halfw, û + halfw, RSS0 + Δrss; grid = profile_grid)
        scale_ci_profile = (10.0^u_lo, 10.0^u_hi)
    end

    # ---- diagnostics: calibrated model vs raw data ---------------------------
    tail_rmse = sqrt(mean(abs2, (ẑ .+ m_t) ./ ŝ .- Z_t))
    z_all = data_org[:, 3]
    p_all = (ẑ .+ zqm.(data_org[:, 1])) ./ ŝ
    r2    = 1 - sum(abs2, p_all .- z_all) / sum(abs2, z_all .- mean(z_all))

    return (
        z_init            = ẑ,
        z_init_err        = z_err,
        z_init_se         = z_se,
        z_init_ci_t       = z_ci_t,
        z_init_ci_profile = z_ci_profile,
        z_init_rss        = z_rss,
        z_init_dof        = z_dof,
        scale             = ŝ,
        scale_inv         = 1 / ŝ,
        scale_err         = scale_err,
        scale_se          = scale_se,
        scale_ci_t        = scale_ci_t,
        scale_ci_profile  = scale_ci_profile,
        log10_scale       = û,
        se_log10_scale    = se_u,
        dlog10s_dzinit    = dudz,
        corr_zinit_scale  = corr_zs,
        delta_target      = Δtarget,
        delta_rss         = Δrss,
        profile_note      = profile_note,
        rss               = RSS0,
        sigma2            = σ²,
        dof               = dof,
        n_params          = fitz ? 2 : 1,     # (s, z_init)
        n_overlap         = n_overlap,
        n_tail_used       = n,
        tail_rmse         = tail_rmse,
        tail_range        = (first(I_t), last(I_t)),
        r2_coeff          = r2,
    )
end
"""
    compute_metrics(A, X)
 
Battery of agreement metrics between a reference vector `A` (experiment) and a
comparison vector `X` (a model) for data spanning several orders of magnitude.
All inputs must be strictly positive.
 
Returns a NamedTuple with `log_MSE`, `log_RMSE`, `max_log_error` (log10-space
errors), `rel_mean`/`rel_median`/`rel_max` (fractional errors), `MAPE`/`sMAPE`
(percent), `L2_norm`/`L2_log_norm` (relative L2 norms), `chi2_log` (χ² of the
log residuals scaled by their own std), `KS_distance` (Kolmogorov–Smirnov
distance between normalised cumulative sums) and the raw `log_err` vector.
 
Used by `compare_datasets`.
"""
function compute_metrics(A,X)
    LA = log10.(A)
    LX = log10.(X)
    log_err = LX .- LA
 
    log_MSE  = mean(abs2, log_err)
    log_RMSE = sqrt(log_MSE)
    max_log_error = maximum(abs.(log_err))
 
    rel_err = abs.((X .- A) ./ A)
    rel_mean   = mean(rel_err)
    rel_median = median(rel_err)
    rel_max    = maximum(rel_err)
 
    MAPE  = 100 * mean(rel_err)
    sMAPE = 100 * mean(abs.(A .- X) ./ ((abs.(A) .+ abs.(X)) ./ 2))
 
    L2_norm     = norm(X .- A) / norm(A)
    L2_log_norm = norm(LX .- LA) / norm(LA)
 
    σlog = std(log_err)
    chi2_log = sum((log_err ./ σlog).^2)
 
    A_norm = cumsum(A ./ sum(A))
    X_norm = cumsum(X ./ sum(X))
    KS_distance = maximum(abs.(X_norm .- A_norm))
 
    return (
        log_MSE = log_MSE,
        log_RMSE = log_RMSE,
        max_log_error = max_log_error,
        rel_mean = rel_mean,
        rel_median = rel_median,
        rel_max = rel_max,
        MAPE = MAPE,
        sMAPE = sMAPE,
        L2_norm = L2_norm,
        L2_log_norm = L2_log_norm,
        chi2_log = chi2_log,
        KS_distance = KS_distance,
        log_err = log_err
    )
end
 
"""
    compare_datasets(x_ref, A, B, C)

Compare two models against experiment on a common current grid `x_ref`:
`A` = experimental z, `B` = CQD prediction, `C` = QM prediction (all > 0).

Prints a PrettyTables summary of `compute_metrics(A, B)` and
`compute_metrics(A, C)` side by side (the better value of each row is
highlighted in red). The log10 errors of both models (`log_err` of each
result) are plotted against current in fig003 (c).
 
Returns `(CQD = metrics_B, QM = metrics_C)`.
"""
function compare_datasets(x_ref::AbstractVector, # current
                            A::AbstractVector,   # Experimental
                            B::AbstractVector,   # CQD
                            C::AbstractVector)   # QM
    @assert length(x_ref) == length(A) == length(B) == length(C) "All vectors must have same length."
    @assert all(A .> 0) && all(B .> 0) && all(C .> 0) "All values must be > 0 for log comparison."
 
    # --- compute for both models ---
    R_B = compute_metrics(A, B);
    R_C = compute_metrics(A, C);
 
    # ------- Pretty Table ---------
    header = ["Metric", "CQD vs Exp", "QM vs Exp"];
    tbl = [
        "log_MSE"        R_B.log_MSE        R_C.log_MSE
        "log_RMSE"       R_B.log_RMSE       R_C.log_RMSE
        "max_log_error"  R_B.max_log_error  R_C.max_log_error
        "rel_mean"       R_B.rel_mean       R_C.rel_mean
        "rel_median"     R_B.rel_median     R_C.rel_median
        "rel_max"        R_B.rel_max        R_C.rel_max
        "MAPE (%)"       R_B.MAPE           R_C.MAPE
        "sMAPE (%)"      R_B.sMAPE          R_C.sMAPE
        "L2_norm"        R_B.L2_norm        R_C.L2_norm
        "L2_log_norm"    R_B.L2_log_norm    R_C.L2_log_norm
        "chi2_log"       R_B.chi2_log       R_C.chi2_log
        "KS_distance"    R_B.KS_distance    R_C.KS_distance
    ];
    hl_min_red = TextHighlighter(
        (tbl, i, j) -> begin
            # Only highlight numeric entries in columns 2 or 3
            if j == 2 || j == 3
                v1 = tbl[i, 2]
                v2 = tbl[i, 3]
 
                # Be safe: only operate if both are numbers
                if isa(v1, Number) && isa(v2, Number)
                    row_min = v1 <= v2 ? v1 : v2
                    return tbl[i, j] == row_min
                else
                    return false
                end
            else
                return false
            end
        end,
        crayon"fg:red bold"  # red, bold; you can add bg if you like
    );
 
    print_table(tbl;
        alignment     = [:l,:c,:c],
        column_labels = header,
        formatters    = [fmt__printf("%8.6f", 2:3)],
        highlighters  = [hl_min_red],
        equal_data_column_widths = true,
    )

    return (CQD = R_B, QM = R_C)
end
 
"""
    LOGX, LOGY

Keyword bundles for a log10 axis in CairoMakie (`Axis(fig[1,1]; LOGX..., LOGY...)`):
the scale plus minor ticks at 2…9 × 10ⁿ.
"""
const LOGX = (xscale = log10, xminorticks = IntervalsBetween(9))
const LOGY = (yscale = log10, yminorticks = IntervalsBetween(9))

"""
    decade_ticks(v)

`(values, labels)` tick specification with `10^{n}` LaTeX labels for decade
values `v` (e.g. `decade_ticks([1e-2, 1e-1, 1.0])`).
"""
decade_ticks(v) = (v, [L"10^{%$(round(Int, log10(x)))}" for x in v])

"""
    logsafe(v)

Copy of `v` with the non-positive / non-finite entries replaced by `NaN`. On a
log axis Makie throws a `DomainError` for values ≤ 0 (Plots dropped them
silently); `NaN` is simply not drawn.
"""
logsafe(v) = map(t -> (isfinite(t) && t > 0) ? float(t) : NaN, v)

"""
    yerr_log!(ax, x, y, σ; kw...)
    xerr_log!(ax, x, y, σ; kw...)

Symmetric error bars that remain valid on a log axis: the lower half-length is
clipped to `0.999·y` (resp. `0.999·x`) so the lower end stays > 0; the upper end
is unchanged. Also fine on a linear axis (where it only matters if σ > |y|).
"""
function yerr_log!(ax, x, y, σ; color = :black, whiskerwidth = 5, linewidth = 1, kw...)
    lo = min.(σ, 0.999 .* abs.(y))
    errorbars!(ax, x, y, lo, σ; color, whiskerwidth, linewidth, kw...)
end
function xerr_log!(ax, x, y, σ; color = :black, whiskerwidth = 5, linewidth = 1, kw...)
    lo = min.(σ, 0.999 .* abs.(x))
    errorbars!(ax, x, y, lo, σ; direction = :x, color, whiskerwidth, linewidth, kw...)
end

"""
    save_fig(fig, path; show = SHOW_FIGS)

Display the CairoMakie figure (if `show`) and save it to `path`; the format
follows the extension (png at `PX_PER_UNIT` pixels per unit, or pdf / svg).
"""
function save_fig(fig, path; show = SHOW_FIGS)
    show && display(fig)
    save(path, fig)
    return path
end

"""
    plot_cqd_vs_qm(ZCQD, ZQM, Icurrent, ki_list, I_compared;
                   palette_name=:rainbow, size=(1100, 1250))

Diagnostic figure showing, for a handful of coil currents, how the CQD
prediction varies with kᵢ against the (kᵢ-independent) QM value.

`I_compared` is a list of three lists of currents (A), one per panel, e.g.
`[[0.0], [0.001, 0.005, 0.010, 0.015], [0.850, 0.900, 0.950, 1.000]]`. Each
current is looked up by value in `Icurrent` (error if absent). For each one,
`ZCQD[row, :]` is drawn versus kᵢ on a **log10 kᵢ axis** (one point per grid
kᵢ) and the QM value `ZQM[row]` as a dashed horizontal line. Three stacked
panels share the kᵢ axis:
1. `I_compared[1]` on a **linear** y axis in **μm**, with the signed values
   (no `abs`, so a negative z_max shows up); lines **and markers**, a
   different marker symbol for each series (CQD and QM of each current);
   symmetric y range ±`ylim_top` (μm), automatic when `nothing` (largest
   |value| rounded up to 1, 2 or 5 × 10ⁿ); legend inside, right, at z = 0;
2. `I_compared[2]`, log10 y axis in mm, range taken from the plotted data;
3. `I_compared[3]`, log10 y axis in mm.

Colours: one colour per current over the whole figure (no repeats), sampled
from `palette_name` with as many colours as there are currents in total. The
**reddest** (last) colour goes to the top panel; panels 2 and 3 take the
remaining colours in order. Each panel has its own legend, inside the plot
area. On the log panels the non-positive CQD values are not drawn (`logsafe`).

Returns the CairoMakie `Figure`.
"""
function plot_cqd_vs_qm(ZCQD, ZQM, Icurrent, ki_list, I_compared;
        palette_name = :rainbow,
        ylim_top = nothing,          # (μm) top panel y range ±ylim_top; nothing = automatic
        size = (1100, 1250),
    )
    @assert length(I_compared) == 3 "I_compared must hold three lists (one per panel)"
    # rows of Icurrent for every requested current (by value)
    function row_of(Ix)
        r = findfirst(I -> isapprox(I, Ix; atol = 1e-9), Icurrent)
        r === nothing && error("plot_cqd_vs_qm: current $(Ix) A is not in the simulated currents")
        return r
    end
    rows = [row_of.(Ip) for Ip in I_compared]

    # one colour per current; the reddest (last in the palette) for the top panel
    n_tot = sum(length, rows)
    cmap  = Makie.resample_cmap(palette_name, n_tot)
    n1    = length(rows[1])
    cols  = [cmap[end-n1+1:end],                                   # panel 1: red end
             cmap[1:length(rows[2])],                              # panel 2
             cmap[length(rows[2])+1 : length(rows[2])+length(rows[3])]]   # panel 3

    kx  = collect(float.(ki_list))                                 # kᵢ (×10⁻⁶), log x axis
    mA(r) = 1000 * Icurrent[r]
    # marker symbols of the upper panel, one per series (CQD, QM, CQD, QM, …)
    mk_cycle = [:circle, :rect, :diamond, :utriangle, :dtriangle, :pentagon, :hexagon, :star5, :cross, :xcross]
    mk(n)    = mk_cycle[mod1(n, length(mk_cycle))]

    fig = Figure(; size)
    # larger axis labels and tick labels (every panel goes through xkw)
    xkw = (LOGX..., xlabelsize = 22, ylabelsize = 22, xticklabelsize = 17, yticklabelsize = 17,
           xticks = decade_ticks(10.0 .^ (floor(Int, log10(minimum(kx))):ceil(Int, log10(maximum(kx))))))

    # ---- panel 1: linear y in μm, signed z_max, lines + markers ----
    ax_l = Axis(fig[1, 1]; xkw..., ylabel = L"Peak position $(\mathrm{\mu m})$")
    hlines!(ax_l, 0.0; color = :black, linestyle = :dot, linewidth = 1)
    for (n, (r, c)) in enumerate(zip(rows[1], cols[1]))
        scatterlines!(ax_l, kx, 1e3 .* ZCQD[r, :]; color = c, linewidth = 2,           # mm → μm
            marker = mk(2n - 1), markersize = 10, markercolor = c, strokecolor = c, strokewidth = 0.8,
            label = "CQD $(mA(r)) mA")
        scatterlines!(ax_l, kx, fill(1e3 * ZQM[r], length(kx)); color = c, linewidth = 1.5, linestyle = :dash,
            marker = mk(2n), markersize = 9, markercolor = :white, strokecolor = c, strokewidth = 1.2,
            label = "QM $(mA(r)) mA")
    end
    # symmetric y range about 0: ±ylim_top (μm) if given, otherwise the largest
    # |value| drawn rounded up to 1, 2 or 5 × 10ⁿ
    ymax_l = maximum(abs, vcat([1e3 .* vec(ZCQD[r, :]) for r in rows[1]]..., [1e3 * ZQM[r] for r in rows[1]]))
    if ylim_top === nothing
        dec    = 10.0^floor(log10(ymax_l))
        ylim_l = dec * first(filter(m -> m * dec >= ymax_l, [1, 2, 5, 10]))
    else
        ylim_l = ylim_top
    end
    ylims!(ax_l, -ylim_l, ylim_l)
    axislegend(ax_l; position = :rc)          # inside, right edge, at mid-height (z = 0)

    # ---- panel 2: log y; range from the data actually drawn (CQD > 0 and |QM|):
    #      ×0.5 below, ×4 above so the upper-left legend does not cover the curves
    vals_a = filter(v -> isfinite(v) && v > 0,
                    vcat([vec(ZCQD[r, :]) for r in rows[2]]..., [abs(ZQM[r]) for r in rows[2]]))
    ya_lo, ya_hi = 0.5 * minimum(vals_a), 4.0 * maximum(vals_a)
    ax_a = Axis(fig[2, 1]; xkw..., LOGY..., ylabel = L"Peak position $(\mathrm{mm})$",
        yticks = decade_ticks(10.0 .^ (floor(Int, log10(ya_lo)):ceil(Int, log10(ya_hi)))))
    for (r, c) in zip(rows[2], cols[2])
        lines!(ax_a, kx, logsafe(ZCQD[r, :]); color = c, linewidth = 2, label = "CQD $(mA(r)) mA")
        hlines!(ax_a, abs(ZQM[r]); color = c, linewidth = 1.5, linestyle = :dash, label = "QM")
    end
    ylims!(ax_a, ya_lo, ya_hi)
    axislegend(ax_a; position = :lt, nbanks = 4)

    # ---- panel 3: log y ----
    ax_b = Axis(fig[3, 1]; xkw..., LOGY..., ylabel = L"Peak position $(\mathrm{mm})$",
        yticks = decade_ticks([1e-1, 1.0]),
        xlabel = L"$k_{i} \quad (\,\times 10^{-6})$")
    for (r, c) in zip(rows[3], cols[3])
        lines!(ax_b, kx, logsafe(ZCQD[r, :]); color = c, linewidth = 2, label = "CQD $(mA(r)) mA")
        hlines!(ax_b, abs(ZQM[r]); color = c, linewidth = 1.5, linestyle = :dash, label = "QM")
    end
    ylims!(ax_b, 5e-1, 3)
    # lower right is empty: at large kᵢ the curves sit at the top
    axislegend(ax_b; position = :rb, nbanks = 4)

    # shared x axis: identical kᵢ range, labels only at the bottom, panels close together
    linkxaxes!(ax_l, ax_a, ax_b)
    for a in (ax_l, ax_a)
        hidexdecorations!(a; grid = false, minorgrid = false, ticks = false, minorticks = false)
    end
    rowgap!(fig.layout, 6)
    return fig
end
 

# =============================================================================
# 0c) Goodness-of-fit tools (used on the scattered points, section 7)
# =============================================================================
 
"""
    FitStats

Container for the log10-space goodness-of-fit metrics returned by
`goodness_of_fit`: `logMSE`, `logRMSE`, `R2_log`, `chi2_log`, `chi2_red`
(reduced χ²), `p_chi2` (χ² tail p-value), `AIC`, `BIC` and `NMAD`
(normalised median absolute deviation of the residuals).
"""
struct FitStats
    logMSE::Float64
    logRMSE::Float64
    R2_log::Float64
    chi2_log::Float64
    chi2_red::Float64
    p_chi2::Float64
    AIC::Float64
    BIC::Float64
    NMAD::Float64
end

"""
    goodness_of_fit(x, y, ypred; σ=nothing, k=0)

Evaluate how well model predictions `ypred` match observations `y` (over
support `x`), working in **log10** space (as everywhere in this script) where
the SG curves are roughly power-law: `r = log10(ypred) − log10(y)`. `k` is the
number of fitted model parameters (used for the degrees of freedom and by
AIC/BIC). Residual sign convention: model − data.

Always returns `logMSE`, `logRMSE`, `R2_log` and the robust scatter `NMAD`.
When per-point uncertainties `σ` are given they are propagated to log10 space
(`σ_log ≈ σ/(y ln10)`) and the χ² statistic, reduced χ² (`χ²/(N−k)`), χ²
p-value and χ²-based AIC/BIC are computed (these do not depend on the log base);
otherwise those are `NaN` and AIC/BIC fall back to a `logMSE`-based surrogate.

Returns a `FitStats`.
"""
function goodness_of_fit(x, y, ypred; σ = nothing, k::Int = 0)
    @assert length(x) == length(y) == length(ypred)
    N = length(y)

    logy    = log10.(y)
    logpred = log10.(ypred)
    r       = logpred .- logy

    logMSE  = mean(r .^ 2)
    logRMSE = sqrt(logMSE)
    R2_log  = 1 - sum(r .^ 2) / sum((logy .- mean(logy)) .^ 2)
    NMAD    = 1.4826 * median(abs.(r))

    if isnothing(σ)
        chi2_log = NaN; chi2_red = NaN; p_chi2 = NaN
        AIC = 2k + N * log(logMSE)          # logMSE as variance surrogate
        BIC = k * log(N) + N * log(logMSE)
    else
        @assert length(σ) == N
        σlog     = σ ./ (y .* log(10.0))    # δ(log10 y) ≈ σ/(y ln10)
        chi2_log = sum((r ./ σlog) .^ 2)
        dof      = max(N - k, 1)
        chi2_red = chi2_log / dof
        p_chi2   = ccdf(Chisq(dof), chi2_log)
        AIC = 2k + chi2_log                 # Gaussian likelihood, up to a constant
        BIC = k * log(N) + chi2_log
    end

    return FitStats(logMSE, logRMSE, R2_log, chi2_log, chi2_red, p_chi2, AIC, BIC, NMAD)
end
 
# =============================================================================
# 0d) Console styling helpers
#
# Plain ANSI escape codes wrapped around a string, so that parts of an `@info`
# / `println` message stand out in the terminal (REPL, VS Code, Windows
# Terminal all support them). No package dependency; the codes are written
# verbatim if the log is redirected to a file, which is harmless but visible.
# For richer styling (256 colours, backgrounds) `PrettyTables.Crayons` is
# already available: `c = crayon"yellow bold"; "$(c)text$(inv(c))"`.
# =============================================================================

"""
    print_table(M; kw...)
    print_table(io, M; kw...)

`pretty_table` with the common look of every table in this script: yellow column
labels, blue rounded border, red title. All other keywords (`title`,
`column_labels`, `formatters`, `alignment`, `highlighters`, …) are passed on and
may also override the defaults. The `io` form (e.g. a text file) is written
without colours.
"""
const TABLE_STYLE  = TextTableStyle(first_line_column_label = crayon"yellow bold",
                                    table_border = crayon"blue bold",
                                    column_label = crayon"yellow bold",
                                    title = crayon"bold red")
const TABLE_FORMAT = TextTableFormat(borders = text_table_borders__unicode_rounded)
print_table(M; kw...)          = pretty_table(M; style = TABLE_STYLE, table_format = TABLE_FORMAT, kw...)
print_table(io::IO, M; kw...)  = pretty_table(io, M; table_format = TABLE_FORMAT, kw...)

"""
    _ANSI

ANSI escape sequences keyed by style name. Colours: `:red`, `:green`,
`:yellow`, `:blue`, `:magenta`, `:cyan`, `:white`; attributes: `:bold`,
`:underline`. `"\\e[0m"` (used by `cstr`) resets every style.
"""
const _ANSI = Dict(
    :red => "\e[31m", :green => "\e[32m", :yellow => "\e[33m", :blue => "\e[34m",
    :magenta => "\e[35m", :cyan => "\e[36m", :white => "\e[37m",
    :bold => "\e[1m", :underline => "\e[4m",
)

"""
    cstr(s, styles...)

Return `string(s)` wrapped in the ANSI codes of the given `styles` (symbols
from `_ANSI`, applied together) and followed by a reset, so it prints in
colour/bold when interpolated into `@info`, `@warn`, `println`, …

# Examples
```julia
@info "kᵢ range: " * cstr("(1.0 – 4.1)×10⁻⁶", :yellow, :bold)
@info cstr("Selected configuration: nz = ", :cyan) * cstr(NZ_FIXED, :yellow, :bold)
```
"""
cstr(s, styles::Symbol...) = join(_ANSI[k] for k in styles) * string(s) * "\e[0m"

"""
    section(label, title)

Print a coloured banner marking the start of a script section, with the
elapsed time since `T_START`, so the REPL output can be navigated when the
script is run top-to-bottom. `label` is the section number ("4"), `title` its
name (the same text as the comment banner above the call).
"""
function section(label, title)
    elapsed = Dates.canonicalize(round(Dates.now() - T_START, Dates.Second))
    line = "═"^96
    println("\n", cstr(line, :blue, :bold))
    println(cstr("  $(label))  $(title)", :blue, :bold),
            cstr("   [t = $(elapsed)]", :blue))
    println(cstr(line, :blue, :bold))
end

"""
    list_jld2_entries(path; io = stdout, show_type = true)

Print the full tree of groups and datasets stored in the JLD2 file `path`
(names only, no values) as a quick reference of *what* is in the archive and
*where* to find it. Groups are printed in bold blue, datasets in green; with
`show_type = true` each dataset is annotated with its element type and, for
arrays, its size (e.g. `Vector{Float64} (47)`), so the layout can be checked
without loading anything into the workspace.

Works on any JLD2 file, not only the run archive, e.g.

    list_jld2_entries(archive_path)
    list_jld2_entries(raw"F:\\...\\SG_ki_scale_results.jld2"; show_type = false)

Returns the vector of full dataset paths (e.g. `"fit/cqd/ki"`), which can be
used directly as keys: `jldopen(path) do f; f["fit/cqd/ki"]; end`.
"""
function list_jld2_entries(path::AbstractString; io::IO = stdout, show_type::Bool = true)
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


"""
    loglog_slope(I, z, σz)

dz/dI at the points `(I, z)` from a weighted cubic smoothing spline of
`log z` vs `log I` (weights `z/σz`, smoothing `s = n`). Repeated currents are
merged first (weighted mean), since Dierckx needs strictly increasing x.
"""
function loglog_slope(I, z, σz)
    # merge repeated currents
    groups = Vector{Vector{Int}}()
    for i in eachindex(I)
        if !isempty(groups) && isapprox(I[i], I[last(groups)[1]]; rtol = 1e-9, atol = 1e-12)
            push!(last(groups), i)
        else
            push!(groups, [i])
        end
    end
    lx = [mean(log.(I[g])) for g in groups]
    w  = [(z[g] ./ σz[g]) .^ 2 for g in groups]
    ly = [sum(w[k] .* log.(z[g])) / sum(w[k]) for (k, g) in enumerate(groups)]
    wk = [sqrt(sum(wi)) for wi in w]
    k  = min(3, length(lx) - 1)
    spl = Spline1D(lx, ly; w = wk ./ mean(wk), k = k, s = float(length(lx)), bc = "extrapolate")
    return z ./ I .* derivative(spl, log.(I); nu = 1)       # dz/dI = (z/I)·dln z/dln I
end


##################################################################################################
#  1) SIMULATION GRIDS
section("1", "SIMULATION GRIDS — QM table, CQD table, analysis configuration")
##################################################################################################

# -----------------------------------------------------------------------------
# Simulated coil currents (A) — common to the QM and CQD tables; non-uniform.
# -----------------------------------------------------------------------------
Icoils = [0.00,
        0.001,0.002,0.003,0.004,0.005,0.006,0.007,0.008,0.009,
        0.010,0.015,0.020,0.025,0.030,0.035,0.040,0.045,0.050,
        0.055,0.060,0.065,0.070,0.075,0.080,0.085,0.090,0.095,
        0.100,0.150,0.200,0.250,0.300,0.350,0.400,0.450,0.500,0.550,
        0.600,0.650,0.700,0.750,0.800,0.850,0.900,0.950,1.00
];
nI = length(Icoils);

"""
    load_tables(dir) -> NamedTuple

Sections 1–2 for one directory: its QM and CQD tables (from the table run, TABLE_INFO),
the QM spline zqm, the CQD matrix z_up_ki and the 2D interpolant ki_itp, plus the
fig_ki_slices / fig_fit_surface figures in RUN_OUTDIR/<dir>/tables/.
"""
function load_tables(dir::AbstractString)
    println("\n", cstr("▶  TABLES for $(dir)", :magenta, :bold))
    table_qm_path, table_cqd_path, σW_FIXED = TABLE_INFO[dir].qm, TABLE_INFO[dir].cqd, TABLE_INFO[dir].σw
    @info "Tables of $(dir)" table_qm_path table_cqd_path σW_FIXED σ_b_source = TABLE_INFO[dir].source

# -----------------------------------------------------------------------------
# QM table: dictionary keyed by (nz_bins, gaussian_width_mm, λ0_raw); each entry
# holds the screen-profile analysis for all currents in `Icoils`.
# -----------------------------------------------------------------------------
JLD2_MyTools.summarize_meta_qm_jld2(table_qm_path)
qm_meta = JLD2_MyTools.list_keys_jld_qm(table_qm_path);
@info "QM table" n_keys = length(qm_meta.keys) nz = qm_meta.nz σw = qm_meta.σw λ0 = qm_meta.λ0
 
# -----------------------------------------------------------------------------
# CQD table: JLD2 group hierarchy /<branch>/ki=…/nz=…/gw=…/lam=… plus a `meta`
# group. `list_keys_jld_cqd` walks the hierarchy once, so the parameter lists
# below reflect what the file actually contains (not only what `meta` declares).
#   ki : induction coefficients in micro-units (×10⁻⁶ is applied in labels only)
#   nz : z-bins, σw : Gaussian smoothing width (mm), λ0 : raw smoothing,
#   λs : spline smoothing (present in `meta` only)
# -----------------------------------------------------------------------------
cqd_info = JLD2_MyTools.list_keys_jld_cqd(table_cqd_path);
# kᵢ is kept at full precision: it is used to build the table keys (make_keypath_cqd
# formats it with %.12g), as interpolation nodes and on a log axis — rounding could
# miss a key or turn a small kᵢ into 0. Round only for display.
cqd_meta = OrderedDict{Symbol,Any}(
    :ki => collect(Float64, cqd_info.ki),
    :nz => cqd_info.nz,
    :σw => round.(cqd_info.σw, digits=3),
    :λ0 => round.(cqd_info.λ0, digits=3),
    :λs => haskey(cqd_info.meta, "meta/λ0_spline") ?
           round.(cqd_info.meta["meta/λ0_spline"], digits=3) : nothing,
);
n_ki = length(cqd_meta[:ki]);


ki_lo, ki_hi = cqd_meta[:ki][KI_START], cqd_meta[:ki][KI_STOP];
@info cstr("kᵢ search bracket for the fit (2D interpolant range): ", :cyan) *
      cstr("$(ki_lo)×10⁻⁶", :yellow, :bold) * cstr(" ≤ kᵢ ≤ ", :yellow) * cstr("$(ki_hi)×10⁻⁶", :yellow, :bold) *
      cstr("   (grid indices $(KI_START):$(KI_STOP), $(KI_STOP - KI_START + 1) of $(n_ki) kᵢ values)", :cyan)

# -----------------------------------------------------------------------------
# Analysis configuration: must exist in BOTH tables
# -----------------------------------------------------------------------------
meta_nz = Int.(intersect(qm_meta.nz, cqd_meta[:nz]));
meta_σw = intersect(qm_meta.σw, cqd_meta[:σw]);
meta_λ0 = intersect(qm_meta.λ0, cqd_meta[:λ0]);
@info "Common parameter grid" meta_nz meta_σw meta_λ0
@info "Selected configuration" nx_bins=NX_FIXED nz_bins=NZ_FIXED gw=σW_FIXED λ0_raw=λ0_FIXED λ0_spline=λ0_SPLINE
 
@assert NZ_FIXED in meta_nz "NZ_FIXED = $NZ_FIXED not in common nz set: $meta_nz"
@assert σW_FIXED in meta_σw "σW_FIXED = $σW_FIXED not in common gw set: $meta_σw"
@assert λ0_FIXED in meta_λ0 "λ0_FIXED = $λ0_FIXED not in common λ0 set: $meta_λ0"
missing_ki = [ki for ki in cqd_info.ki if (:up, ki, NZ_FIXED, σW_FIXED, λ0_FIXED) ∉ cqd_info.keys]
@assert isempty(missing_ki) "CQD file lacks ki = $missing_ki for the selected configuration"
 

# -----------------------------------------------------------------------------
# QM reference curve z_max(I) → cubic spline zqm(I)  (mm)
# -----------------------------------------------------------------------------
data_qm = jldopen(table_qm_path, "r") do file
    JLD2_MyTools.rehash_loaded(file[JLD2_MyTools.make_keypath_qm(NZ_FIXED, σW_FIXED, λ0_FIXED)])
end;
Ic_QM   = [data_qm[i][:Icoil] for i in eachindex(data_qm)];
zmax_QM = [data_qm[i][:z_max_smooth_spline_mm] for i in eachindex(data_qm)];
zqm     = Spline1D(Ic_QM, zmax_QM, k=3);


# -----------------------------------------------------------------------------
# CQD matrix z_up_ki[j, i] = z_max(Icoils[j], ki[i])  (mm), size nI × n_ki
# -----------------------------------------------------------------------------
z_up_ki = Matrix{Float64}(undef, nI, n_ki);
for (i, ki) in enumerate(cqd_meta[:ki])
    println("\t($(@sprintf("%03d", i))/$(n_ki)) loading ki=$(@sprintf("%2.1e", 1e-6*ki))")
    data_up = jldopen(table_cqd_path, "r") do file
        JLD2_MyTools.rehash_loaded(file[JLD2_MyTools.make_keypath_cqd(:up, ki, NZ_FIXED, σW_FIXED, λ0_FIXED)])
    end
    z_up_ki[:, i] = [data_up[l][:z_max_smooth_spline_mm] for l in 1:nI]
end



    # ---- 2) THE (I, kᵢ) INTERPOLANT AND THE TABLE FIGURES (saved in RUN_OUTDIR/<dir>/tables/) ----
    section("2 [$dir]", "THE (I, kᵢ) INTERPOLANT — fig_ki_slices, fig_fit_surface")
    TABDIR = joinpath(RUN_OUTDIR, dir, "tables"); mkpath(TABDIR)

# -----------------------------------------------------------------------------
# fig_ki_slices — CQD z_max(kᵢ) slices vs QM at selected currents
# -----------------------------------------------------------------------------
# currents (A) of the three panels: I_compared in SETTINGS (f) — top (linear, μm) | middle (log) | bottom (log).
# One colour per current from the :rainbow palette; the reddest goes to the top panel.
fig = plot_cqd_vs_qm(z_up_ki, zmax_QM, Icoils, cqd_meta[:ki], I_compared);
save_fig(fig, joinpath(TABDIR, "fig_ki_slices.$(FIG_EXT)"))




# -----------------------------------------------------------------------------
# 2D cubic spline ki_itp(I, kᵢ) → z_max (mm) on the kᵢ sub-range
# KI_START:KI_STOP (exact interpolation, s = 0). Dierckx expects
# Spline2D(x, y, z) with z[i, j] = z(x[i], y[j]), matching z_up_ki's layout.
# -----------------------------------------------------------------------------
ki_bounds = (ki_lo, ki_hi);
@info "kᵢ interpolation range (micro-units)" ki_min = ki_bounds[1] ki_max = ki_bounds[2] n = KI_STOP - KI_START + 1
ki_itp = Spline2D(Icoils, cqd_meta[:ki][KI_START:KI_STOP], z_up_ki[:, KI_START:KI_STOP];
                  kx=3, ky=3, s=0.0);

# -----------------------------------------------------------------------------
# fig_fit_surface — interpolated surface and contour (log10 z)
# -----------------------------------------------------------------------------
# log-spaced currents: the I axes below are logarithmic, so a linear grid would
# give a few very wide cells (vertical bands) at low current
i_surface  = 10 .^ range(-3, 0; length = 301);           # 1 mA … 1 A
ki_surface = range(ki_bounds[1], ki_bounds[2]; length = 301);
Z = [ki_itp(x, y) for y in ki_surface, x in i_surface];
 
logZ    = log10.(max.(abs.(Z), 1e-12));            # clamp away from log10(0)
lo, hi  = floor(minimum(logZ)), ceil(maximum(logZ));
decades = collect(lo:1:hi);
# fixed colour range of fig_fit_surface (mm): values outside it take the end colours
# Z_CRANGE (fixed colour range, mm; values outside take the end colours) is set in SETTINGS (f)
crange     = log10.(Z_CRANGE);
cbar_vals  = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0];

# Makie wants z[i, j] at (x[i], y[j]); Z is indexed [kᵢ, I] → transpose
fit_figs = Figure(size = (1200, 1400));
ax_surf = Axis3(fit_figs[1, 1:2];
    title = "Fitting surface", titlesize = 18,
    xlabelsize = 22, ylabelsize = 22, zlabelsize = 22, xticklabelsize = 16, yticklabelsize = 16, zticklabelsize = 16,
    xlabel = "SG current (A)", ylabel = L"$k_{i}\times 10^{-6}$", zlabel = L"Peak position $(\mathrm{mm})$",
    xticks = (log10.([1e-3, 1e-2, 1e-1, 1.0]), [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]),
    zticks = (log10.([1e-3, 1e-2, 1e-1, 1.0, 10.0]), [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}", L"10^{1}"]),
    azimuth = 1.30π, elevation = deg2rad(25),
    xgridcolor = (:black, 0.15), ygridcolor = (:black, 0.15), zgridcolor = (:black, 0.15));
surface!(ax_surf, log10.(i_surface), ki_surface, permutedims(logZ); colormap = :viridis, colorrange = crange);
xlims!(ax_surf, log10(8e-4), log10(2.05));
zlims!(ax_surf, log10(2e-4), log10(10.0));

# Lower panel: log10 kᵢ axis from the smallest grid kᵢ up to KI_MAX_PLOT. ki_itp
# only covers the fit bracket (≤ ki_hi), so the panel uses its own plotting-only
# spline over every grid kᵢ ≤ KI_MAX_PLOT, built in (I, log10 kᵢ) because the kᵢ
# grid is log-spaced. The fit itself is unaffected.
# KI_MAX_PLOT (×10⁻⁶, top of the kᵢ axis) is set in SETTINGS (f)
sel_plot    = findall(<=(KI_MAX_PLOT), cqd_meta[:ki]);
itp_plot    = Spline2D(Icoils, log10.(cqd_meta[:ki][sel_plot]), z_up_ki[:, sel_plot];
                       kx = 3, ky = 3, s = 0.0);
ki_cont     = 10 .^ range(log10(minimum(cqd_meta[:ki])), log10(KI_MAX_PLOT); length = 301);
logZc       = log10.(max.(abs.([itp_plot(x, log10(y)) for x in i_surface, y in ki_cont]), 1e-12));  # [I, kᵢ]

ax_cont = Axis(fit_figs[2, 1]; LOGX..., LOGY...,
    title = "Fitting contour", titlesize = 18,
    xlabelsize = 22, ylabelsize = 22, xticklabelsize = 17, yticklabelsize = 17,
    xlabel = "SG current (A)", ylabel = L"$k_{i}\times 10^{-6}$",
    xticks = decade_ticks([1e-3, 1e-2, 1e-1, 1.0]),
    yticks = decade_ticks(10.0 .^ (floor(Int, log10(minimum(ki_cont))):round(Int, log10(KI_MAX_PLOT)))),
    xgridvisible = false, ygridvisible = false, xminorgridvisible = false, yminorgridvisible = false);
# smooth heatmap (301 × 301 cells, no seams in the Cairo output) plus white
# labelled iso-lines at 1, 2, 5 × 10ⁿ mm: z can be read off directly, and the
# tilt of the lines shows where z depends on kᵢ
cf = heatmap!(ax_cont, collect(i_surface), ki_cont, logZc;
    colormap = :viridis, colorrange = crange);
decades_c  = floor(minimum(logZc)):ceil(maximum(logZc));
iso_levels = sort(vec([log10(m * 10.0^d) for d in decades_c, m in (1, 2, 5)]));
iso_levels = filter(l -> minimum(logZc) < l < maximum(logZc), iso_levels);
contour!(ax_cont, collect(i_surface), ki_cont, logZc;
    levels = iso_levels, color = :white, linewidth = 1.0,
    labels = true, labelsize = 15, labelfont = :bold, labelcolor = :white,
    labelformatter = l -> string(round(10^l, sigdigits = 1)));
xlims!(ax_cont, extrema(i_surface)...);           # no empty strips beside the heatmap
ylims!(ax_cont, extrema(ki_cont)...);
Colorbar(fit_figs[2, 2], cf; labelsize = 22, ticklabelsize = 16,
    ticks = (log10.(cbar_vals), string.(cbar_vals)), minorticksvisible = false,
    label = L"$ z \ \mathrm{(mm)}$");
rowsize!(fit_figs.layout, 1, Relative(0.55));
save_fig(fit_figs, joinpath(TABDIR, "fig_fit_surface.$(FIG_EXT)"))

    return (; table_qm_path, table_cqd_path, σW_FIXED, qm_meta, cqd_info, cqd_meta, n_ki, ki_lo, ki_hi,
              meta_nz, meta_σw, meta_λ0, data_qm, Ic_QM, zmax_QM, zqm, z_up_ki, ki_bounds, ki_itp)
end

# Tables of every directory, loaded once (sections 1–2 for each), and a switch that makes
# one directory's tables the "current" globals used by analyze_directory and the exports.
const TABLES = OrderedDict{String,NamedTuple}()
for dir in DATA_DIRECTORIES
    haskey(TABLE_INFO, dir) || continue
    TABLES[dir] = load_tables(dir)
end
"Make the tables of `dir` the current ones (globals zqm, ki_itp, z_up_ki, σW_FIXED, …)."
function use_tables!(dir::AbstractString)
    t = TABLES[dir]
    global table_qm_path, table_cqd_path, σW_FIXED = t.table_qm_path, t.table_cqd_path, t.σW_FIXED
    global qm_meta, cqd_info, cqd_meta, n_ki, ki_lo, ki_hi = t.qm_meta, t.cqd_info, t.cqd_meta, t.n_ki, t.ki_lo, t.ki_hi
    global meta_nz, meta_σw, meta_λ0 = t.meta_nz, t.meta_σw, t.meta_λ0
    global data_qm, Ic_QM, zmax_QM, zqm, z_up_ki = t.data_qm, t.Ic_QM, t.zmax_QM, t.zqm, t.z_up_ki
    global ki_bounds, ki_itp = t.ki_bounds, t.ki_itp
    return t
end

# -----------------------------------------------------------------------------
# Calibrated models (mm) — the one place where the model formula is written:
#     z_model(I) = s · (z_init + m(I))        m = zqm(I)  or  ki_itp(I, kᵢ)
# I may be a number or a vector; kᵢ in units of 10⁻⁶, z_init in mm.
# zqm and ki_itp are those of the directory selected with use_tables!(dir).
# -----------------------------------------------------------------------------
model_qm(I, zi, s)      = s .* (zi .+ zqm.(I))
model_cqd(I, ki, zi, s) = s .* (zi .+ ki_itp.(I, Ref(ki)))



##################################################################################################
#  PER-DIRECTORY ANALYSIS (sections 3–A)
#
#  `analyze_directory(DATA_DIR)` runs, for one experimental directory, the whole
#  chain of the single-directory analysis: load z(I) from the summary JLD2,
#  fig001, tail-convergence study (fig002), final fits, diagnostics
#  (fig003–fig005), CSV tables and the run archive, all written to
#  RUN_OUTDIR/<DATA_DIR>/. Uses the globals of sections 0–2 (zqm, ki_itp,
#  cqd_meta, …). Returns one NamedTuple row of results for the combined table.
##################################################################################################
function analyze_directory(DATA_DIR::AbstractString)
    local OUTDIR = joinpath(RUN_OUTDIR, DATA_DIR)
    isdir(OUTDIR) || mkpath(OUTDIR)
    experiment_path = summary_path(DATA_DIR)
    @assert isfile(experiment_path) "Experimental summary not found: $experiment_path"
    # z_init bracket of this directory (ZINIT_BOUNDS_DIR, falling back to ZINIT_BOUNDS)
    local ZB = zinit_bounds(DATA_DIR)
    local ZINIT_FIT_BOUNDS = FIT_ZINIT ? ZB : nothing
    FIT_ZINIT && @info cstr("z_init bracket for $(DATA_DIR): ", :cyan) *
        cstr(@sprintf("[%.2f, %.2f] μm", 1e3 * ZB[1], 1e3 * ZB[2]), :yellow, :bold) *
        cstr(haskey(ZINIT_BOUNDS_DIR, DATA_DIR) ? "  (ZINIT_BOUNDS_DIR)" : "  (default ZINIT_BOUNDS)", :cyan)


    ##################################################################################################
    #  3) EXPERIMENTAL DATA (single directory, summary JLD2) — and fig001
    ##################################################################################################
    # The entry "<DATA_DIR>/nz=<NZ_EXP>/λ0=<λ0_EXP>" of the summary file holds, for
    # every measured current, the raw F=1 / F=2 peak positions (camera frame) with
    # their errors, the currents and their physical uncertainties. They are turned
    # into the F=1 deflection table `data` = [I, δI, z, δz] (see header, steps 1–5).
    section("3", "[$(DATA_DIR)] EXPERIMENTAL DATA — $(DATA_DIR) summary, nz = $(NZ_EXP), λ0 = $(λ0_EXP); fig001")
    ##################################################################################################

    JLD2_MyTools.show_exp_summary(experiment_path, DATA_DIR)

    exp_meta = jldopen(experiment_path, "r") do f
        (T_K = f["meta/TemperatureK"], n_I = f["meta/n_Currents"],
         nz = collect(f["meta/nz"]), λ0 = collect(f["meta/λ0"]))
    end
    @info "Experimental summary" file = experiment_path T_K = exp_meta.T_K n_currents = exp_meta.n_I nz = exp_meta.nz λ0 = exp_meta.λ0
    @assert NZ_EXP in exp_meta.nz "NZ_EXP = $NZ_EXP not in the summary file: nz = $(exp_meta.nz)"
    @assert any(x -> isapprox(x, λ0_EXP; atol = 1e-9), exp_meta.λ0) "λ0_EXP = $λ0_EXP not in the summary file: λ0 = $(exp_meta.λ0)"
    (NZ_EXP == NZ_FIXED && isapprox(λ0_EXP, λ0_FIXED; atol = 1e-9)) ||
        @warn "Experimental (nz, λ0) differs from the simulation configuration" exp = (NZ_EXP, λ0_EXP) sim = (NZ_FIXED, λ0_FIXED)

    exp_key   = JLD2_MyTools.make_keypath_exp(DATA_DIR, NZ_EXP, λ0_EXP)
    exp_entry = jldopen(experiment_path, "r") do f
        JLD2_MyTools.rehash_loaded(f[exp_key])
    end;
    @info "Experimental entry loaded" key = exp_key runstamp = get(exp_entry, :RUNSTAMP, "n/a")

    # ---- raw columns --------------------------------------------------------------
    ic_raw   = Float64.(exp_entry[:Currents])            # SG current(A)
    δic_phys = Float64.(exp_entry[:ErrorCurrentsPhys])   # its physical uncertainty (A)
    x1, δx1  = Float64.(exp_entry[PEAK_KEY_F1][1]), Float64.(exp_entry[PEAK_KEY_F1][2])
    x2, δx2  = Float64.(exp_entry[PEAK_KEY_F2][1]), Float64.(exp_entry[PEAK_KEY_F2][2])
    @assert length(ic_raw) == length(δic_phys) == length(x1) == length(x2) "Length mismatch in $exp_key"

    # ---- 1. peak positions in mm (magnification of the directory) -----------------
    M, δM = MyExperimentalAnalysis.mag_factor(DATA_DIR)
    zf1   = x1 ./ M
    δzf1  = sqrt.((δx1 ./ M) .^ 2 .+ (x1 .* δM ./ M^2) .^ 2)
    zf2   = x2 ./ M
    δzf2  = sqrt.((δx2 ./ M) .^ 2 .+ (x2 .* δM ./ M^2) .^ 2)

    # ---- 2. origin z0 from the zero-current repeats (as in SG2026Q2_experiment_summary.jl)
    # At I = 0 the F=1 and F=2 peaks coincide, so the midpoint of each repeat is the
    # undeflected beam position:
    #   (a) select the repeats at I = 0 (fall back to the lowest current, with a
    #       warning, if a directory has no zero-current point);
    #   (b) midpoint of each repeat   c_k = (z_F1,k + z_F2,k)/2,
    #       error                     δc_k = √(δz_F1,k² + δz_F2,k²)/2   (peak + magnification errors);
    #   (c) origin                    z0 = mean(c_k);
    #   (d) its error = the LARGER of
    #         propagated  √(Σ δc_k²)/n     (the SG2026Q2_experiment_summary.jl definition)
    #         scatter     std(c_k)/√n      (spread of the repeats, n ≥ 2)
    #       so that repeats scattering more than their own errors are not underestimated.
    # The summary file's `centroid_fw_mm` is NOT used: it averages the midpoint over
    # I ≥ 20 mA (weighted toward the highest currents), a different definition.
    rep_idx = findall(x -> abs(x) < 1e-9, ic_raw)                                # (a)
    I_ref   = 0.0
    if isempty(rep_idx)
        I_ref   = minimum(ic_raw)
        rep_idx = findall(x -> isapprox(x, I_ref; atol = 1e-9), ic_raw)
        @warn "No zero-current measurement in $(DATA_DIR): origin taken from the lowest current" I_ref n = length(rep_idx)
    end
    n_rep        = length(rep_idx)
    centroid     = (zf1 .+ zf2) ./ 2                                            # (b)
    err_centroid = sqrt.(δzf1 .^ 2 .+ δzf2 .^ 2) ./ 2
    z0           = mean(centroid[rep_idx])                                      # (c)
    δz0_prop     = sqrt(sum(abs2, err_centroid[rep_idx])) / n_rep               # (d)
    δz0_scat     = n_rep > 1 ? std(centroid[rep_idx]) / sqrt(n_rep) : NaN
    δz0, z0_err_method = (n_rep > 1 && δz0_scat > δz0_prop) ?
        (δz0_scat, @sprintf("scatter std/√n of the %d repeats (> propagated %.5f mm)", n_rep, δz0_prop)) :
        (δz0_prop, n_rep > 1 ?
            @sprintf("propagated peak + magnification errors, √(Σδ²)/n of %d repeats (≥ scatter %.5f mm)", n_rep, δz0_scat) :
            "propagated peak + magnification errors (single point: no scatter estimate)")
    # F1–F2 separation at I_ref: ≈ 0 if the peaks really coincide there
    Δz_ref, δΔz_ref = mean(zf2[rep_idx] .- zf1[rep_idx]), sqrt(sum(δzf1[rep_idx] .^ 2 .+ δzf2[rep_idx] .^ 2)) / n_rep
    @info cstr("Origin in the camera frame (zero-current midpoint): z0 = ", :cyan) *
          cstr(@sprintf("%.5f ± %.5f mm", z0, δz0), :yellow, :bold) *
          cstr("   (M = $(M) ± $(δM); $(n_rep) repeats at I = $(I_ref) A)", :cyan)

    # ---- 3. F=1 deflection (positive for log–log) -------------------------------------
    # δz0 is ONE offset common to every point (fully correlated), not an independent
    # per-point error. With FIT_ZINIT the free z_init absorbs exactly such a rigid shift,
    # so adding δz0 to each point would count it twice (inflated δz at low current →
    # χ²_red, pulls and p-values too optimistic). It is folded in only when z_init ≡ 0.
    zF1_all  = -(zf1 .- z0)
    δzF1_all = FIT_ZINIT ? copy(δzf1) : sqrt.(δzf1 .^ 2 .+ δz0^2)

    # ---- 4. sort, threshold, positivity ------------------------------------------------
    ord  = sortperm(ic_raw)
    I_s, δIphys_s, z_s, δz_s = ic_raw[ord], δic_phys[ord], zF1_all[ord], δzF1_all[ord]

    # ---- 4a. tables of the points NOT used in the fits (printed before the main table)
    # same style as the main table below
    show_points(M, title, labels, units, fmts) = print_table(M;
        alignment     = :c,
        title         = title,
        column_labels = [labels, units],
        formatters    = fmts,
        equal_data_column_widths = true,
        show_row_number_column = true,
        fit_table_in_display_horizontally = false, fit_table_in_display_vertically = false)
    zf1_s, zf2_s = zf1[ord], zf2[ord]

    # (i) zero-current repeats: raw F=1 / F=2 positions, their midpoint, and the
    #     F=1 deflection relative to the origin z0
    i0 = findall(x -> abs(x) < 1e-9, I_s)
    if isempty(i0)
        println(cstr("  No zero-current points in $(DATA_DIR) (lowest current: $(minimum(I_s)) A)", :cyan))
    else
        show_points(hcat(I_s[i0], δIphys_s[i0], zf1_s[i0], zf2_s[i0], (zf1_s[i0] .+ zf2_s[i0]) ./ 2, z_s[i0], δz_s[i0]),
            "ZERO-CURRENT DATA — $(DATA_DIR)  ($(length(i0)) point(s))",
            ["Ic", "δIc (phys)", "z F=1 raw", "z F=2 raw", "midpoint", "z", "δz (pos.)"],
            ["(A)", "(A)", "(mm)", "(mm)", "(mm)", "(mm)", "(mm)"],
            [fmt__printf("%1.5f", 1:2), fmt__printf("%1.5f", 3:7)])
        println("    z F=1/F=2 raw : peak positions in the camera frame / M;  midpoint = (F=1 + F=2)/2")
        println("    z = −(z F=1 raw − z0) : F=1 deflection relative to the origin;  ideally ≈ 0 at I = 0")
        println("    origin z0 = mean of the $(n_rep) midpoints = $(@sprintf("%.5f ± %.5f", z0, δz0)) mm")
        println("      error: ", z0_err_method)
        println("      F=2 − F=1 separation at I = 0: $(@sprintf("%.5f ± %.5f", Δz_ref, δΔz_ref)) mm  (≈ 0 if the peaks coincide)")
    end

    # (ii) currents 0 < I < I_THRESHOLD: measured but discarded from all fits
    ib = findall(x -> 1e-9 <= abs(x) < I_THRESHOLD, I_s)
    if isempty(ib)
        println(cstr("  No points with 0 < I < $(I_THRESHOLD) A in $(DATA_DIR)", :cyan))
    else
        show_points(hcat(I_s[ib], δIphys_s[ib], z_s[ib], δz_s[ib], 100 .* δz_s[ib] ./ abs.(z_s[ib])),
            "DISCARDED DATA (0 < Ic < I_THRESHOLD = $(I_THRESHOLD) A) — $(DATA_DIR)  ($(length(ib)) point(s))",
            ["Ic", "δIc (phys)", "z", "δz (pos.)", "δz/|z|"],
            ["(A)", "(A)", "(mm)", "(mm)", "(%)"],
            [fmt__printf("%1.5f", 1:2), fmt__printf("%1.5f", 3:4), fmt__printf("%1.1f", [5])])
        println("    not used in any fit or goodness-of-fit statistic; δz/|z| shows how poorly")
        println("    resolved the deflection is at these currents (negative z: peak on the wrong side of z0)")
    end

    keep = (I_s .>= I_THRESHOLD) .& isfinite.(z_s) .& (z_s .> 0) .& isfinite.(δz_s)
    n_dropped_pos = count((I_s .>= I_THRESHOLD) .& .!((z_s .> 0) .& isfinite.(z_s)))
    n_dropped_pos > 0 && @warn "$(n_dropped_pos) point(s) above I_THRESHOLD dropped (non-positive or non-finite z)"
    I_s, δIphys_s, z_s, δz_s = I_s[keep], δIphys_s[keep], z_s[keep], δz_s[keep]

    # ---- 5. current uncertainty and propagation into δz -----------------------------
    δI_s = δI_MODE === :frac ? δI_FRAC .* I_s :
           δI_MODE === :phys ? δIphys_s :
           error("δI_MODE must be :frac or :phys, got $δI_MODE")


    dzdI_s   = loglog_slope(I_s, z_s, δz_s)
    δz_total = sqrt.((dzdI_s .* δI_s) .^ 2 .+ δz_s .^ 2)

    data    = hcat(I_s, δI_s, z_s, δz_total);     # [I, δI, z, δz], sorted, I ≥ I_THRESHOLD
    # kept for the final summary figure (all directories together)
    DIR_DATA[String(DATA_DIR)] = (I = copy(I_s), δI = copy(δI_s), z = copy(z_s), δz = copy(δz_total))
    N_data  = size(data, 1);
    I_scan  = logspace10(I_THRESHOLD, 1.00; n = 801);

    print_table(hcat(data, δz_s, dzdI_s);
        alignment     = :c,
        title         = "EXPERIMENTAL DATA — $(DATA_DIR), nz = $(NZ_EXP), λ0 = $(λ0_EXP)  (δI mode: $(δI_MODE))",
        column_labels = [["Ic", "δIc", "z", "δz total", "δz (pos.)", "dz/dI"],
                         ["(A)", "(A)", "(mm)", "(mm)", "(mm)", "(mm/A)"]],
        formatters    = [fmt__printf("%1.5f", 1:2), fmt__printf("%1.4f", 3:5), fmt__printf("%1.3f", [6])],
        equal_data_column_widths = true,
        show_row_number_column = true)
    # brief legend of the table above
    δI_note = δI_MODE === :frac ? "δI = $(δI_FRAC) × Ic (fixed fraction, δI_MODE = :frac)" :
                                  "δI = ErrorCurrentsPhys from the summary file (δI_MODE = :phys)"
    println(cstr("  Columns:", :cyan, :bold))
    println("    Ic         coil current; points sorted, Ic ≥ $(I_THRESHOLD) A, non-positive z removed")
    println("    δIc        current uncertainty: ", δI_note)
    println("    z          F=1 deflection = −(x/M − z0), z0 = mean zero-current midpoint (see table above)")
    println("    δz (pos.)  position error only: peak error ⊕ magnification error",
            FIT_ZINIT ? "  (origin error δz0 not added: z_init absorbs the common offset)" : " ⊕ origin error δz0")
    println("    dz/dI      local slope of z(I) from a weighted log–log smoothing spline")
    println("    δz total   √(δz(pos.)² + (dz/dI · δIc)²)  → used in every fit, error bar, pull and χ²")
    println(cstr("  nz, λ0 in the title: profile-extraction setting of the experiment (NZ_EXP, λ0_EXP)", :cyan))
    @info "Experimental points kept" N = N_data I_range = extrema(data[:, 1]) z_range = extrema(data[:, 3])


    # -----------------------------------------------------------------------------
    # fig001 — CQD family (one curve per kᵢ), QM curve and experiment
    # -----------------------------------------------------------------------------
    color_list = Makie.resample_cmap(:darkrainbow, n_ki);
    fig = Figure(size = (1350, 850));
    ax  = Axis(fig[1, 1]; LOGX..., LOGY...,
        xlabel = "SG current (A)", ylabel = L"Peak position $(\mathrm{mm})$",
        xticks = decade_ticks([1e-3, 1e-2, 1e-1, 1.0]),
        yticks = decade_ticks([1e-3, 1e-2, 1e-1, 1.0]));
    for (i, ki) in enumerate(cqd_meta[:ki])
        mask_cqd = log_mask(Icoils, z_up_ki[:, i])
        lines!(ax, Icoils[mask_cqd], z_up_ki[mask_cqd, i];
            color = color_list[i], linewidth = 1,
            label = L"$k_{i}=%$(round(ki, sigdigits=2))\times 10^{-6}$")
    end
    mask_qm = log_mask(Icoils, zmax_QM);
    lines!(ax, Icoils[mask_qm], zmax_QM[mask_qm]; color = :black, linestyle = :dashdot, linewidth = 2, label = "QM");
    mask_d = log_mask(data[:, 1], data[:, 3]);
    yerr_log!(ax, data[mask_d, 1], data[mask_d, 3], data[mask_d, 4]);
    scatter!(ax, data[mask_d, 1], data[mask_d, 3];
        marker = :circle, markersize = 9, color = :gold, strokecolor = :black, strokewidth = 0.8,
        label = "Experiment $(DATA_DIR)");
    text!(ax, 1e-2, 1;
        text = L"$n_{z} = %$(NZ_FIXED)$ | $\sigma_{\mathrm{conv}}=%$(Int(1e3*σW_FIXED))\mathrm{\mu m}$ | $\lambda_{\mathrm{fit}}=%$(λ0_FIXED)$",
        align = (:center, :center), fontsize = 16);
    Legend(fig[1, 2], ax; nbanks = 2, labelsize = 10, patchsize = (16, 8));
    save_fig(fig, joinpath(OUTDIR, "fig001.$(FIG_EXT)"))




    ##################################################################################################
    #  4) FIT SUBSET, TAIL-CONVERGENCE STUDY
    section("4", "[$(DATA_DIR)] FIT SUBSET, TAIL-CONVERGENCE STUDY (fig002)")
    ##################################################################################################

    # -----------------------------------------------------------------------------
    # Rows of `data` entering the kᵢ loss (FIT_KI_MODE), counted in points:
    #   :full      all points above I_THRESHOLD
    #   :low       first N_FRONT points   (small-deflection regime)
    #   :high      last  N_BACK  points   (asymptotic regime)
    #   :low_high  both windows, mid-current region excluded
    # The calibration tail is chosen separately (N_TAIL) and may overlap.
    # -----------------------------------------------------------------------------
    N_FRONT     = min(N_FRONT_PTS, N_data)   # points in the low-current window
    N_BACK      = min(N_BACK_PTS,  N_data)   # points in the high-current window

    low_range  = 1:N_FRONT;
    high_range = (N_data - N_BACK + 1):N_data;
    @assert last(low_range) ≤ N_data && first(high_range) ≥ 1

    fit_ki_idx = FIT_KI_MODE === :full     ? Colon() :
                 FIT_KI_MODE === :low      ? low_range :
                 FIT_KI_MODE === :high     ? high_range :
                 FIT_KI_MODE === :low_high ? vcat(low_range, high_range) :
                 error("Unknown FIT_KI_MODE = $FIT_KI_MODE")
    data_fitting = data[fit_ki_idx, :];

    # human-readable description of the selected rows: "rows a:b (I = x – y A)"
    fmtI(i) = @sprintf("%.3f", data[i, 1])
    window(r) = "rows $(first(r)):$(last(r)) (I = $(fmtI(first(r))) – $(fmtI(last(r))) A)"
    subset_desc = FIT_KI_MODE === :full     ? "all points above threshold, " * window(1:N_data) :
                  FIT_KI_MODE === :low      ? "the low-current window only, "    * window(low_range) :
                  FIT_KI_MODE === :high     ? "the high-current window only, "   * window(high_range) :
                                              "the low- and high-current windows, " *
                                              window(low_range) * " and " * window(high_range) *
                                              ", mid-current region excluded";

    @info cstr("kᵢ loss evaluated on ", :cyan) * cstr(String(FIT_KI_MODE), :yellow, :bold) *
          cstr(": " * subset_desc, :cyan) *
          cstr("  [$(size(data_fitting, 1)) of $(N_data) points]", :cyan)

    # -----------------------------------------------------------------------------
    # Tail-convergence study
    #
    # For each tail length n_tail in NTAIL_LIST (last n_tail points of `data`):
    #   • CQD : (kᵢ, s_CQD) jointly with `fit_cqd_ki_scale`  (kᵢ loss on data_fitting)
    #   • QM  :  s_QM        with `fit_qm_scale`
    # recorded vs I_min, the lowest current inside the tail. The plateau is the set
    # of tails confined to I_min ≥ I_PLATEAU; the spread of each quantity over the
    # plateau is quoted as a tail-choice systematic σ_sys.
    # -----------------------------------------------------------------------------
    n_plateau_pts = count(data[:, 1] .>= I_PLATEAU)            # points at I ≥ I_PLATEAU
    N_TAIL          = n_plateau_pts   # tail length (points) for the final fits: whole plateau region
    N_TAIL_MAX      = N_data          # longest tail in the convergence scan
    NTAIL_LIST      = 2:1:N_TAIL_MAX
    @assert 2 ≤ N_TAIL ≤ N_data "N_TAIL = $N_TAIL must be between 2 and the $N_data points above I_THRESHOLD"

    nt_lo, nt_hi = first(NTAIL_LIST), last(NTAIL_LIST)
    I_tail_lo    = data[end - nt_hi + 1, 1]     # start of the longest tail
    I_tail_hi    = data[end - nt_lo + 1, 1]     # start of the shortest tail
    I_tail_end   = data[end, 1]                 # every tail ends at the last point

    @info cstr("Tail-convergence scan: ", :cyan) *
          cstr("$(nt_lo) ≤ n_tail ≤ $(nt_hi)", :yellow, :bold) *
          cstr(" points (step $(step(NTAIL_LIST)), $(length(NTAIL_LIST)) tails); tails start between ", :cyan) *
          cstr(@sprintf("%.3f", I_tail_lo), :yellow, :bold) * cstr(" A ", :yellow) * cstr("and ", :cyan) *
          cstr(@sprintf("%.3f", I_tail_hi), :yellow, :bold) *
          cstr(" A ", :yellow) * cstr("and all end at ", :cyan) * cstr(@sprintf("%.3f", I_tail_end), :yellow, :bold) * cstr(" A", :yellow)

    scan_cqd = DataFrame(n_tail = Int[], I_min = Float64[], ki = Float64[], z_init = Float64[],
                         scale = Float64[], tail_rmse = Float64[], r2 = Float64[]);
    scan_qm  = DataFrame(n_tail = Int[], I_min = Float64[],                 z_init = Float64[],
                         scale = Float64[], tail_rmse = Float64[], r2 = Float64[]);
    for nt in NTAIL_LIST
        fc = fit_cqd_ki_scale(data, data_fitting, cqd_meta[:ki], (KI_START, KI_STOP);
                              n_tail = nt, scale_mode = TAIL_SCALE_MODE, zinit_bounds = ZINIT_FIT_BOUNDS)
        fq = fit_qm_scale(data, data_fitting, zqm;
                          n_tail = nt, scale_mode = TAIL_SCALE_MODE, zinit_bounds = ZINIT_FIT_BOUNDS)
        push!(scan_cqd, (nt, fc.tail_range[1], fc.ki, fc.z_init, fc.scale, fc.tail_rmse, fc.r2_coeff))
        push!(scan_qm,  (nt, fq.tail_range[1],        fq.z_init, fq.scale, fq.tail_rmse, fq.r2_coeff))
    end
    CSV.write(joinpath(OUTDIR, "tail_convergence_cqd.csv"), scan_cqd)
    CSV.write(joinpath(OUTDIR, "tail_convergence_qm.csv"),  scan_qm)

    # plateau statistics (centre: median for kᵢ and R², mean for s; spread: std)
    plateau_cqd = scan_cqd[scan_cqd.I_min .>= I_PLATEAU, :]
    plateau_qm  = scan_qm[ scan_qm.I_min  .>= I_PLATEAU, :]
    @assert nrow(plateau_cqd) ≥ 3 "Fewer than 3 scan points have I_min ≥ $I_PLATEAU A; lower I_PLATEAU"

    ki_ref, ki_sys  = median(plateau_cqd.ki),  std(plateau_cqd.ki)
    s_cqd,  s_cqd_σ = mean(plateau_cqd.scale), std(plateau_cqd.scale)
    s_qm,   s_qm_σ  = mean(plateau_qm.scale),  std(plateau_qm.scale)
    r2_cqd, r2_qm   = median(plateau_cqd.r2),  median(plateau_qm.r2)
    zi_cqd, zi_cqd_σ = median(plateau_cqd.z_init), std(plateau_cqd.z_init)   # mm
    zi_qm,  zi_qm_σ  = median(plateau_qm.z_init),  std(plateau_qm.z_init)    # mm

    @info "Tail-choice systematics (plateau: I_min ≥ $(I_PLATEAU) A, n = $(nrow(plateau_cqd)), scale_mode = $(TAIL_SCALE_MODE))" #=
        =# ki_CQD = (ki_ref, ki_sys) z_init_CQD_mm = (zi_cqd, zi_cqd_σ) s_CQD = (s_cqd, s_cqd_σ) #=
        =# z_init_QM_mm = (zi_qm, zi_qm_σ) s_QM = (s_qm, s_qm_σ) #=
        =# R2_CQD = r2_cqd R2_QM = r2_qm ki_scale_cov = cov(plateau_cqd.ki, plateau_cqd.scale)

    # fig002 — kᵢ (CQD) | s (CQD & QM) | R² (CQD & QM), shared x
    xlab = L"Lowest current in the calibration tail $I_{\min}$ (A)";
    # marker + line series: white-filled markers stroked in the line colour
    sl!(ax, x, y, c; marker = :circle, linestyle = :solid, label = nothing) =
        scatterlines!(ax, x, y; color = c, linestyle, linewidth = 1.5, label,
                      marker, markersize = 8, markercolor = :white, strokecolor = c, strokewidth = 0.8)
    mark_plateau!(ax) = vlines!(ax, I_PLATEAU; color = :gray, linestyle = :dot, linewidth = 1)

    fig = Figure(size = (950, 1250));
    Label(fig[0, 1], L"Convergence of $k_{i}$, $s$, $z_{\mathrm{init}}$ vs calibration-tail length ($%$(TAIL_SCALE_MODE)$ scale)";
          fontsize = 17, tellwidth = false)

    p_ki = Axis(fig[1, 1]; ylabel = L"$k_{i}\ \left(\times 10^{-6}\right)$")
    hspan!(p_ki, ki_ref - ki_sys, ki_ref + ki_sys; color = (:blue, 0.15))
    hlines!(p_ki, ki_ref; color = :blue, linestyle = :dash, linewidth = 1)
    mark_plateau!(p_ki)
    sl!(p_ki, scan_cqd.I_min, scan_cqd.ki, :blue;
        label = L"CQD: $k_{i} \pm \sigma_{\mathrm{sys}} = %$(fmt(ki_ref,4)) \pm %$(fmt(ki_sys,1))$")
    axislegend(p_ki; position = :lb, labelsize = 13)

    p_s = Axis(fig[2, 1]; ylabel = L"scale $s$ ($s\,$model$ \approx$ data)")
    hspan!(p_s, s_cqd - s_cqd_σ, s_cqd + s_cqd_σ; color = (:red, 0.15))
    hlines!(p_s, s_cqd; color = :red, linestyle = :dash, linewidth = 1)
    hspan!(p_s, s_qm - s_qm_σ, s_qm + s_qm_σ; color = (:purple, 0.15))
    hlines!(p_s, s_qm; color = :purple, linestyle = :dash, linewidth = 1)
    mark_plateau!(p_s)
    sl!(p_s, scan_cqd.I_min, scan_cqd.scale, :red;
        label = L"CQD: $\bar{s} \pm \sigma_{\mathrm{sys}} = %$(fmt(s_cqd,4)) \pm %$(fmt(s_cqd_σ,1))$")
    sl!(p_s, scan_qm.I_min, scan_qm.scale, :purple; marker = :diamond, linestyle = :dashdot,
        label = L"QM: $\bar{s} \pm \sigma_{\mathrm{sys}} = %$(fmt(s_qm,4)) \pm %$(fmt(s_qm_σ,1))$")
    axislegend(p_s; position = :lc, labelsize = 13)

    # z_init (μm) of both models vs tail length
    p_zi = Axis(fig[3, 1]; ylabel = L"$z_{\mathrm{init}}$ ($\mathrm{\mu m}$)")
    hlines!(p_zi, 0.0; color = :black, linestyle = :dash, linewidth = 1)
    mark_plateau!(p_zi)
    sl!(p_zi, scan_cqd.I_min, 1e3 .* scan_cqd.z_init, :red;
        label = L"CQD: $z_{\mathrm{init}} = %$(fmt(1e3*zi_cqd,3)) \pm %$(fmt(1e3*zi_cqd_σ,1))\ \mathrm{\mu m}$")
    sl!(p_zi, scan_qm.I_min, 1e3 .* scan_qm.z_init, :purple; marker = :diamond, linestyle = :dashdot,
        label = L"QM: $z_{\mathrm{init}} = %$(fmt(1e3*zi_qm,3)) \pm %$(fmt(1e3*zi_qm_σ,1))\ \mathrm{\mu m}$")
    axislegend(p_zi; position = :rt, labelsize = 13)

    p_r2 = Axis(fig[4, 1]; ylabel = L"$R^{2}$ (full data, calibrated model)", xlabel = xlab)
    mark_plateau!(p_r2)
    sl!(p_r2, scan_cqd.I_min, scan_cqd.r2, :red;
        label = L"CQD: $\langle R^{2}\rangle = %$(fmt(r2_cqd,5))$")
    sl!(p_r2, scan_qm.I_min, scan_qm.r2, :purple; marker = :diamond, linestyle = :dashdot,
        label = L"QM: $\langle R^{2}\rangle = %$(fmt(r2_qm,5))$")
    axislegend(p_r2; position = :lb, labelsize = 13)

    linkxaxes!(p_ki, p_s, p_zi, p_r2)
    foreach(a -> hidexdecorations!(a; grid = false, minorgrid = false, ticks = false, minorticks = false), (p_ki, p_s, p_zi))
    rowgap!(fig.layout, 6)
    save_fig(fig, joinpath(OUTDIR, "fig002_tail_convergence.$(FIG_EXT)"))



    ##################################################################################################
    #  5) FINAL FITS WITH UNCERTAINTIES (tail = last N_TAIL points)
    section("5", "[$(DATA_DIR)] FINAL FITS WITH UNCERTAINTIES — tail = last N_TAIL points")
    ##################################################################################################
    I_tail_start = data[end - N_TAIL + 1, 1]     # first current inside the calibration tail
    @info cstr("Calibration tail for the final fits: last ", :cyan) * cstr(N_TAIL, :yellow, :bold) *
          cstr(" points, ", :cyan) *
          cstr(@sprintf("%.3f", I_tail_start), :yellow, :bold) * cstr(" A ≤ I ≤ ", :cyan) *
          cstr(@sprintf("%.3f", data[end, 1]), :yellow, :bold) * cstr(" A", :cyan) *
          cstr("   (scale_mode = $(TAIL_SCALE_MODE); plateau cut I_min ≥ $(I_PLATEAU) A ", :cyan) *
          cstr(I_tail_start ≥ I_PLATEAU ? "✓ inside plateau" : "✗ OUTSIDE plateau", I_tail_start ≥ I_PLATEAU ? :green : :red, :bold) *
          cstr(")", :cyan)

    fit_cs = fit_cqd_ki_scale_with_error(ki_itp, data, data_fitting;
                 n_tail = N_TAIL, bounds = ki_bounds, zinit_bounds = ZINIT_FIT_BOUNDS,
                 scale_mode = TAIL_SCALE_MODE, use_Zse = false);
    @info "CQD: kᵢ + z_init + scale (with errors)" ki = (fit_cs.ki, fit_cs.ki_err) ci_profile = fit_cs.ci_profile #=
        =# z_init_mm = (fit_cs.z_init, fit_cs.z_init_err) z_init_ci_profile = fit_cs.z_init_ci_profile #=
        =# scale = (fit_cs.scale, fit_cs.scale_err) scale_ci_t = fit_cs.scale_ci_t #=
        =# corr_ki_scale = fit_cs.corr_ki_scale corr_ki_zinit = fit_cs.corr_ki_zinit corr_zinit_scale = fit_cs.corr_zinit_scale #=
        =# n_overlap = fit_cs.n_overlap converged = fit_cs.converged
    (fit_cs.ki - ki_bounds[1] < 1e-3 * (ki_bounds[2] - ki_bounds[1]) ||
     ki_bounds[2] - fit_cs.ki < 1e-3 * (ki_bounds[2] - ki_bounds[1])) &&
        @warn "Best-fit kᵢ sits on the edge of the search bracket; widen KI_START:KI_STOP" ki = fit_cs.ki bounds = ki_bounds

    fit_qs = fit_qm_scale_with_error(zqm, data, data_fitting;
                 n_tail = N_TAIL, zinit_bounds = ZINIT_FIT_BOUNDS, scale_mode = TAIL_SCALE_MODE);
    @info "QM: z_init + scale (with errors)" z_init_mm = (fit_qs.z_init, fit_qs.z_init_err) #=
        =# z_init_ci_profile = fit_qs.z_init_ci_profile scale = (fit_qs.scale, fit_qs.scale_err) #=
        =# scale_ci_t = fit_qs.scale_ci_t corr_zinit_scale = fit_qs.corr_zinit_scale tail_rmse_mm = fit_qs.tail_rmse

    # z_init stuck on the edge of its bracket → the bracket (not the data) decides it
    if FIT_ZINIT
        zw = ZB[2] - ZB[1]
        for (name, zi) in (("CQD", fit_cs.z_init), ("QM", fit_qs.z_init))
            min(zi - ZB[1], ZB[2] - zi) < 1e-3 * zw &&
                @warn "$(name): best-fit z_init sits on the edge of its bracket; widen ZINIT_BOUNDS_DIR[\"$(DATA_DIR)\"]" z_init = zi bounds = ZB
        end
    end

    # calibrated model curves used by every figure below:  s·(z_init + model)
    m_qm_scan  = model_qm(I_scan, fit_qs.z_init, fit_qs.scale);
    m_cqd_scan = model_cqd(I_scan, fit_cs.ki, fit_cs.z_init, fit_cs.scale);
    mask_qm_scan  = log_mask(I_scan, m_qm_scan);      # z_init < 0 can make the lowest currents ≤ 0
    mask_cqd_scan = log_mask(I_scan, m_cqd_scan);

    cfg_legend = L"%$(DATA_DIR) | $n_{z} = %$(NZ_EXP)$, $\lambda_{0} = %$(λ0_EXP)$ (exp) | $\sigma_{\mathrm{conv}}=%$(1e3*σW_FIXED)\mathrm{\mu m}$";
    tail_legend = L"tail: $I \geq %$(round(fit_cs.tail_range[1], digits=3))$ A ($n = %$(N_TAIL)$, %$(TAIL_SCALE_MODE))";
    log_ticks   = ([1e-3, 1e-2, 1e-1, 1.0], [L"10^{-3}", L"10^{-2}", L"10^{-1}", L"10^{0}"]);



    ##################################################################################################
    #  6) DIAGNOSTICS ON THE MEASURED POINTS
    section("6", "[$(DATA_DIR)] DIAGNOSTICS ON THE MEASURED POINTS — fig003")
    ##################################################################################################

    I_d, δI_d, z_d, σ_d = data[:, 1], data[:, 2], data[:, 3], data[:, 4];
    m_qm_d  = model_qm(I_d, fit_qs.z_init, fit_qs.scale);
    m_cqd_d = model_cqd(I_d, fit_cs.ki, fit_cs.z_init, fit_cs.scale);
    # log-space metrics below need positive predictions (guaranteed on the fit
    # subset; with FIT_KI_MODE ≠ :full a negative z_init may break it elsewhere)
    @assert all(m_qm_d .> 0) && all(m_cqd_d .> 0) "Calibrated model ≤ 0 at a measured current (z_init too negative); use FIT_KI_MODE = :full or narrow ZINIT_BOUNDS_DIR[\"$(DATA_DIR)\"]"

    # -----------------------------------------------------------------------------
    # Residual quantities for fig003 (relative error, pulls, log errors) of both calibrated models
    #
    # Both models are divided by their own tail-fitted factor; the data are
    # untouched. Two complementary views of (model − exp):
    #   • relative error (model − exp)/exp   → SIZE of the discrepancy
    #   • pull (model − exp)/σ_exp           → SIGNIFICANCE in units of δz
    # Here the points are individual measurements (approximately independent),
    # so χ²_red is meaningful.
    # -----------------------------------------------------------------------------
    lbl_qm  = L"%$(QM_CURVE_LEGEND) ($s = %$(fmt(fit_qs.scale, 4))$, $z_{\mathrm{init}} = %$(fmt(1e3*fit_qs.z_init, 3))\ \mathrm{\mu m}$)";
    lbl_cqd = L"Co-quantum dynamics ($k_{i}=%$(fmt(fit_cs.ki, 4)) \times10^{-6}$, $s = %$(fmt(fit_cs.scale, 4))$, $z_{\mathrm{init}} = %$(fmt(1e3*fit_cs.z_init, 3))\ \mathrm{\mu m}$)";
    # current axis of fig003 and fig004: ticks labelled in mA, minor ticks at every 1…9 × 10ⁿ A
    I_ticks_mA = (xticks = ([0.020, 0.040, 0.080, 0.100, 0.200, 0.400, 0.800, 1.000], ["20", "40", "80", "100", "200", "400", "800", "1000"]),
                  xminorticks = vcat((1:9) .* 1e-3, (1:9) .* 1e-2, (1:9) .* 1e-1, [1.0]),
                  xminorticksvisible = true, xminorgridvisible = true)
    axis_kw = (LOGX..., I_ticks_mA..., xlabel = "SG current (mA)",
        xlabelsize = 18, ylabelsize = 16, xticklabelsize = 15, yticklabelsize = 15, titlesize = 16)
    # filled markers stroked in their own colour, connecting line semi-transparent
    sl_fill!(ax, x, y, c; marker = :circle, label = nothing) =
        scatterlines!(ax, x, y; color = (c, 0.4), linewidth = 1.5, label,
                      marker, markersize = 8, markercolor = c, strokecolor = c, strokewidth = 0.8)

    println("Model comparison — log-space metrics (calibrated models vs raw data)")
    metrics_d = compare_datasets(I_d, z_d, m_cqd_d, m_qm_d);   # log errors → fig003 (c)
    println("""
    Metrics  (e = log10(model) − log10(exp) per point, N = $(length(z_d)); red = the smaller value of the row;
              all are lower-is-better and none uses the error bars δz)
      log_MSE, log_RMSE : mean of e², and its root. Typical model/data mismatch; 10^log_RMSE − 1 ≈ typical fractional error.
      max_log_error     : largest |e| (worst single point).
      rel_mean/median/max : mean, median and largest of |model − exp|/exp (fractional).
      MAPE (%)          : 100 × rel_mean.
      sMAPE (%)         : 100 × mean |model − exp| / ((exp + model)/2); symmetric, bounded by 200 %.
      L2_norm           : ‖model − exp‖ / ‖exp‖ (linear; dominated by the largest-z points).
      L2_log_norm       : ‖e‖ / ‖log10(exp)‖; depends on where the data sit (log10(exp) ≈ 0 near 1 mm), use with care.
      chi2_log          : Σ (e/std(e))²; scaled by the spread of e itself, so ≈ N − 1 for any model — not a fit test.
      KS_distance       : max difference of the normalised cumulative sums of exp and model (shape check).
    For significance against the error bars see the pulls/χ²_red (fig003) and the goodness-of-fit table (section 7).
    """)

    re_qm  = 100 .* relerr(m_qm_d,  z_d);
    re_cqd = 100 .* relerr(m_cqd_d, z_d);

    pull_qm  = pull(m_qm_d,  z_d, σ_d);
    pull_cqd = pull(m_cqd_d, z_d, σ_d);
    # kept for SG_fit_export.jld2 (same points and order as DIR_DATA: data = [I_s, δI_s, z_s, δz_total])
    DIR_DATA[String(DATA_DIR)] = merge(DIR_DATA[String(DATA_DIR)],
        (relerr_qm = re_qm ./ 100, relerr_cqd = re_cqd ./ 100, pull_qm = copy(pull_qm), pull_cqd = copy(pull_cqd)))
    # reduced χ² with the fitted parameters subtracted: χ²/(N − k),
    # k = N_PAR_CQD (kᵢ, s, z_init) or N_PAR_QM (s, z_init) — same as section 7
    chi2red(p, k) = sum(abs2, p) / max(length(p) - k, 1)
    pull_summary(p, k) = (mean = mean(p), std = std(p), chi2 = sum(abs2, p), dof = length(p) - k,
                          chi2_red = chi2red(p, k),
                          frac_within_1σ = mean(abs.(p) .<= 1), frac_within_2σ = mean(abs.(p) .<= 2))
    @info "Pulls — QM  (k = $(N_PAR_QM))"  pull_summary(pull_qm,  N_PAR_QM)...
    @info "Pulls — CQD (k = $(N_PAR_CQD))" pull_summary(pull_cqd, N_PAR_CQD)...

    CSV.write(joinpath(OUTDIR, "model_residuals_scaled.csv"), DataFrame(
        Ic = I_d, z_exp = z_d, dz_exp = σ_d, z_QM = m_qm_d, z_CQD = m_cqd_d,
        relQM = re_qm ./ 100, relCQD = re_cqd ./ 100, pullQM = pull_qm, pullCQD = pull_cqd))

    # -----------------------------------------------------------------------------
    # fig003 — data, calibrated models and goodness-of-fit diagnostics in one figure
    # (merges the former residual stack, the goodness-of-fit diagnostic panels and the
    #  full-uncertainty overlay into one figure):
    #   top, both columns : data (δI, δz) + calibrated models, analysis settings in the legend
    #   (a) relative error (model − exp)/exp in %       → size of the discrepancy
    #   (b) pulls (model − exp)/σ_exp, ±1σ/±2σ bands    → significance in units of δz
    #   (c) log residuals log10(model) − log10(exp)     → the residual the fits minimise
    #   (d) histogram of the log residuals               → their distribution (NMAD)
    # All log quantities are log10, consistent with the log-space metrics table above.
    # -----------------------------------------------------------------------------
    lerr_qm, lerr_cqd = metrics_d.QM.log_err, metrics_d.CQD.log_err
    nmad10(r) = 1.4826 * median(abs.(r))                       # robust spread of the log10 residuals
    # summary numbers shown in the panels (pre-formatted: L-strings cannot interpolate calls with commas)
    rms_qm,  rms_cqd  = fmt(sqrt(mean(abs2, re_qm)), 3), fmt(sqrt(mean(abs2, re_cqd)), 3)
    c2_qm,   c2_cqd   = fmt(chi2red(pull_qm, N_PAR_QM), 3), fmt(chi2red(pull_cqd, N_PAR_CQD), 3)
    lrm_qm,  lrm_cqd  = fmt(metrics_d.QM.log_RMSE, 3), fmt(metrics_d.CQD.log_RMSE, 3)
    nmad_qm, nmad_cqd = fmt(nmad10(lerr_qm), 3), fmt(nmad10(lerr_cqd), 3)
    zero_line!(ax) = hlines!(ax, 0.0; color = :black, linestyle = :dash, linewidth = 1)
    both_models!(ax, yq, yc) = (sl_fill!(ax, I_d, yq, :blue; label = lbl_qm);
                                sl_fill!(ax, I_d, yc, :red; marker = :diamond, label = lbl_cqd))
    panel_text!(ax, s; pos = (0.02, 0.04), align = (:left, :bottom)) =
        text!(ax, pos...; text = s, space = :relative, align, fontsize = 13)

    fig = Figure(size = (1500, 1450));
    # top: data + calibrated models
    ax_fit = Axis(fig[1, 1:2]; axis_kw..., LOGY..., yticks = log_ticks, title = "Data and calibrated models",
        ylabel = L"Peak position $(\mathrm{mm})$", xlabelsize = 18, ylabelsize = 18)
    xerr_log!(ax_fit, I_d, z_d, δI_d)
    yerr_log!(ax_fit, I_d, z_d, σ_d)
    scatter!(ax_fit, I_d, logsafe(z_d); marker = :circle, markersize = 12, color = :transparent,
        strokecolor = :black, strokewidth = 1.2, label = "Experimental data ($(DATA_DIR))")
    # full legend (formerly a separate overlay figure): every fitted parameter with its uncertainty,
    # calibration tail as the legend title, analysis settings as a text line
    lbl_qm_full  = L"%$(QM_CURVE_LEGEND): $s = %$(fmt(fit_qs.scale, 4)) \pm %$(fmt(fit_qs.scale_err, 1))$, $z_{\mathrm{init}} = (%$(fmt(1e3*fit_qs.z_init, 3)) \pm %$(fmt(1e3*fit_qs.z_init_err, 1)))\ \mathrm{\mu m}$"
    lbl_cqd_full = L"Co-quantum dynamics: $k_{i} = \left( %$(fmt(fit_cs.ki, 4)) \pm %$(fmt(fit_cs.ki_err, 1)) \right) \times 10^{-6}$, $s = %$(fmt(fit_cs.scale, 4)) \pm %$(fmt(fit_cs.scale_err, 1))$, $z_{\mathrm{init}} = (%$(fmt(1e3*fit_cs.z_init, 3)) \pm %$(fmt(1e3*fit_cs.z_init_err, 1)))\ \mathrm{\mu m}$"
    lines!(ax_fit, I_scan[mask_qm_scan],  m_qm_scan[mask_qm_scan];  color = :blue, linewidth = 1.75, label = lbl_qm_full)
    lines!(ax_fit, I_scan[mask_cqd_scan], m_cqd_scan[mask_cqd_scan]; color = :red,  linewidth = 2,    label = lbl_cqd_full)
    axislegend(ax_fit, tail_legend; position = :lt, titlesize = 14, labelsize = 14,  # title is positional
        framevisible = false, backgroundcolor = :transparent)
    text!(ax_fit, 0.985, 0.04; text = cfg_legend, space = :relative, align = (:right, :bottom), fontsize = 14)

    # (a) relative error
    ax_rel = Axis(fig[2, 1]; axis_kw..., title = "Relative error",
        ylabel = L"(\mathrm{model}-\mathrm{exp})/\mathrm{exp}\ (\%)")
    zero_line!(ax_rel); both_models!(ax_rel, re_qm, re_cqd)
    panel_text!(ax_rel, L"rms: QM $%$(rms_qm)\,\% $,  CQD $%$(rms_cqd)\,\% $")

    # (b) pulls
    ax_pull = Axis(fig[2, 2]; axis_kw..., title = "Normalised residuals (pulls)",
        ylabel = L"(\mathrm{model}-\mathrm{exp})/\sigma_{\mathrm{exp}}")
    hspan!(ax_pull, -2, 2; color = (:gray, 0.08))
    hspan!(ax_pull, -1, 1; color = (:gray, 0.15))
    zero_line!(ax_pull); both_models!(ax_pull, pull_qm, pull_cqd)
    panel_text!(ax_pull, L"$\chi^{2}_{\mathrm{red}}$: QM $%$(c2_qm)$ ($k=%$(N_PAR_QM)$),  CQD $%$(c2_cqd)$ ($k=%$(N_PAR_CQD)$)")

    # (c) log residuals
    ax_log = Axis(fig[3, 1]; axis_kw..., title = "Log residuals",
        ylabel = L"\log_{10}(\mathrm{model})-\log_{10}(\mathrm{exp})")
    zero_line!(ax_log); both_models!(ax_log, lerr_qm, lerr_cqd)
    panel_text!(ax_log, L"$\mathrm{RMSE}_{\log}$: QM $%$(lrm_qm)$, CQD $%$(lrm_cqd)$")

    # (d) distribution of the log residuals
    ax_hist = Axis(fig[3, 2]; title = "Distribution of the log residuals", titlesize = 16,
        xlabel = L"\log_{10}(\mathrm{model})-\log_{10}(\mathrm{exp})", ylabel = "density",
        xlabelsize = 16, ylabelsize = 16, xticklabelsize = 15, yticklabelsize = 15)
    hist!(ax_hist, lerr_qm;  normalization = :pdf, bins = 12, color = (:blue, 0.35), strokecolor = :blue, strokewidth = 0.8)
    hist!(ax_hist, lerr_cqd; normalization = :pdf, bins = 12, color = (:red,  0.35), strokecolor = :red,  strokewidth = 0.8)
    vlines!(ax_hist, 0.0; color = :black, linestyle = :dash, linewidth = 1)
    panel_text!(ax_hist, L"NMAD: QM $%$(nmad_qm)$, CQD $%$(nmad_cqd)$"; pos = (0.98, 0.96), align = (:right, :top))

    foreach(a -> xlims!(a, 0.95 * I_THRESHOLD, 1.05 * 1.0), (ax_fit, ax_rel, ax_pull, ax_log))   # 0.95·I_THRESHOLD … 1.05 A
    rowsize!(fig.layout, 1, Relative(0.36)); rowgap!(fig.layout, 14)
    save_fig(fig, joinpath(OUTDIR, "fig003.$(FIG_EXT)"))



    ##################################################################################################
    #  7) PUBLICATION FIGURES AND GOODNESS OF FIT
    section("7", "[$(DATA_DIR)] PUBLICATION FIGURES (fig004, fig005), GOODNESS-OF-FIT TABLE")
    ##################################################################################################
    # Measured points (propagated δz) vs the two calibrated models. The points are
    # approximately independent, so χ², p-values and AIC/BIC are meaningful here.

    # columns of the experimental table, named once for the whole section
    I_sc  = data[:, 1];      # SG current(A)
    δI_sc = data[:, 2];      # current uncertainty (A)
    z_sc  = data[:, 3];      # F=1 peak position (mm)
    δz_sc = data[:, 4];      # propagated position uncertainty (mm)

    # field-gradient axis: G(I) and δG ≈ |G(I+δI) − G(I−δI)|/2
    # (G is not linear through the origin, so applying G to δI directly would be wrong)
    gradvsI(x) = TheoreticalSimulation.GvsI(x)
    G_sc   = gradvsI.(I_sc);
    δG_sc  = abs.(gradvsI.(I_sc .+ δI_sc) .- gradvsI.(max.(I_sc .- δI_sc, 0.0))) ./ 2;
    G_scan = gradvsI.(I_scan);

    # calibrated models evaluated at the measured currents (for the GOF block)
    m_qm_sc  = m_qm_d;
    m_cqd_sc = m_cqd_d;

    # residual views (same definitions as section 6)
    re_qm_sc    = relerr(m_qm_sc,  z_sc);          # (model − exp)/exp, dimensionless
    re_cqd_sc   = relerr(m_cqd_sc, z_sc);
    pull_qm_sc  = pull(m_qm_sc,  z_sc, δz_sc);     # (model − exp)/δz
    pull_cqd_sc = pull(m_cqd_sc, z_sc, δz_sc);

    # -----------------------------------------------------------------------------
    # fig004_single_SG_comparison — vs coil current
    # -----------------------------------------------------------------------------
    # styles shared by fig004 and fig005 (same size, 2:1 width:height)
    sg_size = (1200, 600)
    sg_axis =(LOGX..., LOGY..., ylabel = L"Peak position $(\mathrm{mm})$", yticks = log_ticks,
               xlabelsize = 20, ylabelsize = 20, xticklabelsize = 18, yticklabelsize = 18)
    # model curves of these two figures start 5 % below the current threshold
    # (0.95·I_THRESHOLD, e.g. 0.019 A for 0.020 A, the left edge of the axis). I_scan starts at I_THRESHOLD, so the
    # calibrated models are re-evaluated on their own grid; the gradient axis uses the
    # same grid converted point by point, G(I_sg).
    I_line_lo = 0.95 * I_THRESHOLD
    I_sg      = logspace10(I_line_lo, 1.00; n = 801)
    G_sg      = gradvsI.(I_sg)
    m_qm_sg   = model_qm(I_sg, fit_qs.z_init, fit_qs.scale)
    m_cqd_sg  = model_cqd(I_sg, fit_cs.ki, fit_cs.z_init, fit_cs.scale)
    sg_qm     = log_mask(I_sg, m_qm_sg)          # drops points where z_init makes the model ≤ 0
    sg_cqd    = log_mask(I_sg, m_cqd_sg)
    function sg_series!(ax, xd, δxd, xm)
        xerr_log!(ax, xd, z_sc, δxd)
        yerr_log!(ax, xd, z_sc, δz_sc)
        scatter!(ax, xd, logsafe(z_sc); marker = :circle, markersize = 11, color = :white,
                 strokecolor = :black, strokewidth = 0.9, label = "Experiment")
        lines!(ax, xm[sg_qm], m_qm_sg[sg_qm]; color = :blue, linewidth = 1.75,
               linestyle = :dash, label = QM_CURVE_LEGEND)
        lines!(ax, xm[sg_cqd], m_cqd_sg[sg_cqd]; color = :red, linewidth = 2,
            #    label = L"Coquantum dynamics: $k_{i} \approx %$(fmt(fit_cs.ki, 2)) \times 10^{-6}$",
               label = "Coquantum dynamics")
    end

    # directory code name in the lower-right corner; switched on/off with SHOW_DIR_LABEL (or show = …)
    dir_tag!(ax; show = SHOW_DIR_LABEL) =
        show && text!(ax, 0.985, 0.03; text = DATA_DIR, space = :relative, align = (:right, :bottom), fontsize = 18,
                      font = :bold, color = :gray40)

    fig = Figure(size = sg_size);
    ax  = Axis(fig[1, 1]; sg_axis..., I_ticks_mA..., xlabel = "SG current (mA)")
    sg_series!(ax, I_sc, δI_sc, I_sg)
    xlims!(ax, 0.95 * I_THRESHOLD, 1.05 * 1.0)   # 0.95·I_THRESHOLD … 1.05 A (same as fig003)
    axislegend(ax; position = :lt, labelsize = 16)
    dir_tag!(ax)
    save_fig(fig, joinpath(OUTDIR, "fig004_single_SG_comparison.$(FIG_EXT)"))
    save(joinpath(OUTDIR, "fig004_single_SG_comparison.svg"), fig)

    # -----------------------------------------------------------------------------
    # fig005_single_SG_comparison_vsg — vs magnetic-field gradient G(I)
    # -----------------------------------------------------------------------------
    fig = Figure(size = sg_size);
    ax  = Axis(fig[1, 1]; sg_axis..., xlabel = "Magnetic field gradient (T/m)",
               xticks = ([3, 5, 10, 20, 50, 100, 200, 400], ["3", "5", "10", "20", "50", "100", "200", "400"]))
    sg_series!(ax, G_sc, δG_sc, G_sg)
    xlims!(ax, 3, 400)
    axislegend(ax; position = :lt, labelsize = 16)
    dir_tag!(ax)
    save_fig(fig, joinpath(OUTDIR, "fig005_single_SG_comparison_vsg.$(FIG_EXT)"))
    save(joinpath(OUTDIR, "fig005_single_SG_comparison_vsg.svg"), fig)

    # -----------------------------------------------------------------------------
    # Tables: experiment (both axes) and calibrated model curves
    # -----------------------------------------------------------------------------
    df_exp = DataFrame(Ic = I_sc, sIc = δI_sc, G = G_sc, sG = δG_sc, zmax = z_sc, szmax = δz_sc)
    df_sim = DataFrame(Ic = I_scan, G = G_scan, QM = m_qm_scan, CQD = m_cqd_scan)
    CSV.write(joinpath(OUTDIR, "data_exp.csv"), df_exp)
    CSV.write(joinpath(OUTDIR, "data_sim.csv"), df_sim)

    # -----------------------------------------------------------------------------
    # Goodness of fit: calibrated CQD (k = N_PAR_CQD: kᵢ, s, z_init) vs
    # calibrated QM (k = N_PAR_QM: s, z_init)
    # -----------------------------------------------------------------------------
    stats_CQD = goodness_of_fit(I_sc, z_sc, m_cqd_sc; σ = δz_sc, k = N_PAR_CQD)
    stats_QM  = goodness_of_fit(I_sc, z_sc, m_qm_sc;  σ = δz_sc, k = N_PAR_QM)
    # ΔQAIC (quasi-AIC, overdispersion-corrected ΔAIC), CQD − QM:
    #   ΔQAIC = (χ²_CQD − χ²_QM)/ĉ + 2(k_CQD − k_QM),   ĉ = max(χ²_red,CQD, 1)
    # AIC assumes the better model fits within the error bars (χ²_red ≈ 1). With χ²_red ≫ 1
    # (δz too small or a missing model ingredient) the raw ΔAIC overstates the evidence;
    # dividing χ² by ĉ inflates the error bars until CQD — the more general model, with
    # the lower χ² — fits (χ²_red = 1), and compares the models on that scale.
    # ĉ is floored at 1, so the error bars are never shrunk (ΔQAIC = ΔAIC when χ²_red,CQD ≤ 1).
    # Same reading as ΔAIC: < 0 favours CQD, |Δ| > 2 notable, > 10 decisive.
    qaic_ĉ = max(stats_CQD.chi2_red, 1.0)
    dQAIC  = (stats_CQD.chi2_log - stats_QM.chi2_log) / qaic_ĉ + 2 * (N_PAR_CQD - N_PAR_QM)
    @info "Goodness of fit on $(length(z_sc)) points" ΔAIC_CQD_minus_QM = stats_CQD.AIC - stats_QM.AIC ΔBIC_CQD_minus_QM = stats_CQD.BIC - stats_QM.BIC ΔQAIC_CQD_minus_QM = dQAIC qaic_ĉ

    metrics   = ["logMSE", "logRMSE", "R2_log", "chi2_log", "chi2_red", "p_chi2", "AIC", "BIC", "NMAD"]
    gof_table = hcat([getfield(stats_CQD, Symbol(m)) for m in metrics],
                     [getfield(stats_QM,  Symbol(m)) for m in metrics])
    lower_is_better  = Set(["logMSE", "logRMSE", "chi2_log", "chi2_red", "AIC", "BIC", "NMAD"])
    higher_is_better = Set(["R2_log", "p_chi2"])

    hl_best = TextHighlighter(      # highlight, per row, the better of the two models
        (tbl, i, j) -> begin
            (j == 1 || j == 2) || return false
            v_CQD, v_QM = tbl[i, 1], tbl[i, 2]
            (isa(v_CQD, Number) && isa(v_QM, Number)) || return false
            metric = metrics[i]
            metric in lower_is_better  && return tbl[i, j] == min(v_CQD, v_QM)
            metric in higher_is_better && return tbl[i, j] == max(v_CQD, v_QM)
            return false
        end,
        crayon"fg:black bg:#fff7a1");

    print_table(gof_table;
        title         = "Goodness of fit — calibrated models vs data $(DATA_DIR) (k: CQD = $(N_PAR_CQD), QM = $(N_PAR_QM))",
        column_labels = ["CQD", "QM"],
        row_labels    = metrics,
        row_label_column_alignment = :l,
        highlighters  = [hl_best],
        alignment     = [:c, :c],
        equal_data_column_widths = true)
    println("""
    Metrics  (r = log10(model) − log10(exp) per point, N = $(length(z_sc)), σ_r = δz/(z ln10); k = fitted parameters;
              highlighted = the better model of the row)
      logMSE, logRMSE : mean of r², and its root (log10: 10^logRMSE − 1 ≈ typical fractional error).    lower is better
      R2_log          : 1 − Σr² / Σ(log10 exp − mean)²; fraction of the log-variation of the data reproduced.  higher is better
      chi2_log        : χ² = Σ (r/σ_r)²; residuals in units of the error bars.                          lower is better
      chi2_red        : χ²/(N − k); ≈ 1 if the model is right and δz is correct, ≫ 1 = significant misfit. lower is better
      p_chi2          : P(χ² ≥ observed | model correct), dof = N − k; < 0.05 → model rejected at 95 %.  higher is better
      AIC             : χ² + 2k;     compares models, penalising parameters. ΔAIC > 2 notable, > 10 decisive. lower is better
      BIC             : χ² + k ln N; like AIC with a stronger parameter penalty.                         lower is better
      NMAD            : 1.4826 × median|r|; robust (outlier-insensitive) scatter of the log10 residuals. lower is better
    The χ²-based rows (chi2_log … BIC) use the error bars; the others do not. ΔAIC/ΔBIC (CQD − QM) are printed above,
    with ΔQAIC = Δχ²/ĉ + 2Δk, ĉ = max(χ²_red,CQD, 1): ΔAIC corrected for χ²_red ≫ 1 (more cautious; same thresholds).
    """)
    CSV.write(joinpath(OUTDIR, "goodness_of_fit.csv"),
              DataFrame(metric = metrics, CQD = gof_table[:, 1], QM = gof_table[:, 2]))


    ##################################################################################################
    #  SUMMARY
    #  Final numbers in one place: value ± statistical error (t-interval half-width
    #  from the `_with_error` fitters) ± tail-choice systematic (plateau spread of
    #  the convergence scan). Text in green, values in bold magenta.
    section("S", "[$(DATA_DIR)] SUMMARY — results and run archive")
    ##################################################################################################
    res(v, d = 4) = cstr(fmt(v, d), :magenta, :bold)
    pm(v, e_stat, e_sys; d = 4) = res(v, d) * cstr(" ± ", :green) * res(e_stat, 2) *
                                  cstr(" (stat) ± ", :green) * res(e_sys, 2) * cstr(" (sys)", :green)
    row(name, val) = "\n  " * cstr(rpad(name, 12), :green) * val      # "  name……  value"

    @info cstr("DATA", :green, :bold) *
          row("directory",  cstr(DATA_DIR, :magenta, :bold)) *
          row("exp config", cstr("nz = $(NZ_EXP), λ0 = $(λ0_EXP), $(PEAK_KEY_F1), origin zero-current midpoint (n = $(n_rep)), δI $(δI_MODE)", :green)) *
          row("points",     cstr("$(N_data) with I ≥ $(I_THRESHOLD) A", :green))

    @info cstr("RESULT — CQD", :green, :bold) *
          row("kᵢ",         pm(fit_cs.ki, fit_cs.ki_err, ki_sys) * cstr(" × 10⁻⁶", :green)) *
          row("z_init",     pm(1e3 * fit_cs.z_init, 1e3 * fit_cs.z_init_err, 1e3 * zi_cqd_σ; d = 3) * cstr(" μm", :green)) *
          row("scale",      pm(fit_cs.scale, fit_cs.scale_err, s_cqd_σ)) *
          row("corr(kᵢ,s)", res(fit_cs.corr_ki_scale, 2)) *
          row("corr(kᵢ,z)", res(fit_cs.corr_ki_zinit, 2)) *
          row("corr(z,s)",  res(fit_cs.corr_zinit_scale, 2)) *
          row("tail",       cstr("I ≥ $(fmt(fit_cs.tail_range[1], 3)) A, n = $(N_TAIL), $(TAIL_SCALE_MODE)", :green))

    @info cstr("RESULT — QM", :green, :bold) *
          row("z_init",     pm(1e3 * fit_qs.z_init, 1e3 * fit_qs.z_init_err, 1e3 * zi_qm_σ; d = 3) * cstr(" μm", :green)) *
          row("scale",      pm(fit_qs.scale, fit_qs.scale_err, s_qm_σ)) *
          row("tail",       cstr("I ≥ $(fmt(fit_qs.tail_range[1], 3)) A, n = $(N_TAIL), $(TAIL_SCALE_MODE)", :green))

    @info cstr("Done", :green, :bold) *
          row("elapsed",    cstr(Dates.canonicalize(Dates.now() - T_START), :magenta, :bold)) *
          row("OUTDIR",     cstr(OUTDIR, :magenta))



    # -----------------------------------------------------------------------------
    # Single-file archive of the run (JLD2)
    #
    # Same layout as the averaged-curve script, plus the experimental selection
    # (data directory, nz/λ0 of the experiment, origin, magnification). Only plain
    # scalars, strings and Float64 vectors are stored.
    #
    #   meta/                 provenance: script, run stamp, host, Julia version,
    #                         input files, experimental key
    #   settings/             analysis configuration and fit choices
    #   fit/cqd/, fit/qm/     kᵢ (SI units) and calibration factors s with
    #                         statistical (t-interval) and systematic (tail-choice) errors
    #   experiment/           measured points: I, G(I), z_F1 and uncertainties,
    #                         plus both calibrated models at the same currents
    #   model/                calibrated model curves on the dense current scan
    #   statistical_analysis/ relative errors and pulls on the measured points
    #   gof/                  goodness-of-fit table (same rows as goodness_of_fit.csv)
    section("A", "[$(DATA_DIR)] RUN ARCHIVE — single JLD2 file: settings, fits, data, models, GOF")
    # -----------------------------------------------------------------------------
    archive_path = joinpath(OUTDIR, "SG_ki_scale_results.jld2")
    jldopen(archive_path, "w") do f
        # --- provenance ---
        f["meta/script"]          = @__FILE__
        f["meta/run_stamp"]       = RUN_STAMP
        f["meta/host"]            = gethostname()
        f["meta/julia"]           = string(VERSION)
        f["meta/experiment_file"] = experiment_path
        f["meta/experiment_key"]  = exp_key
        f["meta/data_dir"]        = DATA_DIR
        f["meta/qm_file"]         = table_qm_path
        f["meta/cqd_file"]        = table_cqd_path

        # --- settings ---
        f["settings/nx"]            = NX_FIXED
        f["settings/nz"]            = NZ_FIXED
        f["settings/σw_mm"]         = σW_FIXED
        f["settings/λ0"]            = λ0_FIXED
        f["settings/λ_spline"]      = λ0_SPLINE
        f["settings/nz_exp"]        = NZ_EXP
        f["settings/λ0_exp"]        = λ0_EXP
        f["settings/peak_key"]      = String(PEAK_KEY_F1)
        f["settings/origin_mode"]   = "zero_current_midpoint"     # mean F1/F2 midpoint of the I = 0 repeats
        f["settings/z0_n_repeats"]  = n_rep
        f["settings/z0_I_ref_A"]    = I_ref
        f["settings/z0_err_method"] = z0_err_method
        f["settings/z0_mm"]         = z0
        f["settings/z0Err_mm"]      = δz0
        f["settings/dz_includes_z0_err"] = !FIT_ZINIT
        f["settings/magnification"]    = M
        f["settings/magnificationErr"] = δM
        f["settings/I_threshold_A"] = I_THRESHOLD
        f["settings/dI_mode"]       = String(δI_MODE)
        f["settings/dI_frac"]       = δI_FRAC
        f["settings/n_tail"]        = N_TAIL
        f["settings/ki_mode"]       = String(FIT_KI_MODE)
        f["settings/I_plateau_A"]   = I_PLATEAU
        f["settings/fit_zinit"]     = FIT_ZINIT
        f["settings/zinit_bounds_mm"] = collect(Float64, ZB)
        f["settings/n_par_cqd"]     = N_PAR_CQD
        f["settings/n_par_qm"]      = N_PAR_QM

        # --- vertical offsets z_init (mm) of the calibrated models ---
        f["fit/cqd/z_init_mm"]         = fit_cs.z_init
        f["fit/cqd/z_init_ErrStat_mm"] = fit_cs.z_init_err
        f["fit/cqd/z_init_ErrSys_mm"]  = zi_cqd_σ
        f["fit/cqd/corr_ki_zinit"]     = fit_cs.corr_ki_zinit
        f["fit/cqd/corr_zinit_scale"]  = fit_cs.corr_zinit_scale
        f["fit/qm/z_init_mm"]          = fit_qs.z_init
        f["fit/qm/z_init_ErrStat_mm"]  = fit_qs.z_init_err
        f["fit/qm/z_init_ErrSys_mm"]   = zi_qm_σ
        f["fit/qm/corr_zinit_scale"]   = fit_qs.corr_zinit_scale

        # --- fit results (physical units: kᵢ in SI, i.e. micro-units × 1e-6) ---
        f["fit/cqd/ki"]            = fit_cs.ki      * 1e-6
        f["fit/cqd/ki_ErrStat"]    = fit_cs.ki_err  * 1e-6
        f["fit/cqd/ki_ErrSys"]     = ki_sys         * 1e-6
        f["fit/cqd/scale"]         = fit_cs.scale
        f["fit/cqd/scale_ErrStat"] = fit_cs.scale_err
        f["fit/cqd/scale_ErrSys"]  = s_cqd_σ
        f["fit/qm/scale"]          = fit_qs.scale
        f["fit/qm/scale_ErrStat"]  = fit_qs.scale_err
        f["fit/qm/scale_ErrSys"]   = s_qm_σ

        # --- experiment (I ≥ I_THRESHOLD), both x-axes ---
        f["experiment/Current_A"]      = I_sc
        f["experiment/CurrentErr_A"]   = δI_sc
        f["experiment/Gradient_Tm"]    = G_sc
        f["experiment/GradientErr_Tm"] = δG_sc
        f["experiment/zF1_mm"]         = z_sc
        f["experiment/zF1Err_mm"]      = δz_sc
        # calibrated models at the same currents (inputs of the GOF table)
        f["experiment/CQD_up_mm"]      = m_cqd_sc
        f["experiment/QM_zF1_mm"]      = m_qm_sc

        # --- calibrated model curves (s·(z_init + model)) on the dense scan I_scan ---
        f["model/Current_A"]   = I_scan
        f["model/Gradient_Tm"] = G_scan
        f["model/CQD_up_mm"]   = m_cqd_scan
        f["model/QM_zF1_mm"]   = m_qm_scan

        # --- residual views on the measured points (goodness-of-fit inputs) ---
        f["statistical_analysis/Current_A"]   = I_sc
        f["statistical_analysis/relErr_CQD"]  = re_cqd_sc         # already dimensionless
        f["statistical_analysis/relErr_QM"]   = re_qm_sc
        f["statistical_analysis/pull_CQD"]    = pull_cqd_sc
        f["statistical_analysis/pull_QM"]     = pull_qm_sc

        # --- goodness of fit (k: CQD = N_PAR_CQD, QM = N_PAR_QM) ---
        f["gof/metric"]    = metrics
        f["gof/CQD"]       = gof_table[:, 1]
        f["gof/QM"]        = gof_table[:, 2]
    end
    @info cstr("Run archived to ", :green) * cstr(archive_path, :magenta)

    archive_keys = list_jld2_entries(archive_path)     # names-only reference of the archive layout

    # data and calibrated models at the measured currents (the same values as experiment/ in the archive)
    df = DataFrame(
        Current_A       = I_sc,
        B_T             = TheoreticalSimulation.BvsI.(I_sc),
        G_Tm            = G_sc,
        Experiment      = z_sc,
        ErrorExperiment = δz_sc,
        CQD_up_mm       = m_cqd_sc,
        QM_F1_mm        = m_qm_sc,
    )
    CSV.write(joinpath(OUTDIR, "model_data.csv"), df)


    @info cstr("Directory $(DATA_DIR) done → ", :green) * cstr(OUTDIR, :magenta)
    return (
        dir               = String(DATA_DIR),
        n_points          = N_data,
        ki                = fit_cs.ki,              # ×10⁻⁶
        ki_err            = fit_cs.ki_err,          # stat (t half-width), ×10⁻⁶
        ki_se             = fit_cs.se,              # stat, 1σ standard error, ×10⁻⁶
        ki_sys            = ki_sys,                 # tail-choice systematic (1σ spread), ×10⁻⁶
        ki_ci_lo          = fit_cs.ci_profile[1],
        ki_ci_hi          = fit_cs.ci_profile[2],
        scale_cqd         = fit_cs.scale,
        scale_cqd_err     = fit_cs.scale_err,
        scale_cqd_se      = fit_cs.scale_se,
        scale_cqd_sys     = s_cqd_σ,
        scale_qm          = fit_qs.scale,
        scale_qm_err      = fit_qs.scale_err,
        scale_qm_se       = fit_qs.scale_se,
        scale_qm_sys      = s_qm_σ,
        zinit_cqd         = fit_cs.z_init,          # mm
        zinit_cqd_err     = fit_cs.z_init_err,      # stat (t half-width), mm
        zinit_cqd_se      = fit_cs.z_init_se,       # stat, 1σ standard error, mm
        zinit_cqd_sys     = zi_cqd_σ,               # tail-choice systematic, mm
        zinit_qm          = fit_qs.z_init,
        zinit_qm_err      = fit_qs.z_init_err,
        zinit_qm_se       = fit_qs.z_init_se,
        zinit_qm_sys      = zi_qm_σ,
        corr_ki_zinit     = fit_cs.corr_ki_zinit,
        corr_ki_scale     = fit_cs.corr_ki_scale,
        chi2red_cqd       = stats_CQD.chi2_red,
        chi2red_qm        = stats_QM.chi2_red,
        dAIC_cqd_minus_qm = stats_CQD.AIC - stats_QM.AIC,
        dBIC_cqd_minus_qm = stats_CQD.BIC - stats_QM.BIC,
        dQAIC_cqd_minus_qm = dQAIC,                 # overdispersion-corrected ΔAIC (section A, goodness of fit)
        n_tail           = N_TAIL,
        I_tail_min        = fit_cs.tail_range[1],
        z0_mm             = z0,
        z0_err_mm         = δz0,
        outdir            = OUTDIR,
    )
end


##################################################################################################
#  LOOP OVER THE EXPERIMENTAL DIRECTORIES
#  Each directory runs sections 3–A inside `analyze_directory`; a failure in one
#  directory is reported and the loop moves on to the next.
section("LOOP", "ANALYSIS OF $(length(DATA_DIRECTORIES)) DIRECTORIES — nz = $(NZ_EXP), λ0 = $(λ0_EXP)")
##################################################################################################
dir_results = NamedTuple[]
# measured points of every directory [I, δI, z, δz], filled by analyze_directory,
# used by the final summary figure
const DIR_DATA = OrderedDict{String,NamedTuple}()
dir_failed  = Pair{String,String}[]
for (idx, dir) in enumerate(DATA_DIRECTORIES)
    println("\n", cstr("▶▶▶  DIRECTORY [$(idx)/$(length(DATA_DIRECTORIES))]  $(dir)", :magenta, :bold))
    if !isfile(summary_path(dir))
        push!(dir_failed, dir => "summary file not found")
        continue
    end
    if !haskey(TABLES, dir)
        push!(dir_failed, dir => "no tables in $(basename(TABLE_RUN_DIR))")
        continue
    end
    try
        use_tables!(dir)        # this directory's QM/CQD tables, zqm, ki_itp and σW_FIXED
        @info cstr("Tables of $(dir): ", :cyan) * cstr("σ_b = $(TABLE_INFO[dir].sigma_b_um) μm", :yellow, :bold) *
              cstr("  ($(TABLE_INFO[dir].source))", :cyan)
        push!(dir_results, merge(analyze_directory(dir),
                                 (sigma_b_um = TABLE_INFO[dir].sigma_b_um, sigma_w_mm = σW_FIXED)))
    catch err
        @error "Analysis failed for $(dir)" exception = (err, catch_backtrace())
        push!(dir_failed, dir => sprint(showerror, err))
    end
end



##################################################################################################
#  ALL) COMBINED RESULTS — one row per directory
section("ALL", "COMBINED RESULTS — kᵢ and scale factors for every directory")
##################################################################################################
isempty(dir_failed) || @warn "Directories not analysed" dir_failed
@assert !isempty(dir_results) "No directory could be analysed"

df_all = DataFrame([r for r in dir_results])    # concrete NamedTuple eltype
# Total 1σ error = stat ⊕ sys, both at 1σ: the stat part is the standard error `se`,
# NOT the 95 % t half-width `ki_err` (≈ 2σ), so the two are added on the same footing.
df_all.ki_err_tot = sqrt.(df_all.ki_se .^ 2 .+ df_all.ki_sys .^ 2)     # 1σ stat ⊕ sys (×10⁻⁶)
CSV.write(joinpath(RUN_OUTDIR, "ki_all_directories.csv"), df_all)

"""
    weighted_mean(v, σ) -> (mean, err, chi2, dof)

Inverse-variance weighted mean of `v` with per-point 1σ errors `σ`, its error
`1/√Σw`, and the consistency `χ² = Σ w (v − mean)²` with `dof = n − 1`
(`dof = 0` and `χ² = NaN` for a single value: no consistency test possible).
"""
function weighted_mean(v, σ)
    w  = 1 ./ σ .^ 2
    μ  = sum(w .* v) / sum(w)
    n  = length(v)
    return (mean = μ, err = 1 / sqrt(sum(w)),
            chi2 = n > 1 ? sum(w .* (v .- μ) .^ 2) : NaN, dof = n - 1)
end

# inverse-variance weighted mean of kᵢ over the directories (1σ stat ⊕ sys), and
# its consistency χ²/dof (≫ 1 → directory-to-directory scatter beyond the errors)
wm_ki = weighted_mean(df_all.ki, df_all.ki_err_tot)
ki_wmean, ki_wmerr, ki_chi2, ki_dof = wm_ki.mean, wm_ki.err, wm_ki.chi2, wm_ki.dof
ki_mean, ki_std = mean(df_all.ki), (nrow(df_all) > 1 ? std(df_all.ki) : NaN)

tbl_all = hcat(Matrix(df_all[:, [:ki, :ki_err, :ki_sys, :scale_cqd, :scale_cqd_err, :scale_qm, :scale_qm_err]]),
               1e3 .* Matrix(df_all[:, [:zinit_cqd, :zinit_cqd_err, :zinit_qm, :zinit_qm_err]]),     # μm
               Matrix(df_all[:, [:chi2red_cqd, :chi2red_qm, :dAIC_cqd_minus_qm, :n_points, :n_tail, :I_tail_min]]))
print_table(tbl_all;
    title         = "kᵢ FIT PER DIRECTORY (with z_init) — nz = $(NZ_EXP), λ0 = $(λ0_EXP), tail I ≥ $(I_PLATEAU) A ($(TAIL_SCALE_MODE))",
    row_labels    = df_all.dir,
    row_label_column_alignment = :l,
    column_labels = [["kᵢ", "δkᵢ stat", "δkᵢ sys", "s CQD", "δs CQD", "s QM", "δs QM",
                      "z_init CQD", "δz_init CQD", "z_init QM", "δz_init QM",
                      "χ²red CQD", "χ²red QM", "ΔAIC", "N", "n tail", "I tail"],
                     ["×10⁻⁶", "×10⁻⁶", "×10⁻⁶", "", "", "", "", "(μm)", "(μm)", "(μm)", "(μm)",
                      "", "", "CQD−QM", "", "", "(A)"]],
    formatters    = [fmt__printf("%.4f", 1:7), fmt__printf("%.2f", 8:11), fmt__printf("%.3g", 12:14),
                     fmt__printf("%d", 15:16), fmt__printf("%.3f", [17])],
    alignment     = :c,
    equal_data_column_widths = true)

@info cstr("kᵢ over $(nrow(df_all)) directories", :green, :bold) *
      "\n  " * cstr(rpad("weighted", 12), :green) * cstr(@sprintf("%.4f ± %.4f × 10⁻⁶", ki_wmean, ki_wmerr), :magenta, :bold) *
      cstr(@sprintf("   (χ²/dof = %.2f / %d, 1σ errors)", ki_chi2, ki_dof), :green) *
      "\n  " * cstr(rpad("mean ± std", 12), :green) * cstr(@sprintf("%.4f ± %.4f × 10⁻⁶", ki_mean, ki_std), :magenta, :bold)

# -----------------------------------------------------------------------------
# FINAL TABLE — kᵢ, s_CQD and s_QM per directory as  value ± stat ± sys
#   stat : Student-t half-width from the `_with_error` fitters (95 %)
#   sys  : tail-choice systematic (plateau spread of the convergence scan, 1σ)
# Last row: inverse-variance weighted mean over the directories (weights
# 1/(se² + sys²), se = 1σ standard error of the fit), quoted with its 1σ error
# and the consistency χ²/dof.
# Printed to the console and written to final_table.txt.
# -----------------------------------------------------------------------------
pm3(v, s, y; d = 4) = @sprintf("%.*f ± %.*f ± %.*f", d, v, d, s, d, y)     # value ± stat ± sys
pm2(v, e; d = 4)    = @sprintf("%.*f ± %.*f", d, v, d, e)                   # value ± total

# (wm_ki — the kᵢ weighted mean — was computed above, with the same stat ⊕ sys errors)
# weights from 1σ errors: standard error (se) ⊕ tail systematic — not the 95 % half-widths
wm_scq = weighted_mean(df_all.scale_cqd, sqrt.(df_all.scale_cqd_se .^ 2 .+ df_all.scale_cqd_sys .^ 2))
wm_sqm = weighted_mean(df_all.scale_qm,  sqrt.(df_all.scale_qm_se .^ 2  .+ df_all.scale_qm_sys .^ 2))
# z_init in μm; with FIT_ZINIT = false all errors are 0 → no weighted mean
zi_ok   = FIT_ZINIT
wm_zcq  = zi_ok ? weighted_mean(1e3 .* df_all.zinit_cqd, 1e3 .* sqrt.(df_all.zinit_cqd_se .^ 2 .+ df_all.zinit_cqd_sys .^ 2)) : nothing
wm_zqm  = zi_ok ? weighted_mean(1e3 .* df_all.zinit_qm,  1e3 .* sqrt.(df_all.zinit_qm_se .^ 2  .+ df_all.zinit_qm_sys .^ 2))  : nothing
chi2s(w) = (w === nothing || w.dof < 1) ? "—" : @sprintf("χ²/dof = %.1f/%d", w.chi2, w.dof)
pm2w(w; d = 4) = w === nothing ? "—" : pm2(w.mean, w.err; d = d)

final_tbl = vcat(
    hcat(df_all.dir,
         pm3.(df_all.ki,        df_all.ki_err,        df_all.ki_sys),
         pm3.(df_all.scale_cqd, df_all.scale_cqd_err, df_all.scale_cqd_sys),
         pm3.(1e3 .* df_all.zinit_cqd, 1e3 .* df_all.zinit_cqd_err, 1e3 .* df_all.zinit_cqd_sys; d = 2),
         pm3.(df_all.scale_qm,  df_all.scale_qm_err,  df_all.scale_qm_sys),
         pm3.(1e3 .* df_all.zinit_qm,  1e3 .* df_all.zinit_qm_err,  1e3 .* df_all.zinit_qm_sys;  d = 2)),
    permutedims(["Weighted mean", pm2(wm_ki.mean, wm_ki.err), pm2(wm_scq.mean, wm_scq.err), pm2w(wm_zcq; d = 2),
                 pm2(wm_sqm.mean, wm_sqm.err), pm2w(wm_zqm; d = 2)]),
    permutedims(["Consistency",   chi2s(wm_ki), chi2s(wm_scq), chi2s(wm_zcq), chi2s(wm_sqm), chi2s(wm_zqm)]),
)
final_title  = "FINAL RESULTS (with z_init) — nz = $(NZ_EXP), λ0 = $(λ0_EXP) | tail I ≥ $(I_PLATEAU) A ($(TAIL_SCALE_MODE)) | value ± stat ± sys"
final_labels = [["Directory", "CQD  kᵢ", "CQD  scale s", "CQD  z_init", "QM  scale s", "QM  z_init"],
                ["",          "(×10⁻⁶)", "",             "(μm)",        "",            "(μm)"]]
print_table(final_tbl;
    title         = final_title,
    column_labels = final_labels,
    alignment     = [:l, :c, :c, :c, :c, :c],
    highlighters  = [TextHighlighter((tbl, i, j) -> i > nrow(df_all), crayon"bold magenta")],
    fit_table_in_display_horizontally = false,
    fit_table_in_display_vertically   = false)
zb_lines = join([@sprintf("    %-10s [%.2f, %.2f] μm", d, 1e3 * zinit_bounds(d)[1], 1e3 * zinit_bounds(d)[2])
                  for d in DATA_DIRECTORIES], "\n")
final_legend = """
Uncertainties:  value ± stat ± sys
  stat : statistical error of the final fit (tail I ≥ $(I_PLATEAU) A), from the `_with_error` fitters:
         Student-t half-width at 95 % confidence = t-quantile(dof) × standard error, the
         standard error coming from the covariance σ²(JᵀWJ)⁻¹ of the fit (finite-difference Jacobian).
  sys  : tail-choice systematic = standard deviation of the parameter over the plateau of the
         tail-convergence scan (all tails with I_min ≥ $(I_PLATEAU) A), i.e. how much the result
         moves when the number of high-current points used in the fit is changed. Heuristic:
         the plateau tails are nested (each contains the shorter ones), so their values are
         strongly correlated and this spread is only a rough (likely low) estimate.
  Weighted mean : Σwᵢvᵢ/Σwᵢ with wᵢ = 1/(seᵢ² + sysᵢ²), all at 1σ (se = standard error of the fit,
                  i.e. stat / t-quantile); its error is 1/√Σwᵢ (single total ±, 1σ).
  Consistency   : χ² = Σwᵢ(vᵢ − mean)², dof = n − 1; χ²/dof ≫ 1 means the directories scatter
                  more than their quoted 1σ errors.
  z_init brackets per directory (ZINIT_BOUNDS_DIR, default ZINIT_BOUNDS):
$(zb_lines)
  z_init equal to an end of its directory's bracket means the fit stopped at that edge
         (sys ≈ 0 then only says every tail hit the same bound, not that z_init is well determined).
"""
println(final_legend)
open(joinpath(RUN_OUTDIR, "final_table.txt"), "w") do io
    print_table(io, final_tbl; title = final_title, column_labels = final_labels,
                 alignment = [:l, :c, :c, :c, :c, :c],
                 fit_table_in_display_horizontally = false,
                 fit_table_in_display_vertically   = false)
    println(io, final_legend)
end

# fig_all — kᵢ, calibration factors and z_init per directory (shared x)
xs  = 1:nrow(df_all)
fig = Figure(size = (1450, 1150))
Label(fig[0, 1], L"$n_{z} = %$(NZ_EXP)$, $\lambda_{0} = %$(λ0_EXP)$ | tail $I \geq %$(I_PLATEAU)$ A"; fontsize = 17, tellwidth = false)
dir_ticks = (collect(xs), string.(df_all.dir))
ax_kw_all = (xticks = dir_ticks, xminorgridvisible = false, xminorticksvisible = false)
# plain (unweighted) mean and median over the directories: mean → dotted, median → dash-dot, series colour
ki_mn,  ki_md  = mean(df_all.ki),        median(df_all.ki)
scq_mn, scq_md = mean(df_all.scale_cqd), median(df_all.scale_cqd)
sqm_mn, sqm_md = mean(df_all.scale_qm),  median(df_all.scale_qm)
zcq_mn, zcq_md = mean(1e3 .* df_all.zinit_cqd), median(1e3 .* df_all.zinit_cqd)   # μm
zqm_mn, zqm_md = mean(1e3 .* df_all.zinit_qm),  median(1e3 .* df_all.zinit_qm)    # μm
leg_all = (halign = :left, valign = :center, tellheight = false, labelsize = 14, framevisible = false, backgroundcolor = :transparent, patchsize = (35, 10))   # legends in column 2, right of each panel

p_kall = Axis(fig[1, 1]; ax_kw_all..., ylabel = L"$k_{i}\ \left(\times 10^{-6}\right)$")
hspan!(p_kall, ki_wmean - ki_wmerr, ki_wmean + ki_wmerr; color = (:blue, 0.2))
hlines!(p_kall, ki_wmean; color = :blue, linestyle = :dash, linewidth = 1,
    label = L"weighted mean $%$(fmt(ki_wmean, 4)) \pm %$(fmt(ki_wmerr, 2))$")
errorbars!(p_kall, xs, df_all.ki, df_all.ki_err_tot; color = :blue, whiskerwidth = 8)
# both error bars at 1σ (outer: se ⊕ sys, inner: se), consistent with the weighted mean
errorbars!(p_kall, xs, df_all.ki, df_all.ki_se; color = :blue, linewidth = 2, whiskerwidth = 4)
scatter!(p_kall, xs, df_all.ki; marker = :circle, markersize = 13, color = :white, strokecolor = :blue,
    strokewidth = 1, label = L"$k_{i}$ (stat $\oplus$ sys, $1\sigma$)")
scatter!(p_kall, xs, df_all.ki; marker = :circle, markersize = 9, color = :blue, label = L"$k_{i}$ (stat, $1\sigma$)")
hlines!(p_kall, ki_mn; color = :blue, linestyle = :dot,     linewidth = 1.5, label = L"mean $%$(fmt(ki_mn, 4))$")
hlines!(p_kall, ki_md; color = :blue, linestyle = :dashdot, linewidth = 1.5, label = L"median $%$(fmt(ki_md, 4))$")
Legend(fig[1, 2], p_kall; leg_all...)

p_sall = Axis(fig[2, 1]; ax_kw_all..., ylabel = L"scale $s$")
errorbars!(p_sall, xs, df_all.scale_cqd, df_all.scale_cqd_err; color = :red, whiskerwidth = 6)
scatter!(p_sall, xs, df_all.scale_cqd; marker = :circle, markersize = 11, color = :red, label = L"$s_{\mathrm{CQD}}$")
errorbars!(p_sall, xs, df_all.scale_qm, df_all.scale_qm_err; color = :purple, whiskerwidth = 6)
scatter!(p_sall, xs, df_all.scale_qm; marker = :diamond, markersize = 11, color = :purple, label = L"$s_{\mathrm{QM}}$")
hlines!(p_sall, scq_mn; color = :red,    linestyle = :dot,     linewidth = 1.5, label = L"mean $s_{\mathrm{CQD}} = %$(fmt(scq_mn, 4))$")
hlines!(p_sall, scq_md; color = :red,    linestyle = :dashdot, linewidth = 1.5, label = L"median $s_{\mathrm{CQD}} = %$(fmt(scq_md, 4))$")
hlines!(p_sall, sqm_mn; color = :purple, linestyle = :dot,     linewidth = 1.5, label = L"mean $s_{\mathrm{QM}} = %$(fmt(sqm_mn, 4))$")
hlines!(p_sall, sqm_md; color = :purple, linestyle = :dashdot, linewidth = 1.5, label = L"median $s_{\mathrm{QM}} = %$(fmt(sqm_md, 4))$")
Legend(fig[2, 2], p_sall; leg_all...)

p_zall = Axis(fig[3, 1]; ax_kw_all..., ylabel = L"$z_{\mathrm{init}}$ ($\mathrm{\mu m}$)", xticklabelrotation = π / 4)
hlines!(p_zall, 0.0; color = :black, linestyle = :dash, linewidth = 1)
errorbars!(p_zall, xs, 1e3 .* df_all.zinit_cqd, 1e3 .* df_all.zinit_cqd_err; color = :red, whiskerwidth = 6)
scatter!(p_zall, xs, 1e3 .* df_all.zinit_cqd; marker = :circle, markersize = 11, color = :red, label = L"$z_{\mathrm{init}}$ CQD")
errorbars!(p_zall, xs, 1e3 .* df_all.zinit_qm, 1e3 .* df_all.zinit_qm_err; color = :purple, whiskerwidth = 6)
scatter!(p_zall, xs, 1e3 .* df_all.zinit_qm; marker = :diamond, markersize = 11, color = :purple, label = L"$z_{\mathrm{init}}$ QM")
hlines!(p_zall, zcq_mn; color = :red,    linestyle = :dot,     linewidth = 1.5, label = L"mean CQD $%$(fmt(zcq_mn, 3))\ \mathrm{\mu m}$")
hlines!(p_zall, zcq_md; color = :red,    linestyle = :dashdot, linewidth = 1.5, label = L"median CQD $%$(fmt(zcq_md, 3))\ \mathrm{\mu m}$")
hlines!(p_zall, zqm_mn; color = :purple, linestyle = :dot,     linewidth = 1.5, label = L"mean QM $%$(fmt(zqm_mn, 3))\ \mathrm{\mu m}$")
hlines!(p_zall, zqm_md; color = :purple, linestyle = :dashdot, linewidth = 1.5, label = L"median QM $%$(fmt(zqm_md, 3))\ \mathrm{\mu m}$")
Legend(fig[3, 2], p_zall; leg_all...)

linkxaxes!(p_kall, p_sall, p_zall)
xlims!(p_zall, 0.5, nrow(df_all) + 0.5)
foreach(a -> hidexdecorations!(a; grid = false, ticks = false), (p_kall, p_sall))
rowgap!(fig.layout, 6)
save_fig(fig, joinpath(RUN_OUTDIR, "fig_ki_all_directories.$(FIG_EXT)"))

# -----------------------------------------------------------------------------
# fig_summary_all_directories — every directory's measured points together with
# ONE calibrated CQD curve and ONE calibrated QM curve built from the MEDIANS of
# the per-directory fits:
#     CQD: s̃_CQD·(z̃_init,CQD + ki_itp(I, k̃ᵢ))        QM: s̃_QM·(z̃_init,QM + zqm(I))
# (each directory was fitted with its own s and z_init; the median curves show the
#  typical calibrated model, not a joint fit of all the data)
# -----------------------------------------------------------------------------
# Each directory has its own tables (σ_b, background). The global curves need ONE pair of
# tables: those of the directory whose σ_b is closest to the median σ_b of the analysed ones.
const REF_TABLE_DIR = let sb = df_all.sigma_b_um
    String(df_all.dir[argmin(abs.(sb .- median(sb)))])
end
use_tables!(REF_TABLE_DIR)
@info cstr("Global (median / mean) model curves use the tables of ", :cyan) * cstr(REF_TABLE_DIR, :yellow, :bold) *
      cstr("  (σ_b = $(TABLE_INFO[REF_TABLE_DIR].sigma_b_um) μm)", :cyan)
ki_med    = median(df_all.ki);        zi_cqd_med = median(df_all.zinit_cqd);  s_cqd_med = median(df_all.scale_cqd)
zi_qm_med = median(df_all.zinit_qm);  s_qm_med   = median(df_all.scale_qm)
@info "Summary curves (medians over $(nrow(df_all)) directories)" ki_med zi_cqd_med_um = 1e3 * zi_cqd_med s_cqd_med zi_qm_med_um = 1e3 * zi_qm_med s_qm_med

dirs_ok  = [d for d in df_all.dir if haskey(DIR_DATA, d)]
# stroke colours: viridis without its pale-yellow end, so every open marker stays visible on white
cols_dir  = [get(cgrad(:viridis), t) for t in range(0.0, 0.85; length = max(length(dirs_ok), 2))][1:length(dirs_ok)]
mks_dir   = [:circle, :rect, :diamond, :utriangle, :dtriangle, :pentagon, :hexagon, :star5, :ltriangle, :rtriangle]

# fig_summary_all_directories; I_lo = lowest current of the median model curves
# (the x axis starts at 0.95·I_THRESHOLD, so I_lo < I_THRESHOLD extends them to the left edge)
function summary_all_directories_fig(I_lo)
    I_sum      = logspace10(I_lo, 1.00; n = 801)
    m_cqd_sum  = model_cqd(I_sum, ki_med, zi_cqd_med, s_cqd_med)
    m_qm_sum   = model_qm(I_sum, zi_qm_med, s_qm_med)
    mk_cqd_sum = log_mask(I_sum, m_cqd_sum)
    mk_qm_sum  = log_mask(I_sum, m_qm_sum)

    fig = Figure(size = (1700, 900))
    ax  = Axis(fig[1, 1]; LOGX..., LOGY...,
        # title  = L"All directories — $n_{z} = %$(NZ_EXP)$, $\lambda_{0} = %$(λ0_EXP)$, $\sigma_{\mathrm{conv}} = %$(1e3*σW_FIXED)\,\mathrm{\mu m}$",
        xlabel = "SG current (A)", ylabel = L"Peak position $(\mathrm{mm})$",     # same labels as fig003, fig004 and every plot against current
        # x range 0.95·I_THRESHOLD … 1.05 A holds less than two decades → explicit ticks (in A), minor ticks at 1…9 × 10ⁿ
        xticks = ([0.020, 0.040, 0.080, 0.100, 0.200, 0.400, 0.800, 1.000], ["0.02", "0.04", "0.08", "0.1", "0.2", "0.4", "0.8", "1"]),
        xminorticks = vcat((1:9) .* 1e-3, (1:9) .* 1e-2, (1:9) .* 1e-1, [1.0]), xminorgridvisible = true,
        xminorticksvisible = true, yminorticksvisible = true,
        xminorticksize = 4, yminorticksize = 4,
        yticks = decade_ticks([1e-3, 1e-2, 1e-1, 1.0, 10.0]),
        xlabelsize = 22, ylabelsize = 22, xticklabelsize = 17, yticklabelsize = 17, titlesize = 18)
    for (j, d) in enumerate(dirs_ok)
        dd = DIR_DATA[d]
        ok = log_mask(dd.I, dd.z)
        yerr_log!(ax, dd.I[ok], dd.z[ok], dd.δz[ok]; color = (cols_dir[j], 0.8))
        # open markers: transparent fill, the directory is told apart by stroke colour and shape
        scatter!(ax, dd.I[ok], dd.z[ok]; marker = mks_dir[mod1(j, length(mks_dir))], markersize = ms_dir,
                 color = :transparent, strokecolor = cols_dir[j], strokewidth = 1.3, label = d)
    end
    lines!(ax, I_sum[mk_qm_sum], m_qm_sum[mk_qm_sum]; color = :blue, linewidth = 2.5, linestyle = :dash,
        label = L"%$(QM_CURVE_LEGEND): $\tilde{z}_{\mathrm{init}} = %$(fmt(1e3*zi_qm_med, 3))\ \mathrm{\mu m}$, $\tilde{s} = %$(fmt(s_qm_med, 4))$")
    lines!(ax, I_sum[mk_cqd_sum], m_cqd_sum[mk_cqd_sum]; color = :red, linewidth = 2.5,
        label = L"Co-quantum dynamics: $\tilde{k}_{i} = %$(fmt(ki_med, 3))\times 10^{-6}$, $\tilde{z}_{\mathrm{init}} = %$(fmt(1e3*zi_cqd_med, 3))\ \mathrm{\mu m}$, $\tilde{s} = %$(fmt(s_cqd_med, 4))$")
    xlims!(ax, 0.95 * I_THRESHOLD, 1.05 * 1.0)        # 0.95·I_THRESHOLD … 1.05 A (same as fig003, fig004)
    axislegend(ax; position = :lt, labelsize = fs_leg_dir,    # ~ : median over the directories
               backgroundcolor = :transparent, framevisible = false)
    return fig
end
save_fig(summary_all_directories_fig(0.95 * I_THRESHOLD),     # curves reach the left edge, as in fig004
         joinpath(RUN_OUTDIR, "fig_summary_all_directories.$(FIG_EXT)"))

# -----------------------------------------------------------------------------
# Export file SG_fit_export.jld2 — every result of the run in one file
# (it replaces the former SG_ki_scale_all_directories.jld2):
#   meta/                       script, run stamp, analysed and failed directories, units, model
#   settings/                   experimental and simulation configuration, plateau, threshold
#   directories/<dir>/          fit results: ki, cqd_/qm_ scale & zinit, each with _ErrStat and _ErrSys,
#                               ki_ErrTot, profile interval of ki, correlations, χ²_red, ΔAIC/ΔBIC/ΔQAIC,
#                               z0 (+ _Err), tail and point counts;
#                               measured points: current, field, gradient, zf1 position (+ _Err);
#                               at those points relerr_qm/_cqd = (model − exp)/exp (dimensionless)
#                               and pull_qm/_cqd = (model − exp)/δz
#   directories/<dir>/qm/      s_QM·(z_init,QM + zqm(I)) on a dense current grid, with B and G
#   directories/<dir>/cqd/      s_CQD·(z_init,CQD + ki_itp(I, kᵢ)) on the same grid, with B and G
#   global/<stat>/qm/, global/<stat>/cqd/   parameters (ki, scale, zinit) and the same curves for
#                               stat = median | wmean (+ _Err = 1/√Σw, _chi2, _dof) | mean (+ _Err = std/√n, _std)
# Error suffixes:
#   _ErrStat = statistical error of the final fit (Student-t half-width, 95 %)
#   _SE      = 1σ standard error of the final fit (= _ErrStat / t-quantile)
#   _ErrSys  = tail-choice systematic (spread over the plateau of the tail scan, 1σ)
#   _ErrTot  = _SE ⊕ _ErrSys (1σ);   _Err = 1σ uncertainty of a measured or combined value
# Model comparison (per directory, CQD − QM; χ² in log space, see goodness_of_fit; k: CQD 3, QM 2):
#   chi2red_cqd/_qm     χ²/(N − k): does each model agree with the data within δz? ≈ 1 yes, ≫ 1 no
#   dAIC_cqd_minus_qm   ΔAIC = Δχ² + 2Δk;   which model is better, penalising the extra parameter
#   dBIC_cqd_minus_qm   ΔBIC = Δχ² + Δk ln N;   the same with a stronger parameter penalty
#   dQAIC_cqd_minus_qm  ΔQAIC = Δχ²/ĉ + 2Δk, ĉ = max(χ²_red,CQD, 1): ΔAIC corrected for χ²_red ≫ 1
#                       (AIC assumes χ²_red ≈ 1; otherwise the raw ΔAIC overstates the evidence)
#   Δ < 0 favours CQD; |Δ| > 2 notable, > 10 decisive.  When χ²_red ≫ 1, ΔQAIC is the one to quote.
# Model values are kept as computed: with z_init < 0 they can be ≤ 0 at the lowest currents.
# Units: current A, field T, gradient T/m, positions and z_init/z0 mm, kᵢ in units of 10⁻⁶.
# -----------------------------------------------------------------------------
I_dense = collect(range(1.0 / EXPORT_N_DENSE, 1.0; length = EXPORT_N_DENSE))   # (0, 1] A, step 0.5 mA
B_dense = TheoreticalSimulation.BvsI.(I_dense)                # T
G_dense = TheoreticalSimulation.GvsI.(I_dense)                # T/m
# δf ≈ |f(I+δI) − f(I−δI)|/2 for f = B or G (neither is linear through the origin)
prop_err(fun, I, δI) = abs.(fun.(I .+ δI) .- fun.(max.(I .- δI, 0.0))) ./ 2

export_path = joinpath(RUN_OUTDIR, "SG_fit_export.jld2")
jldopen(export_path, "w") do f
    f["meta/script"]      = @__FILE__
    f["meta/run_stamp"]   = RUN_STAMP
    f["meta/directories"] = String.(df_all.dir)
    f["meta/failed"]      = first.(dir_failed)            # directories that could not be analysed
    f["meta/units"] = "current A, field T, gradient T/m, positions/zinit/z0 mm, ki ×1e-6; " *
                      "_ErrStat = stat (95 % t half-width), _SE = stat (1σ standard error), " *
                      "_ErrSys = tail-choice systematic (1σ), _ErrTot = _SE ⊕ _ErrSys (1σ), " *
                      "_Err = 1σ uncertainty of a measured or combined value; " *
                      "relerr = (model − exp)/exp (dimensionless), pull = (model − exp)/δz"
    f["meta/dz_includes_z0_err"] = !FIT_ZINIT    # origin error δz0 folded into δz only without z_init
    f["meta/model"] = "QM: scale*(zinit + zqm(I));  CQD: scale*(zinit + z_CQD(I, ki))  (scale multiplies; = 1/scale of SG2026Q2_fit_ki_scale_z0_dirs.jl)"

    f["settings/nz_exp"]        = NZ_EXP
    f["settings/λ0_exp"]        = λ0_EXP
    f["settings/nz"]            = NZ_FIXED
    f["settings/λ0"]            = λ0_FIXED
    f["settings/σw_mm"]         = σW_FIXED                # tables of REF_TABLE_DIR (global curves)
    f["settings/I_plateau_A"]   = I_PLATEAU
    f["settings/I_threshold_A"] = I_THRESHOLD
    f["settings/table_run"]     = TABLE_RUN_DIR
    f["settings/ref_table_dir"] = REF_TABLE_DIR

    for r in eachrow(df_all)
        d  = String(r.dir)
        g  = "directories/" * d * "/"
        dd = DIR_DATA[d]
        use_tables!(d)                                    # the directory's own model curves
        f[g * "sigma_b_um"]         = TABLE_INFO[d].sigma_b_um
        f[g * "sigma_w_mm"]         = σW_FIXED
        f[g * "sigma_b_source"]     = TABLE_INFO[d].source
        f[g * "table_qm_path"]      = table_qm_path
        f[g * "table_cqd_path"]     = table_cqd_path
        # fit results
        f[g * "ki"]                 = r.ki
        f[g * "ki_ErrStat"]         = r.ki_err
        f[g * "ki_SE"]              = r.ki_se
        f[g * "ki_ErrSys"]          = r.ki_sys
        f[g * "ki_ErrTot"]          = r.ki_err_tot
        f[g * "ki_ci_profile"]      = [r.ki_ci_lo, r.ki_ci_hi]     # profile-likelihood interval (95 %)
        f[g * "cqd_scale"]          = r.scale_cqd
        f[g * "cqd_scale_ErrStat"]  = r.scale_cqd_err
        f[g * "cqd_scale_SE"]       = r.scale_cqd_se
        f[g * "cqd_scale_ErrSys"]   = r.scale_cqd_sys
        f[g * "cqd_zinit"]          = r.zinit_cqd
        f[g * "cqd_zinit_ErrStat"]  = r.zinit_cqd_err
        f[g * "cqd_zinit_SE"]       = r.zinit_cqd_se
        f[g * "cqd_zinit_ErrSys"]   = r.zinit_cqd_sys
        f[g * "qm_scale"]           = r.scale_qm
        f[g * "qm_scale_ErrStat"]   = r.scale_qm_err
        f[g * "qm_scale_SE"]        = r.scale_qm_se
        f[g * "qm_scale_ErrSys"]    = r.scale_qm_sys
        f[g * "qm_zinit"]           = r.zinit_qm
        f[g * "qm_zinit_ErrStat"]   = r.zinit_qm_err
        f[g * "qm_zinit_SE"]        = r.zinit_qm_se
        f[g * "qm_zinit_ErrSys"]    = r.zinit_qm_sys
        f[g * "corr_ki_zinit"]      = r.corr_ki_zinit
        f[g * "corr_ki_scale"]      = r.corr_ki_scale
        f[g * "chi2red_cqd"]        = r.chi2red_cqd
        f[g * "chi2red_qm"]         = r.chi2red_qm
        f[g * "dAIC_cqd_minus_qm"]  = r.dAIC_cqd_minus_qm
        f[g * "dBIC_cqd_minus_qm"]  = r.dBIC_cqd_minus_qm
        f[g * "dQAIC_cqd_minus_qm"] = r.dQAIC_cqd_minus_qm   # Δχ²/ĉ + 2Δk, ĉ = max(χ²_red,CQD, 1)
        f[g * "z0"]                 = r.z0_mm
        f[g * "z0_Err"]             = r.z0_err_mm
        f[g * "n_points"]           = r.n_points
        f[g * "n_tail"]             = r.n_tail
        f[g * "I_tail_min"]         = r.I_tail_min
        f[g * "outdir"]             = r.outdir
        # measured points used in the fits (I ≥ I_THRESHOLD)
        f[g * "current"]            = dd.I
        f[g * "current_Err"]        = dd.δI
        f[g * "magnetic_field"]     = TheoreticalSimulation.BvsI.(dd.I)
        f[g * "magnetic_field_Err"] = prop_err(TheoreticalSimulation.BvsI, dd.I, dd.δI)
        f[g * "gradient"]           = TheoreticalSimulation.GvsI.(dd.I)
        f[g * "gradient_Err"]       = prop_err(TheoreticalSimulation.GvsI, dd.I, dd.δI)
        f[g * "zf1_position"]       = dd.z
        f[g * "zf1_position_Err"]   = dd.δz
        # residuals of the calibrated models at the measured points (sign: model − exp)
        f[g * "relerr_qm"]          = dd.relerr_qm      # (model − exp)/exp, dimensionless
        f[g * "relerr_cqd"]         = dd.relerr_cqd
        f[g * "pull_qm"]            = dd.pull_qm        # (model − exp)/δz
        f[g * "pull_cqd"]           = dd.pull_cqd
        # calibrated model curves on the dense grid
        for (m, z) in (("qm",  model_qm(I_dense, r.zinit_qm, r.scale_qm)),
                       ("cqd", model_cqd(I_dense, r.ki, r.zinit_cqd, r.scale_cqd)))
            f[g * m * "/current"]        = I_dense
            f[g * m * "/magnetic_field"] = B_dense
            f[g * m * "/gradient"]       = G_dense
            f[g * m * "/zf1_position"]   = z
        end
    end

    # global: three summaries of the per-directory parameters, each with its calibrated curves
    #   global/median/  median over the directories (as fig_summary_all_directories)
    #   global/wmean/   weighted mean, w = 1/(se² + sys²) (1σ); _Err = 1/√Σw, plus chi2 and dof
    #   global/mean/    arithmetic mean; _Err = std/√n (standard error of the mean), _std = std
    n_dir = nrow(df_all)
    sem(v) = n_dir > 1 ? std(v) / sqrt(n_dir) : 0.0
    sdv(v) = n_dir > 1 ? std(v) : 0.0
    # z_init weighted means are in μm (nothing when FIT_ZINIT = false → plain mean, error 0)
    wz(wm, v) = wm === nothing ? (mean = mean(v), err = 0.0, chi2 = NaN, dof = 0) :
                                 (mean = wm.mean / 1e3, err = wm.err / 1e3, chi2 = wm.chi2, dof = wm.dof)
    wz_cqd, wz_qm = wz(wm_zcq, df_all.zinit_cqd), wz(wm_zqm, df_all.zinit_qm)
    stats = (
        median = (ki = ki_med,           s_cqd = s_cqd_med,             z_cqd = zi_cqd_med,
                  s_qm = s_qm_med,       z_qm = zi_qm_med),
        wmean  = (ki = wm_ki.mean,       s_cqd = wm_scq.mean,           z_cqd = wz_cqd.mean,
                  s_qm = wm_sqm.mean,    z_qm = wz_qm.mean),
        mean   = (ki = mean(df_all.ki),  s_cqd = mean(df_all.scale_cqd), z_cqd = mean(df_all.zinit_cqd),
                  s_qm = mean(df_all.scale_qm), z_qm = mean(df_all.zinit_qm)),
    )
    use_tables!(REF_TABLE_DIR)                            # global curves: reference tables
    for (name, p) in pairs(stats)
        g = "global/$(name)/"
        f[g * "qm/scale"]           = p.s_qm
        f[g * "qm/zinit"]           = p.z_qm
        f[g * "qm/current"]         = I_dense
        f[g * "qm/magnetic_field"]  = B_dense
        f[g * "qm/gradient"]        = G_dense
        f[g * "qm/zf1_position"]    = model_qm(I_dense, p.z_qm, p.s_qm)
        f[g * "cqd/ki"]             = p.ki
        f[g * "cqd/scale"]          = p.s_cqd
        f[g * "cqd/zinit"]          = p.z_cqd
        f[g * "cqd/current"]        = I_dense
        f[g * "cqd/magnetic_field"] = B_dense
        f[g * "cqd/gradient"]       = G_dense
        f[g * "cqd/zf1_position"]   = model_cqd(I_dense, p.ki, p.z_cqd, p.s_cqd)
    end
    # uncertainties of the weighted mean (1/√Σw) and its consistency χ²/dof
    for (k, w) in (("cqd/ki", wm_ki), ("cqd/scale", wm_scq), ("cqd/zinit", wz_cqd),
                   ("qm/scale", wm_sqm), ("qm/zinit", wz_qm))
        f["global/wmean/$(k)_Err"]  = w.err
        f["global/wmean/$(k)_chi2"] = w.chi2
        f["global/wmean/$(k)_dof"]  = w.dof
    end
    # spread of the arithmetic mean: standard error and standard deviation over the directories
    for (k, v) in (("cqd/ki", df_all.ki), ("cqd/scale", df_all.scale_cqd), ("cqd/zinit", df_all.zinit_cqd),
                   ("qm/scale", df_all.scale_qm), ("qm/zinit", df_all.zinit_qm))
        f["global/mean/$(k)_Err"] = sem(v)
        f["global/mean/$(k)_std"] = sdv(v)
    end
    f["global/n_directories"] = n_dir
end
archive_keys = list_jld2_entries(export_path)     # names-only reference of the archive layout
@info cstr("Export file written: ", :green) * cstr(export_path, :magenta)

@info cstr("Combined results written to ", :green) * cstr(RUN_OUTDIR, :magenta) *
      cstr("   (elapsed $(Dates.canonicalize(round(Dates.now() - T_START, Dates.Second))))", :green)

