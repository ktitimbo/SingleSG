# ==============================================================================
# Stern–Gerlach Experiment — Single-pass Gaussian blur width σ_b at zero current
# Author  : Kelvin Titimbo — Caltech
# Date    : December 2026
#
# ------------------------------------------------------------------------------
# WHY THIS SCRIPT
# ------------------------------------------------------------------------------
# SG2026Q2_fitting_profile.jl obtains the extra (instrumental) Gaussian blur in
# two Gaussian stages:
#   (i)  fit  G_exp = A·(F ⊗ G_w) + P_n   (w is fitted, then discarded),
#   (ii) subtract P_n, divide by A, deconvolve H from G_clean = F ⊗ H
#        (50 000 gradient iterations), then fit a Gaussian to H → σ_w.
# Stage (ii) re-estimates a width that stage (i) already contains, and the
# result depends on the deconvolution regularisation (λ, sym_weight, maxiter).
#
# This script measures the blur in ONE fit, directly on the raw camera profile:
#
#       y(z_j) = A · [F ⊗ G_σb](z_j − z0) + P_n(z_j)  +  noise(σ_j)
#
#   F       theoretical F=1 Stern–Gerlach profile at zero current (unit area),
#           the same one the old script uses (getProbDist_v3, :finite)
#   G_σb    normalised Gaussian kernel, standard deviation σ_b   ← the result
#   z0      offset from the measured centre (mean of fw F1/F2 peaks at I = 0);
#           fitted if FIT_SHIFT = true, fixed at 0 otherwise
#   A       integrated beam signal
#   P_n     degree-n polynomial background (stray light, detector offset)
#   σ_j     per-pixel uncertainty F1_err (fit weights only if WEIGHTING = :errors;
#           always used to report χ²_red)
#
# Output per date: σ_b ± δσ_b for every zero-current repeat, and their mean,
# std, SEM and inverse-variance weighted mean. The summary file uses the same
# layout/field names as `blur_conv_*.jld2` ("convolution" key, field
# `blurrGwidth_um`), so SG2026Q2_experiment_summary.jl can read it unchanged.
#
# The fit is repeated for every background degree in P_DEGREES; each output
# file name carries its date and/or degree label (_P02 … _P10):
#   sigma_b_fit_<date>_Pnn.png    per-date fits, one column per repeat
#   sigma_b_summary_Pnn.png/.csv  σ_b per date for degree nn
#   blur_sigma_b_Pnn.jld2         results for degree nn
#   sigma_b_degree_scan_P02-P10.png/.csv  mean σ_b per date vs degree, and ΔBIC
#   sigma_b_groups_Pnn.csv        σ_b averaged over each date group of DIR_LIST
#   sigma_b_groups_degree_scan_P02-P10.csv  group means ± SEM vs degree
#   sigma_b_final.jld2            everything above as plain arrays, plus the P_DEGREE_REF result per date
#                                 and per group (read by SG2026Q2_sim_tables_exp_estimator.jl)
# all in data_studies/SIGMAB2026_nz<k>_<timestamp>/ (k = z-binning, from the command line)
#
# ------------------------------------------------------------------------------
# ALGORITHM (variable projection + Fourier-space convolution)
# ------------------------------------------------------------------------------
# 1. Theory once per date: F on a fine, uniform, symmetric grid (THEORY_DZ_MM)
#    that covers the whole data window plus a margin; normalise ∫F dz = 1;
#    zero-pad to a power of two ≥ 2N and take its real FFT F̂(k) ONCE.
# 2. Blur + shift are exact multiplications in Fourier space:
#       F ⊗ G_σ (z − z0)  =  IFFT[ F̂(k) · exp(−2π²σ²k²) · exp(−2πi k z0) ]
#    (optionally · sinc(k Δpix) for the pixel box). No kernel truncation, no
#    O(N²) direct convolution; one inverse FFT per model evaluation.
# 3. The blurred theory is sampled at the camera pixel centres by linear
#    interpolation (fine grid ≪ pixel size).
# 4. For fixed (σ, z0) the model is LINEAR in (A, c₀…c_n). These are solved
#    exactly by weighted linear least squares (QR) — variable projection. The
#    nonlinear search is only over (log σ, z0):
#       a) coarse log-spaced scan of σ at z0 = 0 (global, no starting guess),
#       b) Nelder–Mead refinement of (log σ, z0) on the projected χ².
# 5. Uncertainties: full analytic Jacobian at the optimum,
#       ∂y/∂σ  = A·IFFT[F̂ T · (−4π²σk²)],  ∂y/∂z0 = A·IFFT[F̂ T · (−2πik)],
#       ∂y/∂A  = blurred theory,           ∂y/∂c  = polynomial basis,
#    Cov = (JᵀWJ)⁻¹ · s², with s² = RSS/dof (uniform weights) or max(χ²_red, 1)
#    (1/F1_err weights, Birge-scaled). σ_b's error therefore includes its
#    correlation with A, z0 and the background.
#    WEIGHTING defaults to :uniform. Against F1_err, χ²_red ≈ 10–60 (the theory
#    shape is not exact); with 1/F1_err weights the low-count wing pixels then
#    decide σ_b, and the repeat-to-repeat scatter is 3–5× larger.
# 6. Repeats at the lowest current (|I − I_min| ≤ ZERO_CURRENT_TOL) are fitted
#    independently; per date we report mean ± std ± SEM and the weighted mean.
# ==============================================================================

# ── Plotting (CairoMakie; same Computer Modern theme as SG_FIGURES_MAKIE.jl) ──
using CairoMakie, MathTeXEngine
const FIG_EXT  = "png"     # "png" | "pdf" | "svg"
const SAVE_FIG = true
const PX_PER_UNIT = 3      # png resolution factor
set_theme!(Theme(
    fonts    = (regular = texfont(:regular), bold = texfont(:bold),
                italic = texfont(:italic), bold_italic = texfont(:bolditalic)),
    fontsize = 14,
    Axis = (xlabelsize = 16, ylabelsize = 16, xticklabelsize = 13, yticklabelsize = 13,
            titlesize = 15, titlefont = :regular,
            xtickalign = 0.5, ytickalign = 0.5, xticksize = 6, yticksize = 6,
            xminorticksvisible = true, yminorticksvisible = true,
            xminortickalign = 0.5, yminortickalign = 0.5, xminorticksize = 3, yminorticksize = 3,
            xgridvisible = true, ygridvisible = true),
    Legend = (labelsize = 12, framevisible = false, rowgap = 0, patchsize = (18, 8)),
))
savefig_makie(fig, name) = SAVE_FIG && save(joinpath(OUTDIR, "$(name).$(FIG_EXT)"), fig; px_per_unit = PX_PER_UNIT)
using LaTeXStrings, Printf, PrettyTables
# ── Timing ────────────────────────────────────────────────────────────────────
using Dates
const T_START   = Dates.now()
const RUN_STAMP = Dates.format(T_START, "yyyymmddTHHMMSSsss")
# ── Numerics ──────────────────────────────────────────────────────────────────
using LinearAlgebra, FFTW, Optim
using Statistics, StatsBase
# ── Data I/O ──────────────────────────────────────────────────────────────────
using OrderedCollections, JLD2
LinearAlgebra.BLAS.set_num_threads(min(4, Sys.CPU_THREADS))
# ── Working directory & output ────────────────────────────────────────────────
cd(@__DIR__)
const HOSTNAME     = gethostname()
const PROGRAM_FILE = @__FILE__
const BASE_PATH    = raw"F:\SternGerlachExperiments"   # machine-specific
# camera z-binning: default 1, or from the command line, e.g. `julia SG2026Q2_sigma_b_fit.jl 2`
const WANTED_ZBINNING = isempty(ARGS) ? 1 : parse(Int, ARGS[1])
const OUTDIR       = joinpath(@__DIR__, "data_studies", "SIGMAB2026_nz$(WANTED_ZBINNING)_" * RUN_STAMP)
isdir(OUTDIR) || mkpath(OUTDIR)
@info "Output directory" path = OUTDIR
# ── Custom modules ────────────────────────────────────────────────────────────
include("./Modules/atoms.jl")
include("./Modules/samplings.jl")
include("./Modules/DataReading.jl")
include("./Modules/ProfileFitTools.jl")
include("./Modules/JLD2_MyTools.jl")
include("./Modules/TheoreticalSimulation.jl")
TheoreticalSimulation.set_magnetic_field!(:calibration)
TheoreticalSimulation.SAVE_FIG = SAVE_FIG
TheoreticalSimulation.FIG_EXT  = FIG_EXT
TheoreticalSimulation.OUTDIR   = OUTDIR

# ==============================================================================
# ATOM, CAMERA, BEAMLINE  (identical to SG2026Q2_fitting_profile.jl — keep in sync)
# ==============================================================================
const ATOM       = "39K"
const K39_params = TheoreticalSimulation.AtomParams(ATOM)

const CAM_PIXELSIZE        = 6.5e-6
const NX_PIXELS, NZ_PIXELS = (2160, 2560)

const T_CELSIUS  = 205
const T_K        = 273.15 + T_CELSIUS
const X_FURNACE  = 2.0e-3
const Z_FURNACE  = 100e-6
const X_SLIT     = 4.0e-3
const Z_SLIT     = 300e-6
const R_APERTURE = 5.8e-3 / 2
const Y_FURNACETOSLIT = 541.75e-3
const Y_SLITTOSG      = 44.0e-3
const y_SG            = 7.0e-2
const Y_SGTOSCREEN    = 395.25e-3
const Y_SGTOAPERTURE  = 1.0e-3
const R_TUBE          = 35e-3 / 2

const effusion_params = TheoreticalSimulation.BeamEffusionParams(
    X_FURNACE, Z_FURNACE, X_SLIT, Z_SLIT, Y_FURNACETOSLIT, T_K, K39_params)

let ts = TheoreticalSimulation
    ts.DEFAULT_camera_pixel_size  = CAM_PIXELSIZE
    ts.DEFAULT_x_pixels           = NX_PIXELS
    ts.DEFAULT_z_pixels           = NZ_PIXELS
    ts.DEFAULT_x_furnace          = X_FURNACE
    ts.DEFAULT_z_furnace          = Z_FURNACE
    ts.DEFAULT_x_slit             = X_SLIT
    ts.DEFAULT_z_slit             = Z_SLIT
    ts.DEFAULT_y_FurnaceToSlit    = Y_FURNACETOSLIT
    ts.DEFAULT_y_SlitToSG         = Y_SLITTOSG
    ts.DEFAULT_y_SG               = y_SG
    ts.DEFAULT_y_SGToScreen       = Y_SGTOSCREEN
    ts.DEFAULT_R_tube             = R_TUBE
    ts.DEFAULT_c_aperture         = R_APERTURE
    ts.DEFAULT_y_SGToAperture     = Y_SGTOAPERTURE
end

# ==============================================================================
# FIT CONFIGURATION
# ==============================================================================
# WANTED_ZBINNING (camera z-binning) is set near the top, before OUTDIR, from ARGS (default 2)
const WANTED_SMOOTH    = 0.01      # only selects the JLD2 key; the RAW profile is fitted
const P_DEGREES        = 2:10      # polynomial background degrees scanned; every one is fitted and saved
                                    # (odd degrees add nothing: the problem is symmetric about z = 0)
const P_DEGREE_REF     = 8         # reference degree (BIC-preferred), highlighted in the cross-degree summary
const ZERO_CURRENT_TOL = 0.0003    # [A] repeats with |I| − I_min ≤ tol are "zero current"
const THEORY_DZ_MM     = 0.002     # fine theory grid spacing [mm] (pixel = 6.5 µm × nz)
const THEORY_MARGIN_MM = 1.0       # theory grid extends this far beyond the data window
const FIT_HALFWIDTH_MM = nothing   # nothing → symmetric window as in the old script
const FIT_SHIFT        = true      # true: fit the centring offset z0 | false: z0 = 0, i.e. centre fixed at the
                                    # measured fw F1/F2 midpoint (mean over the zero-current repeats).
                                    # Either way σ_b agrees to < 0.2 µm (tested on all dates).
const WEIGHTING        = :uniform  # :uniform (OLS, like stage 1 of the old script) | :errors (1/F1_err)
const INCLUDE_PIXEL_BOX = true    # true: model the pixel box explicitly, so σ_b excludes it
                                    # (false keeps σ_b comparable with the old σ_w)
const SIGMA_SCAN_UM    = exp.(range(log(2.0), log(800.0); length = 90))   # coarse scan [µm]

# Dates in groups: every date is fitted on its own, and at the end the per-date results
# are also averaged within each bracketed group (e.g. one group per measurement campaign).
const DIR_LIST = [
    ["20260819"], 
    ["20260821", "20260826", "20260827", "20260831", "20260902"],
    ["20260903"],
    ["20261105", "20261111", "20261112", "20261113", "20261116", "20261118"],
]
const DIR_FLAT = reduce(vcat, DIR_LIST)          # all dates, in group order
allunique(DIR_FLAT) || error("DIR_LIST: a date appears more than once")
"Group label: its first and last date."
glabel(g) = length(g) == 1 ? g[1] : "$(first(g))–$(last(g))"
const GROUP_COLORS = Makie.wong_colors()[[6, 1, 3, 4, 2, 5, 7]]
gcolor(j) = GROUP_COLORS[mod1(j, length(GROUP_COLORS))]

"""
    group_stats(res, g)

Average of the per-date results `res` over the dates of group `g`:
mean of the date means, between-date std and SEM (the spread between dates is the
honest error here: it is far larger than the fit errors), and the inverse-variance
weighted mean of the per-date weighted means with its (statistical only) error.
"""
function group_stats(res, g)
    s  = [res[d].sigma_b_um for d in g]
    sw = [res[d].sigma_b_w_um for d in g]
    w  = [1 / res[d].sigma_b_w_err_um^2 for d in g]
    n  = length(s)
    return (n = n, mean = mean(s), std = n > 1 ? std(s) : NaN, sem = n > 1 ? std(s) / sqrt(n) : NaN,
            min = minimum(s), max = maximum(s), wmean = sum(w .* sw) / sum(w), wmean_err = sqrt(1 / sum(w)),
            z0_um = mean(res[d].z0_um for d in g), chi2_red = mean(res[d].chi2_red for d in g))
end

summary_path(dir) = joinpath(BASE_PATH, "EXPDATA_ANALYSIS", "summary", dir, dir * "_report_summary.jld2")

# ── Preflight: every input readable before any fitting ────────────────────────
let problems = String[]
    for dir in DIR_FLAT
        path = summary_path(dir)
        if !isfile(path)
            push!(problems, "$dir : file not found ($path)"); continue
        end
        try
            jldopen(path, "r") do f
                key = JLD2_MyTools.make_keypath_exp(dir, WANTED_ZBINNING, WANTED_SMOOTH)
                haskey(f, key) || push!(problems, "$dir : missing key \"$key\"")
            end
        catch err
            push!(problems, "$dir : cannot be opened — $(sprint(showerror, err))")
        end
    end
    isempty(problems) || error("Input preflight failed:\n  " * join(problems, "\n  "))
    @info "Preflight OK" dates = length(DIR_FLAT) groups = length(DIR_LIST)
end

# ==============================================================================
# THEORY
# ==============================================================================
"""
    theory_profile_F1(I0, z_m) -> Vector{Float64}

Unnormalised F=1 line shape on `z_m` [m] at current `I0` [A]: incoherent sum
over the F=1 mF sublevels of `getProbDist_v3` (same as the old script).
"""
function theory_profile_F1(I0::Real, z_m::AbstractVector{<:Real})
    𝒢     = TheoreticalSimulation.GvsI(I0)
    μ_eff = [TheoreticalSimulation.μF_effective(I0, v[1], v[2], K39_params)
             for v in TheoreticalSimulation.fmf_levels(K39_params; Fsel = 1)]
    return mapreduce(μF -> TheoreticalSimulation.getProbDist_v3(
                         μF, 𝒢, z_m, K39_params, effusion_params; pdf = :finite),
                     +, μ_eff)
end

"""
    BlurModel

Precomputed Fourier-space data for one theory profile: fine grid `z` [mm],
spacing `h`, padded FFT length `nfft`, frequencies `k` [1/mm], `F̂`, an optional
fixed transfer function `T0` (pixel box), and the linear interpolation
(indices `i0`, weights `wt`) that maps the fine grid onto the pixel centres.
"""
struct BlurModel
    z    :: Vector{Float64}
    h    :: Float64
    n    :: Int
    nfft :: Int
    k    :: Vector{Float64}
    Fhat :: Vector{ComplexF64}
    T0   :: Vector{Float64}
    i0   :: Vector{Int}
    wt   :: Vector{Float64}
end

function BlurModel(z_fine::Vector{Float64}, F::Vector{Float64}, z_data::AbstractVector{<:Real};
                   pixel_mm::Union{Nothing,Real} = nothing)
    h    = z_fine[2] - z_fine[1]
    n    = length(z_fine)
    nfft = nextpow(2, 2n)
    Fn   = F ./ (sum(F) * h)                       # ∫F dz = 1
    Fhat = rfft(vcat(Fn, zeros(nfft - n)))
    k    = rfftfreq(nfft, 1 / h)                   # cycles per mm
    T0   = pixel_mm === nothing ? ones(length(k)) : sinc.(k .* pixel_mm)
    # linear interpolation fine grid → data points
    s  = (z_data .- z_fine[1]) ./ h
    i0 = clamp.(floor.(Int, s) .+ 1, 1, n - 1)
    wt = s .- (i0 .- 1)
    return BlurModel(z_fine, h, n, nfft, k, Fhat, T0, i0, wt)
end

@inline sample(m::BlurModel, v) = @. (1 - m.wt) * v[m.i0] + m.wt * v[m.i0 + 1]

"""
    blurred(m, σ, z0; deriv=false)

F ⊗ G_σ shifted by z0, sampled at the data points. With `deriv=true`
also returns ∂/∂σ and ∂/∂z0 (analytic, in Fourier space).
"""
function blurred(m::BlurModel, σ::Real, z0::Real; deriv::Bool = false)
    T   = @. m.T0 * exp(-2π^2 * σ^2 * m.k^2) * cis(-2π * m.k * z0)
    FT  = m.Fhat .* T
    g   = sample(m, irfft(FT, m.nfft)[1:m.n])
    deriv || return g
    dσ  = sample(m, irfft(FT .* (-4π^2 * σ .* m.k .^ 2), m.nfft)[1:m.n])
    dz0 = sample(m, irfft(FT .* (-2π * im .* m.k),       m.nfft)[1:m.n])
    return g, dσ, dz0
end

# ==============================================================================
# VARIABLE-PROJECTION FIT
# ==============================================================================
"""
    poly_basis(z, n) -> Matrix

Orthonormal (on the data points) polynomial basis of degree n in the
standardised coordinate t = (z − μ)/s — numerically stable for n ≈ 6–10.
"""
function poly_basis(z::AbstractVector, n::Integer)
    t = (z .- mean(z)) ./ std(z)
    X = hcat((t .^ j for j in 0:n)...)
    return Matrix(qr(X).Q)[:, 1:n+1]
end

"""
    project(m, B, y, w, σ, z0) -> (χ², β, g)

For fixed (σ, z0) solve the weighted linear least squares for β = [A; c]
with design matrix [g  B]; return χ², β and the blurred theory g.
"""
function project(m::BlurModel, B::Matrix{Float64}, y::Vector{Float64}, w::Vector{Float64},
                 σ::Real, z0::Real)
    g  = blurred(m, σ, z0)
    X  = hcat(g, B)
    β  = (w .* X) \ (w .* y)                     # QR-based weighted LSQ
    r  = w .* (y .- X * β)
    return sum(abs2, r), β, g
end

"""
    fit_sigma_b(m, z, y, err; n) -> NamedTuple

One-shot fit of y = A·(F⊗G_σb)(z − z0) + P_n(z). See header (steps 4–5).
"""
function fit_sigma_b(m::BlurModel, z::Vector{Float64}, y::Vector{Float64}, err::Vector{Float64};
                     n::Integer)
    B = poly_basis(z, n)
    # Fitting weights. :uniform (default) — ordinary least squares, like stage 1
    # of the old script; :errors — 1/F1_err. F1_err is always used to report
    # the goodness of fit χ²_red, whatever the fitting weights.
    w = WEIGHTING === :errors ? 1 ./ err : ones(length(y))

    # (a) coarse global scan in σ at z0 = 0
    σscan = 1e-3 .* SIGMA_SCAN_UM                      # mm
    χscan = [project(m, B, y, w, s, 0.0)[1] for s in σscan]
    σ0    = σscan[argmin(χscan)]

    # (b) Nelder–Mead on the projected χ² in (log σ, z0)
    obj(p) = project(m, B, y, w, exp(p[1]), FIT_SHIFT ? p[2] : 0.0)[1]
    p0     = FIT_SHIFT ? [log(σ0), 0.0] : [log(σ0)]
    res    = Optim.optimize(obj, p0, NelderMead(),
                            Optim.Options(g_tol = 1e-12, x_abstol = 1e-10, iterations = 5_000))
    p̂      = Optim.minimizer(res)
    σ̂      = exp(p̂[1])
    ẑ0     = FIT_SHIFT ? p̂[2] : 0.0
    χ², β, g = project(m, B, y, w, σ̂, ẑ0)
    Â      = β[1]

    # (c) analytic Jacobian → covariance of θ = (σ, [z0], A, c…)
    _, dσ, dz0 = blurred(m, σ̂, ẑ0; deriv = true)
    J   = FIT_SHIFT ? hcat(Â .* dσ, Â .* dz0, g, B) : hcat(Â .* dσ, g, B)
    Jw  = w .* J
    dof = length(y) - size(J, 2)
    # parameter covariance:
    #   :errors  → (JᵀWJ)⁻¹ · max(χ²_red, 1)   (Birge-scaled)
    #   :uniform → (JᵀJ)⁻¹ · RSS/dof           (noise level estimated from the residuals)
    s²  = WEIGHTING === :errors ? max(χ² / dof, 1.0) : χ² / dof
    cov = inv(Symmetric(Jw' * Jw)) .* s²
    se  = sqrt.(diag(cov))
    # goodness of fit against the per-pixel errors (independent of the weighting)
    resid = y .- (Â .* g .+ B * β[2:end])
    χ²e   = sum(abs2, resid ./ err)
    χ²r   = χ²e / dof

    # χ² profile along σ at fixed ẑ0 (diagnostic plot)
    χprof = [project(m, B, y, w, s, ẑ0)[1] for s in σscan]

    return (
        sigma_b_um      = 1e3 * σ̂,
        sigma_b_err_um  = 1e3 * se[1],
        z0_um           = 1e3 * ẑ0,
        z0_err_um       = FIT_SHIFT ? 1e3 * se[2] : 0.0,
        A               = Â,
        A_err           = se[FIT_SHIFT ? 3 : 2],
        chi2            = χ²e,          # vs F1_err
        chi2_red        = χ²r,          # vs F1_err
        chi2_obj        = χ²,           # objective actually minimised
        dof             = dof,
        rss             = sum(abs2, resid),   # unweighted residual sum of squares (for BIC)
        npar            = size(J, 2),
        npts            = length(y),
        converged       = Optim.converged(res),
        at_scan_edge    = σ̂ ≤ σscan[2] || σ̂ ≥ σscan[end-1],
        model           = Â .* g .+ B * β[2:end],
        background      = B * β[2:end],
        signal          = Â .* g,
        sigma_scan_um   = SIGMA_SCAN_UM,
        dchi2_profile   = (χprof .- χ²) ./ s²,   # Δχ² scaled by the noise level
    )
end


# ==============================================================================
# FIGURES (CairoMakie)
# ==============================================================================
const C_DATA  = :gray30
const C_MODEL = :crimson
const C_BG    = :royalblue
const ZOOM_MM = 1.6          # half-width of the zoomed panels [mm]

"Output label for degree P, used in every file name: P02 … P10."
plabel(P) = @sprintf("P%02d", P)

"""
    plot_date(dir, P, d, sel, zfit, reps)

One column per zero-current repeat:
  row 1 — data, A·(F⊗G_σb)+P_n and the background P_n (zoom)
  row 2 — data − background vs the convolution A·(F⊗G_σb) alone
  row 3 — residual in % of the peak signal
  row 4 — Δχ² profile along σ (z0 fixed at its best value)
Saved as `sigma_b_fit_<dir>_<Pnn>.<FIG_EXT>`.
"""
function plot_date(dir, P, d, sel, zfit, reps)
    n   = length(reps)
    fig = Figure(size = (430n + 80, 1150))
    for (j, r) in enumerate(reps)
        y  = collect(Float64, d[:F1_profile][r.row, sel])
        pk = maximum(r.signal)
        first_col = j == 1

        ttl = L"\textrm{row}\ %$(r.row):\ \sigma_{b} = %$(round(r.sigma_b_um; digits=1)) \pm %$(round(r.sigma_b_err_um; digits=1))\ \mu\textrm{m},\ z_{c} = %$(round(r.z0_um; digits=1))\ \mu\textrm{m}"
        a1 = Axis(fig[1, j]; title = ttl, ylabel = first_col ? "intensity (a.u.)" : "", xticklabelsvisible = false)
        scatter!(a1, zfit, y; markersize = 4, color = :white, strokecolor = C_DATA, strokewidth = 0.7, label = "data")
        lines!(a1, zfit, r.model; color = C_MODEL, linewidth = 1.8, label = L"A\,(F\otimes G_{\sigma_{b}}) + P_{%$(P)}")
        lines!(a1, zfit, r.background; color = C_BG, linewidth = 1.4, linestyle = :dash, label = L"P_{%$(P)}(z)")
        xlims!(a1, -ZOOM_MM, ZOOM_MM)
        first_col && axislegend(a1; position = :rt)

        a2 = Axis(fig[2, j]; ylabel = first_col ? "signal (a.u.)" : "", xticklabelsvisible = false)
        scatter!(a2, zfit, y .- r.background; markersize = 4, color = :white, strokecolor = C_DATA, strokewidth = 0.7,
                 label = "data − background")
        lines!(a2, zfit, r.signal; color = C_MODEL, linewidth = 1.8, label = L"A\,(F\otimes G_{\sigma_{b}})")
        xlims!(a2, -ZOOM_MM, ZOOM_MM)
        first_col && axislegend(a2; position = :rt)

        a3 = Axis(fig[3, j]; xlabel = L"z\ (\mathrm{mm})", ylabel = first_col ? "residual (% of peak)" : "")
        hlines!(a3, 0; color = :black, linewidth = 0.8)
        lines!(a3, zfit, 100 .* (y .- r.model) ./ pk; color = :black, linewidth = 0.9)
        xlims!(a3, -ZOOM_MM, ZOOM_MM)
        linkxaxes!(a1, a2, a3)

        a4 = Axis(fig[4, j]; xlabel = L"\sigma\ (\mu\mathrm{m})",
                  ylabel = first_col ? L"\Delta\chi^{2}" : "", title = L"\Delta\chi^{2}\ \textrm{profile}\ (z_{c}\ \textrm{fixed})")
        lines!(a4, r.sigma_scan_um, r.dchi2_profile; color = :black, linewidth = 1.5)
        vlines!(a4, r.sigma_b_um; color = C_MODEL, linewidth = 1.2)
        ylims!(a4, 0, 50); xlims!(a4, r.sigma_b_um / 2, r.sigma_b_um * 2)
    end
    rowsize!(fig.layout, 1, Relative(0.32)); rowsize!(fig.layout, 2, Relative(0.27))
    rowsize!(fig.layout, 3, Relative(0.18))
    zctxt = FIT_SHIFT ? "fitted" : "fixed at fw midpoint"
    Label(fig[0, :], L"\textrm{%$(dir):\ zero current repeats, single Gaussian blur}\ \ (n_{z} = %$(WANTED_ZBINNING),\ P_{%$(P)},\ z_{c}\ \textrm{%$(zctxt)})";
          fontsize = 17)
    savefig_makie(fig, "sigma_b_fit_$(dir)_$(plabel(P))")
    return fig
end

"""
    plot_summary(P, res, reps_by_dir)

σ_b per date for degree P: every repeat (small grey dots) and the date mean ± std of
repeats (fit error when there is a single repeat), with the all-date mean.
Saved as `sigma_b_summary_<Pnn>.<FIG_EXT>`.
"""
function plot_summary(P, res, reps_by_dir)
    dirs = collect(keys(res)); x = 1:length(dirs)
    μ    = [res[k].sigma_b_um for k in dirs]
    err  = [isnan(res[k].blurrGwidth_um_std) ? res[k].sigma_b_fit_err_um : res[k].blurrGwidth_um_std for k in dirs]
    fig = Figure(size = (1000, 480))
    zctxt = FIT_SHIFT ? "fitted" : "fixed"
    ax  = Axis(fig[1, 1]; ylabel = L"\sigma_{b}\ (\mu\mathrm{m})", xticks = (x, string.(dirs)), xticklabelrotation = π / 4,
               title = L"\sigma_{b}\ \textrm{per date}\ \ (n_{z} = %$(WANTED_ZBINNING),\ P_{%$(P)},\ z_{c}\ \textrm{%$(zctxt)},\ \textrm{weighting: %$(WEIGHTING)})",
               xminorticksvisible = false)
    for (k, dir) in enumerate(dirs)
        s = [r.sigma_b_um for r in reps_by_dir[dir]]
        scatter!(ax, fill(k, length(s)) .+ range(-0.12, 0.12; length = length(s)), s;
                 markersize = 5, color = (:gray40, 0.9), label = k == 1 ? "individual repeats" : nothing)
    end
    errorbars!(ax, x, μ, err; whiskerwidth = 8, color = C_BG, linewidth = 1.2)
    # open marker: solid outline, light translucent fill of the same colour, so the repeats show through
    scatter!(ax, x, μ; markersize = 13, color = (C_BG, 0.2), strokecolor = C_BG, strokewidth = 1.6,
             label = "mean ± std of repeats")
    # group means: dashed line over the group's dates, band = ± between-date std
    for (j, g) in enumerate(DIR_LIST)
        gs = group_stats(res, g)
        xr = [findfirst(==(first(g)), dirs) - 0.4, findfirst(==(last(g)), dirs) + 0.4]
        c  = gcolor(j)
        isnan(gs.std) || band!(ax, xr, fill(gs.mean - gs.std, 2), fill(gs.mean + gs.std, 2); color = (c, 0.12))
        lines!(ax, xr, fill(gs.mean, 2); color = c, linestyle = :dash, linewidth = 1.6,
               label = @sprintf("%s: %.1f ± %.1f µm (std %.1f)", glabel(g), gs.mean, gs.sem, gs.std))
        j < length(DIR_LIST) && vlines!(ax, xr[2] + 0.1; color = :gray60, linewidth = 0.8)
    end
    axislegend(ax; position = :rt, labelsize = 11)
    savefig_makie(fig, "sigma_b_summary_$(plabel(P))")
    return fig
end

"""
    plot_degree_scan(results, per_repeat)

Cross-degree summary:
  (a) mean σ_b per date vs polynomial degree (one line per date)
  (b) mean σ_b of each date group (DIR_LIST) ± between-date SEM vs degree
  (c) ΔBIC vs degree, summed over the zero-current repeats of each date, relative
      to that date's best degree — why a given degree is preferred
Saved as `sigma_b_degree_scan_P<min>-P<max>.<FIG_EXT>`.
"""
function plot_degree_scan(results, per_repeat)
    Ps    = collect(keys(results)); dirs = collect(keys(results[first(Ps)]))
    cols  = Makie.wong_colors()
    style(k) = (color = cols[mod1(k, length(cols))], linestyle = k > length(cols) ? :dash : :solid)
    fig = Figure(size = (1000, 1150))
    zctxt = FIT_SHIFT ? "fitted" : "fixed"
    a1 = Axis(fig[1, 1]; ylabel = L"\textrm{mean}\ \sigma_{b}\ (\mu\mathrm{m})", xticks = Ps, xticklabelsvisible = false,
              title = L"\sigma_{b}\ \textrm{per date vs background polynomial}\ P_{n}\ \ (n_{z} = %$(WANTED_ZBINNING),\ z_{c}\ \textrm{%$(zctxt)})",
              xminorticksvisible = false)
    for (k, dir) in enumerate(dirs)
        s = [results[P][dir].sigma_b_um for P in Ps]
        scatterlines!(a1, Ps, s; markersize = 7, linewidth = 1.3, style(k)..., label = dir)
    end
    vlines!(a1, P_DEGREE_REF; color = :gray50, linestyle = :dot, linewidth = 1.2)
    Legend(fig[1, 2], a1; nbanks = 1, labelsize = 11)

    a2 = Axis(fig[2, 1]; ylabel = L"\textrm{group mean}\ \sigma_{b}\ (\mu\mathrm{m})", xticks = Ps,
              xticklabelsvisible = false, xminorticksvisible = false)
    for (j, g) in enumerate(DIR_LIST)
        gs = [group_stats(results[P], g) for P in Ps]
        m  = [s.mean for s in gs]; se = [s.sem for s in gs]; c = gcolor(j)
        all(isnan, se) || errorbars!(a2, Ps, m, se; whiskerwidth = 8, color = c, linewidth = 1.2)
        scatterlines!(a2, Ps, m; markersize = 11, color = c, markercolor = (c, 0.2), strokecolor = c, strokewidth = 1.6,
                      label = glabel(g))
    end
    vlines!(a2, P_DEGREE_REF; color = :gray50, linestyle = :dot, linewidth = 1.2)
    Legend(fig[2, 2], a2; labelsize = 11, framevisible = false)

    a3 = Axis(fig[3, 1]; xlabel = L"\textrm{background polynomial degree}\ n\ (P_{n})", ylabel = L"\Delta\mathrm{BIC}\ \textrm{(per date, vs its best)}",
              xticks = Ps, xminorticksvisible = false, yscale = Makie.pseudolog10)
    for (k, dir) in enumerate(dirs)
        b = [sum(bic(r) for r in per_repeat[P][dir]) for P in Ps]
        scatterlines!(a3, Ps, b .- minimum(b); markersize = 7, linewidth = 1.3, style(k)...)
    end
    vlines!(a3, P_DEGREE_REF; color = :gray50, linestyle = :dot, linewidth = 1.2)
    linkxaxes!(a1, a2, a3)
    rowsize!(fig.layout, 1, Relative(0.42))
    savefig_makie(fig, "sigma_b_degree_scan_$(plabel(first(Ps)))-$(plabel(last(Ps)))")
    return fig
end

"BIC of one fit from its unweighted RSS: N·ln(RSS/N) + k·ln N."
bic(r) = r.npts * log(r.rss / r.npts) + r.npar * log(r.npts)

# ==============================================================================
# CLOSING TABLES (PrettyTables, coloured when the terminal supports it)
# ==============================================================================
const TABLE_IO  = IOContext(stdout, :displaysize => (1000, 400))   # never crop columns
const TABLE_FMT = TextTableFormat(borders = text_table_borders__unicode_rounded)
const TABLE_STY = TextTableStyle(title = crayon"bold", subtitle = crayon"dark_gray", row_group_label = crayon"bold")
const DBIC_BAD  = 100.0      # ΔBIC to a date's best degree above which P_DEGREE_REF is flagged as a poor background
"std of the repeats, or the single-fit error when there is one repeat."
std_or_fit(r) = isnan(r.blurrGwidth_um_std) ? r.sigma_b_fit_err_um : r.blurrGwidth_um_std

# Palette: foreground colours only (no backgrounds), readable on dark and light terminals.
# Each entry: crayon for the table, and the same style for the printed key.
const PAL = (
    best = (crayon"bold green",  (color = :green,      bold = true)),   # BIC-best degree of a date
    ref  = (crayon"bold blue",   (color = :light_blue, bold = true)),   # reference degree P_DEGREE_REF
    mean = (crayon"bold yellow", (color = :yellow,     bold = true)),   # group mean ± SEM
    flag = (crayon"red",         (color = :light_red,  bold = false)),  # P_DEGREE_REF fails the background test
    note = (crayon"cyan",        (color = :cyan,       bold = false)),  # worth a look, not a failure
)

"Print a colour key under a table: one `sample  meaning` line per entry."
function print_key(io, entries)
    println(io, "  Key:")
    for (style, sample, text) in entries
        print(io, "    "); printstyled(io, rpad(sample, 16); style...); println(io, "  ", text)
    end
    println(io)
end

"""
    print_degree_grid(results)

σ_b ± std of repeats for every date (rows, grouped as in DIR_LIST, each group closed by
its mean ± between-date SEM) and every background degree (columns). Green ★: the date's
BIC-best degree; bold blue column: P_DEGREE_REF; yellow: group means. A key follows the table.
"""
function print_degree_grid(results)
    Ps   = collect(keys(results)); jref = findfirst(==(P_DEGREE_REF), Ps)
    rows = Vector{String}[]; lab = String[]; kind = Symbol[]; bestc = Int[]; grp = Pair{Int,String}[]
    for g in DIR_LIST
        push!(grp, length(lab) + 1 => "  $(glabel(g))  ($(length(g)) date$(length(g) == 1 ? "" : "s"))")
        for d in g
            jb = argmin([results[P][d].bic for P in Ps])
            push!(rows, [@sprintf("%.2f ± %.2f%s", results[P][d].sigma_b_um, std_or_fit(results[P][d]), c == jb ? " ★" : "  ")
                         for (c, P) in enumerate(Ps)])
            push!(lab, d); push!(kind, :date); push!(bestc, jb)
        end
        length(g) > 1 && push!(rows, [(s = group_stats(results[P], g); @sprintf("%.2f ± %.2f  ", s.mean, s.sem)) for P in Ps])
        length(g) > 1 && (push!(lab, "mean ± SEM"); push!(kind, :mean); push!(bestc, 0))
    end
    isref(c) = jref !== nothing && c == jref
    hl = [
        TextHighlighter((D, i, c) -> kind[i] == :date && c == bestc[i], PAL.best[1]),
        TextHighlighter((D, i, c) -> kind[i] == :mean,                  PAL.mean[1]),
        TextHighlighter((D, i, c) -> isref(c),                          PAL.ref[1]),
    ]
    pretty_table(TABLE_IO, permutedims(reduce(hcat, rows));
        title          = "σ_b ± std of repeats [µm] vs background degree  (nz=$(WANTED_ZBINNING), z0 $(FIT_SHIFT ? "fitted" : "fixed"), weighting: $(WEIGHTING), pixel box: $(INCLUDE_PIXEL_BOX))",
        column_labels  = [["P$(P)" for P in Ps], [isref(c) ? "(ref)" : "" for c in eachindex(Ps)]],
        row_labels     = lab, row_group_labels = grp, stubhead_label = "Date",
        highlighters   = hl, alignment = :c, table_format = TABLE_FMT, style = TABLE_STY)
    print_key(TABLE_IO, [
        (PAL.best[2], "77.64 ± 0.38 ★", "green ★: the degree with the lowest BIC for that date (its best background polynomial)"),
        (PAL.ref[2],  "P$(P_DEGREE_REF) column",    "reference degree P_DEGREE_REF, used for the quoted result"),
        (PAL.mean[2], "mean ± SEM",     "group mean of the dates above ± between-date SEM (groups of DIR_LIST)"),
        ((;),         "77.43 ± 0.37",   "σ_b ± std of the zero-current repeats (fit error if only one repeat), µm"),
    ])
end

"""
    print_reference_table(results)

The result to quote: one row per date at P_DEGREE_REF (σ_b, std), the date's BIC-best
degree and σ_b there, their difference, ΔBIC of P_DEGREE_REF to the best degree, and a
robust z (median/MAD within the group). Red: ΔBIC > DBIC_BAD, i.e. P_DEGREE_REF does not
describe that date's background; such dates are left out of the extra "w/o flagged" row.
"""
function print_reference_table(results)
    Ps = collect(keys(results))
    haskey(results, P_DEGREE_REF) || (@warn "P_DEGREE_REF = $(P_DEGREE_REF) not in P_DEGREES: reference table skipped"; return)
    R  = results[P_DEGREE_REF]
    D  = Matrix{Any}(undef, 0, 7); lab = String[]; kind = Symbol[]; grp = Pair{Int,String}[]
    for g in DIR_LIST
        push!(grp, length(lab) + 1 => "  $(glabel(g))  ($(length(g)) date$(length(g) == 1 ? "" : "s"))")
        s   = [R[d].sigma_b_um for d in g]
        med = median(s); mad = 1.4826 * median(abs.(s .- med))
        bad = falses(length(g))
        for (k, d) in enumerate(g)
            b  = [results[P][d].bic for P in Ps]; jb = argmin(b)
            dB = R[d].bic - b[jb]; bad[k] = dB > DBIC_BAD
            σb = results[Ps[jb]][d].sigma_b_um
            D  = vcat(D, permutedims(Any[s[k], std_or_fit(R[d]), "P$(Ps[jb])", σb, σb - s[k], dB,
                                         mad > 0 ? (s[k] - med) / mad : NaN]))
            push!(lab, d); push!(kind, bad[k] ? :flag : :date)
        end
        if length(g) > 1                                   # a one-date group has no mean to add
            gs = group_stats(R, g)
            D  = vcat(D, permutedims(Any[gs.mean, gs.sem, "", "", "", "", ""])); push!(lab, "mean ± SEM"); push!(kind, :mean)
        end
        keep = g[.!bad]
        if any(bad) && length(keep) > 1
            D = vcat(D, permutedims(Any[mean(R[d].sigma_b_um for d in keep),
                                        std([R[d].sigma_b_um for d in keep]) / sqrt(length(keep)), "", "", "", "", ""]))
            push!(lab, "w/o flagged"); push!(kind, :mean2)
        end
    end
    hl = [
        TextHighlighter((D, i, c) -> kind[i] == :flag,                                    PAL.flag[1]),
        TextHighlighter((D, i, c) -> kind[i] in (:mean, :mean2),                          PAL.mean[1]),
        TextHighlighter((D, i, c) -> c == 3 && D[i, 3] == "P$(P_DEGREE_REF)",             PAL.best[1]),
        TextHighlighter((D, i, c) -> c == 3 && !isempty(D[i, 3]),                         PAL.note[1]),
        TextHighlighter((D, i, c) -> c == 5 && D[i, 5] isa Real && abs(D[i, 5]) > 1,      PAL.note[1]),
        TextHighlighter((D, i, c) -> c == 1,                                              crayon"bold"),
    ]
    pretty_table(TABLE_IO, D;
        title          = "σ_b at the reference degree P$(P_DEGREE_REF)  (nz=$(WANTED_ZBINNING), pixel box: $(INCLUDE_PIXEL_BOX))  — groups of DIR_LIST",
        column_labels  = [["σ_b", "std", "BIC best", "σ_b at best", "Δσ_b", "ΔBIC", "z"],
                          ["[µm]", "[µm]", "", "[µm]", "[µm]", "at P$(P_DEGREE_REF)", "robust"]],
        row_labels     = lab, row_group_labels = grp, stubhead_label = "Date",
        formatters     = [(v, i, j) -> v isa Real ? (isnan(v) ? "—" : j == 7 ? @sprintf("%+.1f", v) : j == 6 ? @sprintf("%.0f", v) : @sprintf("%.2f", v)) : v],
        highlighters   = hl, alignment = :c, table_format = TABLE_FMT, style = TABLE_STY)
    print_key(TABLE_IO, [
        (PAL.best[2], "P$(P_DEGREE_REF)",           "BIC best: the reference degree is also the date's best background degree"),
        (PAL.note[2], "P10  /  -2.54",  "BIC prefers another degree  /  |Δσ_b| > 1 µm between that degree and P$(P_DEGREE_REF)"),
        (PAL.flag[2], "whole row",      "P$(P_DEGREE_REF) does not describe this date's background (ΔBIC > $(round(Int, DBIC_BAD))); left out of \"w/o flagged\""),
        (PAL.mean[2], "mean ± SEM",     "group mean ± between-date SEM; \"w/o flagged\" = same without the red dates"),
        ((;),         "Δσ_b, ΔBIC, z",  "σ_b(best) − σ_b(P$(P_DEGREE_REF));  BIC(P$(P_DEGREE_REF)) − BIC(best);  (σ_b − group median)/MAD, — if undefined"),
    ])
end

# ==============================================================================
# MAIN LOOP — data, window and theory once per date, then every degree
# ==============================================================================
results    = OrderedDict(P => OrderedDict{Any, NamedTuple}() for P in P_DEGREES)          # P → date → summary
per_repeat = OrderedDict(P => OrderedDict{String, Vector{NamedTuple}}() for P in P_DEGREES) # P → date → repeats

for dir in DIR_FLAT
    @info "\e[1;94mDATASET\e[0m \e[1;93m$dir\e[0m"

    d = jldopen(summary_path(dir), "r") do f
        JLD2_MyTools.rehash_loaded(f[JLD2_MyTools.make_keypath_exp(dir, WANTED_ZBINNING, WANTED_SMOOTH)])
    end

    Ic  = d[:Currents]

    # zero-current repeats
    Iabs  = abs.(Ic)
    I_min = minimum(Iabs)
    idxs  = findall(I -> I - I_min ≤ ZERO_CURRENT_TOL, Iabs)
    I0    = mean(Iabs[idxs])

    # centre: arithmetic mean of the fw F1 and F2 peak positions, averaged over the
    # zero-current repeats (z0 is then fitted relative to it, or fixed at 0 if FIT_SHIFT = false)
    (fwF1, _), (fwF2, _) = d[:fw_F1_peak_pos_raw], d[:fw_F2_peak_pos_raw]
    C00 = mean(0.5 .* (fwF1[idxs] .+ fwF2[idxs]))
    z   = collect(Float64, d[:z_mm]) .- C00

    # fit window (symmetric about 0, as in the old script, unless overridden)
    halfw = FIT_HALFWIDTH_MM === nothing ?
            floor(min(maximum(z), abs(minimum(z))); digits = 1) : FIT_HALFWIDTH_MM
    sel   = findall(zi -> abs(zi) ≤ halfw, z)
    zfit  = z[sel]

    # theory once per date on a fine symmetric grid, then its FFT
    Lth    = halfw + THEORY_MARGIN_MM
    nhalf  = ceil(Int, Lth / THEORY_DZ_MM)
    z_fine = collect(THEORY_DZ_MM .* (-nhalf:nhalf))            # [mm], z=0 on a node
    F      = theory_profile_F1(I0, 1e-3 .* z_fine)
    pix_mm = 1e3 * CAM_PIXELSIZE * WANTED_ZBINNING
    m      = BlurModel(z_fine, F, zfit; pixel_mm = INCLUDE_PIXEL_BOX ? pix_mm : nothing)

    # data of the zero-current repeats
    ys   = [collect(Float64, d[:F1_profile][i, sel]) for i in idxs]
    errs = map(idxs) do i
        err = collect(Float64, d[:F1_err][i, sel])
        bad = .!(isfinite.(err) .& (err .> 0))
        any(bad) && (err[bad] .= median(err[.!bad]))           # guard against zero/NaN errors
        err
    end

    for P in P_DEGREES
        reps = NamedTuple[]
        for (k, i) in enumerate(idxs)
            r = fit_sigma_b(m, zfit, ys[k], errs[k]; n = P)
            push!(reps, merge((row = i, current_A = Ic[i]), r))
            @printf("  %s  row %3d  I=%+.5f A  σ_b = %7.2f ± %5.2f µm  z0 = %+6.2f µm  χ²_red = %.3f%s\n",
                    plabel(P), i, Ic[i], r.sigma_b_um, r.sigma_b_err_um, r.z0_um, r.chi2_red,
                    r.at_scan_edge ? "  ⚠ σ_b at scan edge" : "")
        end
        per_repeat[P][dir] = reps

        # ── per-date summary ──────────────────────────────────────────────────
        s    = [r.sigma_b_um for r in reps]
        δs   = [r.sigma_b_err_um for r in reps]
        nrep = length(s)
        wts  = 1 ./ δs .^ 2
        s_std = nrep > 1 ? std(s) : NaN

        # peak of the blurred theory (no background) on the fine grid, mean over repeats
        zmax = mean(begin
            gfine = irfft(m.Fhat .* m.T0 .* exp.(-2π^2 * (1e-3 * r.sigma_b_um)^2 .* m.k .^ 2) .*
                          cis.(-2π .* m.k .* 1e-3 * r.z0_um), m.nfft)[1:m.n]
            z_fine[argmax(gfine)]
        end for r in reps)

        results[P][dir] = (
            current_A          = I0,
            blurrGwidth_um     = mean(s),        # field read by SG2026Q2_experiment_summary.jl
            blurrGwidth_um_std = s_std,
            blurrGwidth_um_sem = nrep > 1 ? s_std / sqrt(nrep) : NaN,
            sigma_b_um         = mean(s),
            sigma_b_w_um       = sum(wts .* s) / sum(wts),   # inverse-variance weighted mean
            sigma_b_w_err_um   = sqrt(1 / sum(wts)),
            sigma_b_fit_err_um = mean(δs),       # typical single-fit (statistical) error
            z0_um              = mean(r.z0_um for r in reps),
            chi2_red           = mean(r.chi2_red for r in reps),
            bic                = sum(bic(r) for r in reps),  # summed over the repeats
            zmax_mm            = zmax,
            n_repeats          = nrep,
            centre_mm          = C00,            # absolute camera position of z = 0
            Pdegree            = P,
        )

        plot_date(dir, P, d, sel, zfit, reps)
    end
end

# ==============================================================================
# PER-DEGREE TABLES, FIGURES, FILES  (every file name carries its _Pnn label)
# ==============================================================================
for P in P_DEGREES
    res  = results[P]
    dirs = collect(keys(res))
    tbl  = reduce(vcat, [permutedims([res[k].current_A, res[k].n_repeats, res[k].sigma_b_um, res[k].blurrGwidth_um_std,
                                      res[k].blurrGwidth_um_sem, res[k].sigma_b_w_um, res[k].sigma_b_w_err_um,
                                      res[k].z0_um, res[k].chi2_red]) for k in dirs])
    pretty_table(tbl;
        title          = "σ_b — single-pass fit  (nz=$(WANTED_ZBINNING), P$(P), weighting: $(WEIGHTING), pixel box: $(INCLUDE_PIXEL_BOX))",
        column_labels  = ["I₀ [A]", "n", "σ_b mean [µm]", "std [µm]", "SEM [µm]",
                          "σ_b wmean [µm]", "± [µm]", "z0 [µm]", "χ²_red"],
        row_labels     = string.(dirs),
        stubhead_label = "Date",
        formatters     = [fmt__printf("%.5f", [1]), fmt__printf("%d", [2]),
                          fmt__printf("%.2f", 3:8), fmt__printf("%.3f", [9])],
        alignment      = :c,
        table_format   = TextTableFormat(borders = text_table_borders__unicode_rounded),
    )
    σ_all = [res[k].sigma_b_um for k in dirs]
    @info @sprintf("%s: σ_b (all dates) = %.2f ± %.2f µm  (mean ± between-date SEM, %d dates)",
                   plabel(P), mean(σ_all), length(σ_all) > 1 ? std(σ_all) / sqrt(length(σ_all)) : NaN, length(σ_all))

    # ── group averages ────────────────────────────────────────────────────────
    gstats = [group_stats(res, g) for g in DIR_LIST]
    pretty_table(reduce(vcat, [permutedims([s.n, s.mean, s.std, s.sem, s.min, s.max, s.wmean, s.wmean_err, s.z0_um, s.chi2_red])
                               for s in gstats]);
        title          = "σ_b — group averages of the per-date means  (nz=$(WANTED_ZBINNING), P$(P))",
        column_labels  = ["dates", "σ_b mean [µm]", "std [µm]", "SEM [µm]", "min [µm]", "max [µm]",
                          "σ_b wmean [µm]", "± stat [µm]", "z0 [µm]", "χ²_red"],
        row_labels     = glabel.(DIR_LIST),
        stubhead_label = "Group",
        formatters     = [fmt__printf("%d", [1]), fmt__printf("%.2f", 2:9), fmt__printf("%.3f", [10])],
        alignment      = :c,
        table_format   = TextTableFormat(borders = text_table_borders__unicode_rounded),
    )
    open(joinpath(OUTDIR, "sigma_b_groups_$(plabel(P)).csv"), "w") do io
        println(io, "group,first_date,last_date,n_dates,Pdegree,sigma_b_mean_um,std_um,sem_um,min_um,max_um,sigma_b_wmean_um,sigma_b_wmean_err_um,z0_um,chi2_red")
        for (j, (g, s)) in enumerate(zip(DIR_LIST, gstats))
            @printf(io, "%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", j, first(g), last(g), s.n, P,
                    s.mean, s.std, s.sem, s.min, s.max, s.wmean, s.wmean_err, s.z0_um, s.chi2_red)
        end
    end

    plot_summary(P, res, per_repeat[P])

    jldopen(joinpath(OUTDIR, "blur_sigma_b_$(plabel(P)).jld2"), "w") do f
        f["convolution"]         = res              # drop-in for SG2026Q2_experiment_summary.jl
        f["per_repeat"]          = per_repeat[P]
        f["groups/dates"]        = DIR_LIST
        f["groups/stats"]        = gstats           # one NamedTuple per group, same order as DIR_LIST
        f["meta/zbinning"]       = WANTED_ZBINNING
        f["meta/smoothing"]      = WANTED_SMOOTH
        f["meta/Pdegree"]        = P
        f["meta/fit_shift"]      = FIT_SHIFT
        f["meta/weighting"]      = string(WEIGHTING)
        f["meta/pixel_box"]      = INCLUDE_PIXEL_BOX
        f["meta/theory_dz_mm"]   = THEORY_DZ_MM
        f["meta/run_stamp"]      = RUN_STAMP
        f["meta/model"]          = "y = A·(F⊗G_σb)(z−z0) + P_n(z); VarPro + FFT; weighting = $(WEIGHTING)"
    end

    open(joinpath(OUTDIR, "sigma_b_summary_$(plabel(P)).csv"), "w") do io
        println(io, "date,Pdegree,current_A,n_repeats,sigma_b_um,std_um,sem_um,sigma_b_wmean_um,sigma_b_wmean_err_um,z0_um,chi2_red,bic")
        for k in dirs
            r = res[k]
            @printf(io, "%s,%d,%.6f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f\n", k, P, r.current_A, r.n_repeats,
                    r.sigma_b_um, r.blurrGwidth_um_std, r.blurrGwidth_um_sem, r.sigma_b_w_um,
                    r.sigma_b_w_err_um, r.z0_um, r.chi2_red, r.bic)
        end
    end
end

# ==============================================================================
# CROSS-DEGREE SUMMARY: mean σ_b per date for every degree, and which degree BIC prefers
# ==============================================================================
Ps    = collect(P_DEGREES)
dirs  = collect(keys(results[first(Ps)]))
σmat  = [results[P][d].sigma_b_um for d in dirs, P in Ps]
bmat  = [results[P][d].bic        for d in dirs, P in Ps]
bestP = [Ps[argmin(bmat[i, :])] for i in eachindex(dirs)]

print_degree_grid(results)        # σ_b ± std for every date and degree, BIC-best marked, group means
print_reference_table(results)    # the result to quote, at P_DEGREE_REF, with flags

Gm  = [group_stats(results[P], g).mean for g in DIR_LIST, P in Ps]
Gse = [group_stats(results[P], g).sem  for g in DIR_LIST, P in Ps]
open(joinpath(OUTDIR, "sigma_b_groups_degree_scan_$(plabel(first(Ps)))-$(plabel(last(Ps))).csv"), "w") do io
    println(io, join(vcat("group", "first_date", "last_date", ["sigma_b_P$(P)_um" for P in Ps], ["sem_P$(P)_um" for P in Ps]), ","))
    for (j, g) in enumerate(DIR_LIST)
        println(io, join(vcat(string(j), first(g), last(g), [@sprintf("%.4f", x) for x in Gm[j, :]],
                              [@sprintf("%.4f", x) for x in Gse[j, :]]), ","))
    end
end

plot_degree_scan(results, per_repeat)

open(joinpath(OUTDIR, "sigma_b_degree_scan_$(plabel(first(Ps)))-$(plabel(last(Ps))).csv"), "w") do io
    println(io, join(vcat("date", ["sigma_b_P$(P)_um" for P in Ps], ["bic_P$(P)" for P in Ps], "bic_best_P"), ","))
    for (i, d) in enumerate(dirs)
        println(io, join(vcat(d, [@sprintf("%.4f", x) for x in σmat[i, :]], [@sprintf("%.3f", x) for x in bmat[i, :]],
                              string(bestP[i])), ","))
    end
end

# ==============================================================================
# FINAL RESULT FILE — plain arrays only (no NamedTuples or custom types), so any
# script can read it with JLD2 alone; SG2026Q2_sim_tables_exp_estimator.jl uses it.
# ==============================================================================
let f_final = joinpath(OUTDIR, "sigma_b_final.jld2"),
    gid     = [findfirst(g -> d in g, DIR_LIST) for d in dirs],
    field(name) = [getfield(results[P][d], name) for d in dirs, P in Ps]
    jldopen(f_final, "w") do f
        # every date × every degree (rows = dates, columns = P_degrees)
        f["dates"]              = String.(dirs)
        f["group_of_date"]      = gid                       # index into "groups"
        f["groups"]             = [String.(g) for g in DIR_LIST]
        f["group_labels"]       = glabel.(DIR_LIST)
        f["P_degrees"]          = Ps
        f["sigma_b_um"]         = σmat                      # mean over the zero-current repeats
        f["std_um"]             = field(:blurrGwidth_um_std)
        f["sem_um"]             = field(:blurrGwidth_um_sem)
        f["fit_err_um"]         = field(:sigma_b_fit_err_um)
        f["wmean_um"]           = field(:sigma_b_w_um)
        f["wmean_err_um"]       = field(:sigma_b_w_err_um)
        f["z0_um"]              = field(:z0_um)
        f["chi2_red"]           = field(:chi2_red)
        f["n_repeats"]          = [results[first(Ps)][d].n_repeats for d in dirs]
        f["bic"]                = bmat
        f["bic_best_P"]         = bestP
        # the result to use: reference degree P_DEGREE_REF, per date and per group
        if haskey(results, P_DEGREE_REF)
            R  = results[P_DEGREE_REF]; gs = [group_stats(R, g) for g in DIR_LIST]
            f["ref/P"]              = P_DEGREE_REF
            f["ref/sigma_b_um"]     = [R[d].sigma_b_um for d in dirs]
            f["ref/std_um"]         = [R[d].blurrGwidth_um_std for d in dirs]
            f["ref/dbic_to_best"]   = [R[d].bic - minimum(results[P][d].bic for P in Ps) for d in dirs]
            f["ref/group_mean_um"]  = [s.mean for s in gs]   # mean of the per-date means
            f["ref/group_std_um"]   = [s.std  for s in gs]   # between-date std (NaN for one date)
            f["ref/group_sem_um"]   = [s.sem  for s in gs]
            f["ref/group_wmean_um"] = [s.wmean for s in gs]
            f["ref/group_wmean_err_um"] = [s.wmean_err for s in gs]
        end
        f["meta/zbinning"]      = WANTED_ZBINNING
        f["meta/pixel_box"]     = INCLUDE_PIXEL_BOX
        f["meta/fit_shift"]     = FIT_SHIFT
        f["meta/weighting"]     = string(WEIGHTING)
        f["meta/P_degree_ref"]  = P_DEGREE_REF
        f["meta/run_stamp"]     = RUN_STAMP
        f["meta/units"]         = "µm; matrices are dates × P_degrees"
    end
    @info "Final result file" path = f_final
end
JLD2_MyTools.tree_jld(joinpath(OUTDIR, "sigma_b_final.jld2"))   # every group and key, with type and size

@info "Done" outdir = OUTDIR runtime = Dates.canonicalize(Dates.now() - T_START)
