# ==============================================================================
# Stern–Gerlach Experiment — Simulation peak tables with the EXPERIMENTAL estimator
# Author  : Kelvin Titimbo — Caltech
# Date    : December 2026
#
# WHY
#   SG2026Q2_injection_recovery.jl showed that the data peaks (E_exp: bin by nz →
#   region above 10 % of the max → cubic spline λ0 → tallest maximum) and the
#   simulation peaks (E_sim: bin by nz → Gaussian σ_w = 75 µm → spline λ = 0.001)
#   are different estimators. Their disagreement (−30 % at 15 mA for nz = 1) is
#   far larger than the noise, and it biases kᵢ. Running the SAME estimator on
#   both sides makes that bias cancel by construction.
#
# WHAT
#   For every date in DIR_LIST, every nz ∈ NZ_LIST, every current, QM and every CQD kᵢ:
#     raw simulated F=1 histogram  (z_profile[:, 2] of the existing tables, 8 M atoms)
#       → Gaussian blur σ_b of the date's GROUP (see "σ_b" below)
#       → + background B = r(I)·A, with r(I) = B/A of THAT DATE's measured mean profiles
#         (only the 10 % region cut depends on it; the spline maximum does not)
#       → E_exp(λ0) for every λ0 ∈ LAM_LIST                → z_max_smooth_spline_mm
#   Written with the same key layout as the original tables, with σw = σ_b in
#   the key, so SG2026Q2_fit_ki_scale_z0_dirs.jl reads them unchanged after
#   pointing table_qm_path / table_cqd_path to the date's folder and setting
#   σW_FIXED = σ_b/1000 (both printed in the closing summary).
#
# σ_b
#   SIGMA_B_UM_FIXED = 80.0     → that value for every date
#   SIGMA_B_UM_FIXED = nothing  → from the newest data_studies/SIGMAB2026_nz<SIGMA_B_NZ>_<stamp>/
#                                 sigma_b_final.jld2 (SG2026Q2_sigma_b_fit.jl), at its reference degree:
#                                   :group → mean of the per-date σ_b over the date's group in the
#                                            DIR_LIST below (it need not match the σ_b run's groups)
#                                   :date  → the date's own σ_b
#   σ_b is rounded to whole µm: the table keys print σw to 1 µm (σw=%.3f mm).
#
# Usage:   julia -t 8 SG2026Q2_sim_tables_exp_estimator.jl              every date of DIR_LIST
#          julia -t 8 SG2026Q2_sim_tables_exp_estimator.jl 20261111 …   only these dates (still
#                                                                       averaged over their whole group)
# Output:  data_studies/SIMTABLES_EXPEST_<stamp>/
#            <date>/qm_f1_table_expest.jld2, cqd_up_table_expest.jld2, check_expest.png
#            tables_summary.jld2 / .csv   per date: group, σ_b used and its source, σW_FIXED,
#                                         table paths, and the measured background r(I) = B/A
#            backgrounds.png              r(I) of every date
# ==============================================================================
using JLD2, OrderedCollections, Statistics, LinearAlgebra, Printf, FFTW, Optim, BSplineKit, Dates
using CairoMakie, MathTeXEngine, LaTeXStrings
LinearAlgebra.BLAS.set_num_threads(1)
cd(@__DIR__)
include("./Modules/JLD2_MyTools.jl")

# ── configuration ─────────────────────────────────────────────────────────────
# Dates in groups (as in SG2026Q2_sigma_b_fit.jl). Each date gets its own tables, with its
# own background; σ_b is averaged over its group when SIGMA_B_AVERAGE = :group.
const DIR_LIST = [
    ["20260819"],
    ["20260821", "20260826", "20260827", "20260831", "20260902"],
    ["20260903"],
    ["20261105", "20261111", "20261112", "20261113", "20261116", "20261118"],
]
const SIGMA_B_UM_FIXED = nothing   # µm, or nothing → read from the newest σ_b run
const SIGMA_B_NZ       = 1         # which SIGMAB2026_nz<k>_* runs to read
const SIGMA_B_AVERAGE  = :group    # :group or :date

const NZ_LIST     = [1, 2, 4]
const LAM_LIST    = [0.01, 0.02, 0.05, 0.1]
const PEAK_THRESH = 0.1        # as my_process_framewise_maxima(…; peak_threshold = 0.1)
const MIN_REGION  = 10
const BG_EDGE_PX  = 200        # background B = median of this many pixels at each edge of the mean profile
const SRC_SIGMA_W = 0.075      # any existing σw key: only the raw column is used
const SRC_LAMBDA  = 0.01       # any existing λ0 key: only the raw column is used

const BASE_PATH = raw"F:\SternGerlachExperiments"
const SRC_QM  = joinpath(BASE_PATH, "SIMULATIONS", "2026Q2_SETUP", "QM_T205_8M_Bexp", "qm_screen_profiles_f1_table.jld2")
const SRC_CQD = joinpath(BASE_PATH, "SIMULATIONS", "2026Q2_SETUP", "CQD_T205_8M_Bexp", "cqd_8M_up_profiles.jld2")
const RUN_STAMP = Dates.format(Dates.now(), "yyyymmddTHHMMSSsss")
const OUTDIR    = joinpath(@__DIR__, "data_studies", "SIMTABLES_EXPEST_" * RUN_STAMP)

# ── which dates ───────────────────────────────────────────────────────────────
const DIR_FLAT = reduce(vcat, DIR_LIST)
allunique(DIR_FLAT) || error("DIR_LIST: a date appears more than once")
const DATES = isempty(ARGS) ? DIR_FLAT : String.(ARGS)
let bad = setdiff(DATES, DIR_FLAT)
    isempty(bad) || error("Dates not in DIR_LIST: $(bad)")
end
group_of(d) = findfirst(g -> d in g, DIR_LIST)
glabel(g) = length(g) == 1 ? g[1] : "$(first(g))–$(last(g))"

# ── σ_b per date ──────────────────────────────────────────────────────────────
"""
    sigma_b_table() -> Dict(date => (raw_um, used_um, source))

σ_b for every date in DATES: fixed, or from the newest SIGMAB2026_nz<SIGMA_B_NZ>_* run that
has a sigma_b_final.jld2 (folder names end in a sortable timestamp), averaged over the
date's group of DIR_LIST (:group) or taken from the date alone (:date).
"""
function sigma_b_table()
    if SIGMA_B_UM_FIXED !== nothing
        v = Float64(SIGMA_B_UM_FIXED)
        return Dict(d => (v, round(v), "fixed in the script") for d in DATES)
    end
    root = joinpath(@__DIR__, "data_studies")
    runs = sort(filter(d -> startswith(d, "SIGMAB2026_nz$(SIGMA_B_NZ)_") && isdir(joinpath(root, d)), readdir(root)))
    good = filter(d -> isfile(joinpath(root, d, "sigma_b_final.jld2")), runs)
    isempty(good) && error("No SIGMAB2026_nz$(SIGMA_B_NZ)_* run with sigma_b_final.jld2 in $root. " *
                           "Run `julia SG2026Q2_sigma_b_fit.jl $(SIGMA_B_NZ)`, or set SIGMA_B_UM_FIXED.")
    run = last(good)
    run == last(runs) || @warn "Newer σ_b runs have no sigma_b_final.jld2 (unfinished or older script); using $run"
    σ = jldopen(joinpath(root, run, "sigma_b_final.jld2"), "r") do f
        f["meta/pixel_box"] || @warn "$run was fitted without the pixel box: its σ_b includes the pixel width, which the table histograms already contain"
        P = f["ref/P"]
        byDate = Dict(zip(f["dates"], f["ref/sigma_b_um"]))
        need = SIGMA_B_AVERAGE == :group ? reduce(vcat, [DIR_LIST[group_of(d)] for d in DATES]) : DATES
        miss = setdiff(unique(need), keys(byDate))
        isempty(miss) || error("Dates not in $run: $(miss). Rerun SG2026Q2_sigma_b_fit.jl with them, or use :date / a fixed σ_b.")
        Dict(map(DATES) do d
            if SIGMA_B_AVERAGE == :group
                g = DIR_LIST[group_of(d)]; v = mean(byDate[x] for x in g)
                d => (v, round(v), "$run, P$P, mean of group $(glabel(g)) ($(length(g)) date$(length(g) == 1 ? "" : "s"))")
            elseif SIGMA_B_AVERAGE == :date
                v = byDate[d]; d => (v, round(v), "$run, P$P, date $d")
            else
                error("SIGMA_B_AVERAGE must be :group or :date, got $(SIGMA_B_AVERAGE)")
            end
        end)
    end
    return σ
end

# ── estimator (copy of MyExperimentalAnalysis.my_process_framewise_maxima, no plots) ──
function E_exp(z::AbstractVector, yb::AbstractVector, λ0::Real)
    above   = yb .> PEAK_THRESH * maximum(yb)
    edges   = findall(diff([false; above; false]) .!= 0)
    regions = filter(r -> length(r) ≥ MIN_REGION, [a:b-1 for (a, b) in zip(edges[1:2:end], edges[2:2:end])])
    isempty(regions) && return NaN
    r = regions[argmax([maximum(yb[q]) for q in regions])]
    zr, w = z[r], yb[r]
    S = try
        BSplineKit.fit(BSplineOrder(4), zr, w, λ0; weights = fill(1 - λ0, length(zr)))
    catch e
        e isa PosDefException ? (return NaN) : rethrow(e)
    end
    negS(x) = -S(x[1])
    guesses = sort([quantile(zr, 0.20), zr[argmax(w)], quantile(zr, 0.65), quantile(zr, 0.75), quantile(zr, 0.90)])
    cands = map(g -> Optim.minimizer(optimize(negS, [minimum(zr)], [maximum(zr)], [g], Fminbox(LBFGS())))[1], guesses)
    filt  = unique(x -> round(x; digits = 9), sort(cands))
    return filt[argmax(S.(filt))]
end

"Gaussian blur on a uniform grid (FFT, zero padded, no wrap-around)."
function gblur(y::AbstractVector, dz::Real, σ::Real)
    n = length(y); m = nextpow(2, 2n); yp = zeros(m); yp[1:n] .= y
    k = rfftfreq(m, 1 / dz)
    return irfft(rfft(yp) .* exp.(-2π^2 * σ^2 .* k .^ 2), m)[1:n]
end

# ── background ratio r(I) = B/A of one date's measured mean F1 profiles ───────
"Measured B/A per current of `date`, sorted by current (not stored anywhere else: computed from data_processed.jld2)."
function measure_background(date)
    jldopen(joinpath(BASE_PATH, "EXPERIMENTS", date, "data_processed.jld2"), "r") do f
        I = Float64.(f["meta/SG1currentInA"]); r = similar(I)
        for j in eachindex(I)
            ȳ = vec(mean(Float64.(f["data/F1ProcessedImages"][:, :, :, j]); dims = (1, 3)))
            B = median([ȳ[1:BG_EDGE_PX]; ȳ[end-BG_EDGE_PX+1:end]]); r[j] = B / (maximum(ȳ) - B)
        end
        o = sortperm(I); (I = I[o], r = r[o])
    end
end
"B/A at current I: linear interpolation of the measured ratio (constant beyond the ends)."
function bg_ratio(bg, I)
    I ≤ bg.I[1] && return bg.r[1]; I ≥ bg.I[end] && return bg.r[end]
    k = searchsortedlast(bg.I, I); t = (I - bg.I[k]) / (bg.I[k+1] - bg.I[k])
    return bg.r[k] + t * (bg.r[k+1] - bg.r[k])
end

"Re-extract one table entry set (OrderedDict index → entry) with E_exp for every λ0."
function reextract(src::AbstractDict, nz::Int, σ_mm::Real, bg)
    idx = collect(keys(src))
    out = Dict(λ => OrderedDict{Int,OrderedDict{Symbol,Any}}() for λ in LAM_LIST)
    res = Matrix{Float64}(undef, length(idx), length(LAM_LIST))
    Threads.@threads for n in eachindex(idx)
        e  = src[idx[n]]; zp = e[:z_profile]
        z  = zp[:, 1]; raw = max.(zp[:, 2], 0.0)
        p  = gblur(raw, nz * 6.5e-3, σ_mm)
        A  = maximum(p)
        y  = p .+ (A > 0 ? bg_ratio(bg, e[:Icoil]) * A : 0.0)
        for (c, λ) in enumerate(LAM_LIST)
            res[n, c] = A > 0 ? E_exp(z, y, λ) : 0.0
        end
    end
    for (n, i) in enumerate(idx), (c, λ) in enumerate(LAM_LIST)
        out[λ][i] = OrderedDict{Symbol,Any}(:Icoil => src[i][:Icoil], :z_max_smooth_spline_mm => res[n, c],
                                            :z_max_sim_original_mm => src[i][:z_max_smooth_spline_mm])
    end
    return out
end

# ==============================================================================
# SETUP: σ_b per date, backgrounds, and the source profiles (read once)
# ==============================================================================
t0 = time()
mkpath(OUTDIR)
const SIGMA_B = sigma_b_table()
for d in DATES
    v = SIGMA_B[d]; @info "σ_b  $d" value_um = round(v[1]; digits = 2) used_um = v[2] source = v[3]
end

const BGS = Dict{String,Any}()
for d in DATES
    BGS[d] = measure_background(d)
    @info @sprintf("Background %s: B/A = %.3f … %.3f over %d currents (%.0f s)", d, extrema(BGS[d].r)..., length(BGS[d].I), time() - t0)
end

const QM_META  = jldopen(f -> Dict(k => f["meta/$k"] for k in ("N", "state", "T", "nx")), SRC_QM, "r")
const QM_SRC   = jldopen(SRC_QM, "r") do fin
    Dict(nz => JLD2_MyTools.rehash_loaded(fin[JLD2_MyTools.make_keypath_qm(nz, SRC_SIGMA_W, SRC_LAMBDA)]) for nz in NZ_LIST)
end
const CQD_INFO = JLD2_MyTools.list_keys_jld_cqd(SRC_CQD; verbose = false)
const CQD_META = jldopen(f -> Dict(k => f["meta/$k"] for k in ("N", "T", "branch", "nx", "ki")), SRC_CQD, "r")
const CQD_SRC  = jldopen(SRC_CQD, "r") do fin
    Dict((ki, nz) => JLD2_MyTools.rehash_loaded(fin[JLD2_MyTools.make_keypath_cqd(:up, ki, nz, SRC_SIGMA_W, SRC_LAMBDA)])
         for ki in CQD_INFO.ki, nz in NZ_LIST)
end
@info @sprintf("Source profiles loaded: QM %d nz, CQD %d kᵢ × %d nz (%.0f s)", length(NZ_LIST), length(CQD_INFO.ki), length(NZ_LIST), time() - t0)

set_theme!(Theme(fonts = (regular = texfont(:regular), bold = texfont(:bold), italic = texfont(:italic),
                          bold_italic = texfont(:bolditalic)), fontsize = 14))

"Check figure: QM and CQD (kᵢ ≈ 1e-6), new vs original peak, per nz."
function check_figure(dir, date, σ_um, out_qm, out_cqd)
    σ_mm = σ_um / 1000
    fig  = Figure(size = (1500, 800)); cols = Makie.resample_cmap(:plasma, length(LAM_LIST) + 1)[1:end-1]
    kref = CQD_INFO.ki[argmin(abs.(log.(CQD_INFO.ki) .- log(1.0)))]
    for (row, (lab, path, key)) in enumerate((("QM", out_qm, (nz, λ) -> JLD2_MyTools.make_keypath_qm(nz, σ_mm, λ)),
                                              ("CQD, ki = $(kref)e-6", out_cqd, (nz, λ) -> JLD2_MyTools.make_keypath_cqd(:up, kref, nz, σ_mm, λ))))
        for (j, nz) in enumerate(NZ_LIST)
            ax = Axis(fig[row, j]; xscale = log10, xlabel = L"I\ (\mathrm{A})",
                      ylabel = j == 1 ? L"z_{\mathrm{new}}/z_{\mathrm{orig}} - 1\ (\%)" : "",
                      title = L"\textrm{%$(lab)},\ n_{z} = %$(nz)")
            hlines!(ax, 0; color = :black, linewidth = 0.7)
            jldopen(path, "r") do f
                for (c, λ) in enumerate(LAM_LIST)
                    d = f[key(nz, λ)]; I = [e[:Icoil] for e in values(d)]
                    zn = [e[:z_max_smooth_spline_mm] for e in values(d)]; zo = [e[:z_max_sim_original_mm] for e in values(d)]
                    m = (I .> 0.005) .& (abs.(zo) .> 1e-3)
                    scatterlines!(ax, I[m], 100 .* (zn[m] ./ zo[m] .- 1); color = cols[c], markersize = 5, label = L"\lambda_{0} = %$(λ)")
                end
            end
            ylims!(ax, -40, 20)
            (row, j) == (1, 1) && axislegend(ax; position = :rb)
        end
    end
    Label(fig[0, :], L"\textrm{%$(date)}:\ \textrm{simulated peak, experimental estimator}\ (\sigma_{b} = %$(Int(σ_um))\,\mu\mathrm{m},\ \textrm{own background})\ \textrm{vs original}\ (\sigma_{w} = 75\,\mu\mathrm{m},\ \lambda = 0.001)"; fontsize = 17)
    save(joinpath(dir, "check_expest.png"), fig; px_per_unit = 2)
end

# ==============================================================================
# MAIN LOOP: one table set per date
# ==============================================================================
paths = Dict{String,Tuple{String,String}}()
for (n, d) in enumerate(DATES)
    σ_um = SIGMA_B[d][2]; σ_mm = σ_um / 1000; bg = BGS[d]; src = SIGMA_B[d][3]
    dir  = joinpath(OUTDIR, d); mkpath(dir)
    out_qm, out_cqd = joinpath(dir, "qm_f1_table_expest.jld2"), joinpath(dir, "cqd_up_table_expest.jld2")
    est  = "E_exp: blur σ_b = $(Int(σ_um)) µm, + B/A($d), region > $(PEAK_THRESH)·max, cubic spline λ0, tallest max"
    @info "[$n/$(length(DATES))] $d" σ_b_um = σ_um group = glabel(DIR_LIST[group_of(d)])

    jldopen(out_qm, "w") do fo
        for (k, v) in QM_META; fo["meta/$k"] = v; end
        fo["meta/s_spline"] = 0.0
        fo["meta/nz"] = NZ_LIST; fo["meta/σw"] = [σ_mm]; fo["meta/λ0"] = LAM_LIST
        fo["meta/estimator"] = est; fo["meta/bg_date"] = d
        fo["meta/sigma_b_um"] = σ_um; fo["meta/sigma_b_source"] = src
        for nz in NZ_LIST
            out = reextract(QM_SRC[nz], nz, σ_mm, bg)
            for λ in LAM_LIST; fo[JLD2_MyTools.make_keypath_qm(nz, σ_mm, λ)] = out[λ]; end
        end
    end
    jldopen(out_cqd, "w") do fo
        for (k, v) in CQD_META; fo["meta/$k"] = v; end
        fo["meta/s_spline"] = 0.0
        fo["meta/nz"] = NZ_LIST; fo["meta/σw"] = [σ_mm]; fo["meta/λ0"] = LAM_LIST
        fo["meta/estimator"] = est; fo["meta/bg_date"] = d
        fo["meta/sigma_b_um"] = σ_um; fo["meta/sigma_b_source"] = src
        for ki in CQD_INFO.ki, nz in NZ_LIST
            out = reextract(CQD_SRC[(ki, nz)], nz, σ_mm, bg)
            for λ in LAM_LIST; fo[JLD2_MyTools.make_keypath_cqd(:up, ki, nz, σ_mm, λ)] = out[λ]; end
        end
    end
    check_figure(dir, d, σ_um, out_qm, out_cqd)
    paths[d] = (out_qm, out_cqd)
    @info @sprintf("  %s done (%.1f min total)", d, (time() - t0) / 60)
end

# ==============================================================================
# SUMMARY: what each date's tables were built with (plain arrays, readable anywhere)
# ==============================================================================
jldopen(joinpath(OUTDIR, "tables_summary.jld2"), "w") do f
    f["dates"]           = DATES
    f["groups"]          = [String.(g) for g in DIR_LIST]
    f["group_of_date"]   = [group_of(d) for d in DATES]
    f["sigma_b_um"]      = [SIGMA_B[d][1] for d in DATES]      # before rounding
    f["sigma_b_used_um"] = [SIGMA_B[d][2] for d in DATES]      # in the tables and their keys
    f["sigma_b_source"]  = [SIGMA_B[d][3] for d in DATES]
    f["sigmaW_FIXED_mm"] = [SIGMA_B[d][2] / 1000 for d in DATES]   # set this in SG2026Q2_fit_ki_scale_z0_dirs.jl
    f["table_qm_path"]   = [paths[d][1] for d in DATES]
    f["table_cqd_path"]  = [paths[d][2] for d in DATES]
    for d in DATES
        f["background/$d/current_A"] = BGS[d].I
        f["background/$d/B_over_A"]  = BGS[d].r
    end
    f["meta/nz"] = NZ_LIST; f["meta/λ0"] = LAM_LIST; f["meta/peak_threshold"] = PEAK_THRESH
    f["meta/sigma_b_average"] = string(SIGMA_B_AVERAGE); f["meta/bg_edge_px"] = BG_EDGE_PX
    f["meta/run_stamp"] = RUN_STAMP
end
open(joinpath(OUTDIR, "tables_summary.csv"), "w") do io
    println(io, "date,group,sigma_b_um,sigma_b_used_um,sigmaW_FIXED_mm,bg_ratio_min,bg_ratio_max,sigma_b_source,table_qm_path,table_cqd_path")
    for d in DATES
        @printf(io, "%s,%s,%.3f,%d,%.3f,%.4f,%.4f,\"%s\",%s,%s\n", d, glabel(DIR_LIST[group_of(d)]), SIGMA_B[d][1], SIGMA_B[d][2],
                SIGMA_B[d][2] / 1000, extrema(BGS[d].r)..., SIGMA_B[d][3], paths[d]...)
    end
end
let fig = Figure(size = (900, 520)), cols = Makie.wong_colors()
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = L"I\ (\mathrm{A})", ylabel = L"B/A",
              title = L"\textrm{Measured background ratio of the mean F1 profiles, per date}")
    for (n, d) in enumerate(DATES)
        m = BGS[d].I .> 0
        scatterlines!(ax, BGS[d].I[m], BGS[d].r[m]; color = cols[mod1(n, length(cols))],
                      linestyle = n > length(cols) ? :dash : :solid, markersize = 5, label = d)
    end
    Legend(fig[1, 2], ax; labelsize = 11)
    save(joinpath(OUTDIR, "backgrounds.png"), fig; px_per_unit = 2)
end

println("\nTables per date  (σW_FIXED for SG2026Q2_fit_ki_scale_z0_dirs.jl = σ_b used / 1000)")
@printf("  %-9s %-19s %9s %8s %10s %15s\n", "date", "group", "σ_b [µm]", "used", "σW_FIXED", "B/A range")
for d in DATES
    @printf("  %-9s %-19s %9.2f %8d %10.3f   %.3f – %.3f\n", d, glabel(DIR_LIST[group_of(d)]), SIGMA_B[d][1], SIGMA_B[d][2],
            SIGMA_B[d][2] / 1000, extrema(BGS[d].r)...)
end
@info "Done" OUTDIR minutes = round((time() - t0) / 60; digits = 1)
