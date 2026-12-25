# Alternatives to summary_stacked_fitmean: reproducibility of the peak position over the runs.
# Reads SG_fit_export.jld2 (written by SG2026Q2_fit_ki_expest_dirs.jl); saves in <run folder>/plots/reproducibility/
#   repro_A_main.<ext>       overlay | ratio to the common CQD curve | k_i of every run
#   repro_B_multiples.<ext>  2×3 panels of the ratio, one run highlighted per panel, the others in gray
#   repro_C_offset.<ext>     all runs in one log-log panel, shifted vertically by a constant factor
#   repro_D_two_panel.<ext>  as A without the ratio: overlay | k_i of every run
#   repro_E_run_deviation.<ext>  one run | deviation of every run from the run average, with the ±σz band
#   repro_F_average.<ext>    mean ± SD of the runs | runs and both models relative to the run average
#   repro_G_parameters.<ext> one run | k_i, scale and offset of every run
#   repro_H_zoom.<ext>       one run, inset with every run at low currents
#   repro_I_overlay.<ext>    left panel of A alone
#   repro_J_boxes.<ext>      box plot of the runs at every set point, relative to the common CQD curve
#   repro_K_boxes_plain.<ext> as J, all boxes alike whatever the number of runs
#   repro_L_data.<ext>       measured points of every run, a color and symbol per run, no curves
# Runs are named I, II, III, … by date, each with its own symbol (SHAPES) in every figure.
# Ratio = measured z (as recorded, no per-run rescaling) / CQD curve with the mean fit parameters of the runs plotted (N_LAST).
# Command line: julia SG2026Q2_plot_reproducibility.jl [run folder]
using JLD2, CairoMakie, Statistics, Printf
include(joinpath(@__DIR__, "Modules", "JLD2_MyTools.jl"))
include(joinpath(@__DIR__, "Modules", "SG_CommonCurves.jl"))   # common_curves

# default: the most recent run with nz = 1, λ0 = 0.02 (largest time stamp)
newest_run() = last(sort(filter(d -> occursin(r"^FIT2026_EXPEST_nz1_lam0\.02_\d{8}T\d{9}$", d) &&
    isfile(joinpath(@__DIR__, "data_studies", d, "SG_fit_export.jld2")), readdir(joinpath(@__DIR__, "data_studies")))))
RUN_FOLDER = isempty(ARGS) ? newest_run() : ARGS[1]
N_LAST     = 6                       # last N directories = the November runs
FIG_EXTS   = ["pdf", "png"]
FIGS       = split(get(ENV, "REPRO_FIGS", "A B C D E F G H I J K L"))   # figures to save, e.g. REPRO_FIGS="D"
SETPOINTS  = [20, 25, 30, 35, 40, 45, 50, 62, 75, 87.5, 100, 125, 150, 175, 200, 250, 300, 400,
              500, 600, 700, 750, 800, 850, 900, 950, 1000]      # (mA) nominal currents
MIN_RUNS   = 3                       # mean ± SD only where at least this many runs were measured
R_LIMS     = (0.72, 1.52)            # y range of the ratio
MAIN_RUN   = 3                       # run shown in the main panel of E, G and H (3 = III)
SHAPES     = [:circle, :rect, :diamond, :utriangle, :dtriangle, :pentagon, :hexagon, :star5, :ltriangle, :rtriangle]
RUN_LABELS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"][1:N_LAST]
run_markers(col) = [MarkerElement(marker = SHAPES[j], markersize = 6, color = :transparent, strokecolor = col, strokewidth = 0.8) for j in 1:N_LAST]
C_CQD, C_QM, C_RUN = "#D62728", "#1F5FBF", "#8A8A8A"
RUN_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]      # Okabe–Ito, one per run (repeats beyond six runs)

RUN_DIR = isabspath(RUN_FOLDER) ? RUN_FOLDER : joinpath(@__DIR__, "data_studies", RUN_FOLDER)
println("using ", RUN_DIR)
OUT     = mkpath(joinpath(RUN_DIR, "plots", "reproducibility"))

f    = jldopen(joinpath(RUN_DIR, "SG_fit_export.jld2"), "r")
dirs = f["meta/directories"][end-N_LAST+1:end]
Imin = f["settings/I_threshold_A"]
curve(p::String) = curve(f[p * "/current"], f[p * "/zf1_position"])
curve(I, z) = (k = (I .>= 0.98Imin) .& (z .> 0); (I = 1e3 .* I[k], z = z[k]))
function loginterp(c, x)             # linear in log I – log z
    k = clamp(searchsortedlast(c.I, x), 1, length(c.I) - 1)
    t = (log(x) - log(c.I[k])) / (log(c.I[k+1]) - log(c.I[k]))
    exp((1 - t) * log(c.z[k]) + t * log(c.z[k+1]))
end
common = common_curves(f, dirs)       # mean fit parameters of these runs only (global/mean averages every directory of the file)
cqd = curve(common.cqd...); qm = curve(common.qm...)
runs = map(dirs) do d
    g = "directories/$d/"
    I, z, δ = 1e3 .* f[g * "current"], f[g * "zf1_position"], f[g * "zf1_position_Err"]
    ref = loginterp.(Ref(cqd), I)
    sp  = [argmin(abs.(log.(SETPOINTS ./ i))) for i in I]
    (; d, I, z, δ, r = z ./ ref, δr = δ ./ ref, sp, own = curve(g * "cqd"), ownqm = curve(g * "qm"),
       s_cqd = f[g * "cqd_scale"], δs_cqd = f[g * "cqd_scale_SE"], s_qm = f[g * "qm_scale"], δs_qm = f[g * "qm_scale_SE"],
       z0_cqd = 1e3 * f[g * "cqd_zinit"], δz0_cqd = 1e3 * f[g * "cqd_zinit_SE"],       # (μm)
       z0_qm = 1e3 * f[g * "qm_zinit"], δz0_qm = 1e3 * f[g * "qm_zinit_SE"],
       ki = f[g * "ki"], δki = f[g * "ki_ErrTot"])
end
close(f)

# mean ± SD over the runs; repeated points of one run at a set point are averaged first
stats = NamedTuple[]
println("set point (mA)  runs  mean ratio  SD(%)  typical σz(%)")
for (k, s) in enumerate(SETPOINTS)
    has = [q for q in runs if any(q.sp .== k)]
    length(has) < MIN_RUNS && continue
    v = [mean(q.r[q.sp .== k]) for q in has]
    e = [mean(q.δr[q.sp .== k]) for q in has]
    push!(stats, (; k, v, I = s, n = length(v), m = mean(v), s = std(v), e = sqrt(mean(abs2, e)),
                  qm = loginterp(qm, s) / loginterp(cqd, s)))
    t = stats[end]; @printf("%7.1f %8d %10.3f %8.2f %8.2f   QM/CQD %.3f\n", s, t.n, t.m, 100t.s, 100t.e, t.qm)
end
kis = [q.ki for q in runs]; ki_m, ki_s = mean(kis), std(kis)
@printf("k_i = %.3f, SD %.3f, SEM %.3f (×1e-6)\n", ki_m, ki_s, ki_s / sqrt(length(kis)))

set_theme!(merge(theme_latexfonts(), Theme(fontsize = 9,
    Axis = (xgridvisible = false, ygridvisible = false, xticksize = 4, yticksize = 4, xminorticksize = 2,
            yminorticksize = 2, xtickalign = 1, ytickalign = 1, xminortickalign = 1, yminortickalign = 1,
            spinewidth = 0.7, xtickwidth = 0.7, ytickwidth = 0.7, titlesize = 9, xlabelsize = 10, ylabelsize = 10))))
xt     = ([20, 50, 100, 200, 500, 1000], ["20", "50", "100", "200", "500", "1000"])
xm     = vcat(20:10:90, 100:100:1000)
logx   = (xscale = log10, xticks = xt, xminorticks = xm, xminorticksvisible = true, limits = (nothing, nothing))
yt     = ([0.03, 0.1, 0.3, 1.0], ["0.03", "0.1", "0.3", "1"])
XL     = (18.5, 1090)
savefig(name, fig) = string(name[7]) in FIGS && for e in FIG_EXTS
    save(joinpath(OUT, "$name.$e"), fig; (e == "png" ? (px_per_unit = 4,) : (pt_per_unit = 1,))...)
end
tag!(ax, s) = text!(ax, 0, 1; text = s, space = :relative, align = (:left, :top), offset = (5, -4), font = :bold, fontsize = 11)
ratio_curves!(ax) = begin
    hlines!(ax, 1; color = C_CQD, linewidth = 1.6)
    lines!(ax, qm.I, qm.z ./ loginterp.(Ref(cqd), qm.I); color = C_QM, linewidth = 1.6, linestyle = :dash)
end

## ---- A: main-text composite ----
fig = Figure(size = (510, 300), figure_padding = (4, 8, 4, 4))
a = Axis(fig[1, 1]; logx..., yscale = log10, yticks = yt, xlabel = "SG current (mA)", ylabel = "Peak position (mm)")
b = Axis(fig[1, 2]; logx..., xlabel = "SG current (mA)", ylabel = "Peak position / CQD", yticks = 0.8:0.1:1.5)
c = Axis(fig[1, 3]; xlabel = L"$k_i$ ($10^{-6}$)", ylabel = "Run", yticks = (1:N_LAST, RUN_LABELS), yreversed = true, xticks = 1.0:0.5:2.5)
for (j, q) in enumerate(runs)
    scatter!(a, q.I, q.z; marker = SHAPES[j], markersize = 5.5, color = :transparent, strokecolor = :gray35, strokewidth = 0.7)
    scatter!(b, q.I, q.r; marker = SHAPES[j], markersize = 4.5, color = :transparent, strokecolor = C_RUN, strokewidth = 0.6)
end
lines!(a, qm.I, qm.z; color = C_QM, linewidth = 1.6, linestyle = :dash)
lines!(a, cqd.I, cqd.z; color = C_CQD, linewidth = 1.6)
ratio_curves!(b)
S(k) = getproperty.(stats, k)
errorbars!(b, S(:I), S(:m), S(:s); color = :black, linewidth = 0.9, whiskerwidth = 4)
scatter!(b, S(:I), S(:m); markersize = 6.5, color = :white, strokecolor = :black, strokewidth = 1)
vspan!(c, ki_m - ki_s, ki_m + ki_s; color = (C_CQD, 0.15)); vlines!(c, ki_m; color = C_CQD, linewidth = 1.6)
errorbars!(c, kis, 1:N_LAST, [q.δki for q in runs]; direction = :x, color = :black, linewidth = 0.9, whiskerwidth = 4)
scatter!(c, kis, 1:N_LAST; marker = SHAPES[1:N_LAST], markersize = 6.5, color = :white, strokecolor = :black, strokewidth = 1)
xlims!(a, XL...); ylims!(a, 0.022, 2.6); xlims!(b, XL...); ylims!(b, R_LIMS...); xlims!(c, 0.95, 2.45); ylims!(c, N_LAST + 0.6, 0.4)
tag!(a, "a"); tag!(b, "b"); tag!(c, "c")
Legend(fig[0, 1:3],
    [run_markers(:gray35)...,
     [LineElement(color = :black, linewidth = 0.9, points = Point2f[(0.5, 0), (0.5, 1)]),
      MarkerElement(marker = :circle, markersize = 6.5, color = :white, strokecolor = :black, strokewidth = 1)],
     LineElement(color = C_CQD, linewidth = 1.6), LineElement(color = C_QM, linewidth = 1.6, linestyle = :dash)],
    [RUN_LABELS..., "Mean ± SD", "CQD", "Existing model"];
    orientation = :horizontal, framevisible = false, patchsize = (16, 10), padding = (0, 0, 0, 0), colgap = 9)
colsize!(fig.layout, 1, Relative(0.36)); colsize!(fig.layout, 3, Relative(0.19)); colgap!(fig.layout, 10); rowgap!(fig.layout, 4)
savefig("repro_A_main", fig)

## ---- B: small multiples of the ratio ----
fig = Figure(size = (510, 330), figure_padding = (4, 8, 4, 4))
for (j, q) in enumerate(runs)
    row, col = fldmod1(j, 3)
    ax = Axis(fig[row, col]; logx..., yticks = 0.8:0.2:1.4, xlabel = row == 2 ? "SG current (mA)" : "",
        xticklabelsvisible = row == 2, yticklabelsvisible = col == 1)
    for o in runs; o === q || scatter!(ax, o.I, o.r; markersize = 3.5, color = (C_RUN, 0.45)); end
    ratio_curves!(ax)
    errorbars!(ax, q.I, q.r, q.δr; color = :black, linewidth = 0.8, whiskerwidth = 3)
    scatter!(ax, q.I, q.r; marker = SHAPES[j], markersize = 5.5, color = :white, strokecolor = :black, strokewidth = 0.9)
    xlims!(ax, XL...); ylims!(ax, R_LIMS...)
    text!(ax, 1, 1; text = "Run $(RUN_LABELS[j])", space = :relative, align = (:right, :top), offset = (-6, -4), font = :bold)
    text!(ax, 1, 1; text = rich(rich("k", font = :italic), subscript("i"), @sprintf(" = (%.2f ± %.2f) × 10", q.ki, q.δki), superscript("−6")),
        space = :relative, align = (:right, :top), offset = (-6, -17), fontsize = 8)
end
Label(fig[1:2, 0], "Peak position / CQD (mean parameters)"; rotation = π / 2, fontsize = 10)
Legend(fig[0, 1:3],
    [MarkerElement(marker = :circle, markersize = 6, color = :white, strokecolor = :black, strokewidth = 0.9),
     MarkerElement(marker = :circle, markersize = 4.5, color = C_RUN),
     LineElement(color = C_CQD, linewidth = 1.6), LineElement(color = C_QM, linewidth = 1.6, linestyle = :dash)],
    ["This run", "Other runs", "CQD", "Existing model"]; orientation = :horizontal, framevisible = false,
    patchsize = (22, 10), padding = (0, 0, 0, 0))
colgap!(fig.layout, 14); rowgap!(fig.layout, 6)
savefig("repro_B_multiples", fig)

## ---- C: vertically offset runs in one panel ----
fig = Figure(size = (250, 330), figure_padding = (4, 8, 4, 4))
FAC = 2.0
ax = Axis(fig[1, 1]; logx..., yscale = log10, xlabel = "SG current (mA)", ylabel = "Peak position × factor (mm)",
    yticks = ([0.1, 1, 10, 100], ["0.1", "1", "10", "100"]), yminorticks = IntervalsBetween(9), yminorticksvisible = true)
for (j, q) in enumerate(runs)
    m = FAC^(N_LAST - j)
    lines!(ax, cqd.I, m .* cqd.z; color = C_CQD, linewidth = 1.2)
    scatter!(ax, q.I, m .* q.z; marker = SHAPES[j], markersize = 5, color = :white, strokecolor = :black, strokewidth = 0.8)
    text!(ax, 1090, m * cqd.z[end]; text = "Run $(RUN_LABELS[j]) (×$(2^(N_LAST - j)))", align = (:left, :center), offset = (4, 0), fontsize = 8)
end
xlims!(ax, 18.5, 4800); ylims!(ax, 0.022, 110)
savefig("repro_C_offset", fig)
## ---- D: as A, without the ratio panel ----
fig = Figure(size = (510, 290), figure_padding = (4, 8, 4, 4))
a = Axis(fig[1, 1]; logx..., yscale = log10, yticks = yt, yminorticks = vcat(0.02:0.01:0.09, 0.1:0.1:0.9, 1:2),
    yminorticksvisible = true, xlabel = "SG current (mA)", ylabel = "Peak position (mm)")
b = Axis(fig[1, 2]; title = "Line, band: mean ± SD", titlefont = :regular, titlegap = 3, xlabel = L"$k_i$ ($10^{-6}$)", ylabel = "Run", yticks = (1:N_LAST, RUN_LABELS), yreversed = true, xticks = 1.0:0.5:2.5)
lines!(a, qm.I, qm.z; color = C_QM, linewidth = 1.6, linestyle = :dash)
lines!(a, cqd.I, cqd.z; color = C_CQD, linewidth = 1.6)
for (j, q) in enumerate(runs)      # open symbols above the curves: the runs stay visible where they overlap
    scatter!(a, q.I, q.z; marker = SHAPES[j], markersize = 5.5, color = :transparent, strokecolor = (:black, 0.6), strokewidth = 0.7)
end
vspan!(b, ki_m - ki_s, ki_m + ki_s; color = (C_CQD, 0.15)); vlines!(b, ki_m; color = C_CQD, linewidth = 1.6)
errorbars!(b, kis, 1:N_LAST, [q.δki for q in runs]; direction = :x, color = :black, linewidth = 0.9, whiskerwidth = 4)
scatter!(b, kis, 1:N_LAST; marker = SHAPES[1:N_LAST], markersize = 6.5, color = :white, strokecolor = :black, strokewidth = 1)
xlims!(a, XL...); ylims!(a, 0.022, 2.6); xlims!(b, 0.95, 2.45); ylims!(b, N_LAST + 0.6, 0.4)
tag!(a, "a"); tag!(b, "b")
axislegend(a, [run_markers((:black, 0.6))...,
     LineElement(color = C_CQD, linewidth = 1.6), LineElement(color = C_QM, linewidth = 1.6, linestyle = :dash)],
    ["Run " .* RUN_LABELS..., "CQD", "Existing model"]; position = :rb, framevisible = false, patchsize = (22, 10))
colsize!(fig.layout, 1, Relative(0.66)); colgap!(fig.layout, 12)
savefig("repro_D_two_panel", fig)

## ---- shared pieces of E – I ----
main_axis(p; kw...) = Axis(p; logx..., yscale = log10, yticks = yt, yminorticks = vcat(0.02:0.01:0.09, 0.1:0.1:0.9, 1:2),
    yminorticksvisible = true, xlabel = "SG current (mA)", ylabel = "Peak position (mm)", kw...)
function model_curves!(ax, q, c)
    lines!(ax, q.I, q.z; color = C_QM, linewidth = 1.6, linestyle = :dash, label = "Existing model")
    lines!(ax, c.I, c.z; color = C_CQD, linewidth = 1.6, label = "CQD")
end
main_limits!(ax) = (xlims!(ax, XL...); ylims!(ax, 0.022, 2.6))
main_legend!(ax) = axislegend(ax; position = :lt, framevisible = false, patchsize = (22, 10), padding = (16, 0, 0, 2))
function one_run!(ax, j)             # run j with its own fits
    q = runs[j]
    model_curves!(ax, q.ownqm, q.own)         # below the points
    errorbars!(ax, q.I, q.z, q.δ; color = :black, linewidth = 0.8, whiskerwidth = 3)
    scatter!(ax, q.I, q.z; marker = SHAPES[j], markersize = 6, color = :white, strokecolor = :black, strokewidth = 0.9,
        label = "Experiment (run $(RUN_LABELS[j]))")
    main_limits!(ax); main_legend!(ax)
end
# deviation of a run from the average of the runs (%), at the set points of `stats`
function run_deviation(q)
    p = [(t.I, 100 * (mean(q.r[q.sp .== t.k]) / t.m - 1)) for t in stats if any(q.sp .== t.k)]
    first.(p), last.(p)
end
function stack!(fig, top, bottom)    # shared current axis, aligned y labels
    linkxaxes!(top, bottom)
    hidexdecorations!(top; ticks = false, minorticks = false)
    w = maximum(tight_yticklabel_spacing!, (top, bottom)); top.yticklabelspace = w; bottom.yticklabelspace = w
    rowsize!(fig.layout, 2, Relative(0.36)); rowgap!(fig.layout, 5)
end
z_mean = [t.m * loginterp(cqd, t.I) for t in stats]     # (mm) average of the runs at the set points
z_sd   = [t.s * loginterp(cqd, t.I) for t in stats]
sd_pct = 100 .* S(:s) ./ S(:m); σ_pct = 100 .* S(:e) ./ S(:m)
dev_axis(p; kw...) = Axis(p; logx..., xlabel = "SG current (mA)", ylabel = "Deviation from\nrun average (%)", kw...)

## ---- E: one run | deviation of every run from the run average ----
fig = Figure(size = (510, 390), figure_padding = (4, 8, 4, 4))
a = main_axis(fig[1, 1]); one_run!(a, MAIN_RUN)
b = dev_axis(fig[2, 1]; yticks = -10:5:10)
band!(b, S(:I), -σ_pct, σ_pct; color = (:black, 0.13))
hlines!(b, 0; color = :black, linewidth = 0.7, linestyle = :dash)
for (j, q) in enumerate(runs)
    scatter!(b, run_deviation(q)...; marker = SHAPES[j], markersize = 6, color = :white, strokecolor = :black, strokewidth = 0.8)
end
ylims!(b, -11, 14.5)
axislegend(b, [PolyElement(color = (:black, 0.13)); run_markers(:black)], [L"$\pm\sigma_z$ (single run)"; RUN_LABELS];
    position = :rt, orientation = :horizontal, framevisible = false, patchsize = (12, 8), padding = (0, 2, 0, 0), colgap = 8)
stack!(fig, a, b); tag!(a, "a"); tag!(b, "b")
savefig("repro_E_run_deviation", fig)

## ---- F: average of the runs | runs and models relative to it ----
fig = Figure(size = (510, 390), figure_padding = (4, 8, 4, 4))
a = main_axis(fig[1, 1]); model_curves!(a, qm, cqd)
errorbars!(a, S(:I), z_mean, z_sd; color = :black, linewidth = 0.8, whiskerwidth = 3)
scatter!(a, S(:I), z_mean; markersize = 6, color = :white, strokecolor = :black, strokewidth = 0.9, label = "Experiment (mean ± SD of runs)")
main_limits!(a); main_legend!(a)
b = dev_axis(fig[2, 1]; yticks = -10:10:40)
band!(b, S(:I), -sd_pct, sd_pct; color = (:black, 0.18), label = "±SD of runs")
hlines!(b, 0; color = :black, linewidth = 0.7, linestyle = :dash)
for (j, q) in enumerate(runs)
    scatter!(b, run_deviation(q)...; markersize = 3.5, color = (:black, 0.45), label = j == 1 ? "Individual runs" : nothing)
end
for (y, col, m, l) in ((100 .* (S(:qm) ./ S(:m) .- 1), C_QM, :rect, "Existing model"), (100 .* (1 ./ S(:m) .- 1), C_CQD, :circle, "CQD"))
    scatterlines!(b, S(:I), y; color = col, linewidth = 1, marker = m, markersize = 5, markercolor = :white,
        strokecolor = col, strokewidth = 0.9, label = l)
end
axislegend(b; position = :rt, nbanks = 2, framevisible = false, patchsize = (18, 8), padding = (0, 2, 0, 0))
stack!(fig, a, b); tag!(a, "a"); tag!(b, "b")
savefig("repro_F_average", fig)

## ---- G: one run | fit parameters of every run ----
fig = Figure(size = (510, 390), figure_padding = (4, 8, 4, 4))
a = main_axis(fig[1, 1:3]); one_run!(a, MAIN_RUN); tag!(a, "a")
for (c, (sets, yl)) in enumerate((
        (((:ki, :δki, C_CQD, :circle, 0.0),), L"$k_i$ ($10^{-6}$)"),
        (((:s_qm, :δs_qm, C_QM, :rect, -0.13), (:s_cqd, :δs_cqd, C_CQD, :circle, 0.13)), L"Scale $s$"),
        (((:z0_qm, :δz0_qm, C_QM, :rect, -0.13), (:z0_cqd, :δz0_cqd, C_CQD, :circle, 0.13)), L"Offset $z_{\mathrm{init}}$ (μm)")))
    p = Axis(fig[2, c]; xlabel = "Run", ylabel = yl, xticks = (1:N_LAST, RUN_LABELS), yautolimitmargin = (0.05, 0.22))   # room for the panel letter
    for (v, δ, col, m, dx) in sets
        y, δy = getproperty.(runs, v), getproperty.(runs, δ)
        hspan!(p, mean(y) - std(y), mean(y) + std(y); color = (col, 0.13)); hlines!(p, mean(y); color = col, linewidth = 1, linestyle = :dash)
        errorbars!(p, (1:N_LAST) .+ dx, y, δy; color = col, linewidth = 0.9, whiskerwidth = 3)
        scatter!(p, (1:N_LAST) .+ dx, y; marker = m, markersize = 5.5, color = :white, strokecolor = col, strokewidth = 0.9)
    end
    xlims!(p, 0.5, N_LAST + 0.5)
    tag!(p, string('a' + c))
end
rowsize!(fig.layout, 2, Relative(0.33)); rowgap!(fig.layout, 8); colgap!(fig.layout, 10)
savefig("repro_G_parameters", fig)

## ---- H: one run, inset with every run at low currents ----
fig = Figure(size = (510, 330), figure_padding = (4, 8, 4, 4))
a = main_axis(fig[1, 1]); one_run!(a, MAIN_RUN)
b = Axis(fig[1, 1]; width = Relative(0.44), height = Relative(0.50), halign = 0.97, valign = 0.16, backgroundcolor = :white,
    xlabel = "SG current (mA)", ylabel = "Peak position (mm)", xlabelsize = 8, ylabelsize = 8, xticklabelsize = 8, yticklabelsize = 8,
    xticks = 20:10:60, yticks = 0.05:0.05:0.15)
translate!(b.blockscene, 0, 0, 200)
x = 20:0.5:65                        # bands: range of the fits of the runs
for (key, col) in ((:ownqm, C_QM), (:own, C_CQD))
    y = [loginterp(getproperty(q, key), xx) for xx in x, q in runs]
    band!(b, x, vec(minimum(y; dims = 2)), vec(maximum(y; dims = 2)); color = (col, 0.28))
end
for (j, q) in enumerate(runs)
    k = q.I .< 65
    errorbars!(b, q.I[k], q.z[k], q.δ[k]; color = (:black, 0.5), linewidth = 0.6)
    scatter!(b, q.I[k], q.z[k]; marker = SHAPES[j], markersize = 5.5, color = :white, strokecolor = :black, strokewidth = 0.8)
end
xlims!(b, 18, 65); ylims!(b, 0.02, 0.19)
leg = axislegend(b, run_markers(:black), RUN_LABELS; position = :lt, nbanks = 2, framevisible = false, labelsize = 8,
    patchsize = (8, 7), padding = (2, 0, 0, 0), rowgap = 0, colgap = 6)
translate!(leg.blockscene, 0, 0, 300)          # above the inset
savefig("repro_H_zoom", fig)

## ---- I: left panel of A alone, every run with its symbol ----
fig = Figure(size = (510, 330), figure_padding = (4, 8, 4, 4))
a = main_axis(fig[1, 1]); model_curves!(a, qm, cqd)
for (j, q) in enumerate(runs)
    scatter!(a, q.I, q.z; marker = SHAPES[j], markersize = 6.5, color = :transparent, strokecolor = :black, strokewidth = 0.7)
end
main_limits!(a)
axislegend(a, [run_markers(:black), [LineElement(color = C_CQD, linewidth = 1.6), LineElement(color = C_QM, linewidth = 1.6, linestyle = :dash)]],
    [RUN_LABELS, ["CQD", "Existing model"]], ["Run", "Model"]; position = :rb, orientation = :horizontal, nbanks = 3,
    titleposition = :top, titlehalign = :left, gridshalign = :left, gridsvalign = :top, framevisible = false, patchsize = (18, 9))
savefig("repro_I_overlay", fig)

## ---- J, K: box plot of the runs at every set point, relative to the common CQD curve ----
# one value per run and set point; box = quartiles, whiskers = full range; J: open box where fewer than N_LAST runs were measured
for (name, by_runs) in (("repro_J_boxes", true), ("repro_K_boxes_plain", false))
    local fig, ax
    fig = Figure(size = (510, 290), figure_padding = (4, 8, 4, 4))
    ax = Axis(fig[1, 1]; logx..., xlabel = "SG current (mA)", ylabel = "Deviation from common CQD (%)", yticks = -30:5:20)
    hlines!(ax, 0; color = C_CQD, linewidth = 1.2, linestyle = :dash)
    C_BOX, C_BOXFILL, HW = "#2F5D8A", "#C6DDF0", 0.0085       # HW: half width of a box in decades
    for t in stats
        v = 100 .* (t.v .- 1)
        lo, q1, md, q3, hi = quantile(v, [0, 0.25, 0.5, 0.75, 1])
        x1, x2, w1, w2 = t.I .* exp10.((-HW, HW, -0.6HW, 0.6HW))
        linesegments!(ax, [t.I, t.I, t.I, t.I, w1, w2, w1, w2], [lo, q1, q3, hi, lo, lo, hi, hi]; color = C_BOX, linewidth = 0.9)
        poly!(ax, Point2f[(x1, q1), (x2, q1), (x2, q3), (x1, q3)]; color = !by_runs || t.n == N_LAST ? C_BOXFILL : "white", strokecolor = C_BOX, strokewidth = 0.9)
        linesegments!(ax, [x1, x2], [md, md]; color = "#12304D", linewidth = 1.8)
        scatter!(ax, t.I, mean(v); marker = :diamond, markersize = 5.5, color = "#D1570F")
    end
    xlims!(ax, XL...)
    box(c) = PolyElement(color = c, strokecolor = C_BOX, strokewidth = 0.9)
    boxes, names = by_runs ? ([box(C_BOXFILL), box("white")], ["Middle 50%, $N_LAST runs", "Middle 50%, $(MIN_RUNS)–$(N_LAST - 1) runs"]) : ([box(C_BOXFILL)], ["Middle 50%"])
    axislegend(ax, [MarkerElement(marker = :diamond, markersize = 7, color = "#D1570F"), LineElement(color = "#12304D", linewidth = 1.8),
            boxes..., LineElement(color = C_CQD, linewidth = 1.2, linestyle = :dash)],
        ["Mean", "Median", names..., "CQD"];
        position = :rb, nbanks = 2, framevisible = false, patchsize = (16, 8))
    savefig(name, fig)
end

## ---- L: measured points of every run, no curves ----
fig = Figure(size = (510, 330), figure_padding = (4, 8, 4, 4))
a = main_axis(fig[1, 1])
for (j, q) in enumerate(runs)
    local col = RUN_COLORS[mod1(j, length(RUN_COLORS))]
    errorbars!(a, q.I, q.z, q.δ; color = col, linewidth = 0.8, whiskerwidth = 3)
    scatter!(a, q.I, q.z; marker = SHAPES[j], markersize = 7, color = (:white, 0.5), strokecolor = col, strokewidth = 1.1, label = "Run $(RUN_LABELS[j])")
end
main_limits!(a)
axislegend(a; position = :rb, framevisible = false, patchsize = (14, 10))
savefig("repro_L_data", fig)
println("saved in ", OUT)
