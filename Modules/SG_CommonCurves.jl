# Common model curves with the MEAN fit parameters of a chosen set of directories.
# global/mean in SG_fit_export.jld2 averages all the directories of the file; common_curves(f, dirs)
# averages only `dirs`, with the model and the reference tables of SG2026Q2_fit_ki_expest_dirs.jl:
#     z(I) = s · (z_init + m(I)),   m = CQD cubic spline in (I, kᵢ) of the reference table, or the QM curve.
# Used by SG2026Q2_plot_fit_ki_expest_dirs.jl (sections [10] – [12]) and SG2026Q2_plot_reproducibility.jl.
# JLD2_MyTools.jl must be included first.
using JLD2, Statistics
using Dierckx: Spline2D

const KI_GRID_FIT = 1:30             # kᵢ grid indices of the spline: KI_START:KI_STOP of the fitting script

"""
    common_curves(f, dirs) -> (; cqd = (; I, z), qm = (; I, z), ki, scale, zinit)

`f`: open SG_fit_export.jld2; I in A, z in mm, on the current grid of global/mean.
Stops if the same calculation does not reproduce the stored global/mean/cqd curve.
"""
function common_curves(f, dirs)
    ref  = f["settings/ref_table_dir"]
    nz, σw, λ0 = f["settings/nz"], f["directories/$ref/sigma_w_mm"], f["settings/λ0"]
    path_cqd, path_qm = f["directories/$ref/table_cqd_path"], f["directories/$ref/table_qm_path"]
    for p in (path_cqd, path_qm)
        isfile(p) || error("Reference table not found: $p")
    end
    Icoils = jldopen(path_qm, "r") do t
        q = JLD2_MyTools.rehash_loaded(t[JLD2_MyTools.make_keypath_qm(nz, σw, λ0)])
        [q[i][:Icoil] for i in eachindex(q)]
    end
    kis   = collect(Float64, JLD2_MyTools.list_keys_jld_cqd(path_cqd).ki)[KI_GRID_FIT]
    z_tab = jldopen(path_cqd, "r") do t
        reduce(hcat, map(kis) do ki
            c = JLD2_MyTools.rehash_loaded(t[JLD2_MyTools.make_keypath_cqd(:up, ki, nz, σw, λ0)])
            [c[l][:z_max_smooth_spline_mm] for l in eachindex(Icoils)]
        end)
    end
    itp = Spline2D(Icoils, kis, z_tab; kx = 3, ky = 3, s = 0.0)
    I   = f["global/mean/cqd/current"]
    model_cqd(ki, zi, s) = s .* (zi .+ itp.(I, Ref(ki)))

    # check: the parameters of global/mean must give the stored curve
    g    = "global/mean/cqd/"
    zref = f[g * "zf1_position"]
    dev  = maximum(abs, model_cqd(f[g * "ki"], f[g * "zinit"], f[g * "scale"]) .- zref) / maximum(abs, zref)
    dev < 1e-6 || error("common_curves does not reproduce global/mean/cqd (relative difference $dev)")

    avg(k) = mean(f["directories/$d/$k"] for d in dirs)
    ki, scale, zinit = avg("ki"), avg("cqd_scale"), avg("cqd_zinit")
    m_qm = f["global/mean/qm/zf1_position"] ./ f["global/mean/qm/scale"] .- f["global/mean/qm/zinit"]   # QM curve before calibration
    return (; cqd = (; I, z = model_cqd(ki, zinit, scale)),
              qm  = (; I = f["global/mean/qm/current"], z = avg("qm_scale") .* (avg("qm_zinit") .+ m_qm)), ki, scale, zinit)
end
