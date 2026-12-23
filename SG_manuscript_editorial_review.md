# Editorial review: Stern–Gerlach manuscript

## Overall recommendation

The scientific narrative is coherent and the manuscript is substantially developed. The next revision should be a focused editorial and structural pass, not a wholesale rewrite. The strongest opportunity is to make the Results more quantitative and to distinguish observations from interpretation more sharply.

## Priority 1 — Resolve before archiving

1. **Calibration-factor interpretation (Discussion, around lines 638–642).** The reported scale factors are \(s=0.915\) for the adiabatic model and \(s=0.945\) for CQD. Since the uncalibrated prediction is divided by these factors to match the data, these correspond to overestimates of approximately 9% and 6%, respectively—not 6% and 9%. The revised files correct this reversal. <span style="color: red; font-weight: bold;">[KT: FIXED.]</span>

2. **Six-run mean in the Appendix (around lines 959–962).** The table gives a mean \(k_i=1.9\pm0.1\times10^{-6}\), and the Conclusions report \(1.9(1)\times10^{-6}\), but the prose immediately above the table still says \(1.7\times10^{-6}\). This is an internal numerical inconsistency. The revised files change the prose to 1.9 × 10⁻⁶. <span style="color: red; font-weight: bold;">[KT: FIXED.]</span>

3. **“Same initial conditions” in the Monte Carlo description (Theoretical models, around lines 378–380).** The translational beam ensemble is common, but the internal-state ensembles are not: the adiabatic model uses an incoherent mixture of eight hyperfine sublevels, whereas CQD samples independent isotropic electron and nuclear moment orientations. Saying the models use the “same initial conditions” is therefore too broad. The revised files specify that the *sampled translational* initial conditions are shared and that the internal magnetic dynamics differ. <span style="color: red; font-weight: bold;">[KT: FIXED, paragraph reorganized.]</span>

4. **Hyperfine-selective detection in the CQD comparison (Discussion, currently commented out around lines 623–634).** This is a substantive point, not merely an editorial one. The experiment measures the F=1 manifold, whereas the CQD simulation appears to classify trajectories by the final electron-moment branch without explicitly modelling the probability that a trajectory is detected in F=1. If F=1 selection is correlated with the initial orientations, velocity, or reorientation history, it could alter the shape and peak position—not just the signal amplitude. The manuscript should either provide a quantitative justification that the detected F=1 profile has the same normalized position distribution as the simulated CQD branch, or include the relevant detection weighting / discuss the limitation explicitly. I would not leave this issue only in a commented-out passage.

5. **Residual field and “zero-field limit” (title, Abstract, magnet degaussing, and Appendix field calibration).** The calibration appendix reports a residual field of 2.1 mT at zero coil current. The manuscript should avoid implying that the experiment reaches exactly zero magnetic field. “Zero-field limit” can be defensible as a regime or extrapolative description, but the text should explicitly distinguish the low-field regime from strictly zero field. Similarly, “removes the remanent magnetization” overstates what degaussing achieves; the revised files change this to “reduces.” <span style="color: red; font-weight: bold;">[KT: FIXED.]</span>

6. **Scope of the quantum-measurement claim (Discussion, around lines 687–691).** A strong-field experiment would make a finite reorientation time difficult to resolve; it does not by itself imply that an experimentally inferred collapse time must be zero or that the collapse rate is literally infinite. The revised files replace that stronger inference with a resolution-limited statement. This is more defensible for a Nature submission. <span style="color: red; font-weight: bold;">[KT: FIXED.]</span>

## Priority 2 — Improve the Results/Discussion architecture

The Results section is about 530 words, while the Discussion is about 2,000 words. The Results are not necessarily too short by a journal rule, but they are short relative to the amount of quantitative evidence in this manuscript.

I recommend the following division:

- **Results:** measured displacement versus current; quantitative comparison of model residuals; location and magnitude of the maximum discrepancy; the transit/reorientation timescale crossover; reproducibility across six runs; fitted \(k_i\) and its run-to-run spread.
- **Discussion:** why finite-rate reorientation reduces the accumulated impulse; why the adiabatic model fails at low field; interpretation and limitations; independent experimental tests; isotope/species outlook; implications for measurement timescales.

Specific changes:
- Bring the six-run result into the main Results. At minimum, report the mean \(k_i=1.9(1)\times10^{-6}\), the run-to-run standard deviation \(0.2\times10^{-6}\), and point to the appendix. This quantitative result has been added to the clean and blue-marked files. <span style="color: red; font-weight: bold;">[KT: FIXED.]</span>
- Strongly consider moving the six-panel `all-runs` figure from the Appendix into the main Results. A single-run figure is useful for showing the current dependence, but the six-run figure establishes reproducibility. If space is tight, combine the representative run and the six-run summary into a compact multipanel figure.
- Move the quantitative timescale crossover result (unity near 35 mA and approximately 30 at 1 A) into Results, where the reader first encounters the evidence. Keep the physical interpretation in Discussion, but avoid repeating the same numerical narrative in both sections.
- Consider moving the scale-factor comparison (0.915 versus 0.945) into Results as a calibration outcome, while keeping its physical interpretation in Discussion.
- Do not move the detailed Breit–Rabi derivation or the field-calibration methodology into the main text; those are appropriately placed in the appendices.

## Priority 3 — Repetition and flow

1. **Introduction, paragraphs around lines 110–117.** The distinction between a static spin sorter, the adiabatic assumption, and a possible finite-time evolution is clearly motivated. The last three sentences partly restate the same point. Consider tightening them so the paragraph ends on the specific unresolved question: whether branch formation has its own dynamical timescale.

2. **Introduction versus Theory.** The Introduction already explains that CQD introduces finite-rate reorientation and that low fields make the reorientation time comparable to transit. The Theory section should define and derive the model rather than repeat the motivation. The present overlap is manageable, but avoid adding further explanatory repetition there.

3. **Results versus Discussion, around Results lines 581–589 and Discussion lines 612–620 and 647–653.** The finite-rate reduction of impulse, the importance of the initial orientation, and the timescale crossover are explained several times. Keep one concise mechanistic paragraph in Results and reserve the fuller physical interpretation for Discussion. In particular, the discussion's timescale section can be shortened once the numerical crossover is established in Results.

4. **Discussion opening, around lines 595–599.** This repeats the abstract and Results. A shorter opening that states the principal finding and then immediately turns to what distinguishes the models would create a stronger transition into the interpretation.

5. **Conclusions.** The Conclusions appropriately summarize the main finding, but “In the zero magnetic field limit” should be changed to “In the low-field limit” unless the authors explicitly define the title's zero-field language as a limiting regime.

## Priority 4 — Specific language and technical edits

- **Apparatus, around lines 180–184:** after degaussing, the field-current relation is reproducible, but the calibration appendix reports a nonzero residual field. State this consistently.
- **Data analysis, around lines 251–254:** add the missing period after the spline-parameter sentence. This punctuation correction is included in the revised files.
- **Data analysis, around lines 280–285:** the opening sentence is difficult to parse because it combines the adopted blur value, averaging, and the baseline-degree selection. Consider rewriting it as: “We use a single blur value, \(\sigma_{\mathrm b}=78~\mu\mathrm m\), for all runs. We obtain this value by averaging the run-specific estimates at baseline degree eight, selected using the Bayesian information criterion.” The following sentences can then explain the degree-sensitivity check.
- **Data analysis, around lines 332–368:** clarify whether \(\delta z_{\mathrm c}\) is a physical displacement added before scaling or an offset in measured coordinates. The equation uses \(s(\delta z_{\mathrm c}+\delta z_-^{\rm sim})\), whereas the prose describes the offset as a correction for remanent field / coordinate shift. The parameter definition and units should make this distinction unambiguous.
- **Theory, around lines 373–380:** the revised wording now distinguishes shared translational sampling from different internal-state descriptions.
- **Results, around lines 561–564:** “within about ±5%” is useful, but state explicitly whether this refers to pointwise fractional residuals over the full nonzero-current range and whether the low-current point nearest zero is excluded.
- **Discussion, around lines 638–643:** the scale-factor overestimate percentages were reversed; corrected in the revised files. Also consider whether the scale-factor values and the maximum 34% low-current discrepancy are clearly distinguished as different comparisons.
- **Discussion, around lines 656–662:** “though unlikely” is an unsupported probability judgment unless backed by a calculation or citation. Prefer “which may permit nonadiabatic transitions” or quantify why they are negligible.
- **Discussion, around lines 687–691:** avoid treating the strong-field limit as proof that a collapse time is zero. The revised wording is more cautious.
- **Conclusions, around lines 695–699:** use “low-field limit” rather than “zero magnetic field limit”; “CQD attributes” is clearer than “CQD interprets ... as arising.”
- **Author contributions, around lines 709–715:** Arthur Chang is listed in the contributions but is commented out of the author list. Confirm whether this is intentional and whether the contribution warrants authorship or acknowledgement.

## Priority 5 — Nature-facing presentation

- The title is attention-grabbing, but “Anomalous quantum measurement” may imply a stronger conclusion than the data establish. The manuscript compares the data with a specific adiabatic Stern–Gerlach model, not with every possible quantum-mechanical treatment. Consider a title that foregrounds the measured low-field deviation or finite-time dynamics without implying that quantum measurement itself is anomalous.
- In the Abstract, “single fitted parameter” should be understood as the one additional CQD parameter \(k_i\), since the analysis also uses scale and offset calibration parameters. “A single additional fitted parameter” would be more precise.
- The Abstract says the finite-time model reproduces the displacement “across the full field range.” Consider “across the full investigated current range” because the actual field range begins at a nonzero residual field.
- The main text should not overstate the result as establishing a fundamental collapse time. The strongest defensible claim is that the data are consistent with finite-rate magnetic-moment reorientation within CQD and that the weak-field SG regime provides a way to test whether a characteristic measurement timescale is present.
- Check that all figure files, figure numbering, and captions are synchronized after any decision to move the six-run figure into the main text.

## Summary of edits already applied in the two revised files

The blue-marked and clean LaTeX files include a conservative set of edits:
- “removes” changed to “reduces” for remanent magnetization;
- missing punctuation after the smoothing-spline sentence corrected;
- the Monte Carlo description clarified to distinguish translational from internal initial conditions;
- the strong-field collapse-time statement made more cautious;
- the scale-factor overestimate percentages corrected;
- “CQD interprets” changed to “CQD attributes”;
- “zero magnetic field limit” changed to “low-field limit” in the Conclusions;
- the stale six-run mean \(1.7\times10^{-6}\) corrected to \(1.9\times10^{-6}\);
- a concise six-run reproducibility result added to Results.

These are targeted editorial revisions, not a complete scientific validation or a line-by-line rewrite of every sentence. The hyperfine-selective detection issue, residual-field framing, and offset definition require author-side scientific confirmation before submission.
