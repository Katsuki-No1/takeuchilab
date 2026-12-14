# 研究・実装の基本方針（本人の指示、2026-11-02）

## 1. 単純で物理的に解釈できるモデルを優先する

- 物理的解析では、単純なモデルで近似できるものを優先する。
- モデルを複雑化してパラメータを増やすと近似精度は向上しやすいが、
  パラメータや結果の物理的意味を失い、解釈が難しくなる可能性がある。
  近似精度の向上だけを理由に複雑化しない。

## 2. 一度の実装は最小単位で行う

- 明示的な指示がなければ、一度に行う実装は依頼を満たす最小単位とする。
- 指示の範囲外、または本人の認識から外れる可能性のある実装を、独断で追加しない。

## 3. 情報源の優先順位と先行研究の扱い

- 本人の研究方針として、最も信頼する情報源は文献（教科書・専門書等）と
  大学が公開している教材とし、次に先行研究を参照する。
- 先行研究は解析手法や実験手法を参考にするために幅広く読むが、
  記載内容を丸呑みしない。本人の目安である「80%程度の精度」と捉え、
  前提・条件・根拠を吟味して利用する。
- この「80%」は情報を批判的に読むための本人の目安であり、
  文献全般の正確性を統計的に保証する数値として扱わない。

## 4. 理解のしやすさを最も重視する

- 説明・実装では、本人にとって理解しやすいことを最も重視する。
- モデルの前提、式や変数の意味、処理の流れが追えるように、簡潔に説明・実装する。

## Model-complexity evaluation policy (user instruction, 2026-12-12)

- When extending a research model, separately evaluate improvement from added
  fitting flexibility and evidence supporting the added physical mechanism.
  Lower training error alone is not evidence of greater physical validity.
- For every model comparison, report the added mechanism; fitted physical and
  observation parameters (including amplitudes, backgrounds and widths);
  fixed/shared parameters and their independent constraints; training error;
  held-out prediction error and its uncertainty; parameter identifiability;
  and consistency with independent measurements and physical laws.
- Use comparable data, windows, preprocessing, observation models and fitting
  effort. Hold out whole temperatures or acquisition conditions where appropriate.
  Do not present predictions recalibrated on held-out data as fully independent;
  label shape-only evaluations explicitly.
- Evaluate whether added rates are constrained by the data, using profiles or
  suitable uncertainty analysis. When an added mechanism can be disabled, refit
  the remaining parameters for that simpler comparison. Use synthetic-data
  recovery/null comparisons when needed to establish mechanism discrimination.
- AIC/AICc/BIC are supplementary only when their likelihood and sampling
  assumptions are justified. Equal parameter counts alone do not establish
  mechanism validity. Retain uncertainty in external measurements and simulation
  predictions rather than fixing uncertain quantities as exact truths.
- Report fit improvement, predictive improvement and mechanism identification
  separately, with comparison plots. If the evidence cannot distinguish
  mechanisms, say so and report identifiable effective quantities or bounds;
  do not force a mechanism ranking. Mark any unperformed evaluation explicitly.
- Detailed protocol: 研究日誌/熱脱出の最終モデル設計メモ.md,
  anchors model-validation-2026-12-12 and model-policy-adopted-2026-12-12.

# nextnano material reference (user instruction, 2026-11-03)

- Before preparing any new III-nitride simulation, read
  `nextnano/input/2026-11-03_III-N_material_params/README.md` and its
  `params.csv`. These are the current material-reference files. The older
  `2026-11-02_III-N_literature_params/prams.csv` is a historical snapshot.
- Select explicit record IDs and compatible parameter sets; obey each row's
  usage status. Do not load comparison-only, withheld, or disabled alternative
  rows as defaults. The CSV is not a native nextnano input or an automatic loader.
- Keep the used CSV snapshot and SHA-256, selected record IDs, actual input
  values, unit/energy-reference/tensor conversions, interpolation rules and
  deviations in the calculation ID's input records. Verify material outputs
  against those records; do not silently use incompatible template/DB defaults.
- Literature constants do not establish sample composition, geometry, strain,
  polarity, carrier population or actual interface escape barriers. Do not
  substitute normalized EDS fractions for InGaN's cation-sublattice composition.
- The user authorized literature research and recording of lattice constants,
  Eg, effective masses/k·p, band alignment, elasticity, deformation potentials,
  polarization and dielectric constants. This instruction does not authorize
  inventing missing sample values or calling unperformed simulations complete.

# Analysis transparency

For every data-processing or scientific-analysis task in this repository:

- Make the processing path inspectable with graphs or images, not only final
  numerical results.
- Show which source data were loaded, how derived traces or images were built,
  how peaks or other detected features were selected, the analyzed range and
  window boundaries, which data belong to each window, and every correction,
  averaging, smoothing, normalization, clipping, or fitting step applied before
  plotting.
- Record explicit statements when a processing step was not applied. Do not
  leave important behavior implicit in code defaults.
- Keep exact plot data and analysis conditions in a compact, consolidated
  output instead of creating many small CSV files.
- Put diagnostic visualizations in the task's `visualize` directory when one is
  defined.
- If a user does not specify process visualizations, propose suitable
  diagnostic outputs before implementing the analysis.

## Three-stage TRPL scalar-baseline convention

For the three-stage TRPL analysis family, when a scalar baseline is requested:

- Build the raw V trace by summing all wavelength pixels at each time point.
- Use 950–990 ns as the default reference interval.
- Average the selected V-trace values, then divide by the wavelength-pixel
  count to convert the wavelength-summed V value into one per-pixel scalar.
- Subtract that same scalar from every time–wavelength image pixel before
  integrating a spectrum. Do not substitute a wavelength-dependent background.
- Retain negative values unless the user explicitly requests clipping.
- Record and visualize the selected V points, mean V value, wavelength-pixel
  count, converted scalar, analysis endpoint, and any excluded acquisition-edge
  rows.

## Research journal and three-domain organization (user instruction, 2026-11-02)

- The canonical research workspace is `/home/clann/takeuchilab`. Read
  `研究日誌/現在地.md`, the latest relevant daily entry under `研究日誌/2026/`, and
  `研究データの整理.md` before continuing research work. For later years, use the
  matching year directory.
- Classify each research activity before choosing input and output paths:
  - PL observations and analysis (CWPL/TRPL): inputs under `data_PL/`; new
    artifacts under `data_PL/output/<activity-id>/`.
  - TEM quantum-dot morphology: original measurements under
    `TEM_QD/量子ドットのTEM解析/`; new artifacts under
    `TEM_QD/output/<activity-id>/`.
  - nextnano simulation: inputs under `nextnano/input/<run-id>/`; results,
    logs, figures and numerical analysis under `nextnano/output/<run-id>/`.
    Match the run IDs and retain the input actually used and calculation settings.
- Do not put new research artifacts in an unclassified root `outputs/` or
  `results/` folder. When reusing a legacy script, explicitly set its output
  directory to the correct domain, or make a narrowly scoped path change if
  needed. Do not silently rerun it into its old default location.
- Retain existing data, user edits, previous analyses and historical paths.
  Existing PL results are indexed from `data_PL/output/README.md`. The TEM
  artifacts copied from the Windows checkout are indexed by `TEM_QD/README.md`.
  Do not perform broad relocation or numerical reanalysis just to write a log.
- Keep samples separate in numerical summaries; identify file-internal groups
  and document any pooling. Comparisons may overlay samples but must retain
  labels, units, counts, data provenance and comparable axis limits.
- Separate PL observations, TEM measurements and simulation predictions.
  Python shape/strain models are not nextnano runs; label the method explicitly.
  Cross-domain discussions link each domain's artifacts from the journal.
- After an actual research activity, append to the Japanese daily journal using
  `研究日誌/テンプレート.md`: activity date, work done, findings, thoughts, source
  data, conditions, outputs, changes and reasons, unresolved points and next steps.
  Use Japan time. Distinguish analysis dates, measurement dates and later log dates;
  do not infer activity dates solely from file modification times.
- In `考えたこと / 本人の言葉`, preserve the user's wording verbatim and append
  later comments without rewriting earlier statements. Never invent first-person
  thoughts, intentions or decisions. If absent, mark them `未記入`; label any
  assistant interpretation separately as `考察補助（Codex）`.
- Separate observations, calculations, model assumptions and hypotheses. Mark
  unperformed analyses/runs as unperformed. Do not claim a proposed next step was
  agreed or completed. Update the journal index and `研究日誌/現在地.md` with the
  supported state at the end of the work.

