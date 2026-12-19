# 熱脱出レートモデルの実行方法

[解析計画書](../../研究日誌/CWPL_TRPLを用いた熱脱出レート方程式の解析計画.md)の線形人口モデルを、[Pythonコマンド](../../scripts/qd_escape_rates.py)と[モデル本体](../../src/tlab_analysis/escape_rates.py)に実装した。[example.json](example.json)は実測を含まない設定例。入力条件・速度・誤差を実試料に転用しない。

## コマンド

WSLのリポジトリ直下で使用する。`preflight`はデータのパスと設定の未入力箇所を確認する。測定ファイルの内容は読み込まない。`validate`は測定ファイル、形状、採用マスク、フィットパラメータの初期値と境界を確認する。`predict`は指定値で予測し、`fit`は観測値と誤差を使い推定する。後者2つは別々の新規活動IDを使う。

```bash
.venv/bin/python scripts/qd_escape_rates.py preflight data_PL/escape_rates/1541.template.json
.venv/bin/python scripts/qd_escape_rates.py validate data_PL/escape_rates/example.json
.venv/bin/python scripts/qd_escape_rates.py predict data_PL/escape_rates/example.json --activity-id YYYY-MM-DD_escape_rates_demo
.venv/bin/python scripts/qd_escape_rates.py fit data_PL/escape_rates/1541.json --activity-id YYYY-MM-DD_1541_escape_rates
```

[1541の設定ひな形](1541.template.json)に、2026-07-27の温度依存TRPLの10 Kファイルと、2026-10-15のCWPL集計の25 K行を候補として登録した。両測定で同じ速度を共有できるかは励起条件と発光帯の照合で判断する。`preflight`はひな形の`null`を未入力として列挙し、終了コード2を返す。採用する系列と条件を確認して`1541.json`へ保存する。`wavelength_window_nm`など全域を用いる任意項目は省略できる。合成設定例には観測値を入れていないので`fit`では使えない。

## 設定する観測

- 1つの設定につき1試料。`measurements`の各項に一意の`id`、`sample_id`、`cohort`、`temperature_K`、`al_fraction`、測定条件を指定する。複数の測定系列で同じ速度を使う場合は、同一と扱う根拠を`shared_rates_reason`に書く。励起パワー、レーザー波長、密度、測定日などは追加項目として各測定条件に保存できる。
- TRPLの`source`は`{"format":"img","path":"…","time_scale_to_ns":…,"wavelength_scale_to_nm":…}`。元画像が持つ軸の換算を指定する。既存の三段階処理では1000と4を使う系列があるため、採用するファイルの校正と照合する。欠損・飽和・取得端は明示的にマスクする。
- `format:"npz"`では`wavelength_nm`、TRPLの`time_ns`、観測がある場合は`values`を指定。`values`の配列順は`[時間, 波長]`、CWPLは`[波長]`。NPZには任意で`mask`、`sigma`、または選択点の行優先順の`covariance`を入れられる。設定へ直接記述する場合は`format:"inline"`。
- CWPLの集計値は`format:"xlsx_cell"`にして`path`、`sheet`、`temperature_cell`、`intensity_cell`、帯域を示す`representative_wavelength_nm`を指定できる。温度の一致と数値キャッシュを確認する。観測帯域のエネルギー範囲を`optics.energy_bounds_eV`に指定し、単一のピーク波長を積分強度の実測点へ読み替えない。
- TRPLでは`analysis_time_ns`、必要なら`wavelength_window_nm`、`exclude_time_rows`（元の時間軸上の0始まり）、`exclude_at_or_above`（飽和扱い）を指定する。実際の時間ビン端は全時間軸の中点から作る。`time_bin_signal`は時間ビン積分を`integral`、ビン内平均を`mean`とする。
- `wavelength_bands_nm`に帯域名と上下限の辞書を指定すると、同じマスクの下で波長別信号を合計した測定・モデルの時間応答を保存する。発光群の帰属はこの帯域名と独立に扱う。
- `background.mode`は`fixed`（生データと同じ単位の予測背景`value`）または`scalar_reference`。後者は既定950–990 nsの全波長和の平均を全波長画素数で割り、全画素から同じ値を引く。`time_ns`で参照範囲を指定できる。除外行を参照から除き、負値を保持する。平滑化・規格化・欠損補間は省略する。
- `excitation`に`time_zero_ns`、`pulse_width_ns`、`injection`を指定。幅0は瞬間注入、正の幅は矩形注入。周期残留を扱う場合だけ`period_ns`を入れる。`time_zero_ns`は共通値または選択済み波長ごとの値。後者で人口・流束の時刻を分光器と別に指定するには`population_time_zero_ns`を使う。CWPLの`generation`は単位時間の生成。
- `irf`には`{"mode":"measured","delay_ns":[…],"density":[…]}`、`{"mode":"gaussian","sigma_ns":…}`、または立ち上がりを解析しないときの近似`{"mode":"delta"}`を明示する。Gaussian版はGauss–Hermite積分の`quadrature_points`を増やして収束を確認できる。波長別のIRFは`{"per_channel":[…]}`。測定IRFの入力は面積を1に正規化する。`delta`の時定数は時間分解能より速い機構の判定に使わない。
- 観測`gain`は規格化と検出効率の設定。`optics.spectra`に状態ごとの中心と幅を指定するとGaussian型の発光をエネルギービンで積分する。`spectrometer_fwhm_eV`はエネルギー分解能。`fabry_perot`には実測などで制約した`index`、`length_nm`、`F`、任意の`angle_deg`・`phase_rad`を与える。Airy項は単一平面モデル。校正が足りない場合は`optics.weights`へ観測重みを状態別に指定できる。経験的重みには放射・検出倍率を含めるので、物理的な放射率や捕獲容量へ換算しない。
- `fit`は物理的根拠のある`sigma`または`covariance`を要求する。`holdout: true`で除いた条件は予測と残差だけに使う。増倍カメラに整数Poisson尤度を自動適用しない。

## モデルとパラメータ

| `topology` | 状態 | 経路 |
|---|---|---|
| `single_decay` | B | 1状態の比較 |
| `two_state` | B, W | B ⇄ W |
| `QWM` | B, W, M | QD ⇄ WL ⇄ GaN母層。任意でQD ⇄ GaN母層 |
| `M0` | H, L | 発光2群の独立再結合 |
| `MW` | H, L, W | H/L ⇄ W |
| `MW_lower` | H, L, W, M- | MW＋WL ⇄ 下側GaN |
| `MWG` | H, L, W, M+, M- | MW_lower＋上側GaN |
| `MWD` | H, L, W | MW＋H ⇄ L |
| `MWGD` | H, L, W, M+, M- | MWG＋H ⇄ L |

同じ観測を`models`の複数モデルへ渡せる。モデル間で状態名が変わる場合、`conditions.<観測id>`にそのモデルの`optics`・`excitation`または`generation`を指定する。観測窓・誤差・IRF・背景は共通。

<a id="arrival-budget"></a>

### QDに到達する前後の収支（2026-12-19）

[QWMのひな形](QWM.model.template.json)は1モデル分。`models`の下の任意の名前に割り当てる。未確定の値は`null`。B、W、MはQD、WL、母層。方向別に分ける場合は既存のMWG等のH・LとM+・M−にも同じ指定が使える。[式と適用条件](../../研究日誌/熱脱出の最終モデル設計メモ.md#dos-first-capture-2026-12-19)

1. `partitions`は同じ種、同じエネルギー原点、共通の投影面積で指定する。低占有・群内熱化の極限で、各準位またはサブバンド端について次の面密度に `degeneracy` と exp(−E/kBT) を掛けて足す。0Dは `dot_density_cm2`、2Dは A、3Dは A^(3/2) × `thickness_nm` × 10⁻⁷。A = m kBT / (2πℏ²) × 10⁻⁴ cm⁻²、m は `dos_mass_m0` × 自由電子質量（SI）。`energy_eV` は単数または配列で、他の物性も準位ごとに指定できる。等価層やスピンは一度だけ数え、WLに厚さを再乗算しない。3Dの有効厚に母層の共有体積を重複させない。WL・GaNが混成した状態を別々に数えない。
2. `W:B`など下りの速度を外部から与え、逆過程は`balance_from`で kᵢⱼ = kⱼᵢ Zⱼ/Zᵢ とする。絶対捕獲速度は状態数比だけから得られない。生成・消滅には適用しない。BからMの直接経路は初期ひな形では無効。必要な対照でのみ`M:B`と`B:M`を加える。
3. CWでは観測条件の`generation`、パルスでは`excitation.injection`に生成量を指定する。例えば母層起点の単位応答は`{"M": 1}`。まずB、W、Mを起点別に確認し、吸収・照射条件と整合する重みで合成する。未吸収光を含めない。母層生成の割合を実験値として固定していない。
4. `radiative_ns_inv`、`nonradiative_ns_inv`、`outflow_ns_inv`の和が不可逆除去率。明示した移動は含めない。省略した成分は0。旧形式の`removal_ns_inv`と非放射・流出の個別指定は併用できない。旧形式で収支を求めると放射以外の残差は非放射に一括され、外部流出と識別できない。`qd_only: true`は観測重みからW・Mを除く。これらの放射は物理収支に残る。経験的な`optics.weights`は放射率を含む校正済みの観測係数として扱う。
5. `arrival_budget: true`で`arrays.npz`のモデル・測定ごとに以下を追加。全て無限時間での生成1個当たりの量。有限窓の通過回数、実測光子数、内部量子効率の実測値と区別する。電子・正孔を個別に追うとき、片方の到達は発光可能な対の成立を保証しない。

|出力|読み方|
|---|---|
|`states`, `source_fraction`, `log_partitions`|状態順、生成割合、指定した場合の ln Z |
|`first_qd_by_state`, `first_qd_fraction`, `never_qd_fraction`|QD直接生成を含む初回到達先と合計、未到達分。後二者の和は1 |
|`never_qd_radiative`, `never_qd_nonradiative`, `never_qd_outflow`|初回到達前に放射、非放射、領域外流出で終わった内訳 |
|`first_exit_by_state`, `first_recapture_by_state`, `recaptured_fraction`|QD集合からの初回脱出先、最初の戻り先、戻った割合。群内のH⇄Lを除く |
|`recapture_given_exit`, `qd_yield_given_arrival`|初回脱出後に戻る条件付き確率、初回到達後のQD発光収率。分母0の場合は出力しない |
|`emitted_by_state`, `nonradiative_by_state`, `outflow_by_state`|往復を含む最終転帰。全状態の3種の合計は1 |
|`qd_photon_yield`, `total_photon_yield`|QD光子収率と全状態の光子収率。前者は到達率×到達後の条件付き収率 |

### 旧形式と共通の設定

`removal_ns_inv`は放射を含む全除去率。明示したGaNへの移動はここから除く。`radiative_ns_inv`はその内訳で、全除去率以下の値。`rates_ns_inv`は`"W:M-"`のように方向を指定し、省略した枝は0になる。時間はns、エネルギーはeV。速度は定数、`prefactor_ns_inv`と`activation_eV`によるArrhenius型、または`target_minus_origin_eV`・`distance_nm`・`localization_nm`を追加したホッピング候補を使用できる。エネルギー差の符号とキャリアの帰属は設定に記録する。

`{"balance_from":"M-:W"}`で逆向き速度と状態群の分配関数から順方向の速度を制約できる。`partitions`に状態ごとの`energy_eV`と`state_count`（数値または同長の配列）を与える。WLやGaNの状態密度は共通体積・面積への換算済みの離散重みにする。

`parameters`の各項に`value`、推定する場合は`bounds`を設定し、`{"parameter":"名前"}`で速度や観測式から参照する。放射率が全除去率を超えない範囲を指定する。推定に使うパラメータの値と測定倍率を両方自由にすると生じる不定性は、プロファイルとJacobianの特異値で点検する。

`profile`はパラメータ名からスキャン値配列への辞書。値を固定ごとに残りを再フィットする。`bootstrap_comparisons`の各項は`{"null":"MW","alternative":"MWD","replicates":…,"seed":…}`で、指定した誤差モデルから帰無側の合成測定を作る。失敗試行数や範囲は出力から確認し、適合の改善と機構の同定を区別する。

## nextnanoのAl対照と速度モデルの接続

次のコマンドは入力を用意する段階と、Windowsでソルバーを起動する段階に分かれる。25 Kは基準条件。追加温度は選んだ測定系列に合わせる。メッシュと局所量子領域の収束確認用には、別IDで`--grid-factor`と`--quantum-padding-nm`を指定する。

```bash
.venv/bin/python nextnano/input/1541_escape_rates/prepare.py --run-id YYYY-MM-DD_1541_Al_control --temperature 25
```

```powershell
& 'nextnano/input/1541_escape_rates/run.ps1' -RunId 'YYYY-MM-DD_1541_Al_control' -Cases @('1541_Al00_25K','1541_Al10_25K','1541_Al20_25K')
```

計算が完了した後に`analyze.py YYYY-MM-DD_1541_Al_control`で、材料DB出力を照合し、全状態のエネルギー・領域確率と投影を保存する。その結果から、始状態と受け入れ状態の位置・局在・境界依存を確認する。次に`--selection <path.json>`を指定する。選択JSONにはケース名から経路指定の配列を与える。経路指定は`route`（`QD:WL`、`QD:GaN+`、`WL:GaN+`、`WL:GaN-`）、`carrier`（`electron`または`hole`）、`origin_index`（native状態番号）、任意の`receiving_index`を持つ。`min_origin_weight`、`min_target_weight`の既定値は0.5。薄い上側GaNの終点格子が存在しない場合は細分化した別IDで確認する。

検討した障壁を速度則へ接続するには、該当経路の設定に`prefactor_ns_inv`と次の項を入れる。ファイルは設定JSONの場所から解決する。温度とAl組成が一致するレコードを要求する。

```json
{
  "nextnano_proxy": {
    "path": "../../nextnano/output/YYYY-MM-DD_1541_Al_control/paths.json",
    "route": "WL:GaN-",
    "carrier": "hole",
    "quantity": "geometric_barrier_eV"
  }
}
```

`receiving_gap_eV`を選ぶ場合は受け入れ状態の指定が必要。どちらも速度式の候補となる量で、微視的な脱出率は別途必要。エネルギー差が下りの場合は活性化項を0にする。Alのみを変える数値対照は固定形状・固定WL/QD組成で行い、実試料1537・1541・1542間の比較は別の実行設定にする。今回の実装では電子・正孔別の非線形相関方程式には進まず、キャリア別nextnanoの障壁を有効人口モデルのシナリオとして使用する。

## 結果の記録

PL側は`data_PL/output/<活動ID>/`へ`manifest.json`、`summary.json`、`arrays.npz`と診断図を保存する。NPZの`dN/…`は観測ごとの元信号・補正後信号・軸・マスク、`mN/dN/…`はモデル予測・残差・人口・速度行列・流束・光学重み。流束は最後の軸を出発状態、その前を到着状態とする。時間窓内の通過数には再通過を含む。放射・総除去の積分は同じ有効人口スケールで保存する。観測の誤差と光学校正が限られるときは、有効率・区間・上限として解釈する。

nextnano側は同じrun IDで`nextnano/input/`と`nextnano/output/`へ分ける。入力の材料CSVの控え、SHA-256、使用行、補間・変換、実際の値を`variants.json`と一緒に保持する。`catalogue.json`と`paths.json`は計算出力の解析記録。材料照合と経路を選ぶ前に、当該経路の速度パラメータを確定しない。
