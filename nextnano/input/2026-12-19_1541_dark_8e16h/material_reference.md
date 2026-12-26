# III族窒化物の材料パラメータ参照表 v1

調査日：2026-11-03（日本時間）。対象はウルツ鉱型AlN・GaN・InNと、InGaN・AlGaN。結晶構造・方位・極性が実試料と一致するかは本番前に確認する。

**今後のシミュレーション準備では、この説明と [params.csv](params_snapshot.csv) を材料定数の参照元にする。** CSVは文献メモであり、nextnanoが自動読込する入力形式ではない。実際の入力へ移す際に必要な換算・採用行・変更点を残す。

本人が2026-11-03に、格子定数・Eg、有効質量またはk·p定数、バンド整列、弾性・変形ポテンシャル・分極・誘電率の文献調査と、今後の参照を指定したことに基づく。旧 [prams.csv](../2026-11-02_III-N_literature_params/prams.csv) は2026-11-02時点の履歴として保持する。

## 表の読み方

135行、UTF-8 BOM付き。1行は1つの材料・パラメータ・出典。数値、単位、温度、方向、参照状態、セット名、採用状態、DOI、公開URL、表・ページ、nextnanoへの注意点を記載した。研究対象試料で測定された定数と主張するものではない。

| usage_status | 意味 | 行数 |
|---|---|---:|
| baseline_reference | 初期モデルを作る際に優先参照する文献値。試料への適用と近似を確認して採用 | 98 |
| requires_conversion | 圧電d係数。e係数への換算・規約照合が必要 | 9 |
| baseline_requires_energy_reference_mapping | 無歪みVBMの基準値。ソフトの平均価電子帯基準へ変換して使う | 3 |
| reference_only | 比較・照合用。基準値と重ねて入力しない | 11 |
| reference_only_not_selected | 出典の不整合により採用しない係数 | 1 |
| withheld | 値の採用保留。空欄を0と解釈しない | 1 |
| alternative_set_not_enabled | 異なる分極規約の比較資料。従来セットから自動切替しない | 12 |

`parameter_set`は混ぜてよい数値を無条件に保証する印ではなく、出典・物理的規約の追跡用。異なる温度モデル・分極規約・Hamiltonianの値を個別につまみ食いしない。全135行を一括で計算へ流し込まない。

## 基準にする材料モデル

最初の準位計算を準備する際の参照は、**異方的な電子有効質量＋6バンド価電子帯k·p**。A1–A6、結晶場分裂、スピン軌道分裂を一組にする。単一の「正孔質量」を任意に加えて同じ量を二重指定しない。モデルを採用・実行したわけではない。

- 格子・電子質量・価電子帯・弾性・変形ポテンシャル：主に専門書章VM2007の推薦値。A7は線形k項であり、対応しない実装で省略するなら近似として記録する。
- Egの温度モデル：GaN・AlNはVM2007、InNは引用原著Wu2003の低濃度試料Aを優先する。したがって、元のVM2007全項目をそのまま複製したセットではない。
- 分極：VM2007の従来規約のPsp・d・弾性定数・分極ボーイングを同じセットとして参照する。これは先行研究との比較用の初期候補であり、Dreyer2016が指摘する参照構造・proper/improperの問題が解決済みとは扱わない。
- 静的比誘電率：GaN・AlNはFonoberov2003が用いた異方的値、InNはWinkelnkemper2006の等方近似。異なる原著の使用値を補っており、一つの実験で測定された統一テンソルではない。
- バンド整列：Wei–Zunger1996の無歪みWZ計算を暫定参照とし、実界面の報告値を比較用に区別した。

8バンドへ進むときは、伝導帯結合を含めたKane行列要素・遠隔バンド項・Aの繰込みを一貫させる。この表の6バンドAと電子質量だけで完全な8バンドセットがそろうとは扱わない。異なるセットの候補は [Rinkeら2008](https://arxiv.org/pdf/0801.0421) Table Vにあるが、今回は数値を混ぜて採用していない。

## 温度・混晶の扱い

材料の無歪みEgにはVarshni式を用いる参照モデルを記録した。

```text
Eg(T) = Eg(0) - alpha*T^2/(T + beta)
```

TはK。CSVのalphaは原表と同じmeV/Kなので、EgをeVで扱う際は1000で割る。300 KのEg照合行に再び温度補正をかけない。PLの局在・再分配やS字型温度変化をVarshni係数へ押し込まない。

InNについて、VM2007著者稿はbeta=154 K、Eg(300 K)=0.608 eVを記載する一方、引用元Wu2003 Table I試料Aは **Eg(0)=0.690 eV、alpha=0.414 meV/K、beta=454 K**。新表では原著の一組を優先し、154 Kは非採用行、0.608 eVは注記付き保留行に残した。誤植と断定したわけではない。旧prams.csvの保留は変更せず、今回の優先方針を追加した。必要温度のEgは計算時に式から求める。

混晶では次を共通定義とする。

```text
P(x) = (1-x)*P(GaN) + x*P(XN) - b_P*x*(1-x)
XN = InN（InGaN）またはAlN（AlGaN）
```

xは**III族副格子のInまたはAl割合**。本人説明によるEDSの全原子正規化In割合を、そのままxにしない。

- Egと従来規約PspにはCSVの非ゼロbowingを使う参照モデルを記録。AlGaNではalpha・betaにも非ゼロbowingがある。InGaNのalpha・betaはVM2007 Table 2の非ゼロbowing対象ではない。
- 表にbowingがない格子・質量・A・D・弾性・誘電率等は、初期モデルで線形補間するなら、そのモデル仮定を計算条件へ明記する。実験的に全組成で線形と証明されたわけではない。
- 圧電では、Cとdを補間してからeへ換算する方法と、二元系eを換算後に補間する方法は一般には同じでない。VM2007のdを原始パラメータにする初期モデルでは前者を候補とし、採用した順序を記録する。
- 300 Kの格子定数・質量を低温まで固定する場合、温度依存を省略した近似として記録する。未知の熱膨張係数を0とみなした測定値を作らない。

## バンド整列と変形ポテンシャル

CSVの無歪み整列基準は、GaNの**価電子帯最大値VBM**を0としてAlN=-0.81 eV、InN=+0.48 eV。Wei–Zunger1996 Table IIの「右側の材料の価電子帯が高いと正」という符号をこの基準へ整理したもの。1996年のLAPW値を歴史的な初期候補として使うのであり、対象QDの障壁がこの値で確定するわけではない。

同じ材料順序に対して `DeltaEc = DeltaEv + DeltaEg` で整合させる。別途固定のCBO比を指定して過剰に拘束しない。実効障壁は、さらに組成・歪み・分極電位・位置・電子／正孔の準位によって変わる。

この共通基準はGaNを介する2接合を採用するモデル。原論文のAlN/InN直接接合の報告値1.25 eVまで、3接合が厳密に推移則を満たすデータだとは扱わない。

nextnanoの`valence-band-energies`や`bandoffset`は平均価電子帯のエネルギー基準を使う。VBMと同じ値と仮定せず、採用した分裂・バンド順序で変換し、無歪みバルクのバンド端出力を照合する。[nextnano³のWZ仕様](https://www.nextnano.com/nextnano3/input_parser/keywords/binary-wz-default.htm)、[nextnano++の材料定義](https://www.nextnano.com/docu/nextnanoplus/latest/reference/database/new_materials.html)

VM2007 Table 3の極性界面VBOは、原表が歪み・分極込みと明記しているため比較専用にした。別途歪み・Poissonを解く入力への無条件転用を避ける。Mahmood2007の0.85 eVも異なる実試料の報告値であり、抄録確認にとどまる。文献間の差を統計的な誤差棒に置き換えない。

a1・a2は**バンド間**変形ポテンシャルであり、nextnanoが要求する絶対伝導帯係数と区別する。採用Hamiltonianで `ac,z=a1+D1`、`ac,xy=a2+D2` を照合する。関係式の補足原著：[Gačevićら2016の補足資料](https://www.scl.rs/papers/Vukmirovic_PRB_2016.pdf)、PDF p.17。2003年のDと2007年のaを無説明で混ぜない。今回は換算数値を新規計算していない。

## 圧電・分極・誘電率

VM2007 Table 1のd13という表記をCSVではd31として識別した。原文表記は各行の注記に残した。dはpm/V、nextnanoが使うeはC/m²なので数値を直接コピーしない。

標準の工学剪断Voigt規約で、同じ結晶軸・テンソル定義なら、換算の候補式は次のとおり。

```text
e31 = d31*(C11+C12) + d33*C13
e33 = 2*d31*C13 + d33*C33
e15 = d15*C44
```

dがpm/V、CがGPaなら積に1e-3を掛けてC/m²。これは換算の説明であり換算済み値をCSVに登録したわけではない。特にd15の符号、軸の向き、剪断の2倍、d13/d31の表記規約を照合する。原表の正のd15を根拠なく反転したり、nextnano既定の負のe15を同じ値として混ぜたりしない。[公式の結晶軸・Voigt・圧電テンソルの説明](https://www.nextnano.com/docu/nextnanoplus/latest/getting_started/electrostatics/piezoelectricity_in_wurtzite.html)

Dreyer2016のH参照Pspとproper/improper e31を別セットとして収録した。H参照の大きい正のPspを従来の負のPspへ単純置換しない。同論文の面内二軸式だけで剪断を含む3D QDモデルが完成するわけではない。従来セットのままならその近似・系統差を記録し、別規約へ進む場合は全体を整合させる。

静的比誘電率は分極・Poissonの参照値。光学誘電率・波長依存屈折率ではなく、Fabry–Perot補正用の屈折率をこの定数の平方根だけで決めない。励起子補正を採用する場合にも、遮蔽の静的／高周波モデルを明記する。

## 今後の計算への参照方法

1. 新しい入力を作る前に、このREADMEとparams.csvを読む。使用する結晶相、温度、軸、近似モデル、parameter_set、record_idを選ぶ。
2. 計算IDの入力フォルダに、使用時点のparams.csvの控えとSHA-256、使用行ID、換算後の実際の値、補間式・順序、変更理由を保存する。未採用・保留・比較専用行を値の候補へ自動混入させない。
3. 材料値は入力内の局所上書きか、計算専用の材料設定へ反映する。インストール先の共通DBを黙って書き換えない。テンプレート・DBに残る値も出力して確認し、この表から全て自動反映されたと主張しない。
4. 入力の構文確認に加え、対象温度の無歪みバルクEg・整列・分裂、歪み・分極の符号と単位を検証してからQD計算へ進む。必要な診断図は計算開始前に提案し、計算結果と参照値を区別する。
5. 文献値を変える場合は表の版を更新し、以前の計算IDに残した控えは保持する。実試料から推定した値は文献値を上書きせず、試料別入力へ出典付きで残す。

この作業では文献値の転記・定義の照合だけを行った。混晶値の生成、温度補間、歪み計算、PLフィット、nextnano実行、物性DB変更は行っていない。新規の実験データ処理・数値解析図もない。

## 出典と確認範囲

| CSVのsource_id | 出典・確認箇所 |
|---|---|
| VM2007 | I. Vurgaftman, J. R. Meyer, *Electron Bandstructure Parameters*, in J. Piprek (ed.), *Nitride Semiconductor Devices: Principles and Simulation*, Ch.2, pp.13–48 (2007). [DOI](https://doi.org/10.1002/9783527610723.ch2)。数値は[著者公開稿](https://www.researchgate.net/publication/229775219_Band_Parameters_for_Wurtzite_Nitride_Semiconductors)のTables 1–3（稿内pp.34–36）と本文で確認。公開稿の題は*Band Parameters for Wurtzite Nitride Semiconductors*。出版社本文との全面照合ではない |
| Wu2003 | J. Wu et al., *Temperature dependence of the fundamental band gap of InN*, JAP 94, 4457–4460 (2003). [DOI](https://doi.org/10.1063/1.1605815)／[著者稿](https://digital.library.unt.edu/ark:/67531/metadc779438/m2/1/high_res_d/824836.pdf)。Eq.(2)、Table I試料A。12–295 Kの吸収測定と0 K外挿 |
| WeiZunger1996 | S.-H. Wei, A. Zunger, *Valence band splittings and band offsets of AlN, GaN, and InN*, APL 69, 2719–2721 (1996). [DOI](https://doi.org/10.1063/1.117689)／[著者所属機関のPDF](https://www.colorado.edu/faculty/zunger-matter-by-design/sites/default/files/attached-files/299.pdf)。Table IIの無歪みWZ LAPWと符号規約 |
| Fonoberov2003 | V. A. Fonoberov, A. A. Balandin, *Excitonic properties of strained wurtzite and zinc-blende GaN/AlxGa1-xN quantum dots*, JAP 94, 7178–7186 (2003). [DOI](https://doi.org/10.1063/1.1623330)／[著者稿](https://arxiv.org/pdf/cond-mat/0310363)。Table I、静的誘電率の使用値。原著自身による誘電率測定ではない |
| Winkelnkemper2006 | M. Winkelnkemper, A. Schliwa, D. Bimberg, *Interrelation of structural and electronic properties of InGaN/GaN quantum dots using an eight-band k·p model*, PRB 74, 155322 (2006). [DOI](https://doi.org/10.1103/PhysRevB.74.155322)／[著者稿](https://arxiv.org/pdf/cond-mat/0610462)。Table IとSec.II A。誘電率は文献・方向平均という仮定を確認 |
| Dreyer2016 | C. E. Dreyer et al., *Correct Implementation of Polarization Constants in Wurtzite Materials and Impact on III-Nitrides*, PRX 6, 021038 (2016). [本文](https://journals.aps.org/prx/pdf/10.1103/PhysRevX.6.021038)。Tables I–II、Eqs.(15),(18)。異なる分極参照・proper/improperの整合性確認用 |
| Mahmood2007 | Z. H. Mahmood et al., *Determination of InN-GaN heterostructure band offsets from internal photoemission measurements*, [著者プレプリント](https://arxiv.org/abs/0706.0583) (2007)。**抄録のみ確認**した異なる界面の比較値。本番基準にはしていない |

専門書章を基準とし、原著の異なる条件・改訂・規約を照合した。2026年時点で全物性の唯一の最新確定値であるとは主張しない。誤差が掲載されていない行に架空の数値誤差を付けていない。
