# 試料1541　QCSEとキャリア密度の入力記録

計算ID `2026-12-17_1541_QCSE_SP`。12月17日に開始し、18日に強遮蔽の対照を追加した。 [結果・留意点](../../output/2026-12-17_1541_QCSE_SP/README.md)

## 共通条件

- 25 K、GaN基板、ウルツ鉱型、z方向が+c。3次元周期セル内に同じ半楕円体を3層、各WL上に整列。46 nm角、1層あたり4.726×10¹⁰ cm⁻²。これは指定下限を超える試行値。隣接距離の実測値として使わない。
- 下面からAl₀.₁Ga₀.₉N 3.870197 nm、In₀.₁Ga₀.₉N WL 1.000 nm、平坦部GaN 5.944946 nm。周期10.815143 nm、QD上のGaNは突出高の分だけ減る。末端側にもAlGaN。WLはQDの下まで連続としTEM高さに含めた。Al幅は既存EDSの幅に基づく。全元素EDS比をInの陽イオン比には使っていない。
- [材料原本](../2026-11-03_III-N_material_params/README.md)、[保存したCSV](params_snapshot.csv)、[規約](material_reference.md)。SHA-256 は `918f257ad62f8962c1608771b34fcc50fdf67ac3b377336295fc135dbb9aec2e`。許可された3区分の110レコードのみを採用。個々のID、物性、単位、窒化物のエネルギー基準、結晶軸、補間、変形ポテンシャル、dからeへの変換、材料の例外、親ファイルとハッシュは [30%の記録](variants.json) と [40%の記録](screened.json) の record_ids、materials、conversion_rules ほかを参照。入力値を組み立てた後で分極源の制御を追加した。
- 既存の25 Kでの独立な6材料のVBMとEgを再検算した [照合結果](../../output/2026-12-17_1541_QCSE_SP/bulk_verified.json)。各3D計算で正式な入力のSHA、正常終了、出力DBの材料パラメータ、固有値から求めた全128遷移と出力遷移を照合。温度依存Egあり、格子定数の温度変化なし。静的歪みを保持。
- 量子領域は中央の1層周辺、xyは±20.5 nm、zは11.8851〜24.1903 nm。Γ単一帯8準位、価電子帯6バンド16準位、k=0。各入力の `grid` にメッシュを保存。量子領域の外に出る状態は別途横方向に近似した。3D全セルでのバンド分散計算はしていない。

## 二つの条件

両JSONの conversion_rules は親の材料セットからの継承記録を含む。そこにある representative_TEM の最近傍選択は旧形状に限る。今回の形状は各 cases の geometry と以下の2条件、光学処理は今回の計算方法を優先する。conditions の No pump は基底生成時の条件。光励起時の対数と外部電荷は後段の states.json と condition.json に記録した。

1. [prepare.py](prepare.py) が [前回](../2026-12-16_1541_CWPL_shape_In30_40/README.md) のQ30_r34、Q30_h2276の遷移エネルギー差を使い、直径16.619 nmのまま低密度530 nmへ高さを一次外挿した。傾きと計算値は variants.json に保存。全高3.560 nmはTEMの実測対ではない。 [通常分極](polar.nnp) と [分極源ゼロ](flat.nnp) の両方で計算。最初の無効な出力指定を含む試行は inactive_request に分離し集計から除いた。
2. [screened.py](screened.py) がQD In 40%とTEM39点の直径・高さの各中央値を組み合わせた。直径21.686 nm、全高4.675 nm、突出高3.675 nm。単一の実測対ではない。 [分極源ゼロ](test40.nnp) と [残留分極源40%](source40.nnp) が計算基底。後者の40%はIn組成とは別の数値。相殺電荷を簡単に表現するため全材料のPsp、e31、e33、e15だけを0.4倍した。弾性定数や歪み、Eg、組成を相殺率に連動させない。変更前は unscaled_materials、変更後は materials。残留分極源は外部から与える仮定で、試料での実測値ではない。

## 再現

WSLの研究ルートで `.venv/bin/python -B nextnano/input/2026-12-17_1541_QCSE_SP/prepare.py`。40%の入力生成は同じ場所の screened.py に順に `test40 21.686 3.675 no`、`source40 21.686 3.675 partial` を渡す。既存の旧入力・結果を参照する。入力生成済みなら保存済みの nnp と json をそのまま使える。

Windows PowerShell でこのフォルダの `run.ps1 -Cases "polar,flat" -Threads 2` と `second.ps1 -Cases "test40,source40" -Threads 3`。nextnano++ 2.4.27、BLAS 1。既存結果は上書き禁止。ローカル認証ファイルは配布しない。以降の自己無撞着反復、光学補正、輸送、作図は結果側のREADMEを参照。
