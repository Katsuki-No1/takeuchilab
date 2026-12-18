# 1541の固定構造と上下の熱脱出　入力

2026-12-18 JST。計算ID `2026-12-18_1541_Al_loss`。前回の[In 40%の検討](../../output/2026-12-17_1541_QCSE_SP/README.md)から形状と分極条件の一つを取り出した。 [解析結果](../../output/2026-12-18_1541_Al_loss/README.md)

## 300 Kの比較

- [Al 0%](Al00.nnp)、[Al 10%](Al10.nnp)、[Al 20%](Al20.nnp)。Al 0%は等厚GaN置換。各挿入区間3.870197 nm、平坦部GaN 5.944946 nm、ピッチ10.815143 nm。中央のQDを計算対象とする整列3層、挿入区間4か所、GaN基板、ウルツ鉱型、+cがz、xyz周期。46 nm角、層あたり4.726×10¹⁰ cm⁻²。半楕円体QDはIn 40%、直径21.686 nm、突出高3.675 nm。連続したWLはIn 10%・厚さ1 nm。試料1541のTEMの10 nm・5 nm両区分39点から直径と高さそれぞれの中央値を採り、WL込みの全高と仮定した。個別の実測対ではない。Inの決定に全元素EDSは不使用。
- 25 Kに対する変更は300 KのVarshni補正とAl組成。各条件で歪み、古典Poisson、中央部分領域のΓと6バンド価電子帯k·pを解く。各2状態を要求し各先頭のみを採用。波動関数の確率出力あり。300 Kのポンプ下の自己無撞着解、光学スペクトル、光強度への再調整はなし。
- 3Dは前回の有分極基底と同じく全材料のPspとe31・e33・e15を一様に0.4倍した。補償電荷を簡略化した対照で、QDのIn 40%とは独立。0.4はQCSEの寄与率や測定された遮蔽率ではない。歪み・変形ポテンシャルを保持。WL断面の静電位のみをさらに縮小した感度は結果側に記載した。

## 物性と再現

[材料表](params_snapshot.csv)の SHA-256 は `918f257ad62f8962c1608771b34fcc50fdf67ac3b377336295fc135dbb9aec2e`。[参照規約](material_reference.md)の許可3区分から110レコード。 [記録](variants.json) の record_ids、conversion_rules、unscaled、cases.materials にID、単位変換と式、分極変更前、実入力値を保存。実行ファイルはnextnano++ 2.4.27、2スレッド、BLAS 1。共通DBを変更していない。

[生成コード](build.py)は親のsource40.nnp、元材料表、TEM表のハッシュを照合。従来の[変換コード](../2026-12-03_InGaN_QD_preliminary/prepare.py)を呼び、GaN基準のVBMから結晶場・スピン軌道分裂を引く。Eg・PspとAlGaNのVarshni係数にbowing、その他は線形。αはmeV/KからeV/Kへ換算。弾性とdを混晶化後e=dC×10⁻³、ac,z=a1+D1、ac,xy=a2+D2。A7と熱膨張は省略。 [無歪みバルク](bulk.nnp) 5材料のVBM、Egを1×10⁻⁷ eV以内で照合してから3Dを実行し、解析時に各出力DBも照合した。

新しい保存先を用意した場合の順序は、WSLの研究ルートから `.venv/bin/python -B nextnano/input/2026-12-18_1541_Al_loss/build.py`、Windowsのこの入力フォルダで `.\run.ps1 -Cases bulk -Threads 2`、WSLで同じ build.py に `verify` を付けて起動、Windowsで `.\run.ps1 -Cases "Al00,Al10,Al20" -Threads 2`。既存の計算を上書きしない。認証ファイルはローカルのものを使用。出力と図の再集計には新規計算は不要。
