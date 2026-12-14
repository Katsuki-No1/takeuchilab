# 1541固定形状でのAl組成対照入力

実行条件はnextnano++、25 K、Al 0・10・20%。Al 0%は挿入区間を同じ厚さのGaNに置き換えた条件。試料1537の構造は使用しない。WL In 15.00%、QD In 18.85%、QD直径21.686 nm・高さ4.805 nm、WL厚1.90 nm、挿入区間厚3.870197 nm。採用入力の3層配置、歪み・分極・静電場、周期セル、局所量子領域とメッシュを全条件で共通にした。

入力生成は [prepare.py](../1541_escape_rates/prepare.py)。2026-12-06の採用入力と現行材料参照のハッシュを検査してからAl区間の材料ブロックを変える。現行材料の控えは [params_snapshot.csv](params_snapshot.csv)、説明は [material_reference.md](material_reference.md)。[variants.json](variants.json)にケースごとの入力SHA、実際の材料値、行ID、バンド整列・圧電の変換と補間の記録を保存した。110件の行ID一覧は一括生成時の参照集合。0%ケースの実入力にAlGaN材料ブロックは入らず、AlN・AlGaN用の行はこのケースの数値に寄与しない。

実行はWindows版nextnano++のCLIでケースごとにWindows一時フォルダへ入力を写し、2 OpenMPスレッドと1 BLASスレッドを指定した。ライセンスは既存のユーザー側ファイルを指定。実行ログは識別情報を除いて出力に保存し、入力のコピーと計算完了マーカーを照合する。GUIと共通データベースの内容は変更しない。

経路定義、レートモデルの仮定、結果は[対応する出力](../../output/2026-12-10_1541_Al_directional/README.md)を参照。
