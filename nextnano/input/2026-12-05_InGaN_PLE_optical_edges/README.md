# nextnano光学端の計算入力

- 15 Kの1541を中心に、1537・1541・1542の平面WLを15／150／300 Kで計算。WL厚1.9 nm、In 20%を中心にした1541の感度試験、量子領域・メッシュ確認、挿入層Al対照を追加。3Dは1541の同じ半楕円体と3周期を使い、価電子帯状態数を24から48に増やした。
- [材料参照](../2026-11-03_III-N_material_params/README.md)、[CSV原本の控え](params_snapshot.csv)。SHA-256 `918f257ad62f8962c1608771b34fcc50fdf67ac3b377336295fc135dbb9aec2e`。採用ID、各入力値、単位・混合・換算は[ケース設定](parameters.json)に収録。既存入力の生成・TEMとEDSの根拠は[12月3日の入力](../2026-12-03_InGaN_QD_preliminary/README.md)を参照。
- [準備コード](prepare.py)は12月3日の材料変換と形状生成を再利用する。Windows版nextnano++ 2.4.27の[CLI実行スクリプト](run.ps1)にケース名を渡す。WindowsがWSLのUNCパス上のスクリプト署名を要求する場合、スクリプトをWindowsのローカル一時フォルダへコピーして実行する。ログと出力はワークスペースの同じ計算IDに保存される。
- [科学計算の結果](../../output/2026-12-05_InGaN_PLE_optical_edges/README.md)

