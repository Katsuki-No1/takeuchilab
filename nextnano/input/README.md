# nextnano入力

試料1541の面密度は本人指定により各QD層で **3.0×10¹⁰ cm⁻²超**。正方単位胞1個／層では L < 57.735… nm。基準46 nmは比較用であり、実測の最近接距離とは区別する。 [採用した制約](2026-12-12_1541_density_check/density.json) ／ [対応する3D入力](2026-12-12_1541_density_check/README.md)

`<計算ID>/` ごとに入力ファイルと設定を保存する。同じ計算IDの結果は `../output/<計算ID>/` に対応させる。
初期状態で計算入力は未登録。新しい計算を準備したとき、目的・サンプル・条件・変更理由を研究日誌にも残す。

## 文献調査・計算準備

- [2026-12-06 1541のWL内In < QD内Inを課した25 K計算](2026-12-06_1541_WL_less_than_QD/README.md)。CWPL照合用にWL 15%、17%の条件を比較。

- [2026-12-06 1541・25 K CWPLに合わせたQD内In組成](2026-12-06_1541_CWPL_In_fit/README.md)。25 K、QD内In 16.59%の3D入力。

- [2026-12-06 1541のQD内In組成の感度](2026-12-06_1541_QD_In_sensitivity/README.md)。EDS組成を使わず、固定構造で15%、20%、18.3%。

- [2026-12-06 1541の深い6バンド正孔準位の再検証](2026-12-06_1541_deep_crosscheck/README.md)。固定構造の量子領域を3条件で比較。

- [2026-12-05 PLE補完用の光学端と発光候補](2026-12-05_InGaN_PLE_optical_edges/README.md)。3試料の平面WLと1541の3D計算。

- [2026-12-03：QD正孔・脱出経路の追加計算入力](2026-12-03_InGaN_QD_escape_optics/README.md)。価電子帯出力24状態、光学用の補足物性。

- [2026-12-03：半楕円体QD・WL暫定入力](2026-12-03_InGaN_QD_preliminary/README.md)。採用した材料定数・実試料条件の仮設定・実行スクリプト。

- **現行参照元**：[2026-11-03：材料定数の定義・出典・使用方法](2026-11-03_III-N_material_params/README.md) ／ [params.csv](2026-11-03_III-N_material_params/params.csv)。格子・Eg温度依存・質量/k·p・バンド整列・弾性・変形ポテンシャル・分極・静的比誘電率。今後の入力作成時に優先参照し、計算IDごとに採用値を保存する。

- [2026-11-02：AlN・GaN・InNの格子定数とバンドギャップ](2026-11-02_III-N_literature_params/README.md) ／ [prams.csv](2026-11-02_III-N_literature_params/prams.csv)。計算準備用の文献メモであり、シミュレーション入力・計算結果ではない。

- [2026-11-02：QD/PL/PLE実現性確認用の公式入力控え](2026-11-02_QD_PL_PLE_feasibility/README.md)。構文確認のみ。実試料の計算入力ではない。
