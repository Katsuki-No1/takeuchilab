# InGaN/GaN量子ドットのnextnano計算に使う資料

2026-12-01（日本時間）。対象は1537・1541・1542。半楕円体QDの実試料モデルを作るときに参照する資料を確認した。実試料入力の作成と計算は保留。

## 基準にするファイル

| 入力項目 | 参照するファイル | 使う箇所 |
|---|---|---|
| QDの直径・高さ | [1537・1541・1542のTEM比較Excel](../../../TEM_QD/output/1537_comparison/1537_1541_1542_形状比較.xlsx) | 各試料のデータシートの `直径 D (nm)`・`高さ h (nm)`。同じ測定行の組を保つ。半楕円体の底面を円とする場合は半径 \(D/2\)、高さ \(h\)。代表寸法の選定は保留。 |
| 層順序・積層数 | [A〜Cの試料構造図](/mnt/c/Users/clann/OneDrive/sample_structureA-C.pdf)、[秋季応物予稿](</mnt/c/Users/clann/OneDrive/ドキュメント/InGaN量子ドット_秋季応物学会.pdf>) | サファイア上のGaNとn-GaN、GaN/AlGaN、その上に InGaN QD/GaN/AlGaN の3周期。構造図の12 nmはGaNとAlGaNを含む括弧の寸法。 |
| 試料番号とAl比 | [3試料の温度依存レポート](../../../report/AlGaN_3サンプル温度依存_詳細レポート.html)、[1537の構造図](/mnt/c/Users/clann/OneDrive/structure_1537.pdf)、上記のA〜C構造図・予稿 | レポートの試料番号とA/B/Cを、構造図と予稿の公称Al比に対応させる。1537/A＝0%、1541/B＝10%、1542/C＝20%。 |
| III族窒化物の物性値 | [現行params.csv](../../input/2026-11-03_III-N_material_params/params.csv)、[定義・採用方法](../../input/2026-11-03_III-N_material_params/README.md) | GaN・InN・AlNと混晶の文献値。計算条件が確定したら使用版、採用行、換算値、補間・エネルギー基準を記録する。 |

TEM比較Excelの測定点は1537が27点、1541が39点、1542が36点。1541の39点には、Excel内の「10nm」26点と「5nm」13点が含まれる。この区分の物理的意味は未確認。

A〜C構造図の別版は3.5 µmの括弧をn-GaNに付け、上表の図はGaN on sapphireに付けている。下地の厚さを入力する場合は成長記録で確認する。[構造図の別版・1ページ目](/mnt/c/Users/clann/OneDrive/ドキュメント/sample_structureA_C.pdf)

## nextnano++の入力形式を確認する資料

- [公式の3D GaN/AlN QD例](</mnt/c/Program Files/nextnano/2026_05_19/nextnano++/examples/quantum_dots/QD_GaN_Andreev_PRB_2000_3D_nnp.nnp>)は、窒化物QDの歪み、分極、ポアソン方程式、固有準位・波動関数出力の入力例。試料の材料・寸法は上表の資料で決める。[公式解説](https://www.nextnano.com/docu/nextnanoplus/latest/examples/quantum_dot_hexagonal_GaN.html)
- [公式の1D GaN/AlN例](</mnt/c/Program Files/nextnano/2026_05_19/nextnano++/examples/quantum_dots/QD_GaN_Andreev_PRB_2000_1D_nnp_strain-PzPr-poisson-6kp.nnp>)は、面内に一様なWLを計算する際の量子井戸入力例。半楕円体の定義と、3D光学遷移の出力形式は公式資料で確認する。[半楕円体の形状指定](https://www.nextnano.com/docu/nextnanoplus/latest/reference/keywords/structure/region_shapes.html#semiellipsoid) ／ [3D光学遷移例](https://www.nextnano.com/docu/nextnanoplus/latest/examples/quantum_dot_spherical_GaAs.html)
- OneDriveの `nextnano_台形.txt` と `nextnano_kp8.txt` は旧入力案。仮の組成・寸法が含まれ、前者では1537の見出しに対してAl比の例が0.20。実試料の数値の出典は上表を使う。

## 保留項目

- GaNとAlGaNの個別層厚、QDのIn組成、WLの厚さとIn組成、成長面と極性は根拠資料待ち。
- [In組成fitting.xlsx](/mnt/c/Users/clann/OneDrive/ドキュメント/In組成fitting.xlsx)には各試料のInラインデータがある。本人の説明によると全原子を基準としたInの割合なので、InGaNの陽イオン組成 \(x=\mathrm{In}/(\mathrm{In}+\mathrm{Ga})\) を入力する根拠としては追加確認が必要。
- nextnano++ 2.4.27は起動した。公式1D例の実行と公式3D例の構文・構造生成の確認は、ライセンス期限切れで停止した。実試料計算は未実施。[1D実行ログ](environment/official_1D.log) ／ [3D構造確認ログ](environment/official_3D_structure.log)
