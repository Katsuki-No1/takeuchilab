# AlN・GaN・InN：格子定数とバンドギャップの文献メモ

**2026-11-03追記**：本人から追加物性の文献調査・記録と今後の参照の指示を受けた。今後の現行参照元は [params.csvと使用方法](../2026-11-03_III-N_material_params/README.md)。このフォルダのprams.csvは2026-11-02時点の履歴として保持し、数値を上書きしていない。下記の「追加物性は許可後」は当時の範囲を表す。

- 調査日：2026-11-02（日本時間）。分野：nextnano用の材料物性文献調査。
- 成果物：[prams.csv](prams.csv)。ファイル名は本人の指定どおり。UTF-8 BOM付きCSV。
- 対象元素Al・Ga・N・Inを、III族窒化物のAlN・GaN・InNとして整理した。結晶構造は**ウルツ鉱型を仮定**。実サンプルの構造・組成・温度は未指定。
- 格子定数a・cは300 K。バンドギャップは0 Kと300 Kを別行にし、各行に出典と注意点を記録した。金属単体のAl・Ga・Inや単体窒素の値ではない。
- 12行（数値11件・InNの300 K未採用行1件）。格子定数とバンドギャップ以外の物性値は登録していない。値は計算採用の確定値ではなく文献参照値。

## 出典と確認箇所

1. I. Vurgaftman and J. R. Meyer (2007), **Electron Bandstructure Parameters**, in J. Piprek (ed.), *Nitride Semiconductor Devices: Principles and Simulation*, Chapter 2, pp. 13–48. [DOI / Wiley](https://onlinelibrary.wiley.com/doi/10.1002/9783527610723.ch2)。数値は[著者公開稿](https://www.researchgate.net/publication/229775219_Band_Parameters_for_Wurtzite_Nitride_Semiconductors)のTable 1（稿内p.34）で確認。著者稿の題名は *Band Parameters for Wurtzite Nitride Semiconductors*。出版社の本文全体を確認したとは扱わない。
2. J. Wu et al. (2003), **Temperature dependence of the fundamental band gap of InN**, *J. Appl. Phys.* **94**, 4457–4460. [DOI](https://doi.org/10.1063/1.1605815) ／ [著者稿（UNT所蔵）](https://digital.library.unt.edu/ark:/67531/metadc779438/m2/1/high_res_d/824836.pdf)。Table 1の試料Aの0 K外挿値を確認。
3. M. Feneberg et al. (2010), **High-excitation and high-resolution photoluminescence spectra of bulk AlN**, *Phys. Rev. B* **82**, 075208. [出版社・抄録](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.82.075208)。AlNについてレビュー後の独立測定を照合し、CSV注記に残した。全文は未確認。
4. I. Vurgaftman and J. R. Meyer (2003), **Band parameters for nitrogen-containing semiconductors**, *J. Appl. Phys.* **94**, 3675–3696. [DOI](https://doi.org/10.1063/1.1600519) ／ [著者公開論文](https://www.researchgate.net/publication/202847559_Band_Parameters_for_Nitrogen-Containing_Semiconductors)。Table Iと本文で旧版との違いを照合した。

## 使用時の注意

- InNの300 K値は未採用。2007年著者稿と引用原著の温度依存に不整合があり、値欄を空欄、`record_status=withheld_source_inconsistency`とした。0と解釈しない。原著の0 K値は確認できる。
- 文献値の転記・照合のみ。温度補間、混晶補間、平均化、フィッティング、歪み補正、量子閉じ込め計算は実施していない。図・実験解析・nextnano実行は今回の活動に含まない。
- 混晶の組成、ドットと障壁の材料、結晶構造、解析温度に応じた物性値の最終採用は未決定。元素比だけから混晶のバンドギャップを確定していない。
- 追加物性値の調査・CSVへの追記は本人の許可を得てから行う。
