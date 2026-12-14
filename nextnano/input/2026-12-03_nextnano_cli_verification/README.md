# nextnano++ のCLI動作確認用入力

- 実行日は2026-12-03（日本時間）。公式のGaN/AlN 1D例で、認証後にソルバーまで進めるかを確認した。実試料入力の作成は未実施。
- 使用したファイルは `QD_GaN_Andreev_PRB_2000_1D_nnp_strain-PzPr-poisson-6kp.nnp`。インストール済みの公式例からバイト単位でコピーし、一時ディレクトリに置いた同一内容のファイルを実行した。
- nextnano++ 2.4.27（2025-12-11、ライブラリー2025-07-29）、インストール済み `database.nnp`、OpenMP 2スレッド、BLAS 1スレッド。1D周期境界、300 K、メッシュ間隔0.05 nm。入力の温度依存Egと格子定数は無効。
- 公式例の局所材料設定とインストール済みの共通DBを使用した。実行環境の確認のため、入力・材料設定に改変を加えていない。現行参照表は読み合わせに使用し、この公式例に採用した行ID・換算・補間はない。実試料への適用値と材料出力の照合は未実施。
- ライセンスの自動検出と、以前のファイルを `--license` で明示する条件を試した。実行ログは[同じIDの出力先](../../output/2026-12-03_nextnano_cli_verification/README.md)に保存。

## SHA-256

| ファイル | SHA-256 |
|---|---|
| 実行に使用した公式入力 | `5b6f327442de9488067a0febf32bd672a5d9fb56db88ea0093c6b864cff3ebcb` |
| 現行材料参照表の控え `params_reference_snapshot.csv` | `918f257ad62f8962c1608771b34fcc50fdf67ac3b377336295fc135dbb9aec2e` |
| インストール済み `database.nnp` | `651f94ac3b42f3b70621231e7100ebd08e0f0d6340e857a1f6b44fef5239a0a8` |
| 実行ファイル `nextnano++_Intel_64bit.exe` | `085ce540941bddc6d47941e7b8e5f4569e725717aadcf39a2ba715389b8eae41` |

## 公式3D例

認証後に同梱の `QD_GaN_Andreev_PRB_2000_3D_nnp.nnp` をそのまま実行した。SHA-256は `63269b86fe465e93a2b7d8f2d5c7c99879adb1fdceedaa44043b5d9974fb80c7`。300 K、全軸周期境界、六角錐台GaN QDとGaN WL、AlN母材。OpenMP 4、BLAS 1。他の実行条件と現行材料表の扱いは上記に同じ。[完了した1D・3D公式例](../../output/2026-12-03_nextnano_cli_verification/README.md)
