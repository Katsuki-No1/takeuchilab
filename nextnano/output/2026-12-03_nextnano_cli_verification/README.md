# nextnano++ のCLI動作確認と実試料条件の確認

2026-12-03（日本時間）。[実際に使用した公式入力・設定・ハッシュ](../../input/2026-12-03_nextnano_cli_verification/README.md)

## CLIの実行結果

Windows版nextnano++ 2.4.27を、公式GaN/AlN 1D入力を指定してPowerShellから起動した。

| ライセンス指定 | 終了コード | ログの確認結果 |
|---|---:|---|
| 自動検出 | -1 | ライセンスの検査で停止。ファイル名の表示は空欄。[実行ログ](autodetect.log) |
| 以前のファイルを明示 | -1 | `License has expired`。[実行ログ](prior_file.log) |

実試料の準位・バンド端・波動関数・光学遷移の計算は未実施。公式例もソルバー出力を得ていないため、数値結果の図、補正・平均・平滑化・規格化・クリッピング・フィッティングはない。ログ保存時には認証情報と連絡先に関わる行を除いた。

登録済みの有効なファイルが見つかれば、Windowsの `nextnano++_Intel_64bit.exe` に `--license <発行された.licのフルパス>` を渡して再試行する。[nextnano++の公式CLI引数](https://www.nextnano.com/docu/nextnanoplus/latest/reference/command_line/index.html)

## 実試料資料の追加確認

| 項目 | 確認結果と根拠 |
|---|---|
| 試料と積層 | 1537、1541、1542はQD 3周期。各試料の公称Al比は0%、10%、20%。成長条件資料のスライド1・4と前回の構造資料を照合。 |
| QDの公称In組成 | 成長条件資料のスライド2に、1537–1544共通条件として In content 25% と記載。成長条件の公称値として扱う。個々の埋め込みQDの実測組成・分布は未確認。 |
| 基板と成長面 | 同スライド2にc面 (0001) のGaN-on-sapphire、3.5 µm、PA-MBEと記載。対象構造の極性を独立に測定した記録は今回の資料に見当たらなかった。 |
| QDの寸法 | 既定のTEM比較Excel（1537、1541、1542の試料別シート）から同じ行の直径と高さを使う。1537は27点、1541は39点（10nm区分26点、5nm区分13点）、1542は36点。代表寸法、サイズ群の分類、1541の区分の意味は未確定。 |
| GaNとAlGaNの層厚 | 1537のGaN障壁は成長条件資料のSeries 1・3で公称12 nm。Series 2の構造図では12 nmの括弧がGaNとAlGaNにまたがる。1541・1542の個別層厚は未確認。 |
| WL | WLの厚さとIn組成は未確認。EDSの全原子正規化値を陽イオン副格子組成に代入していない。 |

- [成長条件資料](</mnt/c/Users/clann/OneDrive/ドキュメント/Growth conditions of InGaN QDs samples .pptx>)（スライド1、2、4）。
- [A〜Cの試料構造図](/mnt/c/Users/clann/OneDrive/sample_structureA-C.pdf)、[1537の構造図](/mnt/c/Users/clann/OneDrive/structure_1537.pdf)、[前回の使用資料一覧](../2026-12-01_InGaN_QD_source_review/README.md)。
- [TEM比較Excel](../../../TEM_QD/output/1537_comparison/1537_1541_1542_形状比較.xlsx)。画像・データの再集計、代表寸法の選択、各試料や区分の混合は行っていない。

実試料の目標出力は、QDの電子・正孔準位、WL電子・正孔サブバンド準位、バンド端の空間分布、波動関数、光学遷移行列要素。実計算時は構造断面・メッシュ・バンド端・波動関数密度を保存し、温度・境界条件・材料定数の入力値と照合する。

## 同日追記　AlGaN厚さ候補

本人指定の1541のAlマップと同じ資料群の1542のAlマップで、画像内10 nmバーを使ってAl濃化帯4本の平均半値幅を求めた。1541は3.87 nm、1542は3.58 nm。次の実試料入力で用いる場合はEDS JPEG上の幅に由来する概算として扱う。GaN単独の層厚、WL厚・In組成、今回発行されたライセンスファイルの保存先は引き続き確認待ち。[TEM解析の測定根拠](../../../TEM_QD/output/2026-12-03_AlGaN_EDS_width/README.md)

## 認証後の再実行

本人指定の `C:\Users\clann\Documents\nextnano\License_nnp.lic` を明示して公式入力を再実行。1D・3Dとも終了コード0。1Dは1.581 s、3Dは110.224 s、3Dの計算点は436,724点。1D・3Dで構造、バンド端、固有値、波動関数の出力を確認した。[1D実行ログ](registered_file_1D.log) ／ [3D実行ログ](registered_file_3D.log)

3Dは同梱公式ファイルを改変せず4スレッド、BLAS 1スレッドで実行。固有状態は公式例のGamma電子と単一バンドHH。現行表の値を使った半楕円体InGaNの計算は[別の計算ID](../2026-12-03_InGaN_QD_preliminary/README.md)に記録する。
