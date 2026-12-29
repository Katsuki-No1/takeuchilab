# 1541　高性能PCで実行する手順

試料1541の有限3段、300 K、暗状態の**感度計算**。標準は最上部AlGaNの表面アクセプター。軽量検証を通過した場合だけ、細かい格子に進む。ここでの PASS は当該条件で次の数値計算を試せるという意味。試料物性や光励起時の再現性は保証しない。

## Windowsで開始

1. ZIP全体を新しいローカルフォルダに展開する。フォルダ階層を保ち、この README と Gate.ps1 がある `nextnano\input\2026-12-29_1541_surface_gate` をPowerShellで開く。参考資料の evidence は実行証跡としては読まない。
2. 実行先の正規のnextnano++、データベース、利用可能なライセンス、Windows PythonとNumPy 2.xを使用する。動作確認した版はnextnano++ 2.4.27、Windows Python 3.14、NumPy 2.4.4。Python 3.12とNumPy 2.xでも解析可能。NumPyがない場合の例は `python -m pip install "numpy>=2,<3"`。インストール先の既定値は run.ps1 冒頭。異なる場合は下の各コマンド末尾に `-Install 'D:\...\nextnano++' -License 'D:\...\License_nnp.lic' -Python 'D:\...\python.exe'` のうち必要なものを追加する。ライセンスを同梱・共有しない。
3. 次の1行で材料検算と軽量計算を実行する。3スレッドが既定。大きな計算は開始しない。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Gate.ps1 -Stage Pilot
```

4. `PASS trap pilot` を確認後、高性能PCで次の1行を実行する。事前判定を再計算してから細格子の40/80を解き、通過時だけ50/100を解いて比較する。途中までの場合は `-Stage First` で40/80まで。`-Stage Check` は計算を起動せず既存結果を点検する。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Gate.ps1 -Stage Main
```

5. `..\..\output\2026-12-29_1541_surface_gate\gate_trap_final.json` の passed と tests を確認する。停止時は該当の gate_*.json、*.log、*.memory.csv、各ケースの bias_00000 内の iteration_quantum_poisson.dat を残す。既存の出力は自動上書きしない。中断したケースの途中再開には対応しない。再実行時は元結果を保全して別の新規フォルダで開始する。ログは外部共有前に個人情報を点検する。

比較対象の電位固定モデルは両コマンドに `-Model pin` を追加する。こちらは32/64→50/100。各モデルの合否は独立。*.nnp を直接GUIで実行するとゲートと監視が働かない。

## 何を判定するか

- 原入力・材料表のハッシュ、採用した110レコード、5材料のバンド端・分裂・圧電・自発分極・弾性、実行した入力のコピー、正常終了とコピー完了を確認。内部各面で −ΔPz と分極電荷の面積平均積分の差が 10⁻⁹ C/m² 未満。WLの連続、QDが3段、面内周期、各段のGaNと面内の隙間も検査する。
- ログで非収束、反復上限、未完了を検出したら停止。最終行は厳密反復、電子・正孔の残差が各 10⁻³ 未満、電位残差 10⁻⁴ V 未満。固有値の使用数、出力行数、非有限値、順序を検査。電子・正孔の最終準位の占有数は各0.001個/セル未満。
- 準位を増やして、電子基底・価電子帯最上位と両者の差の変化が各1 meV未満、3D電位変化の絶対値最大が1 mV未満。量子領域での各キャリアの占有数合計の変化は0.001個と多準位側の1%の大きい方未満。閾値は今回の暫定判断。連続した数値変化と全占有列をJSONに残す。
- 細格子は開始時に空き物理メモリとコミット余裕を各16 GiB以上、TEMPと保存先の空き各4 GiB以上を確認する。16 GiBは暫定の開始目安で、確保量や必要量の実測ではない。変更する場合は `-HeadroomGiB`。12月25日と同程度の約23万量子点なら50/100の単一ベクトル集合だけで約2.15 GiB。反復用領域や各種行列も必要。2秒ごとに監視し、空き350 MiB未満が12秒継続、またはコミット余裕1536 MiB未満で停止。Windowsの応答や安全余裕を保証するものではない。
- このPCでは細格子を実行していない。細格子の収束、面内格子の依存性、電子・正孔の空間局在、束縛準位数、正孔励起状態の完全性、PLや外部電場の一致は別途検証が必要。

## ファイルの役割

prepare.py が reference.nnp を基に生成し、実際の条件は variants.json と各入力に記録。reference.json と reference_conditions.json は12月25日の親入力の履歴で、8/16は旧値。材料は params_snapshot.csv と material_reference.md、採用ID・変換・実値は reference.json。check_bulk.py はバルク検算、evaluate.py は生出力から各段階を判定する。test_gate.py は無計算テスト、report.py は拡張診断全件とMatplotlibを要する作図用。移行先の基本操作では両者は不要。拡張診断の mix16 は保存名にかかわらず実入力32/32。step16、pin24 は未使用の候補。
