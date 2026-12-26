# 試料1541　有限3層の暗状態と定常光励起

2026-12-19。**入力生成と構文検査まで完了。実試料の計算は未実施。** [旧条件の点検](../../output/2026-12-18_1541_Al_loss/audit_2026-12-19/README.md) ／ [開発日誌](../../../研究日誌/2026/2026-12-19.md) ／ [捕獲前後の収支](../../../data_PL/escape_rates/README.md#arrival-budget)

同日追記　[裏面の光生成とWLの面内境界を修正](../../../研究日誌/2026/2026-12-19.md#wl-periodic-2026-12-19)。[変更範囲とメモリ概算図](../../output/2026-12-19_1541_finite_SP/visualize/input_check.png) ／ [算出条件と座標](../../output/2026-12-19_1541_finite_SP/input_check.json)

## 引き継いだ条件と変更点

- [旧入力](../2026-12-18_1541_Al_loss/Al10.nnp)の材料順序、+zを+cとした結晶軸、面内46 nm周期を維持。各層1個、換算4.73×10¹⁰ cm⁻²は下限3.0×10¹⁰ cm⁻²超を満たす比較条件。隣接距離の実測値ではない。歪み監査で一律の符号反転を示す根拠は得られず、反転しない。
- 1541のTEM 39点から独立に取った直径と全高の中央値は21.686、4.675 nm。モデルBでWL 1.0 nmを一度だけ含め、半楕円体の突出高3.675 nm。QD In 40%、WL In 10%は感度比較の仮定。平坦部GaN 5.94495 nm、各挿入層3.87020 nm、周期10.81514 nm。Al 0・10・20%は同じ形状の対照。0%はGaNで置換。
- z周期を解除。下からn-GaN、無添加GaNバッファ、挿入層、［WL＋QD、GaN、挿入層］×3、任意厚のGaNキャップ。上端は電極・追加表面電荷を置かない境界、下端は0 Vのオーミック接触という仮定。下地全体にドナーを置き、下端の接触領域は最大0.5 nm。全空間への固定フェルミ接触を除いた。表面ピニング、背景補償、実試料の極性、裏面接触の妥当性は要検討。
- [材料表](../2026-11-03_III-N_material_params/README.md)と[変換コード](../2026-12-03_InGaN_QD_preliminary/prepare.py)を使用。110レコードの選択とSHA-256を照合し、Psp、e31、e33、e15は全材料で変換後の未低減値と照合。格子定数は固定、バンドギャップは指定温度でVarshni式。古典正孔質量にはGaNの代用値が残る。母層密度や輸送を解釈する前に感度を確認する。
- 3層を含む量子領域をx,yとも±23 nmに拡張し、WL全幅と面内周期を一致させた。zは0.5〜35.8 nmのまま。旧幅41 nmでは両端の各2.5 nmが量子領域から外れていた。[nextnano++の仕様](https://www.nextnano.com/docu/nextnanoplus/latest/reference/keywords/quantum/region/boundary.html)では、全体に周期指定があり量子領域がその方向の全幅に及ぶ場合に自動で周期境界となる。旧境界は既定のNeumann条件で、無限大のポテンシャル障壁を設定したことを意味しない。実行後は量子副格子の周期性と、WLの各層を横切るバンド端・電位・量子密度の連続性を確認する。

|設定|計算順|意味|
|---|---|---|
|`dark`|strain → poisson → [quantum_poisson](https://www.nextnano.com/docu/nextnanoplus/latest/reference/keywords/run/quantum_poisson.html)|ドナーのイオン化と平衡電荷を含む自己無撞着計算|
|`cw`|strain → current_poisson → [quantum_current_poisson](https://www.nextnano.com/docu/nextnanoplus/latest/reference/keywords/run/quantum_current_poisson.html)|光生成、連続の式、準フェルミ準位、量子電荷と電位を連立する定常近似|

CWでは[体積生成率](https://www.nextnano.com/docu/nextnanoplus/latest/reference/keywords/structure/region_generation_injection.html)を、最下部の挿入層の下面 z=0 nm から上面（36.3156276671 nm＋キャップ厚）までに限定。まずこの範囲だけにGaN値を設定し、WL、QD、AlGaNを各材料の値で上書きする。Al 0%の挿入部はGaN値を継承。下側の無添加バッファ、n-GaN、裏面接触に直接生成はない。この段差は光吸収を実測した結果ではなく対照条件で、吸収係数が分かれば深さ依存を別に検証する。総生成数を保つための再規格化はしない。下地への輸送、そこでの再結合と接触への流出は許す。全材料でSRH・放射を有効化し、Augerは無効。出力の生成分布と下向きの正孔電流、下地の正味再結合を分けて確認する。パルス後の時間依存遮蔽は扱っていない。

## 実行前の計算規模の確認

ひな形のΓ電子24・6バンド正孔48準位は未収束の初期候補。旧格子の座標を使うと量子領域は約23万点で、波動関数を1組保持するだけで約1.03 GiBと見積もる。[計算方法](../../output/2026-12-19_1541_finite_SP/input_check.py)に反復用配列、疎行列、歪み、電流、Poissonなどのメモリは含まない。実機のピーク値は未測定。

次回は空きRAMを確保し、1条件ずつ暗状態から始める。まず `electron_states=8` と `hole_states=16` で動作・ピークメモリを確認し、同じ構造・格子のまま16・32、24・48へ増やす案。各段階で最上位付近の占有、電子・正孔総数、各WLとQDへの局在、電位・遷移エネルギー、自己無撞着残差を比較する。少数準位でWL状態を取りこぼすと収束を誤認する。暗状態とCWでは別々に確認する。実行済みの入力ファイルは自動で書き換わらない。

## 次回の入力準備

[ひな形](conditions.template.json)を複製して設定する。`null`は未決定。検査用の人工値を流用しない。`condition_source`に根拠と感度条件を記録。1つの計算IDにつき温度と励起条件を1組指定する。

- 共通で `mode`、温度 K、n-GaNのモデル厚・バッファ厚・キャップ厚 nm、ドナー濃度 cm⁻³、[イオン化エネルギー](https://www.nextnano.com/docu/nextnanoplus/latest/reference/keywords/impurities.html) eV、縮退度を指定する。厚い下地を切り詰めた場合は厚さ依存性を確認する。キャップなしは0を明示。
- CWでのみ各材料の `generation_cm3_s`（cm⁻³ s⁻¹）、電子・正孔の移動度（cm² V⁻¹ s⁻¹、指定温度での値）、SRH寿命（s）・基準濃度（cm⁻³）、放射係数（cm³ s⁻¹）が必要。0生成の材料にも0を明示する。暗状態の輸送項は使用しない。
- リポジトリ直下での**入力生成のみ**の書式は次の通り。

```bash
.venv/bin/python nextnano/input/2026-12-19_1541_finite_SP/build.py RUN_ID --conditions CONDITIONS.json
```

新規 `nextnano/input/RUN_ID/` に入力4本、材料表の写しと説明、設定・ハッシュ・採用値を含む `variants.json`、実行用の `run.ps1` を保存する。既存IDは上書きしない。スクリプトはソルバーを起動しない。

次の実行時はbulkを先に計算し、同じ生成スクリプトに `RUN_ID --verify-bulk` を渡して `nextnano/output/RUN_ID/bulk/` の入力ハッシュ、各材料の価電子帯上端とギャップを照合する。合格後にのみ個別デバイスへ進む。実出力の分極、ドナー分布、生成率、電位・電場、量子密度、準フェルミ準位、収束残差と電流収支も点検する。終了コードだけで収束を判定しない。

## 実施済みの検査

[単体テスト](../../../tests/test_finite_sp.py)の人工条件を一時領域に生成し、Windows版nextnano++ 2.4.27 の `--parse` のみで暗状態・CWそれぞれのbulkとAl 0・10・20%の計8本を検査。全件で構文検査完了、Poisson・電流ソルバー時間は各0秒。実試料入力の確定、材料出力の照合、局在率・遮蔽率・脱出障壁・発光の再計算は未実施。
