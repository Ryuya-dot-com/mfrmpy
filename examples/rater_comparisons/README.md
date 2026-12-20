# 保存結果から評価者の厳しさを比較する

この教材には、同じ合成評定から作った学校間比較の2例と、同じ演技を使った年度比較の2例が入っています。4例とも `mfrmpy 0.3.0.dev9` で適合済みです。点推定・区間の単位はlogitです。

## 最初に読むファイル

配布ZIPを展開し、`reference/school_shared/report.html` をブラウザで開いてください。ページ内で **Prespecified group DFF contrast** を検索すると、学校間の推定差と区間に移動できます。ほかの3例も `reference/<例名>/report.html` にあります。参照用のHTMLとCSVはオフラインで読めます。

| 例名 | 評定数 | 問いと結果 |
|---|---:|---|
| `school_shared` | 480 | R1と比べたR3の厳しさは、A校よりB校で **+0.593** 大きい。95%モデル近似区間は **[−0.036, +1.222]**。 |
| `school_missing` | 432 | B校の共通採点が欠け、学校間の差は **保留**。B校の欠測は48評定。 |
| `annual_recordings` | 240 | 共通録画で比べたR3の年度差（B年 − A年）は **+0.203**、区間は **[−0.761, +1.168]**。前年のR1・R2の厳しさを両年で固定すると **−0.703**。 |
| `annual_mode` | 240 | A年の全評定が会場、B年の全評定が録画。方式差と独立したR3の年度差は **保留**。 |

区間はいずれも固定SDの多相ラッシュモデルに基づく95%の近似区間です。各表の `Estimate`、`Lower`、`Upper` とともに `Status`、`Reason` を読んでください。保留行の空欄は、推定値がゼロという意味ではありません。

**開発版での再読込**　上記の区間は教材作成時の記録です。0.4.0 開発版で `school_shared` を開くと、保存時と区間計算の実装が異なるため、点推定 +0.593 と `point_only` が表示され、標準誤差・上下限は空欄になります。現行の結果を報告するときは `Status` と `Reason` を確認してください。CSV・HTML・Python の一致は、旧版と同じ区間を復元できたことまでは保証しません。

## 学校間の比較を元の採点までたどる

対象は `(R3 − R1)のB校での厳しさの差 − (R3 − R1)のA校での厳しさの差` です。両校とも60人、共通の4課題、1〜5点の評定で、適合モデルでは各校の能力SDを1に固定しています。

1. `school_shared` の **Group DFF shared works** を開きます。R1・R3がともに採点した作品はA校20件、B校20件です。対比の区間はゼロも +0.5 logitも含み、この評定からはどちらも排除できません。
2. `shared_ratings.csv` で作品 `B002` を選ぶと、課題I3はR1が5点、R3が2点、I4は4点と3点です。`ratings.csv` には対応する元の行があります。1作品の点数差と、全体から推定した学校間のlogit差は単位が違います。
3. `school_missing` の **Group DFF assignment coverage** では、B校の共通作品は予定20件、実測0件です。A校には20件が残っています。**Group DFF assignment discrepancies** の48行で不足する採点を確認できます。うち40行は、該当する1評定が得られれば指定対比が構造上識別できる位置です。追加後の区間幅はこの表からは決まりません。

## 年度差と採点方式を切り分ける

対象は同じ審査員R3の厳しさのB年 − A年で、正の値が「B年のほうが厳しい」に対応します。`annual_recordings` の **Anchor sensitivity intervals** には、比較の前提ごとに行があります。

| `Basis` | 推定差 | 標準誤差 | 95%モデル近似区間 |
|---|---:|---:|---|
| `no_anchors`　共通録画を使う | +0.203 | 0.492 | [−0.761, +1.168] |
| `conditional`　R1・R2の前年推定値を既知として両年で固定 | −0.703 | 0.334 | [−1.357, −0.049] |
| `shared_calibration`　同じ固定値を使い、前年の校正誤差と共有評定の共分散を加味 | −0.703 | 0.314 | [−1.319, −0.087] |

固定する審査員についての仮定で推定差の符号が変わります。R3自身の変化を報告するときは、どの行を使ったかを明示します。

**Anchor sensitivity occasion overlap** には両年に採点された録画6本が載っています。うちR3が両年に採点した4本は **Anchor sensitivity shared works** からたどれます。`shared_ratings.csv` には6本に対応する全24評定があります。たとえば `A020` でR3はA年に3点、B年に4点を付けました。前年値の校正と本分析が共有する60作品・120評定は、年度間の録画6本とは異なる集計です。

`annual_mode` では同じ作品・得点を使い、A年は会場、B年は録画という方式をモデルに加えます。`ratings.csv` の `RatingYear` と `Mode` を照合すると、どちらの年度にも両方式で採点した例がありません。共通録画が6本あっても年と方式の効果を分けられず、**Anchor sensitivity** の `AssignmentSupport` は `unsupported` になります。

## Pythonから再現する

下記は配布ZIPを展開したディレクトリで実行するWindows PowerShell用の手順です。検証環境はWindows x64、python.org版CPython 3.14.0（64ビット）、NumPy 2.4.3、SciPy 1.17.1、pandas 3.1.2です。学校間の区間を表示する際、ライブラリは記録されたPythonのビルドと数値ライブラリの版、実装を照合します。環境が違うと点推定だけになり、その理由が表示される場合があります。参照用の出力はZIPの `reference` に保存してあります。

```powershell
py -3.14 -VV
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt .\mfrmpy-0.3.0.dev9-py3-none-any.whl
.\.venv\Scripts\python.exe replay.py --output results
.\.venv\Scripts\python.exe verify.py results
```

`replay.py` は指定された出力先を絶対パスに変換してdev9のCSV出力に渡します。Pythonから直接 `export_csv()` を呼ぶ場合も、この環境では `Path("results").resolve()` のように指定してください。

`replay.py` は4例を読み込み、各例の表を端末に表示してCSVとHTMLを書き出します。1例だけ読むには `--case annual_recordings` のように指定します。`verify.py` は4例がそろった出力先で、元評定・共通採点、CSVのハッシュ、Python・CSV・HTMLの22表を照合します。HTMLの数値は表示桁数まで比較します。同梱済みの出力も `verify.py reference` で確認できます。

Pythonで1表だけ確認するには、同じディレクトリから次を実行します。

```python
import mfrmpy

analysis = mfrmpy.load_project("cases/school_shared.mfrm")
records = analysis.tables("rater_dff") if hasattr(analysis, "tables") else mfrmpy.tables(analysis, "rater_dff")
tables = {title: frame for title, frame, _ in records}
print(tables["Prespecified group DFF contrast"][["Estimate", "Lower", "Upper", "Status"]])
print(tables["Group DFF shared works"][["Group", "SharedWorks", "WorkIDs"]])
```

各例の `tables/00_manifest.csv` に、Python・HTMLと共通の表題（`Title`）およびCSVの相対パス（`File`）があります。`File` は管理ファイルのある `tables` ディレクトリを基準に開いてください。

## 評定の出所

学校間は従来候補 `0.2.3.dev3` の学校別能力分散の合成例（第13反復）、年度差は同候補の共通録画6本の合成例（第44反復）の入力評定と割付を使用しました。配布用の4件は、その入力を使って `0.3.0.dev9` で一度適合して保存したものです。以後の読み込みに再推定は不要です。
