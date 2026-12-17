# ablation/SRCycleGAN — SR-CycleGAN（比較手法）

実 EID512 を 1 段で PCD-like 1024 にする比較手法。著者公開コード（zhuofeng/SR-cycleGAN）を clone して要る所だけ残し、パラメータは論文どおり、データの読み込みと Docker まわりだけこのリポジトリに合わせた。主系統（`stage1/` `stage2/`）からは何も import しない。

- 何を残し、何を変えたか、論文とコードの食い違い: `UPSTREAM.md`
- 値の根拠: `docs/reference/value_ledger.md` の ABL-SR-01〜18
- 上流の README: `README_upstream.md`、ライセンス: `LICENSE`（BSD）

## 動かし方（リポジトリ直下、ホストのシェルで）

```bash
bash start_ablation.sh PC1 SRCycleGAN                              # 学習（batch 4、lr 1e-5、100 + 100 epoch、10,000 patch/epoch）
bash start_ablation.sh PC1 SRCycleGAN --niter 1 --niter_decay 1    # 短い試し（--flag は yaml より優先）
bash start_ablation.sh PC1 SRCycleGAN resume 2026_1218_0300        # 続きから（latest。epoch 番号も可）
bash start_ablation.sh PC1 SRCycleGAN infer --name 2026_1218_0300 --epoch 200 --cases EID-049
bash start_ablation.sh PC1 SRCycleGAN tb                           # 全 run の TensorBoard（ポート 6008）
```

- 設定: `configs/train.yaml`（学習）、`configs/test.yaml`（推論）。既定値は無い（書いていないキー・未知のキーはエラー）。推論は、ネットワークの形などを run の `launch.yaml` から引き継ぐ
- マシンごとの値（`eid_dir` `pcd1024_dir` `num_threads` `gpu_gen` `ablation_tb_port` `ablation_runs_checkpoints_dir`）は `configs/machines.yaml` から `train.sh` / `infer.sh` が渡す
- ほかの学習が同じコンテナで動いていると止まる（`--allow_concurrent` で解除）

## 学習中に見るもの

- **ターミナル**: 進捗バー（全 200 epoch を通した枚数、経過と残り時間、枚/秒、今の epoch、直近の損失、学習率）。800 枚ごとに損失 12 個の行。`--tqdm false` でバーなし
- **TensorBoard**（学習を始めると、その run だけを映すものがポート 6008 に立ち、ブラウザが開く。全 run は `bash start_ablation.sh <マシン> SRCycleGAN tb`）
  - `loss/*`（損失 12 個）、`lr`、`perf/img_per_sec`（読み込み込みの速さ）、`perf/epoch`、`perf/epoch_sec`
  - `patch/*`: 学習中の patch（入力 real_A、出力 fake_B、戻し rec_A、PCD 側の real_B、fake_A、rec_B）。2,000 枚ごと
  - `preview/panel`: epoch 末に EID-049-079 を丸ごと通した結果。入力（最近傍で 2 倍）| 出力 | 見比べ用の PCD を横に並べて 1/2 に縮めた絵
  - `preview/crop`: 同じ 3 枚の中央 256×256（等倍）。`preview/fake_B`: 出力だけ（等倍）
  - 表示は HU −1400〜3000
- **ファイル**: `<run>/preview/epoch_NNN.png`（出力の 16bit PNG）、`<run>/loss_log.txt`
- **監視ツール（watch）**: `machines.yaml` の `ablation_runs_checkpoints_dir` の下なので、TensorBoard のスカラーがそのまま status に載る

## 入出力

| | 場所 | 中身 |
|---|---|---|
| 学習の入力 A（clinical） | `eid_dir` の `configs/splits/eid_v5.yaml` の train 症例 | 実 EID、512、patch 128 |
| 学習の入力 B（micro） | `pcd1024_dir` の PCD-003〜016 | PCD、1024、patch 256。A とは対応させない |
| 学習の結果 | `runs/ablation/SRCycleGAN/<run>/` | `<epoch>_net_{G_A,G_B,D_A,D_B}.pth`（5 epoch ごと）、`latest_*`、`*_state.pth`（再開用）、`launch.yaml`（実効設定）、`loss_log.txt`、`tb/`、`preview/epoch_NNN.png`（EID-049-079 を丸ごと通した 16bit PNG） |
| 推論の出力 | `outputs/ablation/SRCycleGAN/<run>_<epoch>/<case>/<slice>.png` | 1024、1ch 16bit、stored = HU + 1400 |

推論に使うのは G_A（論文の G1）だけ。評価専用症例（`configs/eval_only.yaml`）は学習に入らない（起動時に検査）。推論には通してよい（`--input_dir /workspace/DataSet/DataSet_new/EID` など）。
