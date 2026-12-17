# UPSTREAM — ablation/SRCycleGAN

## 出どころ

- 論文: T. Zheng et al., "SR-CycleGAN: super-resolution of clinical CT to micro-CT level with multi-modality super-resolution loss," *J. Med. Imaging* 9(2), 024003 (2022)。DOI 10.1117/1.JMI.9.2.024003（PMC8983071）。本文の Code availability に記載のリポジトリが下
- コード: **https://github.com/zhuofeng/SR-cycleGAN** の commit `08a66923b5a7040de4d796da85e3e83388d81d1a`（2024-03-12）を 2026-12-18 に clone。junyanz/pytorch-CycleGAN-and-pix2pix の派生（`LICENSE` は BSD。そのまま残してある）。上流の README は `README_upstream.md`
- SpicaV2 の初回 commit `741924c` と、改行コード（CRLF）以外は同じ内容であることを確認した。ここには LF にして置いた
- 2026-10-27 の `old/ablation/SRCycleGAN/` は、同じコードを SpicaV5 の流儀で書き直したもの。こちらは上流のファイル構成・学習ループ・モデルのクラスをそのまま残している

## 残したファイルと削ったファイル

| ここ | 上流 | 扱い |
|---|---|---|
| `train.py` | `train.py` | ループは上流のまま。表示を TensorBoard に、再開用の state の保存、epoch 末のプレビュー、乱数の種を追加 |
| `models/medical_cycle_gan_model.py` | 同名 | 上流のまま（変えた所は下の表） |
| `models/base_model.py`、`models/__init__.py` | 同名 | 上流のまま（変えた所は下の表） |
| `models/networks.py` | 同名（1801 行） | 使う定義だけ残した: `get_norm_layer` `get_scheduler` `init_weights` `init_net` `define_G` `define_D` `GANLoss` `ResnetBlock` `NLayerDiscriminator` `Clinical2MicroGenerator`（論文の G1）`Micro2ClinicalGenerator`（G2）。中身は上流のまま |
| `pytorch_ssim/__init__.py`、`util/image_pool.py` | 同名 | 上流のまま（1 文字も変えていない） |
| `options/*.py` | 同名 | オプションの宣言は上流の行を残し、使わないものを削った。値の決め方だけ置き換えた（下） |
| `data/__init__.py`、`data/base_dataset.py` | 同名 | DataLoader の作り方は上流のまま。RGB 画像用の変換関数を削った |
| `data/spica_2D_dataset.py` | `data/medical_2D_dataset.py` の代わり | **新規**（このリポジトリのデータ用） |
| `util/ct_io.py`、`util/tb_visualizer.py`、`test.py` | `util/myutils.py`、`util/visualizer.py`、`medicaltest.py` の代わり | **新規** |
| `util/util.py` | 同名 | `mkdirs` / `mkdir` だけ残した |

削ったもの: pix2pix / colorization / 普通の cycle_gan / test / template のモデル、`medical_cycle_ganx4`（4 倍用。SSIM に窓 3 を使うなど別物）、3D・U-Net・旧版の generator、`custom_layers.py`、`spectral_normalization.py`（import されていない）、NIfTI 用のデータセット 5 種と `util/myutils.py`、visdom / HTML（`util/visualizer.py` `util/html.py`）、`medicaltest*.py`、`medicalTrain_publicset.py`、`playground.py`、`scripts/`、`datasets/`、`docs/`、`environment.yml`、`options/LR0.nii.gz`。

削った networks.py が上流と同じであることの確認（2026-12-18、scratch の CPU torch 2.14）: 8 倍・2 倍、instance・batch の全部の組で、G1 / G2 / D の state_dict のキー・形・同じ種での初期値が上流と一致し、同じ入力に対する出力の差が 0。

## 変えた所（コードの中は `[SpicaV5]` の印）

| 所 | 上流 | ここ | 理由 |
|---|---|---|---|
| f↓ / f↑ の倍率（`medical_cycle_gan_model.py`） | `AvgPool2d(8)` / `UpsamplingNearest2d(8)` の決め打ち | `2 ** sampling_times` | 2 倍で使うため。8 倍のときは上流と同じ |
| cycle / downsample / upsample の損失の形 | `L1Loss` 固定 | `cycle_loss: l1 \| l2`（設定は l2） | 論文 Eq. 1, 5, 6 は squared l2 |
| 学習率の減衰（`base_model.update_learning_rate`） | `scheduler.step(self.metric)`（metric は 0 のまま）。LambdaLR では「epoch を 0 に設定」になり、**学習率が最後まで下がらない** | plateau 以外は `scheduler.step()` | 論文 Sec. 3.3.2 は 100〜200 epoch で線形に 0 へ |
| 重みの保存（`base_model.save_networks`） | ネットワークを CPU に移して保存し GPU に戻す | 重みのコピーだけ CPU に移す | 保存される中身は同じ。torch.compile 済みの関数を作り直させないため |
| 再開 | 重みだけ読む（Adam の状態は初期化） | `<label>_state.pth`（optimizer、終わった epoch、実効設定）も保存して戻す | リポジトリの決まり（再開の基準は checkpoint の実効設定） |
| 設定の決め方（`options/base_options.py`） | argparse の default が実効値 | yaml（`--config`）+ `--flag`。どちらにも無ければエラー。default は上流の値の記録として残してあるだけ | リポジトリの決まり（既定値・フォールバック禁止） |
| 真偽値のオプション | `store_true` | `true` / `false` を明示 | 同上 |
| G の forward | そのまま | `precision: bf16` で autocast、`compile: true` で torch.compile（損失・D・推論は FP32） | リポジトリの決まり。設定は fp32 / compile あり |
| 乱数の種 | 決めない | `seed` | 再現のため |
| D の print | "using SpectralNormalization in the Discriminator" と出す | 消した | SpectralNorm の行はコメントアウトされていて使われていない |
| データ | NIfTI、肺マスクの中、5 症例 × 2000 patch を最初に切って固定、4 回に 1 回 µCT を縮めて入力に混ぜる、モダリティごとの min-max | 16bit PNG、マスクなし、毎 epoch 10,000 patch を引き直す、混ぜない、HU の窓 [−1400, 4096] → [−1, 1] | このリポジトリのデータに合わせた。「混ぜる」は論文に無い |
| 表示 | visdom + HTML | TensorBoard + 16bit PNG のプレビュー | 環境に合わせた |
| 推論 | `medicaltest.py`（32×32 に切って並べる。BN は train モードが default） | `test.py`（丸ごと or 切って並べるを選べる。設定は丸ごと・eval モード） | 上流は著者の環境の絶対パス入りで動かない。値の根拠は下 |

## 論文と上流のコードの食い違いと、設定の値

方針（研究者 2026-12-18「パラメータなどは論文通り」、2026-10-27「論文とコードが違う所は論文の値」）: 論文に書いてあれば論文、書いてなければ上流のコード。論文の引用は 2026-12-18 に PMC8983071 の本文で確認（Web 取得用のサブエージェントの報告による。Sec. 4.6 の途中まで）。根拠の詳細は値の台帳 `docs/reference/value_ledger.md` の ABL-SR-01〜18。

| 項目 | 論文 | 上流のコード | 設定（`configs/train.yaml`） |
|---|---|---|---|
| 損失の重み λ1〜λ7 | 1.0 / 1.0 / 0.7 / 0.3 / 1.0 / 1.0 / 1.0（Table 1） | λ3 = λ4 = 1.0、ほかは同じ | 論文 |
| cycle / down / up の損失 | squared l2（Eq. 1, 5, 6） | L1 | l2（MSE。平均） |
| GAN の損失 | log の形（Eq. 2） | lsgan | vanilla |
| identity の損失 | 無し（Eq. 8） | 0.2（idt_B はさらに ×0.1） | 0.0 |
| 正規化層 | G1 は "Conv+BN+ReLU"（Sec. 4.2） | instance | batch |
| G1 の ResBlock | 9（Sec. 4.2） | 9 | 9 |
| f↓ / f↑ | average pooling / nearest upsampling（Sec. 2.3.2） | 同じ | 同じ |
| SSIM の定数・窓 | "C1 and C2 are constant numbers"（値なし） | 0.01² / 0.03²、窓 11、σ 1.5 | コード |
| G2・D の形、活性化、初期化、β1、画像プール | 記載なし（D は "CNN-based discriminator"） | G2 = ResNet 9 ブロック + 縮小、D = 70×70 PatchGAN、G1 は PReLU、normal 0.02、0.5、50 | コード |
| batch / 学習率 / epoch | 4 / 1e-5 / 100 一定 + 100 で線形に 0（Sec. 3.3.2） | 同じ値。ただし学習率は実際には下がらない（上の表） | 論文 |
| 1 epoch | 2000 patch × 5 症例 = 10,000（Sec. 3.3.1） | 同じ | 10,000（毎 epoch 引き直す） |
| 倍率・patch | 8 倍、32 / 256 | 同じ | **2 倍、128 / 256**（データに合わせた） |
| 正規化 | clinical [−1000, 2500] HU、µCT [0, 15000] を [−1, 1]（Sec. 3.2） | モダリティごとの min-max | HU [−1400, 4096] を [−1, 1]（主系統と同じ） |
| 推論 | n×n を G1 に通す（Sec. 2.4。n と並べ方は記載なし） | 32×32 に重なりなしで切って並べる。BN は train モード | 512 を丸ごと。BN は eval モード（どちらも `--tile_size` / `--eval` で変えられる） |

根拠なしで置いた値（仮置き）: 推論の BN のモード（ABL-SR-17）、推論を丸ごとにするか切るか（ABL-SR-18）、FP32 か bf16 か（ABL-SR-15）。前の 2 つは学習し直さずに選び直せる。

## 試し実行（2026-12-18、リポジトリ外の scratch venv、CPU torch 2.14、合成データ EID 256² × 5 症例 / PCD 512² × 4 症例）

- 学習 2 epoch（patch 32 / 64、ngf 8）: 損失 12 個が有限、`<epoch>_net_{G_A,G_B,D_A,D_B}.pth` と `<epoch>_state.pth`、`latest_*`、`launch.yaml`、`loss_log.txt`、`tb/`、`preview/`。学習率が 2 epoch 目に半分になる（減衰が効く）
- 再開: 設定を渡さずに state の実効設定で epoch 3 を続行。済んだ run に同じ名前で新規 → エラー
- エラー系: 未知の `--flag`、必須の値の欠落、patch の関係の違い、評価専用症例の混入、yaml の未知キー・型違い、test.yaml に学習側のキー
- 上流の default 側の経路（bf16 + identity 0.2 + l1 + lsgan + instance）と `compile: true` も 1 epoch 通る。compile あり・なしで損失の値が一致
- 推論: 丸ごと・eval と、32 に切る・eval なしの両方。epoch 末のプレビューと、同じ重みの推論（丸ごと・eval）が画素一致
- `start_ablation.sh` は偽の docker で呼び出しを確認。**GPU の実機では未実行**（速度・メモリは最初の run で測る。旧実装の実測は PC1 で 19.5 枚/秒・7.8 GB）
