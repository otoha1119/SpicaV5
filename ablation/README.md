# ablation/ — 比較手法（2026-12-18〜）

主系統とは別に、比べる相手の手法を 1 つずつディレクトリに自己完結で置く。主系統のコードからは import しない。共有するのは Docker（`docker/`）、`configs/machines.yaml`、`configs/splits/`、`configs/eval_only.yaml` だけ。2026-11-11 以前のものは `old/ablation/`（起動は `bash old/start_ablation.sh`）。

起動はリポジトリ直下の `start_ablation.sh`（説明はファイルの先頭）。各ディレクトリの決まり: `train.sh` / `infer.sh`（コンテナ内の入口。`SPICA_MACHINE` `SPICA_RUN_NAME` `SPICA_RESUME` `SPICA_RESUME_TAG` `SPICA_TB_PORT` を受ける）、学習の結果は `runs/ablation/<名前>/<run>/`、推論の出力は `outputs/ablation/<名前>/`。

| 名前 | 何 | 出どころ | 追加日 |
|---|---|---|---|
| `SRCycleGAN` | SR-CycleGAN。実 EID512 → PCD-like 1024 を 1 段で。著者公開コードを削って置き、パラメータは論文どおり | Zheng et al., J Med Imaging 9(2) 024003 (2022)、zhuofeng/SR-cycleGAN `08a6692` | 2026-12-18 |
