# train-watch — 学習の監視と自律改良（auto-study の簡易版）

学習 PC の数値を git で Mac に運び、Mac の Claude（`/watch-training` スキル）が判断して、学習 PC の Codex に「止める・直す・回し直す」を依頼する。
やり取りは Discord（otoham サーバーのカテゴリ `spica-watch`）に短く残す。2026-11-04 新設。

```
学習 PC                                   otoha1119/SpicaV5-watch-data（watch-data ブランチ）           Mac
pc_agent.py loop ── status/<PC>/<run>.json ──▶                  ──▶ mac.py wait / sync（Claude）
  ・exporter.py をコンテナに流し込み TB scalar を要約                       判断 → 止める / work_dir で直して push
  ・NaN / Inf は即停止（autostop）                                      → mac.py request
  ・requests/ を処理（stop は自分、それ以外は Codex） ◀── requests/<id>.md, notes/<id>.md ──
  └ responses/<id>.md ─────────────────────────▶                   ──▶ sync で確認・Discord に中継
Discord: #watch-log（やり取りの履歴・改良内容の md）、#watch-call（研究者の判断が必要なときの呼び出し）、#watch-chat（研究者とホストの会話）
```

- コード: このディレクトリ（ブランチ `016-f_main-train_watch`）。学習ブランチとは独立に、別の checkout から動かす
- データ: 別の private リポジトリ `otoha1119/SpicaV5-watch-data` のブランチ `watch-data`（2026-11-07 に SpicaV5 から移した。SpicaV5 の git グラフが自動 commit で見にくくなるため。コードは置かない。書き手ごとにディレクトリが分かれているので衝突しない）
- 送るのは数値と Markdown だけ。**医用画像とその派生画像は送らない**
- **job**（kind job、2026-11-04 追加）: 学習と並べて解析・推論を走らせる。pc_agent が依頼の commit（省略時は HEAD）を学習リポジトリ内の別 worktree `.watch_jobs/<id>/`（`.git/info/exclude` 済み）に展開し、添付スクリプトを `_job/` に置き、コンテナ内で `cd /workspace/.watch_jobs/<id> && <command>` を裏で実行（`$SPICA_JOB_OUT` = `_out/`）。終了で `_out/` のテキストだけを `results/<id>/` に push して応答を書く。画像などは PC の `data_dir/.local/jobs/<id>/` に残す。`_out/blobs/` のファイル（重みなど。画像・ボリュームの拡張子は拒否、95 MB まで）は使い捨てブランチ `watch-blob/<id>` に 1 commit で push し、Mac の `mac.py fetch-blobs <id> --to <dir>` が取り出してブランチを消す。Codex は通さない
- **#watch-chat**（2026-11-04 追加）: 外出先から Discord でホストの Claude と会話する（Remote Control / 公式 channels は使わない）。`mac.py wait` は git の更新（status/ だけの更新を除く）に加え、#watch-chat に `call_user_id` 本人が書いた bot 以外のメッセージが来ても終わる。`mac.py chat-inbox` で読んで既読に（既読位置は data_dir/.local/chat.json）、`mac.py chat "..." [--file x.md]` で返事（.md / .txt だけ添付）。初回は `mac.py setup-chat`。bot の **Message Content Intent**（Developer Portal → Bot → Privileged Gateway Intents）を有効にしておくこと（無効だと本文が空で届き、chat-inbox がエラーで止まる）
- 自律範囲: 停止は承認なし。パラメータと、それに伴うバグの修正は同じブランチで直してよい。新しい損失・構造などの大きな変更は、新しいブランチを切るなら可。今のブランチへの大きな変更と Pivot は研究者の承認（#watch-call）。詳細は `skill/SKILL.md` と `codex_prompt.md`

## 複数のプロジェクト（2026-12-14、MRI2026 = subaru を追加）

1 台の PC の pc_agent 1 本で、Spica と subaru（研究室の Kaggle コンペ MRI2026、リポジトリ otoha1119/subaru）を両方見る。

| | spica（今まで） | subaru |
|---|---|---|
| 設定 | `pc_config.json` の直下 | `pc_config.json` の `projects.subaru`（runner `wsl_venv`） |
| 学習の場所 | Docker のコンテナ `spicav5` | WSL の venv（`~/.venvs/mri2026`）。リポジトリは Windows 側に置き、WSL からは `/mnt/c/...` で読む |
| 数値 | TensorBoard の scalar（`exporter.py`、コンテナ内） | `outputs/<run>/log.csv`（`csv_exporter.py`、ホストの python） |
| 起動 | `pc_agent launch -- bash start.sh ...` | `pc_agent --project subaru launch -- python baseline/train.py`（`mri2026/starter` で venv を有効にして起動。同時に 1 つだけ） |
| data リポジトリ | otoha1119/SpicaV5-watch-data | otoha1119/subaru-watch-data（どちらもブランチ `watch-data`） |
| 共有設定 | `config.json`（Discord カテゴリ spica-watch） | `config_subaru.json`（カテゴリ subaru-watch、#subaru-log / #subaru-call / #subaru-chat） |
| Codex の手順書 | `codex_prompt.md` | `codex_prompt_subaru.md` |
| Mac の skill | `/watch-training`（`watch/skill`） | `/watch-subaru`（subaru の `.claude/skills`。git 管理外） |

- `--project` を付けない呼び出し（今までの skill・Codex の手順・PC3〜5 の設定）は spica として動く。`projects` が無い PC の動きは変わらない
- **GPU は Spica 優先**（研究者の決定 2026-12-14）: subaru の `yield_to: spica`。Spica の学習中は subaru の launch を断り、subaru の学習中に Spica の学習が始まったら（Codex の launch でも手で起動しても）subaru を止めて応答（kind autostop）を返す
- subaru の job は WSL の venv で `.watch_jobs/<id>/` を cwd にして走る。データは worktree に無いので、本体のデータを環境変数 `BRATS_DATA` で指す（ベースラインの `common.py` がこれを読む）
- loop はプロジェクトごとに try を分けて回す。片方でエラーが出ても、もう片方は止まらない

### PC1 に subaru を足す手順（初回だけ）

1. Windows 側に subaru を clone する（改行を変えない）:
   ```bash
   cd ~/Documents
   git clone -c core.autocrlf=false https://github.com/otoha1119/subaru.git subaru
   git clone -b watch-data https://github.com/otoha1119/subaru-watch-data.git subaru-watch-data
   ```
2. WSL（Ubuntu）で venv を作り、データを入れる。Kaggle のトークンは WSL の `~/.kaggle/access_token` に置く:
   ```bash
   cd /mnt/c/Users/<you>/Documents/subaru/mri2026/starter && bash setup.sh
   ~/.venvs/mri2026/bin/pip install kagglehub
   ~/.venvs/mri2026/bin/python -c "import kagglehub, shutil; p = kagglehub.competition_download('mri2026'); shutil.copytree(p, '/mnt/c/Users/<you>/Documents/subaru/mri2026', dirs_exist_ok=True, ignore=shutil.ignore_patterns('starter'))"
   ```
   （`starter/` は git のコードを使う。Kaggle の配布物で上書きしない）
3. `pc_config.json` に `projects.subaru` を足す（`pc_config.example.json` を参照。`repo_dir` / `wsl_repo_dir` / `data_dir` を書き換える）
4. pc_agent を起動し直す（`start_agent.bat` は起動のたびに git pull する）。`python watch/pc_agent.py --project subaru running` と `export` で確かめる

## 学習 PC のセットアップ（Windows、Git Bash）

1. 必要なもの: Git for Windows（Git Bash）、Python 3（start.sh と同じもの）、Docker Desktop（既存）、**Codex CLI**（`npm i -g @openai/codex` → `codex login`）
2. コードとデータの checkout（学習用の SpicaV5 とは別のフォルダ）:
   ```bash
   cd ~/Documents
   git clone -b 016-f_main-train_watch https://github.com/otoha1119/SpicaV5.git SpicaV5-watch
   git clone -b watch-data https://github.com/otoha1119/SpicaV5-watch-data.git SpicaV5-watch-data
   ```
3. `SpicaV5-watch/watch/pc_config.example.json` を `pc_config.json` にコピーして書き換える（`machine` / `repo_dir` = 学習に使う SpicaV5 の checkout / `data_dir` / `launch_shell`（`wsl` = ふだん VS Code のターミナルで `bash start.sh` を打つのと同じ WSL、`git_bash`）/ `git_bash`）
4. Discord に直接書くなら（推奨）、Windows のユーザー環境変数 `DISCORD_BOT_TOKEN` に auto-study の bot トークンを入れる（Mac の `~/.config/autostudy/secrets.env` と同じ値）。
   入れない場合は `"discord": false` にすると Mac が sync のときに中継する（Mac が止まっていると通知が遅れる）
5. 起動（Git Bash で。閉じると止まる）:
   ```bash
   cd ~/Documents/SpicaV5-watch && python watch/pc_agent.py loop
   ```
   確認だけなら `python watch/pc_agent.py export`（push しない）、`python watch/pc_agent.py running`
   Windows では `watch\start_agent.bat` をダブルクリックでもよい（落ちたら 30 秒後に起動し直す。ログイン時に自動で起動するなら、`Win+R` → `shell:startup` にこの bat のショートカットを置く）

## ウィンドウと job の片付け（Windows。全部の学習 PC で共通。2026-11-12 に整理）

研究者の指示（2026-11-09、11-11）:「ターミナルを溜めない・最小化で残さない・必ず閉じる」。どの PC でも、pc_config の `launch_shell: wsl` なら次が働く（コードは pc_agent.py で共通。PC ごとの設定は要らない）。

| 仕組み | 中身 | 場所 |
|---|---|---|
| 表示ウィンドウの自己終了 | job のログ窓・launch の窓は、終わると 30 秒後に自分で閉じる。失敗したときだけ 1 分残す（`FAIL_WINDOW_KEEP_S`）。閉じられても終了コード 0 で終わる（0 以外だと Windows Terminal がタブを残す） | `open_job_window`、`launch` |
| スクリプトはファイルで渡す | 窓に流すスクリプトは `<repo>/.watch_jobs/_win/*.sh` に書いて `wsl -- bash <file>` で渡す（`bash -c` の文字列だと wsl が `$rc` などを先に展開して壊れた） | `open_wsl_window` |
| 監査 | 5 分ごと + 依頼・job の直後に、印（環境変数 `SPICA_WATCH_WIN=1`）の付いた bash のうち仕事の終わったものと、取り残された tail / sleep を閉じる。研究者の端末（印なし）は触らない。手で走らせるなら `python watch/pc_agent.py audit` | `audit_windows` |
| job の作業場所 | job ごとの worktree（`<repo>/.watch_jobs/<id>/`）は終了時に `git worktree remove` で消す。出力は `data_dir/.local/jobs/<id>/` に残す | `finish_job` |
| Codex の規則 | 新しいウィンドウを開かない・最小化で残さない・報告の直前に audit | `codex_prompt.md` |
| 自分の入れ替え | pc_agent.py が更新されたら自分を再実行する。起動用の bat（`start_agent.bat`）は起動のたびに git pull する | `self_reload_if_updated`、`start_agent.bat` |

注意: pc_agent のプロセスが古いまま常駐していると、上の直しは効かない（PC1 で 11/05 起動の古いプロセスが 11/11 まで残り、job の窓が溜まった）。直しが効いていないときは、pc_agent の起動時刻を確かめる。

## Mac のセットアップ（初回だけ。済み）

```bash
git worktree add ../SpicaV5-watch -b 016-f_main-train_watch main      # コード
git clone -b watch-data https://github.com/otoha1119/SpicaV5-watch-data.git ../SpicaV5-watch-data   # データ（別リポジトリ）
cp watch/mac_config.example.json watch/mac_config.json
python3 watch/mac.py setup            # Discord のカテゴリ・チャンネルを作り config.json に id を書く
python3 watch/mac.py install-skill    # ~/.claude/skills/watch-training
```
使うときは Claude Code で `/watch-training`。

## 未検証（2026-11-04 時点。Mac 上の偽コンテナと偽 Codex で往復だけ確認）

- Windows での `launch`（`git-bash.exe -c` で新しいウィンドウを開き、その中で winpty 付きの start.sh が動くか）
- Windows での pc_agent 全般（パス表記、`docker exec -i` に標準入力でスクリプトを流す動作、長時間の常駐）
- 本物の spicav5 コンテナでの `stop`（run 名で学習プロセスを見つけて SIGTERM。保存中に止めた場合も latest から resume できるか）
- Codex の権限: 既定は `--dangerously-bypass-approvals-and-sandbox`（docker と git push に要るため）。Windows のサンドボックス事情で別の指定が要るかもしれない
- Codex の実際の振る舞い（codex_prompt.md の規則を守るか、3 分以内の起動確認、報告の形）
- 大きな event ファイル（画像入り）での exporter の速度とキャッシュ（`/tmp/spica_watch_exporter_cache.json`、コンテナを作り直すと最初から読み直す）
- 実 run の TB tag 名での `mac.py` の要約（tag 名にヒント文字列を含むものだけ表示。全部は JSON に入っている）
