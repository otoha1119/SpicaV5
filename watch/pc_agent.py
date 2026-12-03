"""train-watch の学習 PC 側エージェント（ホストで動かす。python3 + stdlib）。

    python watch/pc_agent.py loop                 # 常駐: 数値の書き出し・NaN の即停止・依頼の処理
    python watch/pc_agent.py running              # コンテナ内で学習中のプロセスを表示
    python watch/pc_agent.py stop <run>           # その run の学習プロセスを止める
    python watch/pc_agent.py launch -- bash start.sh PC1 resume <run> --lr 1e-4   # 学習を裏で起動（Codex はこれを使う）
    python watch/pc_agent.py export               # 書き出しを 1 回だけ（確認用。push しない）
    python watch/pc_agent.py jobs                 # 走っている job（kind job の依頼）を表示

設定は watch/pc_config.json（例: pc_config.example.json）。既定値は持たない。
"""
import argparse
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (HERE, DataRepo, WatchError, discord_post, discord_token, git, load_json, need, now_iso,  # noqa: E402
                    now_stamp, one_line, read_doc, shared_config, write_doc)

PC_CONFIG = HERE / "pc_config.json"
REQUEST_POLL_S = 60   # 依頼の確認間隔（git の pull だけなので軽い）。数値の書き出しは pc_config の interval_s ごと
FAIL_WINDOW_KEEP_S = 60     # 失敗した起動 / job の表示ウィンドウを残す時間。失敗の中身は応答（responses/）と run / job のログに残るので、窓は 1 分で閉じる（研究者の指示 2026-11-11: 溜めない・最小化で残さない・必ず閉じる。旧 30 分）
WINDOW_AUDIT_S = 300        # pc_agent が自分の開いたウィンドウを監査する間隔。仕事が終わった残骸を閉じる（旧 30 分。依頼・job の処理の直後にも 1 回かける）
WINDOW_MARK = "SPICA_WATCH_WIN=1"   # pc_agent が開いた bash の環境変数の印（監査はこの印のある bash だけを対象にする。研究者の端末は触らない）
KEYS = ["machine", "repo_dir", "data_dir", "container", "interval_s", "active_min", "codex_cmd", "codex_timeout_s",
        "discord", "launch_shell", "git_bash"]
RESULT_RE = re.compile(r"^RESULT:\s*(ok|failed|needs_user)\s*$", re.M)

# コンテナ内で学習プロセスを列挙する（tensorboard・推論を除き、train*.py を動かしている python）。
# 引数（run 名・run の親ディレクトリ）があれば、run 名が語として現れ、かつ親ディレクトリのパスも含むものだけ
# （同じ分に起動した別 Stage の同名 run を巻き込まないため。stage1 は --name と --checkpoints_dir、stage2 / ablation は --run_dir に出る）
PS_SNIPPET = r"""
import os, re, sys
name, parent = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else (None, None)
pat = re.compile(r'(?<![0-9A-Za-z_.\-])' + re.escape(name) + r'(?![0-9A-Za-z_.\-])') if name else None
for p in os.listdir('/proc'):
    if not p.isdigit() or int(p) == os.getpid():
        continue
    try:
        cmd = open('/proc/%s/cmdline' % p, 'rb').read().replace(b'\0', b' ').decode('utf-8', 'replace').strip()
    except OSError:
        continue
    if 'python' not in cmd or 'tensorboard' in cmd or 'pc_agent' in cmd or not re.search(r'train[0-9A-Za-z_]*\.py', cmd):
        continue
    if pat is None or (pat.search(cmd) and parent in cmd):
        print(p, cmd)
"""

# コンテナ内でシグナルを送る（slim イメージには kill / ps の実行ファイルが無いので python で送る）
KILL_SNIPPET = r"""
import os, signal, sys
sig = getattr(signal, sys.argv[1])
for p in sys.argv[2:]:
    try:
        os.kill(int(p), sig)
    except ProcessLookupError:
        pass
"""


def load_cfg():
    cfg = load_json(PC_CONFIG)
    for k in KEYS:
        if k not in cfg:
            raise WatchError(f"{PC_CONFIG} に {k} がありません（pc_config.example.json を参照）")
    return cfg


def docker_py(cfg, snippet, *args, timeout=120, stdin_text=None):
    """コンテナ内の python に snippet を流し込んで実行する。"""
    p = subprocess.run(["docker", "exec", "-i", cfg["container"], "python", "-", *args],
                       input=stdin_text if stdin_text is not None else snippet, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise WatchError(f"コンテナ内の python が失敗しました（{cfg['container']}）:\n{p.stderr.strip()[-2000:]}")
    return p.stdout


def container_running(cfg):
    p = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", cfg["container"]], capture_output=True, text=True)
    return p.returncode == 0 and p.stdout.strip() == "true"


# ---------------------------------------------------------------- 書き出し

def export(cfg):
    if not container_running(cfg):
        return {"machine": cfg["machine"], "runs": [], "container": "stopped"}
    src = (HERE / "exporter.py").read_text(encoding="utf-8")
    args = ["--machine", cfg["machine"], "--machines_yaml", "/workspace/configs/machines.yaml",
            "--active_min", str(cfg["active_min"]), "--cache", "/tmp/spica_watch_exporter_cache.json"]
    for r in cfg.get("extra_roots", []):
        args += ["--extra_root", r]
    out = docker_py(cfg, None, *args, timeout=600, stdin_text=src)
    return json.loads(out)


def status_label(run):
    return f"{run['root_key'].replace('_checkpoints_dir', '').replace('checkpoints_dir', 'stage1')}__{run['run'].replace('/', '__')}"


def write_status(repo, cfg, data):
    """run ごとに status/<machine>/<label>.json。中身が変わったときだけ書く。書いた run のラベルを返す。"""
    d = repo.path / "status" / cfg["machine"]
    d.mkdir(parents=True, exist_ok=True)
    changed = []
    for run in data["runs"]:
        label = status_label(run)
        f = d / f"{label}.json"
        old = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
        if old is not None:
            old.pop("exported_at", None)
        if old == run:
            continue
        f.write_text(json.dumps({**run, "exported_at": now_iso()}, ensure_ascii=False, indent=1), encoding="utf-8")
        changed.append(label)
    seen = {status_label(r) for r in data["runs"]}
    for f in d.glob("*.json"):   # exporter に出なくなった run（コンテナ停止・30 分以上更新なし）は停止扱いにする
        if f.name == "_agent.json" or f.stem in seen:
            continue
        old = json.loads(f.read_text(encoding="utf-8"))
        if old.get("alive"):
            old.update({"alive": False, "missing_since": now_iso()})
            f.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
            changed.append(f.stem)
    beat = d / "_agent.json"   # PC が生きている印。30 分ごとに更新（毎回だと commit が増えるため）
    old = json.loads(beat.read_text(encoding="utf-8")) if beat.is_file() else {}
    if changed or time.time() - old.get("epoch", 0) > 1800:
        beat.write_text(json.dumps({"epoch": int(time.time()), "at": now_iso(), "container": data.get("container", "running"),
                                    "active_runs": [status_label(r) for r in data["runs"]]}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    return changed


# ---------------------------------------------------------------- 停止・起動

def running(cfg, run_dir=None):
    if not container_running(cfg):
        return []
    args = [PurePosixPath(run_dir).name, str(PurePosixPath(run_dir).parent)] if run_dir else []
    out = docker_py(cfg, PS_SNIPPET, *args)
    return [line.split(" ", 1) for line in out.splitlines() if line.strip()]


def resolve_run(repo_path, cfg, run):
    """stop の対象をコンテナ内の run ディレクトリに解決する。絶対パスならそのまま、run 名なら status から一意に探す。"""
    if run.startswith("/"):
        return run
    hits = []
    for f in (Path(repo_path) / "status" / cfg["machine"]).glob("*.json"):
        if f.name == "_agent.json":
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        if run in (s.get("run"), PurePosixPath(s.get("run_dir", "")).name, f.stem):
            hits.append(s["run_dir"])
    if len(set(hits)) != 1:
        raise WatchError(f"run {run} を一意に決められません（候補 {sorted(set(hits))}）。status の run_dir（コンテナ内の絶対パス）で指定してください")
    return hits[0]


def stop(cfg, run_dir):
    """その run の学習プロセスを SIGTERM → 30 秒待って残れば SIGKILL。止めたプロセス数を返す。"""
    if not run_dir.startswith("/") or not re.fullmatch(r"[0-9A-Za-z_.\-]+", PurePosixPath(run_dir).name):
        raise WatchError(f"run ディレクトリが不正です: {run_dir}")
    procs = running(cfg, run_dir)
    if not procs:
        return 0
    pids = [p for p, _ in procs]
    docker_py(cfg, KILL_SNIPPET, "SIGTERM", *pids)
    for _ in range(30):
        time.sleep(1)
        if not running(cfg, run_dir):
            return len(pids)
    left = [p for p, _ in running(cfg, run_dir)]
    docker_py(cfg, KILL_SNIPPET, "SIGKILL", *left)
    time.sleep(3)
    if running(cfg, run_dir):
        raise WatchError(f"{run_dir} の学習プロセスが止まりません: {running(cfg, run_dir)}")
    return len(pids)


def ensure_jobs_excluded(src):
    """学習リポジトリの .git/info/exclude に /.watch_jobs/ を足す（研究者の .gitignore は触らない）。"""
    exclude = Path(src) / ".git" / "info" / "exclude"
    lines = exclude.read_text(encoding="utf-8").splitlines() if exclude.is_file() else []
    if f"/{JOBS_DIR}/" not in lines:
        exclude.parent.mkdir(parents=True, exist_ok=True)
        exclude.write_text("\n".join(lines + [f"/{JOBS_DIR}/"]) + "\n", encoding="utf-8")


def open_wsl_window(cfg, name, script, maximize=False):
    """新しいコンソールで WSL の bash にスクリプトを走らせる。スクリプトはファイルに書いて渡す。
    wsl.exe の引数に bash -c '<文字列>' で渡すと、wsl が引数を 1 行にまとめて外側のシェルに読ませるので $rc・$t などが先に展開されて壊れる
    （PC1 で 2026-11-11 に判明: launch が `case in 0|...` の構文エラーで、run の起動が黙って失敗していた）。"""
    repo = Path(cfg["repo_dir"])
    ensure_jobs_excluded(repo)
    d = repo / JOBS_DIR / "_win"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}.sh"
    f.write_bytes(script.replace("\r", "").encode("utf-8"))
    wsl = shutil.which("wsl")
    if wsl is None:
        raise WatchError("wsl.exe が PATH にありません（launch_shell: wsl）")
    si = None
    if maximize:  # 学習の窓は最大化で開く（研究者の指示 2026-11-12）
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 3  # SW_MAXIMIZE
    subprocess.Popen([wsl, "--cd", str(repo), "--", "env", WINDOW_MARK, "bash", f"{JOBS_DIR}/_win/{name}.sh"], creationflags=subprocess.CREATE_NEW_CONSOLE,
                     startupinfo=si)


def launch(cfg, command):
    """学習を裏で起動する。Windows は新しいウィンドウ（start.sh が端末を要るため）、それ以外は nohup。
    Windows のシェルは pc_config の launch_shell: wsl（研究者がふだん VS Code のターミナルで打つ `bash` = WSL と同じ）| git_bash。"""
    if not command:
        raise WatchError("launch に起動コマンドがありません（launch -- bash start.sh ...）")
    if len(command) < 2 or command[0] != "bash" or not Path(command[1]).name.startswith("start"):
        raise WatchError(f"launch できるのは bash start*.sh だけです: {shlex.join(command)}")
    repo = Path(cfg["repo_dir"])
    line = shlex.join(command)
    if platform.system() == "Windows":
        shell = need(cfg, "launch_shell", str(PC_CONFIG))
        # 正常終了なら 30 秒後に閉じる（ウィンドウが溜まらないように）。失敗したときだけ残して原因を読めるようにする
        tail = (f"{line}; rc=$?; echo; echo '[watch] 終了コード' $rc; "
                f"case $rc in 0|130|137|143) ;; *) echo '[watch] 失敗したので {FAIL_WINDOW_KEEP_S // 60} 分だけウィンドウを残します'; sleep {FAIL_WINDOW_KEEP_S};; esac; "   # 130/137/143 = 止められた（監視の stop・Ctrl-C）は閉じる
                f"echo '[watch] 30 秒後に閉じます'; sleep 30; exit 0")
        if shell == "wsl":
            open_wsl_window(cfg, f"launch_{now_stamp()}", tail + "\n", maximize=True)
        elif shell == "git_bash":
            gb = Path(need(cfg, "git_bash", str(PC_CONFIG)))
            if not gb.is_file():
                raise WatchError(f"git-bash.exe がありません: {gb}")
            subprocess.Popen([str(gb), "-c", f"cd {shlex.quote(repo.as_posix())} && {tail}"], cwd=str(repo),
                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            raise WatchError(f"launch_shell は wsl | git_bash です: {shell!r}（{PC_CONFIG}）")
        return f"新しいウィンドウ（{shell}）で起動: {line}"
    logdir = Path(cfg["data_dir"]) / ".local" / "launch"
    logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / f"{now_stamp()}.log"
    with open(log, "ab") as f:
        subprocess.Popen(["nohup", *command], cwd=str(repo), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    return f"裏で起動: {line}（ログ {log}）"


# ---------------------------------------------------------------- job（学習と並べて走らせる解析・推論。kind job）
# 依頼の commit を学習リポジトリの中の .watch_jobs/<rid>/ に別 worktree として展開し（学習中の作業ツリーは触らない）、
# 依頼に添付されたスクリプト（watch-data の jobs/<rid>/）を _job/ に置いて、コンテナ内で依頼のコマンドを裏で実行する。
# リポジトリは /workspace にマウントされているので、コンテナからは /workspace/.watch_jobs/<rid> に見える。
# 終わったら _out/ のテキスト（数値・表・md）だけを watch-data の results/<rid>/ に push し、応答を書く（Mac が起きる）。
# 画像などそれ以外は PC の data_dir/.local/jobs/<rid>/ に残す（医用画像を外に出さない）。
JOBS_DIR = ".watch_jobs"
JOB_RESULT_EXT = {".json", ".csv", ".tsv", ".md", ".txt", ".yaml", ".yml"}
JOB_RESULT_MAX = 200_000   # 1 ファイルの上限（バイト）
JOB_LOG_TAIL = 80          # 応答に載せるログの末尾の行数
# _out/blobs/ に置いたファイル（重みなど）は、watch-data とは別の使い捨てブランチ watch-blob/<id> に 1 commit で push する
# （watch-data の履歴を太らせないため。Mac が mac.py fetch-blobs で取り出してブランチを消す）。画像・ボリュームは送らない
BLOB_MAX = 95_000_000      # GitHub の 1 ファイル上限 100 MB
BLOB_DENY_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".dcm", ".ima", ".nii", ".gz", ".npy", ".npz",
                 ".mha", ".mhd", ".raw", ".h5", ".hdf5"}


def push_blobs(repo, rid, d):
    """d 直下のファイルを watch-blob/<rid> に push。送ったもの・送らなかったものを返す。"""
    sent, refused = [], []
    entries = []
    for f in sorted(d.iterdir()) if d.is_dir() else []:
        if not f.is_file():
            continue
        if f.suffix.lower() in BLOB_DENY_EXT or f.stat().st_size > BLOB_MAX:
            refused.append(f.name)
            continue
        sha = git(repo.path, "hash-object", "-w", str(f), timeout=300).stdout.strip()
        entries.append(f"100644 blob {sha}\t{f.name}")
        sent.append(f"{f.name}（{f.stat().st_size / 1e6:.1f} MB）")
    if entries:
        tree = subprocess.run(["git", "-C", str(repo.path), "mktree"], input=("\n".join(entries) + "\n").encode("utf-8"),
                              capture_output=True, check=True).stdout.decode().strip()   # bytes で渡す（Windows の text モードは \n を \r\n にし、名前に \r が付く）
        commit = git(repo.path, "commit-tree", tree, "-m", f"watch: blobs {rid}").stdout.strip()
        git(repo.path, "push", "-q", "-f", "origin", f"{commit}:refs/heads/watch-blob/{rid}", timeout=1800)
    return sent, refused


def job_root(cfg, rid):
    return Path(cfg["repo_dir"]) / JOBS_DIR / rid


def start_job(repo, cfg, rid, fm):
    if not container_running(cfg):
        raise WatchError(f"コンテナ {cfg['container']} が動いていません（job はコンテナ内で走る）")
    src = Path(cfg["repo_dir"])
    root = job_root(cfg, rid)
    if root.exists():
        raise WatchError(f"{root} が既にあります")
    ensure_jobs_excluded(src)
    commit = fm.get("commit") or "HEAD"   # 指定が無ければ、いま学習が使っているコード
    if fm.get("commit"):
        git(src, "fetch", "-q", "origin", timeout=300)
    git(src, "worktree", "add", "--detach", str(root), commit, timeout=300)
    att = repo.path / "jobs" / rid
    if att.is_dir():
        shutil.copytree(att, root / "_job")
        for f in (root / "_job").rglob("*"):   # Windows の git（autocrlf）が CRLF にする。コンテナの bash / python は LF で読む
            if f.is_file() and f.suffix.lower() in (".sh", ".py", ".yaml", ".yml", ".json", ".txt", ".md"):
                f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
    (root / "_out").mkdir()
    cdir = f"/workspace/{JOBS_DIR}/{rid}"
    inner = (f"cd {cdir} && export SPICA_JOB_OUT={cdir}/_out && ( {fm['command']} ) > _out/job.log 2>&1; "
             f"echo $? > _out/exit_code.tmp && mv _out/exit_code.tmp _out/exit_code")
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS} if platform.system() == "Windows" \
        else {"start_new_session": True}
    with open(root / "_out" / "docker_exec.log", "ab") as f:
        subprocess.Popen(["docker", "exec", "-e", f"SPICA_MACHINE={cfg['machine']}", cfg["container"], "bash", "-c", inner],
                         stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    jobs = repo.read_state("jobs")
    jobs[rid] = {"started": now_iso(), "commit": git(root, "rev-parse", "HEAD").stdout.strip(), "kind": "job",
                 "summary": fm.get("summary", ""), "command": fm["command"]}
    repo.write_state("jobs", jobs)
    open_job_window(cfg, rid, fm.get("summary", ""), fm.get("command", ""))
    post(cfg, "log", f"[{cfg['machine']}] job {rid} を開始: {fm.get('summary', '')}")


def is_training_command(command):
    """job のコマンドが学習の起動か（学習の窓は最大化で開く）。"""
    return any(k in (command or "") for k in ("run_train.py", "train_y.py", "train_u.py", "train_v.py"))


def open_job_window(cfg, rid, summary, command=""):
    """Windows では job のログを流す見るだけのウィンドウを開く（閉じても job は止まらない。job 本体は裏の docker exec）。"""
    if platform.system() != "Windows" or cfg.get("launch_shell") != "wsl" or shutil.which("wsl") is None:
        return
    log = f"{JOBS_DIR}/{rid}/_out/job.log"
    # 監査（audit_windows）が HUP で閉じたときも終了コード 0 で終える。0 以外で終わると Windows Terminal はタブを
    # 「プロセスはコード 129 で終了しました」のまま残す（PC1 で job タブが溜まった原因。2026-11-11）
    tail = (f"trap 'kill $t 2>/dev/null; exit 0' HUP TERM INT; "
            f"printf '\\033]0;job {rid}\\007'; echo '[watch] job {rid}: {shlex.quote(summary)[1:-1]}'; "
            f"echo '[watch] ログを表示しているだけです。このウィンドウを閉じても job は止まりません。正常に終われば自動で閉じます'; echo; "
            f"tail -n +1 -F {log} 2>/dev/null & t=$!; "
            f"while [ ! -f {JOBS_DIR}/{rid}/_out/exit_code ] && [ -d {JOBS_DIR}/{rid} ]; do sleep 5; done; "
            f"rc=$(cat {JOBS_DIR}/{rid}/_out/exit_code 2>/dev/null); sleep 2; kill $t 2>/dev/null; echo; echo \"[watch] job 終了（終了コード ${{rc:-不明}}）\"; "
            f"case \"$rc\" in ''|0|130|137|143) ;; *) echo '[watch] 失敗したので {FAIL_WINDOW_KEEP_S // 60} 分だけウィンドウを残します（ログは {log}）'; sleep {FAIL_WINDOW_KEEP_S};; esac; "
            f"echo '[watch] 30 秒後に閉じます'; sleep 30; exit 0")
    try:
        open_wsl_window(cfg, f"job_{rid}", tail + "\n", maximize=is_training_command(command))
    except (OSError, WatchError) as e:
        print(f"[watch] job のログ表示ウィンドウを開けませんでした（job は続行）: {e}", flush=True)


def finish_job(repo, cfg, rid, info, exit_code):
    root = job_root(cfg, rid)
    out = root / "_out"
    keep = Path(cfg["data_dir"]) / ".local" / "jobs" / rid   # PC に残す出力（画像を含む。blobs/ は除く）
    copy_errors = []
    # 1 ファイルずつ写し、失敗しても止まらない。blobs/ は大きいので写さず _out から直接 push する
    # （PC1 で 2026-11-12、90 MB のかけらの copytree が Errno 22 で落ち、ループが毎回そこで止まって依頼も処理されなくなった）
    for f in sorted(out.rglob("*")) if out.is_dir() else []:
        rel = f.relative_to(out)
        if not f.is_file() or rel.parts[0] == "blobs":
            continue
        try:
            (keep / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, keep / rel)
        except OSError as e:
            copy_errors.append(f"{rel.as_posix()}: {e}")
    res = repo.path / "results" / rid
    sent, skipped = [], []
    for f in sorted(keep.rglob("*")) if keep.is_dir() else []:
        if not f.is_file() or f.name in ("exit_code", "docker_exec.log") or f.relative_to(keep).parts[0] == "blobs":
            continue
        rel = f.relative_to(keep)
        if f.suffix.lower() in JOB_RESULT_EXT and f.stat().st_size <= JOB_RESULT_MAX and f.name != "job.log":
            (res / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, res / rel)
            sent.append(rel.as_posix())
        elif f.name != "job.log":
            skipped.append(rel.as_posix())
    try:
        blobs, refused = push_blobs(repo, rid, out / "blobs")
    except (subprocess.SubprocessError, OSError, WatchError) as e:
        blobs, refused = [], [f"blob の push に失敗: {e}"]
    log = keep / "job.log"
    tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-JOB_LOG_TAIL:]) if log.is_file() else "（ログなし）"
    git(Path(cfg["repo_dir"]), "worktree", "remove", "--force", str(root), check=False, timeout=300)
    ok = exit_code == "0"
    body = (f"- commit: {info['commit']}\n- コマンド: `{info['command']}`\n- 終了コード: {exit_code}\n"
            f"- 開始 {info['started']} → 終了 {now_iso()}\n- 結果（watch-data の results/{rid}/）: {', '.join(sent) or 'なし'}\n"
            f"- 使い捨てブランチ watch-blob/{rid}（mac.py fetch-blobs {rid}）: {', '.join(blobs) or 'なし'}"
            f"{'（送らなかったもの: ' + ', '.join(refused) + '）' if refused else ''}\n"
            f"- PC にだけ残したもの（{keep}）: {', '.join(skipped[:30]) or 'なし'}{' ほか' if len(skipped) > 30 else ''}\n"
            f"{'- 写せなかったもの: ' + '; '.join(copy_errors[:10]) + chr(10) if copy_errors else ''}\n"
            f"## ログの末尾\n\n```\n{tail}\n```\n\nRESULT: {'ok' if ok else 'failed'}\n")
    respond(repo, cfg, rid, {"kind": "job", "run": ""}, body, "ok" if ok else "failed",
            f"job {rid} {'終了' if ok else '失敗（終了コード ' + exit_code + '）'}: {info['summary']}")


def job_progress(repo, cfg):
    """走っている job のログの末尾を status/<machine>/_jobs.json に書く（数値の送信と同じ間隔。Mac は status/ だけでは起きないので定期確認で読む）。"""
    jobs = repo.read_state("jobs")
    f = repo.path / "status" / cfg["machine"] / "_jobs.json"
    if not jobs and not f.is_file():
        return
    rows = {}
    for rid, info in jobs.items():
        log = job_root(cfg, rid) / "_out" / "job.log"
        lines = log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n").splitlines() if log.is_file() else []
        rows[rid] = {"started": info["started"], "summary": info["summary"], "log_tail": [x for x in lines if x.strip()][-20:]}
    # 中身（jobs）が変わったときだけ書く。at（時刻）だけの書き直しは毎回 commit になり、watch-data の履歴を太らせるため
    try:
        if f.is_file() and json.loads(f.read_text(encoding="utf-8")).get("jobs") == rows:
            return
    except ValueError:
        pass
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"at": now_iso(), "jobs": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


def check_jobs(repo, cfg):
    jobs = repo.read_state("jobs")
    for rid, info in list(jobs.items()):
        ec = job_root(cfg, rid) / "_out" / "exit_code"
        if ec.is_file():
            code = ec.read_text(encoding="utf-8").strip()
        elif not container_running(cfg):
            code = "コンテナ停止"
        else:
            continue
        finish_job(repo, cfg, rid, info, code)
        del jobs[rid]
        repo.write_state("jobs", jobs)
        repo.commit_push(f"watch: {cfg['machine']} job {rid}")


# ---------------------------------------------------------------- 依頼の処理

def post(cfg, kind, text, files=None):
    """Discord に投稿。pc_config の discord が false なら投稿せず False（Mac が中継する）。"""
    if not cfg["discord"]:
        return False
    try:
        discord_post(kind, text, files=files, mention=(kind == "call"))
        return True
    except WatchError as e:
        print(f"[watch] Discord 投稿に失敗（Mac 側で中継される）: {e}", flush=True)
        return False


def respond(repo, cfg, rid, fm, body, result, summary):
    """応答を書く。Discord の #log / #call（needs_user のとき）に投稿できたかを別々に記録し、できなかった分は Mac が中継する。"""
    head = f"[{cfg['machine']}] {summary}"
    log_ok = post(cfg, "log", head)
    call_ok = post(cfg, "call", head + "（判断が必要）") if result == "needs_user" else True
    write_doc(repo.path / "responses" / f"{rid}.md",
              {"id": rid, "machine": cfg["machine"], "kind": fm.get("kind", ""), "run": fm.get("run", ""), "result": result,
               "summary": summary, "at": now_iso(), "discord_log_posted": "true" if log_ok else "false",
               "discord_call_posted": "true" if call_ok else "false"}, body)


def codex(cfg, rid, req_text):
    agent = f"{shlex.quote(sys.executable)} {shlex.quote(str(HERE / 'pc_agent.py'))}"
    prompt = (HERE / "codex_prompt.md").read_text(encoding="utf-8").replace("<pc_agent>", agent).replace("<学習リポジトリ>", cfg["repo_dir"])
    ctx = (f"\n\n# この PC の情報\n- machine: {cfg['machine']}\n- 学習リポジトリ: {cfg['repo_dir']}\n"
           f"- pc_agent: {sys.executable} {HERE / 'pc_agent.py'}\n- コンテナ: {cfg['container']}\n\n# 依頼（requests/{rid}.md）\n\n{req_text}\n")
    out = Path(cfg["data_dir"]) / ".local" / "codex" / f"{rid}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [c.replace("{repo_dir}", cfg["repo_dir"]).replace("{out}", str(out)) for c in cfg["codex_cmd"]]
    exe = shutil.which(cmd[0])  # Windows の npm は codex.cmd を入れる。subprocess は裸の名前から .cmd を探さないので PATH から解決する
    if exe is None:
        raise WatchError(f"{cmd[0]} が PATH にありません（pc_config.json の codex_cmd を確認）")
    cmd[0] = exe
    try:
        p = subprocess.run(cmd, input=prompt + ctx, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=cfg["codex_timeout_s"])
    except subprocess.TimeoutExpired:
        return "failed", f"Codex が {cfg['codex_timeout_s']} 秒で終わりませんでした（{rid}）", ""
    msg = out.read_text(encoding="utf-8") if out.is_file() else ""
    if p.returncode != 0 or not msg.strip():
        return "failed", f"Codex が失敗しました（終了コード {p.returncode}）", (msg + "\n\n```\n" + p.stderr[-3000:] + "\n```")
    m = RESULT_RE.search(msg)
    return (m.group(1) if m else "failed"), one_line(msg) or "（要約なし）", msg


def handle_requests(repo, cfg):
    started = repo.read_state("started")
    jobs = repo.read_state("jobs")
    for f in sorted((repo.path / "requests").glob("*.md")):
        fm, body = read_doc(f)
        rid = fm.get("id", f.stem)
        if fm.get("machine") != cfg["machine"] or (repo.path / "responses" / f"{rid}.md").exists() or rid in jobs:
            continue
        if rid in started and fm.get("kind") == "job" and job_root(cfg, rid).exists():
            # job はもう起動している（作業場所がある）。再読み込みで jobs の記録だけ失われた。中断扱いにせず引き取って見守る
            # （2026-11-12 PC3: 中断と返したので Mac が出し直し、同じ学習が 2 つ動いてメモリがあふれた）
            jobs[rid] = {"started": started[rid], "commit": git(job_root(cfg, rid), "rev-parse", "HEAD").stdout.strip(), "kind": "job",
                         "summary": fm.get("summary", ""), "command": fm.get("command", "")}
            repo.write_state("jobs", jobs)
            repo.commit_push(f"watch: {cfg['machine']} job {rid} を引き取り")
            print(f"[watch] job {rid} は起動済みだったので引き取ります（中断扱いにしない）", flush=True)
            continue
        if rid in started:   # 処理中に落ちた。やり直さず失敗として返す（二重起動を避ける）
            respond(repo, cfg, rid, fm, "エージェントが処理中に再起動しました。状態を確認してから依頼し直してください。", "failed",
                    f"{rid} は処理中にエージェントが再起動したため中断扱い")
            repo.commit_push(f"watch: {cfg['machine']} response {rid}")
            continue
        started[rid] = now_iso()
        repo.write_state("started", started)
        print(f"[watch] 依頼 {rid}（{fm.get('kind')}）を処理します", flush=True)
        try:
            if fm.get("kind") == "job":   # 応答は終わったときに check_jobs が書く
                start_job(repo, cfg, rid, fm)
                repo.commit_push(f"watch: {cfg['machine']} job {rid} 開始")   # jobs の記録をすぐ残す（再読み込みで失わない）
                continue
            if fm.get("kind") == "stop":
                n = stop(cfg, resolve_run(repo.path, cfg, need(fm, "run", f.name)))
                result, summary, detail = "ok", (f"{fm['run']} を止めました（{n} プロセス）" if n else f"{fm['run']} は動いていませんでした"), body
            else:
                result, summary, detail = codex(cfg, rid, f.read_text(encoding="utf-8"))
        except Exception as e:   # 依頼 1 件の失敗でループを止めない
            result, summary, detail = "failed", f"{rid} の処理でエラー: {one_line(str(e))}", traceback.format_exc()
        respond(repo, cfg, rid, fm, detail, result, summary)
        repo.commit_push(f"watch: {cfg['machine']} response {rid}")


def hard_stops(repo, cfg, data):
    """最新値が NaN / Inf の run は即停止（判断は要らない。直して回し直すのは Mac の Claude）。"""
    done = repo.read_state("hard_stopped")
    for run in data["runs"]:
        if not run["alive"] or not run["hard_stop"]:
            continue
        label = status_label(run)
        step = max((t["last_step"] for t in run["tags"].values()), default=0)
        # 同じ NaN を二度扱わない印 = NaN になった tag の最終値の書き込み時刻。resume して同じ step でまた NaN になれば時刻が違うので止める
        # （resume 直後で新しい値がまだ無いときは前回の NaN と同じ時刻なので、起動したばかりの run を止めない）
        mark = max(t["last_wall"] for t in run["tags"].values() if isinstance(t["last"], str))
        if done.get(label) == mark:
            continue
        n = stop(cfg, run["run_dir"])
        rid = f"{now_stamp()}-{cfg['machine']}-autostop-{label}"
        reasons = ", ".join(run["hard_stop"][:5])
        respond(repo, cfg, rid, {"kind": "autostop", "run": run["run"]},
                f"最新値が NaN / Inf になったので止めました（step {step}）。\n\n" + "\n".join(f"- {r}" for r in run["hard_stop"]),
                "ok", f"🛑 {label} を即停止（{reasons}、{n} プロセス）")
        done[label] = mark
        repo.write_state("hard_stopped", done)



# ---------------------------------------------------------------- ウィンドウの監査・自己再読み込み

AUDIT_SNIPPET = r"""
# 1) pc_agent が開いた印付きの bash（SPICA_WATCH_WIN=1）で、仕事をしている子孫が無いもの
# 2) wsl が直接起動した `bash -c ...`（親が PID 1 かセッションリーダー、ログインシェルではない）で、
#    子孫が bash / sleep / printf だけのもの = 仕事が終わった表示ウィンドウ（印の無い旧版の窓も拾う）
# 3) 印付きの窓の bash が先に死んで取り残された tail / sleep（親が PID 1）。これが残ると窓が閉じない
# 研究者の端末（ログインシェル -bash、VS Code の node 配下の bash、子に本物の処理があるもの）は触らない
# tail は「job が走っている間のログ表示」なので仕事中として扱う（2026-11-11 修正: 以前は暇とみなして bash だけを止め、tail -F が残って窓が永久に閉じなかった）
k=0; n=0
desc() { local p=$1 c; for c in $(pgrep -P $p); do echo $c; desc $c; done; }
for p in $(pgrep -x bash); do
  cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  marked=0; tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx 'SPICA_WATCH_WIN=1' && marked=1
  ppid=$(ps -o ppid= -p $p | tr -d ' ')
  case "$cmd" in "bash -c "*) wslspawn=1;; *) wslspawn=0;; esac
  [ "$ppid" = "1" ] || [ "$ppid" = "$(ps -o sid= -p $p | tr -d ' ')" ] || wslspawn=0
  [ $marked = 1 ] || [ $wslspawn = 1 ] || continue
  n=$((n+1))
  busy=0
  ds=$(desc $p)
  for c in $ds; do
    cn=$(ps -o comm= -p $c 2>/dev/null)
    case "$cn" in bash|sleep|printf|"") ;; *) busy=1;; esac
  done
  [ $busy = 0 ] || continue
  if [ $marked = 0 ] && [ -z "$(pgrep -P $p)" ]; then case "$cmd" in "bash -c "*) ;; *) continue;; esac; fi
  echo "close idle window bash pid=$p marked=$marked etimes=$(ps -o etimes= -p $p | tr -d ' ') cmd=${cmd:0:80}"
  for c in $ds; do kill $c 2>/dev/null; done        # 子孫（sleep など）を先に止める。残ると窓が閉じない
  kill -HUP $p 2>/dev/null && k=$((k+1))   # 窓の bash は HUP を受けると終了コード 0 で終わる（open_job_window の trap）。0 以外だとタブが残る
done
o=0
for p in $(pgrep -x tail; pgrep -x sleep); do
  [ "$(ps -o ppid= -p $p 2>/dev/null | tr -d ' ')" = "1" ] || continue
  tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx 'SPICA_WATCH_WIN=1' || continue
  echo "kill orphan pid=$p cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-80)"
  kill $p 2>/dev/null && o=$((o+1))
done
echo "candidates=$n closed=$k orphans=$o"
"""


def audit_windows(cfg, verbose=False):
    """pc_agent が開いた表示ウィンドウ（印 SPICA_WATCH_WIN=1 の bash）のうち、子プロセスを持たない = 何もしていない残骸を閉じる。
    Windows + launch_shell wsl のときだけ。研究者の端末（印なし）は触らない。研究者の指示 2026-11-09「たまに監査して使ってないなら消す」。"""
    if platform.system() != "Windows" or cfg.get("launch_shell") != "wsl" or shutil.which("wsl") is None:
        return
    try:
        # スクリプトは標準入力で渡す。wsl.exe の引数に複数行のスクリプトを渡すと引数の解釈で壊れ、何も閉じずに黙って終わっていた（PC1 で 2026-11-11 に判明）
        # バイト列で渡す（text=True だと Windows が改行を CRLF に変え、bash が $'\\r': command not found で落ちる。checkout で CRLF になった場合に備えて \\r も落とす。PC1 で 2026-11-11 に判明）
        script = AUDIT_SNIPPET.replace("\r", "").encode("utf-8")
        p = subprocess.run([shutil.which("wsl"), "--", "bash", "-s"], input=script, capture_output=True, timeout=60)
        out = (p.stdout or b"").decode("utf-8", "replace").replace("\r", "").strip()
        err = (p.stderr or b"").decode("utf-8", "replace").strip()
        if p.returncode != 0 or "candidates=" not in out:
            print(f"[watch] ウィンドウの監査が動いていません（終了コード {p.returncode}）: {err[-400:]}", flush=True)
        if out and (verbose or not out.endswith("closed=0 orphans=0")):
            print(f"[watch] ウィンドウの監査:\n{out}", flush=True)
    except (subprocess.SubprocessError, OSError) as e:
        print(f"[watch] ウィンドウの監査に失敗（続行）: {e}", flush=True)


def self_reload_if_updated(started_mtime):
    """watch/pc_agent.py が更新されていたら、文法を確かめてから自分を同じ引数で再実行する（研究者が agent を立ち上げ直さなくてよいように）。
    job の状態は data リポジトリの state に入っているので失われない。"""
    me = Path(__file__).resolve()
    try:
        mtime = me.stat().st_mtime
    except OSError:
        return
    if mtime == started_mtime:
        return
    import py_compile
    try:
        py_compile.compile(str(me), doraise=True)
    except py_compile.PyCompileError as e:
        print(f"[watch] pc_agent.py が更新されたが文法エラーなので再読み込みしない: {e}", flush=True)
        return
    print(f"[watch] pc_agent.py が更新されたので再読み込みします（{now_iso()}）", flush=True)
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, str(me)] + sys.argv[1:])

def loop(cfg):
    repo = DataRepo(cfg["data_dir"], need(shared_config(), "data_branch", "watch/config.json"))
    if cfg["discord"]:
        discord_token()   # 投稿する設定ならトークンが無いと始めない
    print(f"[watch] {cfg['machine']} のエージェントを開始（依頼の確認 {REQUEST_POLL_S} 秒ごと、数値の送信 {cfg['interval_s']} 秒ごと）", flush=True)
    last_export = 0.0
    last_audit = time.time()
    started_mtime = Path(__file__).resolve().stat().st_mtime
    while True:
        try:
            self_reload_if_updated(started_mtime)
            repo.pull()
            if time.time() - last_export >= cfg["interval_s"]:
                last_export = time.time()   # 書き出しが失敗しても毎分やり直さない
                data = export(cfg)
                changed = write_status(repo, cfg, data)
                job_progress(repo, cfg)
                repo.commit_push(f"watch: {cfg['machine']} status ({len(changed)} run)")
                hard_stops(repo, cfg, data)
                repo.commit_push(f"watch: {cfg['machine']} autostop")
            n_resp = len(list((repo.path / "responses").glob("*.md")))
            handle_requests(repo, cfg)
            check_jobs(repo, cfg)
            if len(list((repo.path / "responses").glob("*.md"))) != n_resp:
                last_audit = 0.0   # 依頼や job が 1 つ片付いた直後は、すぐに 1 回監査する（残った窓を次の 5 分まで待たせない）
            if time.time() - last_audit >= WINDOW_AUDIT_S:
                last_audit = time.time()
                audit_windows(cfg)
        except Exception:
            print(f"[watch] {now_iso()} ループでエラー（続行）:\n{traceback.format_exc()}", flush=True)
        time.sleep(REQUEST_POLL_S)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("loop")
    sub.add_parser("export")
    sub.add_parser("running")
    sub.add_parser("audit")   # 表示ウィンドウの監査を 1 回だけかける（溜まった窓を今すぐ閉じる）
    sub.add_parser("jobs")
    s = sub.add_parser("stop")
    s.add_argument("run", help="run 名（status から一意に決まるとき）か、コンテナ内の run ディレクトリ")
    s = sub.add_parser("launch")
    s.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    try:
        cfg = load_cfg()
        if a.cmd == "loop":
            loop(cfg)
        elif a.cmd == "export":
            print(json.dumps(export(cfg), ensure_ascii=False, indent=1)[:20000])
        elif a.cmd == "jobs":
            repo = DataRepo(cfg["data_dir"], need(shared_config(), "data_branch", "watch/config.json"))
            for rid, info in repo.read_state("jobs").items():
                print(rid, info["started"], info["command"])
        elif a.cmd == "audit":
            audit_windows(cfg, verbose=True)
        elif a.cmd == "running":
            for pid, cmd in running(cfg):
                print(pid, cmd)
        elif a.cmd == "stop":
            print(f"{stop(cfg, resolve_run(cfg['data_dir'], cfg, a.run))} プロセスを止めました")
        elif a.cmd == "launch":
            cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
            print(launch(cfg, cmd))
    except WatchError as e:
        sys.exit(f"[watch] {e}")


if __name__ == "__main__":
    main()
