"""train-watch の CSV 用 exporter（runner wsl_venv のプロジェクト。ホストの python3 + stdlib で動く）。

Docker を使わないプロジェクト（subaru = MRI2026 のベースライン）は、学習の記録を TensorBoard ではなく
<workdir>/outputs/<run>/log.csv（エポックごとに 1 行）に書く。それを exporter.py と同じ形（status/<machine>/<run>.json）にする。

- run = outputs/ の下で config.json を持つディレクトリ（名前は 年月日_時分秒）
- 学習中 = その PC で学習プロセスが動いていて、かつ一番新しい run であること（学習は同時に 1 つだけ。pc_agent の launch がそうする）
- 学習中でなく、log.csv も直近 active_min 分以内に更新されていない run は出さない
- log.csv の数値の列（loss, val_C, WT, TC, ET, seconds）を tag にする。step = epoch
- summarize() と jnum() は exporter.py と同じ計算（exporter.py はコンテナに標準入力で流し込むので import できない。直すときは両方を直す）
"""
import csv
import json
import math
import time
from pathlib import Path

MAX_SERIES = 100   # 間引いた系列の最大点数（exporter.py と同じ）
CONFIG_MAX = 20000


def jnum(x):
    """JSON に NaN / Inf を書かない（文字列にする）。exporter.py と同じ。"""
    if x is None:
        return None
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return round(x, 6)


def summarize(points):
    """points = [[step, wall, value], ...]。exporter.py の summarize() と同じ計算。"""
    seq = []
    for s, w, v in sorted(points, key=lambda p: p[1]):
        while seq and seq[-1][0] >= s:
            seq.pop()
        seq.append((s, w, v))
    last_wall = seq[-1][1]
    pts = [(s, v) for s, _, v in seq]
    vals = [v for _, v in pts]
    fin = [(s, v) for s, v in pts if math.isfinite(v)]
    last5 = [v for _, v in fin[-5:]]
    slope = None
    tail = fin[-20:]
    if len(tail) >= 3 and tail[-1][0] != tail[0][0]:
        n = len(tail)
        ms = sum(s for s, _ in tail) / n
        mv = sum(v for _, v in tail) / n
        den = sum((s - ms) ** 2 for s, _ in tail)
        slope = sum((s - ms) * (v - mv) for s, v in tail) / den * 1000 if den else None   # 1000 step あたり
    idx = sorted(set([round(i * (len(pts) - 1) / (MAX_SERIES - 1)) for i in range(MAX_SERIES)])) if len(pts) > MAX_SERIES else range(len(pts))
    return {
        "n": len(pts),
        "last_step": pts[-1][0],
        "last_wall": round(last_wall, 3),
        "last": jnum(vals[-1]),
        "min": jnum(min(v for _, v in fin)) if fin else None,
        "max": jnum(max(v for _, v in fin)) if fin else None,
        "mean_last5": jnum(sum(last5) / len(last5)) if last5 else None,
        "slope_per_1k_steps": jnum(slope),
        "nonfinite": sum(1 for v in vals if not math.isfinite(v)),
        "series": [[pts[i][0], jnum(pts[i][1])] for i in idx],
    }


def read_rows(path):
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def export(machine, out_root, run_dir_prefix, training_alive, active_min):
    """out_root = ホストから見た outputs/（Windows のパス）。run_dir_prefix = 学習の環境（WSL）から見た outputs/ のパス。
    training_alive = その PC でこのプロジェクトの学習プロセスが動いているか。"""
    out_root = Path(out_root)
    now = time.time()
    res = {"machine": machine, "runs": [], "container": "wsl"}
    if not out_root.is_dir():
        return res
    run_dirs = sorted(d for d in out_root.iterdir() if d.is_dir() and (d / "config.json").is_file())
    finals = {r.get("run"): r for r in read_rows(out_root / "runs.csv")}   # 学習が最後まで終わった run の 1 行
    for d in run_dirs:
        log = d / "log.csv"
        newest = max(f.stat().st_mtime for f in (log, d / "config.json") if f.is_file())
        alive = training_alive and d == run_dirs[-1]
        if not alive and now - newest > active_min * 60:
            continue
        rows = read_rows(log)
        tags = {}
        wall_last = log.stat().st_mtime if log.is_file() else newest
        for i, row in enumerate(rows):
            step = to_float(row.get("epoch"))
            if step is None:
                continue
            wall = wall_last - (len(rows) - 1 - i)   # log.csv は行ごとの時刻を持たないので、書いた順が分かるだけの値にする
            for k, v in row.items():
                x = to_float(v)
                if k == "epoch" or x is None:
                    continue
                tags.setdefault(k, []).append([int(step), wall, x])
        summary = {t: summarize(p) for t, p in sorted(tags.items())}
        res["runs"].append({
            "root_key": "outputs",
            "run": d.name,
            "run_dir": f"{run_dir_prefix.rstrip('/')}/{d.name}",
            "alive": alive,
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(newest)),
            "hard_stop": [f"{t}: {s['last']}" for t, s in summary.items() if s["nonfinite"] and isinstance(s["last"], str)],
            "tags": summary,
            "launch_yaml": (d / "config.json").read_text(encoding="utf-8", errors="replace")[:CONFIG_MAX],
            "final": finals.get(d.name),   # runs.csv の行（終わっていなければ None）。val_C は一番よかったエポックの重みでの値
        })
    return res


if __name__ == "__main__":   # 確認用: python3 csv_exporter.py <outputs> [active_min]
    import sys
    print(json.dumps(export("local", sys.argv[1], sys.argv[1], False, float(sys.argv[2]) if len(sys.argv) > 2 else 1e9),
                     ensure_ascii=False, indent=1)[:20000])
