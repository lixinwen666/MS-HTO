#!/usr/bin/env python3
"""从 hf-mirror.com 下载 IC-ThermBench S2–S5 数据（EDA1 无法访问 Google Drive / Zenodo 时可用）。

上游把数据放在 Google Drive 与 HuggingFace；EDA1 到 Google 不通、zenodo 只是引用 DOI，
但国内镜像 hf-mirror.com 可直连，因此本脚本按 ``<mirror>/datasets/<repo>/resolve/main/<file>``
下载，并只用标准库 + ``curl``。

    python3 scripts/fetch_dataset_hf.py --scope level2            # 下到 train_data/s2
    python3 scripts/fetch_dataset_hf.py --scope level3 level5     # 可一次下多个
    python3 scripts/fetch_dataset_hf.py --all --dest /data/ictb    # 全量（约 4.4 GB）

踩坑记录（实测）：闭合区间 ``-r a-b`` 恰好结束在文件末尾时，hf-mirror 的 CDN 会挂住不返回
任何字节；把最后一段改成开放区间 ``-r a-`` 才能正常收尾。脚本已按此处理，并按段做断点续传。
另一个坑：``manifest.json`` 这类小文件（< 4 MiB）CDN 会**忽略 Range**，每段都返回整个文件，
多段并发写 ``.part*`` 会让 part 按重试次数膨胀而永远等不到期望长度；因此小文件改走整文件下载。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("level2", "level3", "level4", "level5")
DEFAULT_REPO = "day3/IC-ThermBench-S2-S5"
DEFAULT_MIRROR = "https://hf-mirror.com"
# 小于该体积的文件不分段：CDN 对小文件会忽略 Range（见 download_single 注释）
SMALL_FILE_BYTES = 4 << 20


def _curl(args: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["curl", "-sL", "--max-time", "120", *args],
                          capture_output=True, check=False)


def remote_size(url: str) -> int:
    """用 HEAD 取 Content-Length（跟随重定向，取最后一次出现的那条）。"""
    proc = _curl(["-I", url])
    sizes = [
        line.split(b":", 1)[1].strip()
        for line in proc.stdout.splitlines()
        if line.lower().startswith(b"content-length:")
    ]
    if not sizes:
        raise RuntimeError(f"无法取得 Content-Length: {url}")
    return int(sizes[-1])


def fetch_chunk(url: str, path: Path, rng: str, expected: int, attempts: int = 30) -> None:
    for attempt in range(1, attempts + 1):
        have = path.stat().st_size if path.exists() else 0
        if have == expected:
            return
        if have > expected:
            path.unlink()
        with path.open("ab") as fh:
            subprocess.run(["curl", "-sL", "--max-time", "2400", "-r", rng, url],
                           stdout=fh, stderr=subprocess.DEVNULL, check=False)
        have = path.stat().st_size if path.exists() else 0
        if have == expected:
            return
        print(f"    重试 {path.name}（{have}/{expected} B）", flush=True)
        time.sleep(min(5 * attempt, 30))
    raise RuntimeError(f"{path.name} 未能下完: {have}/{expected}")


def download_single(url: str, dest: Path) -> None:
    """整文件下载（用于 manifest.json 这类小文件）。

    实测：小文件上 hf-mirror 的 CDN 会**忽略 Range**，每段都返回整个文件；
    多段并发写 ``.part*`` 会让每个 part 按重试次数膨胀（如 42363 B 的文件涨到 169450 B），
    永远等不到期望长度而卡死。小文件因此不走分段，直接整文件拉取并按 Content-Length 校验。
    """
    total = remote_size(url)
    if dest.exists() and dest.stat().st_size == total:
        print(f"  {dest.name}: 已存在 ({total} B)，跳过")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        dest.unlink(missing_ok=True)
        subprocess.run(["curl", "-sL", "--max-time", "300", "-o", str(dest), url], check=False)
        size = dest.stat().st_size if dest.exists() else 0
        if size == total:
            print(f"  {dest.name}: 完成 ({size} B)", flush=True)
            return
        print(f"    重试 {dest.name}（{size}/{total} B）", flush=True)
        time.sleep(min(5 * attempt, 15))
    raise RuntimeError(f"{dest.name} 下载不完整: {size}/{total} B")


def download(url: str, dest: Path, chunks: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = remote_size(url)
    if dest.exists() and dest.stat().st_size == total:
        print(f"  {dest.name}: 已存在 ({total / 1048576:.0f} MiB)，跳过")
        return
    if total <= SMALL_FILE_BYTES or chunks <= 1:
        download_single(url, dest)
        return
    span = (total + chunks - 1) // chunks
    parts = []
    for i in range(chunks):
        start = i * span
        end = min(start + span - 1, total - 1)
        if start > end:
            break
        # 尾段用开放区间，避免 CDN 挂住（见模块 docstring）
        rng = f"{start}-" if end == total - 1 else f"{start}-{end}"
        parts.append((Path(f"{dest}.part{i}"), rng, end - start + 1))
    print(f"  {dest.name}: {total / 1048576:.0f} MiB / {len(parts)} 段 → {dest}")
    with ThreadPoolExecutor(max_workers=len(parts)) as pool:
        futures = [pool.submit(fetch_chunk, url, p, r, n) for p, r, n in parts]
        while any(not f.done() for f in futures):
            done = sum(p.stat().st_size for p, _, _ in parts if p.exists())
            print(f"    {done / total * 100:5.1f}%  {done / 1048576:.0f}/{total / 1048576:.0f} MiB",
                  flush=True)
            time.sleep(10)
        for f in futures:
            f.result()
    with dest.open("wb") as out:
        for part, _, _ in parts:
            with part.open("rb") as src:
                while chunk := src.read(8 << 20):
                    out.write(chunk)
            part.unlink()
    size = dest.stat().st_size
    if size != total:
        raise SystemExit(f"{dest}: 大小不符 {size} != {total}")
    print(f"  {dest.name}: 完成 ({size} B)")


def scope_dest(scope: str, dest: str | None) -> Path:
    if dest:
        return Path(dest).expanduser()
    return PROJECT_ROOT / "train_data" / f"s{scope.removeprefix('level')}"


def main() -> int:
    parser = argparse.ArgumentParser(description="经 hf-mirror 下载 IC-ThermBench 数据")
    parser.add_argument("--scope", nargs="+", choices=SCOPES,
                        help="要下载的层级；默认仅 level2（S2）")
    parser.add_argument("--all", action="store_true", help="等价于 --scope level2 level3 level4 level5")
    parser.add_argument("--dest", help="目标目录（仅对单个 scope 有效）；默认 train_data/s<N>")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"HuggingFace 仓库（默认 {DEFAULT_REPO}）")
    parser.add_argument("--mirror", default=DEFAULT_MIRROR, help=f"镜像站点（默认 {DEFAULT_MIRROR}）")
    parser.add_argument("--chunks", type=int, default=4, help="每个文件的并发分段数（默认 4）")
    args = parser.parse_args()

    scopes = SCOPES if args.all else (args.scope or ("level2",))
    if args.dest and len(scopes) > 1:
        parser.error("--dest 只能配合单个 --scope 使用")

    base = f"{args.mirror.rstrip('/')}/datasets/{args.repo}/resolve/main"
    for scope in scopes:
        root = scope_dest(scope, args.dest) / f"{scope}_steady"
        print(f"[{scope}] → {root}")
        names = ["input.mat", "output.mat"]
        if scope == "level5":
            names.append("manifest.json")
        for name in names:
            download(f"{base}/{scope}_steady/{name}", root / name, args.chunks)
    print("完成。下一步: ms-hto train --data-root <目录> --scope <层级>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
