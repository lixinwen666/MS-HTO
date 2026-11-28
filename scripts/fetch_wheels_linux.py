#!/usr/bin/env python3
"""在 Linux 侧直接下载 torch + CUDA 运行时的 wheelhouse（适用于 pypi.org 被墙、国内镜像可用的机器）.

EDA1 实测结论（2026-11）：``pypi.org`` 与 ``zenodo.org`` 返回 403，但
``mirrors.aliyun.com`` / ``download.pytorch.org`` 可访问；且同一 URL 下
curl（HTTP/2）约 2.5 MB/s，而 Python urllib（HTTP/1.1）仅 0.08 MB/s，
所以本脚本用 ``curl`` 子进程并行下载。

用法::

    python3 scripts/fetch_wheels_linux.py                     # 下载到 ./wheels
    python3 scripts/fetch_wheels_linux.py --dest /data/wheels --workers 6
    python3 scripts/fetch_wheels_linux.py --torch-version 2.5.1 --cuda cu124

依赖版本从 torch wheel 自身的 METADATA 里解析，因此换 torch 版本无需改脚本。
下载完成后可用 ``bash scripts/install_offline.sh`` 离线安装。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import email
import html
import os
import re
import subprocess
import sys
import time
import urllib.parse
import zipfile

PYPI = "https://mirrors.aliyun.com/pypi/simple"
PYTORCH = "https://download.pytorch.org/whl"
# 这些标签的 wheel 与 EDA1（linux x86_64）不兼容；漏掉 armv7l 会误选到 ARM 包
BAD_TAGS = ("aarch64", "armv7l", "arm64", "win32", "win_amd64", "macosx",
            "musllinux", "i686", "ppc64", "ppc64le", "s390x", "riscv64")
PY = sys.version_info[:2]


_PAGE_CACHE: dict[str, bytes] = {}


def fetch(url: str, timeout: int = 60) -> bytes:
    """拉取索引页。用 curl 而非 urllib：EDA1 上 urllib(HTTP/1.1) 只有 ~80 kB/s。"""
    if url in _PAGE_CACHE:
        return _PAGE_CACHE[url]
    proc = subprocess.run(
        ["curl", "-sS", "-L", "--retry", "3", "--max-time", str(timeout), url],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"curl 取索引失败({proc.returncode}): {url} "
                           f"{proc.stderr.decode('utf-8', 'replace').strip()[:160]}")
    _PAGE_CACHE[url] = proc.stdout
    return proc.stdout


def download(url: str, dest: str) -> float:
    """用 curl 下载单个文件，返回 MB/s。"""
    tmp = dest + ".part"
    t0 = time.time()
    proc = subprocess.run(
        ["curl", "-sS", "-L", "--retry", "5", "--retry-delay", "2",
         "--connect-timeout", "20", "-o", tmp, url],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"curl 退出码 {proc.returncode}: {proc.stderr.strip()[:200]}")
    if os.path.getsize(tmp) < 1024:
        os.remove(tmp)
        raise RuntimeError("下载内容过小，疑似 404/空文件")
    os.rename(tmp, dest)
    return os.path.getsize(dest) / max(time.time() - t0, 1e-6) / 1048576


def version_key(text: str):
    return tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[.\-+]", text))


def norm(pkg: str) -> str:
    """PEP 503 规范化包名（大小写、下划线/点/连字符等价）。"""
    return re.sub(r"[-_.]+", "-", pkg).lower()


def python_ok(spec: str) -> bool:
    """判断 Requires-Python 是否覆盖当前解释器。"""
    if not spec:
        return True
    for part in spec.split(","):
        m = re.match(r"\s*(>=|<=|==|!=|>|<)\s*(\d+)(?:\.(\d+))?", part.strip())
        if not m:
            continue
        op, ver = m.group(1), (int(m.group(2)), int(m.group(3) or 0))
        if op == ">=" and PY < ver:
            return False
        if op == ">" and PY <= ver:
            return False
        if op == "<=" and PY > ver:
            return False
        if op == "<" and PY >= ver:
            return False
        if op == "==" and PY != ver:
            return False
        if op == "!=" and PY == ver:
            return False
    return True


def pick_from_pypi(pkg: str, version: str | None) -> tuple[str, str, str]:
    """在 PyPI 镜像里挑选兼容当前平台/解释器的 wheel，返回 (版本, 文件名, URL)。"""
    page = fetch(f"{PYPI}/{pkg}/").decode("utf-8", "replace")
    prefix = pkg.replace("-", "_")
    cands = []
    for attrs, text in re.findall(r"<a\s+([^>]*)>([^<]*)</a>", page):
        href = re.search(r'href="([^"]+)"', attrs)
        if not href:
            continue
        href = html.unescape(href.group(1)).split("#")[0]
        fname = (text.strip() or href.rsplit("/", 1)[-1]).split("#")[0]
        low = fname.lower()
        if not low.endswith(".whl") or not low.startswith(prefix + "-"):
            continue
        if any(t in low for t in BAD_TAGS):
            continue
        ver = fname[len(prefix) + 1:].split("-")[0]
        if version and ver != version:
            continue
        # 新版索引带 data-requires-python，可据此排掉要 Python>=3.11 的新包
        req = re.search(r'data-requires-python="([^"]*)"', attrs)
        if req and not python_ok(html.unescape(req.group(1))):
            continue
        if "py3-none-any" in low:
            pref = 0
        elif "cp310" in low and "x86_64" in low and "manylinux" in low:
            pref = 1
        elif "py3-none-manylinux" in low and "x86_64" in low:
            pref = 2
        else:
            continue
        cands.append((pref, version_key(ver), ver, href, fname))
    if not cands:
        raise RuntimeError(f"{pkg}=={version}: 镜像中未找到兼容 wheel")
    best_pref = min(c[0] for c in cands)
    _, _, ver, href, fname = max((c for c in cands if c[0] == best_pref), key=lambda c: c[1])
    url = href if href.startswith("http") else urllib.parse.urljoin(f"{PYPI}/{pkg}/", href)
    return ver, fname, url


def torch_wheel_url(torch_version: str, cuda: str) -> str:
    page = fetch(f"{PYTORCH}/{cuda}/torch/").decode("utf-8", "replace")
    target = f"torch-{torch_version}+{cuda}-cp310-cp310-linux_x86_64.whl"
    hits = set()
    for href in re.findall(r'href="([^"]+\.whl[^"]*)"', page):
        href = href.split("#")[0]
        fname = urllib.parse.unquote(href.rsplit("/", 1)[-1])
        if fname == target:
            hits.add(href)
    if not hits:
        raise RuntimeError(f"{PYTORCH}/{cuda} 中没有 {target}")
    return urllib.parse.urljoin(f"{PYTORCH}/{cuda}/torch/", sorted(hits)[0])


def torch_requirements(wheel_path: str) -> list[tuple[str, str | None]]:
    """从 torch wheel 的 METADATA 解析运行期依赖（去掉 extras 与其它平台的条目）。"""
    with zipfile.ZipFile(wheel_path) as zf:
        meta = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
        msg = email.message_from_bytes(zf.read(meta))
    wanted: list[tuple[str, str | None]] = []
    for raw in msg.get_all("Requires-Dist") or []:
        requirement, _, marker = raw.partition(";")
        marker = marker.strip().lower()
        if "extra ==" in marker or "win32" in marker or "darwin" in marker or "aarch64" in marker:
            continue
        # 形如 python_version < "3.9" / python_version >= "3.12"
        py_marker = re.search(r'python_version\s*(>=|<=|==|!=|>|<)\s*"([\d.]+)"', marker)
        if py_marker and not python_ok(f"{py_marker.group(1)}{py_marker.group(2)}"):
            continue
        if marker and not py_marker and "python_version" in marker:
            continue  # 其它无法判定的 python_version 组合，保守跳过
        m = re.match(r"([A-Za-z0-9_.\-]+)\s*(?:\((==|>=|>|<=|<)?\s*([\w.\-]+)\))?",
                     requirement.strip())
        if not m:
            continue
        pkg, op, ver = m.group(1), m.group(2), m.group(3)
        wanted.append((pkg, ver if op == "==" else None))
    return wanted





def main() -> int:
    ap = argparse.ArgumentParser(description="并行下载 torch + CUDA wheelhouse（Linux）")
    ap.add_argument("--dest", default="wheels", help="wheel 输出目录（默认 ./wheels）")
    ap.add_argument("--torch-version", default="2.5.1")
    ap.add_argument("--cuda", default="cu124", help="cu124 / cu121 / cu118 / cpu")
    ap.add_argument("--workers", type=int, default=6, help="并发下载数")
    ap.add_argument("--force", action="store_true", help="已存在的 wheel 也重新下载")
    ap.add_argument("--requirements", default="", metavar="FILE",
                    help="额外固定版本的包清单（如 requirements-lock.txt），torch 行会被忽略")
    ap.add_argument("--no-bootstrap", action="store_true",
                    help="不下载 pip/setuptools/wheel（install_offline.sh 需要它们）")
    args = ap.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    failures: list[str] = []

    torch_url = torch_wheel_url(args.torch_version, args.cuda)
    torch_name = urllib.parse.unquote(torch_url.rsplit("/", 1)[-1])
    torch_path = os.path.join(args.dest, torch_name)
    print(f"torch: {torch_name}")
    if args.force or not os.path.exists(torch_path):
        print(f"  下载 {download(torch_url, torch_path):.2f} MB/s")
    else:
        print(f"  已存在，跳过下载 ({os.path.getsize(torch_path)/1048576:.1f} MiB)")

    deps = torch_requirements(torch_path)

    # 3) pip/setuptools/wheel 引导包 + lock 文件里固定版本的依赖；pins 优先于 torch 的松散约束
    extra_pins: list[tuple[str, str | None]] = []
    if not args.no_bootstrap:
        extra_pins += [("pip", None), ("setuptools", None), ("wheel", None)]
    if args.requirements:
        with open(args.requirements, encoding="utf-8") as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                m = re.match(r"([A-Za-z0-9_.\-]+)\s*==\s*([\w.\-]+)$", line)
                if not m or m.group(1).lower() == "torch":
                    continue
                extra_pins.append((m.group(1), m.group(2)))
    pins = {norm(pkg): ver for pkg, ver in extra_pins if ver}
    ordered = extra_pins + [(pkg, pins.get(norm(pkg), ver)) for pkg, ver in deps]

    # 目录里已有的 wheel 按 “包名+版本” 去重，避免同版本不同 tag 重复下载
    present: dict[tuple[str, str], int] = {}
    for f in sorted(os.listdir(args.dest)):
        if f.endswith(".whl"):
            base = f[:-4].split("-")
            if len(base) >= 2:
                present[(norm(base[0]), base[1])] = os.path.getsize(os.path.join(args.dest, f))

    print(f"待解析 {len(ordered)} 项（含 torch 依赖 {len(deps)} 个），逐个查镜像索引…")
    todo: dict[str, tuple[str, str]] = {}
    seen: set[tuple[str, str]] = set()
    for pkg, ver in ordered:
        try:
            resolved, fname, url = pick_from_pypi(pkg, ver)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {pkg}=={ver}: {exc}", flush=True)
            failures.append(f"{pkg}=={ver}")
            continue
        key = (norm(pkg), resolved)
        if key in seen:
            continue
        seen.add(key)
        todo[fname] = (f"{pkg}=={resolved}", url)

    def job(item):
        fname, (label, url) = item
        pkg, _, ver = label.partition("==")
        size = present.get((norm(pkg), ver))
        if not args.force and size:
            return f"{label}: 已存在 ({size/1048576:.1f} MiB)"
        return f"{label}: {download(url, os.path.join(args.dest, fname)):.2f} MB/s"


    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(job, it): it[1][0] for it in todo.items()}
        for fut in cf.as_completed(futures):
            try:
                print("  " + fut.result(), flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  FAIL {futures[fut]}: {exc}", flush=True)
                failures.append(futures[fut])

    wheels = [f for f in os.listdir(args.dest) if f.endswith(".whl")]
    total = sum(os.path.getsize(os.path.join(args.dest, f)) for f in wheels) / 1024 ** 3
    print(f"\n完成：{len(wheels)} 个 wheel，共 {total:.2f} GiB，耗时 {time.time()-t0:.0f}s")
    if failures:
        print("失败项：\n  " + "\n  ".join(failures))
        return 1
    print("下一步：bash scripts/install_offline.sh --wheelhouse " + args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
