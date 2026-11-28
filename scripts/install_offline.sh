#!/usr/bin/env bash
# 在 EDA1 上用本地 wheelhouse 建立 .venv 并安装 MS-HTO（无需访问 pypi.org）。
#
# 用法:
#   bash scripts/install_offline.sh                      # 自动找 ./wheels 或 ~/wheels
#   bash scripts/install_offline.sh --wheelhouse /path/to/wheels
#   bash scripts/install_offline.sh --recreate           # 重建 .venv
#
# wheelhouse 由 scripts/fetch_wheels_linux.py 在 EDA1 本机生成（走国内镜像 + curl 并行下载）；
# 完全隔离的机器上用 Windows 端 scripts/fetch_wheels.ps1 生成后拷过来。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHEELHOUSE=""
VENV_DIR="$PROJECT_ROOT/.venv"
PYTHON_BIN="python3"
RECREATE=0

usage() {
    sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --wheelhouse) WHEELHOUSE="${2:?缺少目录参数}"; shift 2 ;;
        --venv) VENV_DIR="${2:?缺少目录参数}"; shift 2 ;;
        --python) PYTHON_BIN="${2:?缺少解释器参数}"; shift 2 ;;
        --recreate) RECREATE=1; shift ;;
        -h|--help) usage 0 ;;
        *) echo "未知参数: $1" >&2; usage 2 ;;
    esac
done

if [[ -z "$WHEELHOUSE" ]]; then
    for candidate in "$PROJECT_ROOT/wheels" "$HOME/wheels" "$HOME/Downloads/ms_hto_wheels"; do
        if [[ -d "$candidate" ]]; then WHEELHOUSE="$candidate"; break; fi
    done
fi
if [[ -z "$WHEELHOUSE" || ! -d "$WHEELHOUSE" ]]; then
    echo "error: 找不到 wheelhouse，请用 --wheelhouse 指定（内含 numpy/h5py/torch 等 .whl）" >&2
    exit 2
fi
WHEELHOUSE="$(cd "$WHEELHOUSE" && pwd)"

# 兼容 scp -r / 解压带来的多一层目录：当前目录没有 .whl 时下探一层子目录
if ! compgen -G "$WHEELHOUSE/*.whl" > /dev/null; then
    for sub in "$WHEELHOUSE"/*/; do
        if compgen -G "$sub*.whl" > /dev/null; then
            echo "wheelhouse 自动下探: ${sub%/}"
            WHEELHOUSE="$(cd "${sub%/}" && pwd)"
            break
        fi
    done
fi

echo "项目目录 : $PROJECT_ROOT"
echo "wheelhouse: $WHEELHOUSE"
echo "venv     : $VENV_DIR"

# 1) 检查 wheelhouse 是否齐全
missing=()
for pattern in "pip-*.whl" "setuptools-*.whl" "wheel-*.whl" \
               "numpy-*.whl" "h5py-*.whl" "torch-*.whl" "pytest-*.whl"; do
    # shellcheck disable=SC2086
    if ! compgen -G "$WHEELHOUSE/$pattern" > /dev/null; then
        missing+=("$pattern")
    fi
done
if (( ${#missing[@]} )); then
    echo "error: wheelhouse 缺少: ${missing[*]}" >&2
    echo "       本机可联网（国内镜像）时运行: python3 scripts/fetch_wheels_linux.py --requirements requirements-lock.txt" >&2
    echo "       完全隔离时在 Windows 上运行 scripts/fetch_wheels.ps1 后重新上传。" >&2
    exit 2
fi
echo "wheel 数量: $(find "$WHEELHOUSE" -maxdepth 1 -name '*.whl' | wc -l)"

# 2) 创建 / 重建 venv
if (( RECREATE )) && [[ -d "$VENV_DIR" ]]; then
    echo "删除旧 venv: $VENV_DIR"
    rm -rf "$VENV_DIR"
fi
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
VENV_PY="$VENV_DIR/bin/python"
"$VENV_PY" - <<'PY'
import platform
import sys

print(f"venv python: {sys.version.split()[0]} / {platform.machine()}")
if sys.version_info[:2] != (3, 10):
    print("warning: wheel 是按 cp310 下载的，当前解释器版本不同可能无法安装")
PY

PIP=("$VENV_PY" -m pip)
OFFLINE=(--no-index --find-links "$WHEELHOUSE" --disable-pip-version-check)

# 3) 升级构建工具（系统自带 setuptools 59.6.0 不支持 src 布局与 PEP 660）
echo "== 安装 pip / setuptools / wheel =="
"${PIP[@]}" install "${OFFLINE[@]}" --upgrade pip setuptools wheel

# 4) 安装锁定版本的运行/测试依赖（numpy / h5py / torch / pytest 及传递依赖）
echo "== 安装 requirements-lock.txt =="
"${PIP[@]}" install "${OFFLINE[@]}" -r "$PROJECT_ROOT/requirements-lock.txt"

# 5) 以可编辑方式安装本项目（关闭构建隔离，避免联网拉 setuptools）
echo "== 安装 MS-HTO (editable) =="
( cd "$PROJECT_ROOT" && "${PIP[@]}" install "${OFFLINE[@]}" --no-build-isolation -e ".[test]" )

# 6) 自检：依赖版本、CUDA 可见性、前向冒烟
echo "== 自检 =="
"$VENV_PY" - <<'PY'
import h5py
import numpy
import torch

print(f"numpy {numpy.__version__} / h5py {h5py.__version__} / torch {torch.__version__}")
if torch.cuda.is_available():
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"cuda 可用，GPU {torch.cuda.device_count()} 块: {', '.join(names)}")
    device = "cuda"
else:
    print("warning: CUDA 不可用，将退回 CPU 训练（检查驱动或 wheel 是否装成了 +cpu）")
    device = "cpu"
open("/tmp/ms_hto_device", "w", encoding="utf-8").write(device)
PY
MS_HTO_BIN="$VENV_DIR/bin/ms-hto"
if [[ -x "$MS_HTO_BIN" ]]; then
    "$MS_HTO_BIN" smoke --device "$(cat /tmp/ms_hto_device)"
else
    "$VENV_PY" -m ms_hto.cli smoke --device "$(cat /tmp/ms_hto_device)"
fi

# 7) 若初始数据已就位，直接给出训练命令
DATA_DIR="$PROJECT_ROOT/train_data/s2"
if compgen -G "$DATA_DIR/*input*.mat" > /dev/null && compgen -G "$DATA_DIR/*output*.mat" > /dev/null; then
    echo
    echo "已检测到 S2 数据: $DATA_DIR"
    echo "训练命令:"
    echo "  $VENV_DIR/bin/ms-hto train --data-root $DATA_DIR --scope level2 \\"
    echo "      --output $PROJECT_ROOT/outputs/level2 --device auto"
else
    echo
    echo "提示: $DATA_DIR 下还没有 input*/output*.mat，先上传并整理数据："
    echo "  python3 $PROJECT_ROOT/scripts/prepare_dataset.py --zip <zip> --scope level2 --dest $DATA_DIR"
fi

echo
echo "完成。启用环境: source $VENV_DIR/bin/activate"
