"""
shm_io.py  —  /dev/shm 二进制格式读写

头部格式（变长，所有字段 uint32 小端）：
  [ndim] [shape_0] ... [shape_{ndim-1}] [dtype_code]
  = 4 + 4*ndim + 4 字节

所有元数据在 Python 侧已知，WL 侧直接 Skip 跳过头部，无需重新解析。
"""

import os
import struct
import numpy as np
from wolframclient.language import wlexpr

SHM_DIR = "/dev/shm"

# dtype_code → (numpy dtype, WL BinaryReadList 类型字符串)
# 类型字符串全部对齐官方 BinaryRead 支持的名称：
#   Integer8/16/32/64, UnsignedInteger8/16/32, Real32/64, Complex64/128
_DTYPE_TABLE = {
    0: (np.float32,    "Real32"),
    1: (np.float64,    "Real64"),
    2: (np.uint8,      "UnsignedInteger8"),
    3: (np.uint16,     "UnsignedInteger16"),
    4: (np.int32,      "Integer32"),
    5: (np.int64,      "Integer64"),
    6: (np.complex64,  "Complex64"),       # IEEE 单精度复数（2×float32）
    7: (np.complex128, "Complex128"),      # IEEE 双精度复数（2×float64）
    8: (np.int8,       "Integer8"),
    9: (np.int16,      "Integer16"),
    10:(np.uint32,     "UnsignedInteger32"),
}

# numpy dtype → code（写入时查表）
DTYPE_TO_CODE = {np.dtype(v[0]): k for k, v in _DTYPE_TABLE.items()}

# 没有直接对应 WL BinaryRead 类型、需要在写入前无损提升的 dtype。
# 提升只改内存表示，不改变 SHM 头部布局与磁盘格式：
#   bool    -> uint8   （字节 0/1 完全相同；WL 按 UnsignedInteger8 读取）
#   float16 -> float32 （WL 无 half 类型；按 Real32 读取，无需新增类型）
_DTYPE_PROMOTION = {
    np.dtype(np.bool_):   np.uint8,
    np.dtype(np.float16): np.float32,
}


def _promote_dtype(arr: np.ndarray) -> np.ndarray:
    """把 bool/float16 提升为可直接写入 SHM 的 dtype，其余原样返回。

    bool -> uint8, float16 -> float32。头部格式不变，仅升级内存 dtype。
    """
    target = _DTYPE_PROMOTION.get(arr.dtype)
    if target is not None:
        return arr.astype(target)
    return arr


def write_array(arr: np.ndarray, name: str, shm_dir: str = SHM_DIR) -> str:
    """将 ndarray 写入 /dev/shm/name，返回完整路径。

    - 自动确保 C 连续（非 C 连续时复制一份，GB 级数据请提前 ascontiguousarray）
    - tofile() 是 C 层写入，不经过 Python heap
    - bool -> uint8、float16 -> float32 在此处自动提升，磁盘格式与头部不变
    """
    # 提升无直接 WL 类型的 dtype（bool->uint8, float16->float32）
    arr = _promote_dtype(arr)

    dtype_code = DTYPE_TO_CODE.get(arr.dtype)
    if dtype_code is None:
        raise TypeError(
            f"不支持的 dtype: {arr.dtype}。"
            f"支持: {[str(np.dtype(v[0])) for v in _DTYPE_TABLE.values()]}"
        )

    ndim = arr.ndim
    # struct 格式: ndim 个 shape 值 + 1 个 dtype_code，全部 uint32 小端
    header = struct.pack(f"<{'I' * (ndim + 2)}", ndim, *arr.shape, dtype_code)

    path = os.path.join(shm_dir, name)
    arr_c = np.ascontiguousarray(arr)
    with open(path, "wb") as f:
        f.write(header)
        arr_c.tofile(f)
    return path


def wl_read_expr(path: str, dtype_code: int, shape: tuple):
    """构建 WL Module 表达式，从 SHM 读取数组并重塑。

    所有元数据（路径、类型、形状、跳过字节数）在 Python 侧已知，
    生成的 WL 代码无需解析头部，直接 Skip + BinaryReadList。
    """
    _, wl_type = _DTYPE_TABLE[dtype_code]
    ndim = len(shape)
    total = 1
    for s in shape:
        total *= s

    # 头部字节数 = 4*(ndim+2)：ndim字段(4) + shape(4*ndim) + dtype(4)
    header_bytes = 4 * (ndim + 2)
    shape_wl = "{" + ", ".join(str(s) for s in shape) + "}"

    code = (
        f'Module[{{s, raw}}, '
        f's = OpenRead["{path}", BinaryFormat -> True]; '
        f'Skip[s, "Byte", {header_bytes}]; '
        f'raw = BinaryReadList[s, "{wl_type}", {total}]; '
        f'Close[s]; '
        f'ArrayReshape[raw, {shape_wl}]'
        f']'
    )
    return wlexpr(code)
