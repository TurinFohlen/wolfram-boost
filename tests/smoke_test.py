#!/usr/bin/env python3
"""
smoke_test.py  —  wolfram_boost 冒烟测试

测试：
  1. 小数组走 ZMQ（透传，行为与原 session 一致）
  2. 大数组走 SHM（自动路由，结果一致）
  3. 表达式中混合大小数组
  4. SHM 文件求值后自动清理
  5. 表达式嵌套（大数组作为子表达式参数）

dtype 扩展（均走 SHM）：
  6. int8      —— Dimensions / Total / Mean
  7. int16     —— Total
  8. uint32    —— Max / Min / Mean
  9. bool      —— 自动转 uint8，Total == numpy.sum(mask)
 10. float16   —— 自动升级 float32，Wolfram Mean ≈ numpy(float32)
 11. complex64 —— Total / Mean / Abs（类型名对齐官方 Complex64）
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from wolframclient.language import wl
from wolfram_boost import SHMWolframSession

KERNEL = "/opt/Wolfram/WolframEngine/14.3/Executables/WolframKernel"
LIB    = "/opt/Wolfram/WolframEngine/14.3/SystemFiles/Libraries/Linux-ARM64"
os.environ["LD_LIBRARY_PATH"] = LIB + ":" + os.environ.get("LD_LIBRARY_PATH", "")

def check(label, got, expected, tol=1e-6):
    diff = abs(float(got) - float(expected))
    ok = diff < tol
    print(f"  {'✅' if ok else '❌'} {label}: got={got:.8f} expected={expected:.8f} diff={diff:.2e}")
    return ok

def check_exact(label, got, expected):
    """整数精确比对（Total / Max / Min 等）。"""
    ok = int(got) == int(expected)
    print(f"  {'✅' if ok else '❌'} {label}: got={got} expected={expected}")
    return ok

def check_list(label, got, expected):
    """列表比对（Dimensions 等）。"""
    g = list(got)
    e = list(expected)
    ok = g == e
    print(f"  {'✅' if ok else '❌'} {label}: got={g} expected={e}")
    return ok

def to_complex(x):
    """把 Wolfram 返回的复数转为 Python complex。

    支持 Python complex/int/float，以及 Wolfram 的 Complex[re, im] 与
    Rational[num, den]（默认 consumer 会把复数反序列化为 WLFunction）。
    """
    if isinstance(x, complex):
        return x
    if isinstance(x, (int, float)):
        return complex(x)
    # Wolfram Complex[re, im] / Rational[num, den] -> WLFunction(head, ...)
    if hasattr(x, "head") and hasattr(x, "args"):
        head = str(getattr(x.head, "name", x.head))
        if head == "Complex" and len(x.args) == 2:
            re, im = x.args
            return complex(float(re), float(im))
        if head == "Rational" and len(x.args) == 2:
            num, den = x.args
            return complex(float(num) / float(den))
    if isinstance(x, (list, tuple)) and len(x) == 2:
        return complex(float(x[0]), float(x[1]))
    return complex(float(x))

def check_complex(label, got, expected, tol=1e-4):
    g = to_complex(got)
    e = complex(expected)
    diff = abs(g - e)
    ok = diff < tol
    print(f"  {'✅' if ok else '❌'} {label}: got={g} expected={e} diff={diff:.2e}")
    return ok

def main():
    print(f"Kernel: {KERNEL}")
    session = SHMWolframSession(kernel=KERNEL)
    all_ok = True

    # ── 测试 1：小数组（100×2，1.6KB < 20KB 阈值，走 ZMQ）
    print("\n[1] 小数组 ZMQ 路径")
    small = np.random.rand(100, 2).astype(np.float64)
    result = session.evaluate(wl.Mean(wl.Flatten(small)))
    expected = float(np.mean(small))
    all_ok &= check("Mean(Flatten(small))", result, expected)

    # ── 测试 2：大数组（10000×2，160KB > 20KB 阈值，走 SHM）
    print("\n[2] 大数组 SHM 路径")
    large = np.random.rand(10000, 2).astype(np.float64)
    result = session.evaluate(wl.Mean(wl.Flatten(large)))
    expected = float(np.mean(large))
    all_ok &= check("Mean(Flatten(large))", result, expected)

    # ── 测试 3：float32（另一种 dtype）
    print("\n[3] float32 数组")
    img = np.random.rand(1000, 1000).astype(np.float32)
    result = session.evaluate(wl.Mean(wl.Flatten(img)))
    expected = float(np.mean(img))
    all_ok &= check("Mean(Flatten(img_float32))", result, expected, tol=1e-4)

    # ── 测试 4：SHM 文件自动清理（求值后 /dev/shm 不应留有残留）
    print("\n[4] SHM 文件清理")
    import glob
    before = set(glob.glob(f"/dev/shm/wl_{id(session):x}_*.bin"))
    arr = np.random.rand(5000, 5000).astype(np.float32)
    session.evaluate(wl.Total(wl.Flatten(arr)))
    after = set(glob.glob(f"/dev/shm/wl_{id(session):x}_*.bin"))
    leaked = after - before
    ok = len(leaked) == 0
    print(f"  {'✅' if ok else '❌'} 残留文件数: {len(leaked)}")
    if leaked:
        for f in leaked:
            print(f"    泄漏: {f}")
    all_ok &= ok

    # ── 测试 5：表达式嵌套（大数组作为子表达式参数）
    print("\n[5] 嵌套表达式")
    a = np.random.rand(5000, 2).astype(np.float64)
    b = np.random.rand(5000, 2).astype(np.float64)
    # wl.Plus(a, b) 两个大数组都走 SHM
    result = session.evaluate(wl.Mean(wl.Flatten(wl.Plus(a, b))))
    expected = float(np.mean(a + b))
    all_ok &= check("Mean(Flatten(a + b))", result, expected)

    # ── 测试 6：int8（2D，走 SHM，Integer8）
    print("\n[6] int8 数组（2D，SHM）")
    i8 = np.random.randint(-128, 128, size=(500, 50), dtype=np.int8)
    result = session.evaluate(wl.Dimensions(i8))
    all_ok &= check_list("Dimensions", result, list(i8.shape))
    result = session.evaluate(wl.Total(wl.Flatten(i8)))
    all_ok &= check_exact("Total", result, int(np.sum(i8)))
    result = session.evaluate(wl.N(wl.Mean(wl.Flatten(i8))))   # N 避免返回有理数
    all_ok &= check("Mean", result, float(np.mean(i8)), tol=1e-6)

    # ── 测试 7：int16（走 SHM，Integer16）
    print("\n[7] int16 数组（SHM）")
    i16 = np.random.randint(-32768, 32768, size=15000, dtype=np.int16)
    result = session.evaluate(wl.Total(i16))
    all_ok &= check_exact("Total", result, int(np.sum(i16)))

    # ── 测试 8：uint32（走 SHM，UnsignedInteger32）
    print("\n[8] uint32 数组（SHM）")
    u32 = np.random.randint(0, 2**32, size=8000, dtype=np.uint32)
    result = session.evaluate(wl.Max(u32))
    all_ok &= check_exact("Max", result, int(np.max(u32)))
    result = session.evaluate(wl.Min(u32))
    all_ok &= check_exact("Min", result, int(np.min(u32)))
    result = session.evaluate(wl.N(wl.Mean(u32)))
    all_ok &= check("Mean", result, float(np.mean(u32)), tol=1e-6)

    # ── 测试 9：bool（自动转 uint8，走 SHM，UnsignedInteger8）
    print("\n[9] bool 数组（SHM，自动转 uint8）")
    mask = np.random.rand(30000) > 0.5
    result = session.evaluate(wl.Total(mask))
    all_ok &= check_exact("Total(bool)", result, int(np.sum(mask)))

    # ── 测试 10：float16（自动升级 float32，走 SHM，Real32）
    print("\n[10] float16 数组（自动升级 float32，SHM）")
    f16 = np.random.rand(15000).astype(np.float16)
    result = session.evaluate(wl.Mean(f16))
    expected = float(np.mean(f16.astype(np.float32)))
    all_ok &= check("Mean(float16->float32)", result, expected, tol=1e-4)

    # ── 测试 11：complex64（走 SHM，Complex64）
    # 期望用 complex128 累加，与 Wolfram 机器复数（Real64 分量）累加对齐
    print("\n[11] complex64 数组（SHM）")
    c64 = (np.random.rand(5000) + 1j * np.random.rand(5000)).astype(np.complex64)
    c128 = c64.astype(np.complex128)
    result = session.evaluate(wl.Total(c64))
    all_ok &= check_complex("Total", result, complex(np.sum(c128)), tol=1e-4)
    result = session.evaluate(wl.Mean(c64))
    all_ok &= check_complex("Mean", result, complex(np.mean(c128)), tol=1e-4)
    result = session.evaluate(wl.Total(wl.Abs(c64)))
    all_ok &= check("Total(Abs)", result, float(np.sum(np.abs(c128))), tol=1e-4)

    session.terminate()

    print(f"\n{'='*40}")
    print(f"{'🎉 全部通过' if all_ok else '❌ 有失败项'}")

if __name__ == "__main__":
    main()
