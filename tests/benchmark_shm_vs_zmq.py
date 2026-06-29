#!/usr/bin/env python3
"""
Benchmark: /dev/shm 极限压力测试
覆盖从 1.6KB 到 500MB+ 的完整范围，找出 SHM 的带宽上限
"""

import os
import struct
import time
import statistics
import numpy as np
from wolframclient.evaluation import WolframLanguageSession
from wolframclient.language import wl, wlexpr

KERNEL_PATH = "/opt/Wolfram/WolframEngine/14.3/Executables/WolframKernel"
LIB_PATH = "/opt/Wolfram/WolframEngine/14.3/SystemFiles/Libraries/Linux-ARM64"
os.environ['LD_LIBRARY_PATH'] = LIB_PATH + ':' + os.environ.get('LD_LIBRARY_PATH', '')

WARMUP = 2
ROUNDS = 10           # 大数组减少轮数，避免时间过长
ROUNDS_SMALL = 20     # 小数组保持 20 轮
SHM_PATH = "/dev/shm/bench_data.bin"

# ── 完整测试谱：从小到 500MB+ ─────────────────────────────────
SIZES = [
    # (rows, cols, label, rounds)
    (100,       2, "tiny     (100×2,    1.6KB)  ", ROUNDS_SMALL),
    (2000,      2, "small    (2000×2,   32KB)  ", ROUNDS_SMALL),
    (10000,     2, "medium   (10000×2, 160KB)  ", ROUNDS_SMALL),
    (50000,     2, "large    (50000×2, 800KB)  ", ROUNDS),
    (1000,   1000, "1M       (1000²,    8MB)   ", ROUNDS),
    (2000,   2000, "4M       (2000²,   32MB)   ", ROUNDS),
    (5000,   2000, "10M      (5000×2000,80MB)  ", ROUNDS),
    (8000,   4000, "32M      (8000×4000,256MB) ", 5),
    (16000,  4000, "64M      (16000×4000,512MB)", 5),
]

def make_array(rows, cols):
    return np.random.rand(rows, cols).astype(np.float64)

# ── SHM 路径（复用文件，减少磁盘分配开销）────────────────────
def write_shm(arr):
    """写入共享内存，返回文件大小"""
    with open(SHM_PATH, "wb") as f:
        f.write(struct.pack("II", arr.shape[0], arr.shape[1]))
        f.write(arr.tobytes())
    return arr.nbytes + 8   # 数据 + 8 字节头部

WL_SHM = wlexpr('''
    Module[{stream, rows, cols, data},
        stream = OpenRead["/dev/shm/bench_data.bin", BinaryFormat -> True];
        rows = BinaryRead[stream, "Integer32"];
        cols = BinaryRead[stream, "Integer32"];
        data = BinaryReadList[stream, "Real64", rows * cols];
        Close[stream];
        Mean /@ Partition[data, cols]
    ]
''')

def bench_shm(session, arr, rounds):
    times = []
    file_size = arr.nbytes + 8
    for i in range(rounds):
        t0 = time.perf_counter()
        write_shm(arr)
        t_write = time.perf_counter()
        session.evaluate(WL_SHM)
        t_total = time.perf_counter()
        times.append((t_total - t0) * 1000)
        
        # 进度指示
        if i % max(1, rounds // 4) == 0:
            bw = file_size / (t_total - t0) / 1e6 if (t_total - t0) > 0 else 0
            print(f"\r    [{i}/{rounds}] {t_write-t0:5.1f}ms写 + {t_total-t_write:5.1f}ms读 = {t_total-t0:5.1f}ms ({bw:.0f} MB/s)", 
                  end="", flush=True)
    print("\r    " + " "*70, end="\r")  # 清除进度行
    return times, file_size

# ── ZMQ 路径 ─────────────────────────────────────────────────
def bench_zmq(session, arr, rounds):
    rows, cols = arr.shape
    times = []
    for i in range(rounds):
        flat = arr.flatten().tolist()
        expr = wl.Map(wl.Mean, wl.Partition(flat, cols))
        t0 = time.perf_counter()
        session.evaluate(expr)
        t_total = time.perf_counter()
        times.append((t_total - t0) * 1000)
        
        if i % max(1, rounds // 4) == 0:
            print(f"\r    [{i}/{rounds}] {t_total-t0:6.1f}ms", end="", flush=True)
    print("\r    " + " "*70, end="\r")
    return times

# ── 内存检查 ─────────────────────────────────────────────────
def check_memory(rows, cols):
    """估算所需内存，警告如果不够"""
    required = rows * cols * 8  # float64
    avail = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    if hasattr(os, 'sysconf'):
        try:
            avail = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        except:
            avail = 8 * 1024**3  # 假设 8GB
    
    print(f"    数组大小: {required/1024**2:.0f} MB | 可用内存: ~{avail/1024**3:.1f} GB")
    if required > avail * 0.7:
        print(f"    ⚠️  可用内存不足，可能触发交换或 OOM！")
        return False
    return True

# ── stats / fmt ────────────────────────────────────────────────
def stats(times):
    return dict(
        mean=statistics.mean(times),
        median=statistics.median(times),
        mn=min(times),
        mx=max(times),
        sd=statistics.stdev(times) if len(times) > 1 else 0,
    )

def fmt(s):
    return (f"mean={s['mean']:7.1f}ms  median={s['median']:7.1f}ms  "
            f"min={s['mn']:6.1f}ms  max={s['mx']:7.1f}ms  σ={s['sd']:5.1f}ms")

# ── main ───────────────────────────────────────────────────────
def main():
    print("═" * 80)
    print("  wolfram-shm 极限压力测试 — 从 1.6KB 到 500MB+")
    print("═" * 80)
    
    print("\n启动 WolframKernel session...")
    session = WolframLanguageSession(kernel=KERNEL_PATH)

    print(f"预热 {WARMUP} 轮...")
    wa = make_array(100, 2)
    for _ in range(WARMUP):
        write_shm(wa)
        session.evaluate(WL_SHM)
        session.evaluate(wl.Map(wl.Mean, wl.Partition(wa.flatten().tolist(), 2)))

    print(f"\n{'='*80}")
    print(f"开始正式测试")
    print(f"{'='*80}\n")

    summary = []
    estimated_total = sum(r for _, _, _, r in SIZES) * 2  # SHM + ZMQ
    print(f"预计总测试次数: ~{estimated_total} 轮\n")

    for rows, cols, label, rounds in SIZES:
        file_size = rows * cols * 8 + 8  # 数据 + 头部
        size_mb = file_size / 1024**2
        print(f"▶ {label} ({size_mb:.1f} MB)")
        
        if not check_memory(rows, cols):
            print("    跳过（内存不足）\n")
            continue

        arr = make_array(rows, cols)

        # 大数组跳过 ZMQ 测试（会超时或极度缓慢）
        if size_mb > 50:
            print("    SHM 测试...")
            t_shm, fs = bench_shm(session, arr, rounds)
            bw = fs / (statistics.median(t_shm) / 1000) / 1e6
            print(f"    SHM: {fmt(stats(t_shm))}")
            print(f"    带宽: {bw:.0f} MB/s")
            print(f"    ZMQ: 跳过（{size_mb:.0f}MB 会导致极长延迟）\n")
            
            s = stats(t_shm)
            summary.append((label.strip(), fs, s, None, "SHM", None, bw))
            continue

        # 中等大小：完整对比
        print("    SHM...", end="", flush=True)
        t_shm, fs = bench_shm(session, arr, rounds)
        bw_shm = fs / (statistics.median(t_shm) / 1000) / 1e6 if statistics.median(t_shm) > 0 else 0
        
        print("    ZMQ...", end="", flush=True)
        t_zmq = bench_zmq(session, arr, rounds)
        
        s, z = stats(t_shm), stats(t_zmq)
        winner = "SHM" if s["median"] < z["median"] else "ZMQ"
        ratio = z["median"] / s["median"] if s["median"] > 0 else float('inf')
        
        summary.append((label.strip(), fs, s, z, winner, ratio, bw_shm))
        
        print(f"    SHM: {fmt(s)}  ({bw_shm:.0f} MB/s)")
        print(f"    ZMQ: {fmt(z)}")
        print(f"    → {winner} 胜出  (ZMQ/SHM={ratio:.2f}x)\n")

    # ── 汇总表 ──────────────────────────────────────────────
    print("=" * 100)
    print(f"{'数据集':<32} {'大小':>8} {'SHM中位':>10} {'ZMQ中位':>10} {'赢家':>5} {'倍率':>8} {'SHM带宽':>10}")
    print("-" * 100)
    for label, fs, s, z, winner, ratio, bw in summary:
        size_str = f"{fs/1024**2:.1f}MB"
        shm_str = f"{s['median']:7.1f}ms" if s else "N/A"
        zmq_str = f"{z['median']:7.1f}ms" if z else "跳过"
        ratio_str = f"{ratio:>7.2f}x" if ratio else "N/A"
        bw_str = f"{bw:>7.0f} MB/s" if bw else "N/A"
        print(f"{label:<32} {size_str:>8} {shm_str:>10} {zmq_str:>10} {winner:>5} {ratio_str:>8} {bw_str:>10}")

    # 清理
    try:
        os.remove(SHM_PATH)
    except:
        pass

    session.terminate()
    
    print("\n" + "=" * 100)
    print("测试完成。大数组的 SHM 带宽应接近你的内存带宽（通常 2-10 GB/s）。")
    print("如果 500MB+ 数组的延迟 < 200ms，说明已经达到内存带宽级别。")

if __name__ == "__main__":
    main()