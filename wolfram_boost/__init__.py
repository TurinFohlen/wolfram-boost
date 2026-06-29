"""
wolfram_boost  —  wolframclient 的大数组 SHM 路由包装层

替换 WolframLanguageSession 直接使用，API 完全兼容：

    from wolfram_boost import SHMWolframSession
    from wolframclient.language import wl
    import numpy as np

    session = SHMWolframSession(
        kernel="/opt/Wolfram/WolframEngine/14.3/Executables/WolframKernel"
    )

    img = np.random.rand(4096, 4096, 3).astype(np.float32)
    result = session.evaluate(wl.ImageMeasurements(img, "MeanIntensity"))
"""

from .session import SHMWolframSession, DEFAULT_THRESHOLD
from .shm_io import write_array, wl_read_expr, DTYPE_TO_CODE

__all__ = [
    "SHMWolframSession",
    "DEFAULT_THRESHOLD",
    "write_array",
    "wl_read_expr",
    "DTYPE_TO_CODE",
]
