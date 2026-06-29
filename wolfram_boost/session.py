"""
session.py  —  自动 SHM 路由的 Wolfram 会话
"""
import os, threading, numpy as np
from wolframclient.evaluation.kernel.localsession import WolframLanguageSession
from wolframclient.language.expression import WLFunction
from .shm_io import write_array, wl_read_expr, DTYPE_TO_CODE, _promote_dtype

DEFAULT_THRESHOLD = 20 * 1024

class SHMWolframSession(WolframLanguageSession):
    def __init__(self, *args, threshold=DEFAULT_THRESHOLD, shm_dir="/dev/shm", **kwargs):
        super().__init__(*args, **kwargs)
        self.threshold = threshold
        self.shm_dir = shm_dir
        self._counter = 0
        self._lock = threading.Lock()

    def _next_name(self):
        with self._lock:
            self._counter += 1
            return f"wl_{id(self):x}_{self._counter:06d}.bin"

    def _route(self, expr, pending):
        # ndarray：小→list，大→SHM 表达式
        if isinstance(expr, np.ndarray):
            if expr.nbytes >= self.threshold:
                # bool->uint8、float16->float32 在路由时提升，
                # 使其命中 DTYPE_TO_CODE 走 SHM（路由阈值/清理逻辑不变）
                expr = _promote_dtype(expr)
                dtype_code = DTYPE_TO_CODE.get(expr.dtype)
                if dtype_code is None:
                    return expr.tolist()   # 不支持的 dtype 退回 list
                name = self._next_name()
                path = write_array(expr, name, self.shm_dir)
                pending.append(path)
                return wl_read_expr(path, dtype_code, expr.shape)
            else:
                return expr.tolist()       # 小数组转 list 安全传输

        # WLFunction：递归处理所有参数
        if isinstance(expr, WLFunction):
            routed = tuple(self._route(a, pending) for a in expr.args)
            return WLFunction(expr.head, *routed)

        # list / tuple
        if isinstance(expr, (list, tuple)):
            return type(expr)(self._route(e, pending) for e in expr)

        # 其他原样返回
        return expr

    def do_evaluate_future(self, expr, result_update_callback=None, **kwargs):
        pending = []
        expr = self._route(expr, pending)
        future = super().do_evaluate_future(expr, result_update_callback=result_update_callback, **kwargs)
        if pending:
            def _cleanup(f):
                for path in pending:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
            future.add_done_callback(_cleanup)
        return future