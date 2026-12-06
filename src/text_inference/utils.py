from __future__ import annotations
import time
import threading

def register_time(func, tb_logger, name, step, *args, **kwargs):
    start = time.perf_counter()
    result = func(*args, **kwargs)
    tb_logger.log(name, time.perf_counter() - start, step)
    return result

#lock = threading.Lock()

def register_time_mt(func, *args, **kwargs):
    start = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - start

def log_mt(logger, result):
    #lock.acquire()
    logger.debug(result)
    #lock.release()