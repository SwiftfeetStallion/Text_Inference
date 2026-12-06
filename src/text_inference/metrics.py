from __future__ import annotations

import os
import time
#import cloudpickle
import psutil

from torch.utils.tensorboard import SummaryWriter


class MetricsLogger:
    def __init__(self, log_dir):
        self.run_name = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
        self.writer = SummaryWriter(
            log_dir=os.path.join(log_dir, self.run_name)
        )
        self.process = psutil.Process(os.getpid())

    def log(self, name, value, step=0):
        self.writer.add_scalar(name, value, step)

    def log_throughput(self, records, elapsed, step=0):
        throughput = records / elapsed if elapsed > 0 else 0
        self.log("performance/throughput_records_sec", throughput, step)
        self.log("performance/elapsed_sec", elapsed, step)

    def log_memory(self, step=0, prefix="memory"):
        memory_mb = self.process.memory_info().rss / (1024 ** 2)
        self.log(f"{prefix}/stack_size_mb", memory_mb, step)
        return memory_mb

    #def log_serialization(self, data, step=0):
    #    start = time.perf_counter()
    #    payload = cloudpickle.dumps(data)
    #    serialization_time = time.perf_counter() - start
#
    #    payload_size_mb = len(payload) / (1024 ** 2)
#
    #    self.log("serialization/serialize_time_sec", serialization_time, step)
    #    self.log("serialization/payload_size_mb", payload_size_mb, step)
#
    #    return payload, serialization_time, payload_size_mb

    def close(self):
        self.writer.flush()
        self.writer.close()
