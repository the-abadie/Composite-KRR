"""Capture wall and CPU times at the same stage boundaries as the search."""
from time import perf_counter, process_time, time


class RunTimer:
    def __init__(self):
        self.started_unix = time()
        self.cpu = {}
        self.start = self.tick()

    def tick(self):
        wall = perf_counter()
        self.cpu[wall] = process_time()
        return wall

    def profile(self, timings, training_start, training_end, end):
        return {
            "started_unix_seconds": self.started_unix,
            "process_cpu_seconds": self.cpu[end] - self.cpu[self.start],
            "training_process_cpu_seconds": self.cpu[training_end] - self.cpu[training_start],
            "phases": {
                label: {"start_offset_seconds": start - self.start, "wall_seconds": stop - start,
                        "process_cpu_seconds": self.cpu[stop] - self.cpu[start]}
                for start, stop, label in timings if start in self.cpu and stop in self.cpu
            },
        }
