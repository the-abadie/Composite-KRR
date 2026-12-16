"""Track the search budget, protocol identity and device timings."""
import json
import os
import socket
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from composite_krr.backends.torch_runtime import require_torch
from composite_krr.search.profile import SearchProfile


class SearchClock:
    """Measure synchronized search wall time on one allocated device."""

    def __init__(self, spec):
        self.arm = spec.search.paired_optimizer
        protocol = spec.model_dump(mode="json", exclude={"output", "run_name", "template_preset"})
        protocol["search"].pop("paired_optimizer")
        self.identity = dict(protocol_sha256=sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
                             job=os.getenv("SLURM_JOB_ID"), host=socket.gethostname(),
                             visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
        output = Path(spec.output.directory)
        if output.parent.name != self.arm:
            raise ValueError("Expected output .../<optimizer>/<replicate> for paired search.")
        self.budget = None
        self.profile = None
        self.profile_enabled = spec.reporting.search_profile
        self.screening_diagnostics = spec.reporting.screening_diagnostics
        if self.arm.startswith("g4"):
            self.limits = spec.search.g4_budget
            self.wasserstein_channels = {i: self.limits.wasserstein_channels[d.id]
                                         for i, d in enumerate(spec.descriptors)
                                         if d.id in self.limits.wasserstein_channels}
        elif self.arm != "control":
            path = output.parent.parent / "control" / output.name / "search_summary.json"
            summary = json.loads(path.read_text())
            record = summary["settings"]["search_timing"]
            if (summary["status"] != "complete" or record["arm"] != "control"
                    or record["identity"] != self.identity or not np.isfinite(record["seconds"])
                    or record["seconds"] <= 0):
                raise ValueError("Missing or incompatible paired control timing.")
            self.budget = record["seconds"]

    def start(self, cache):
        torch = require_torch()
        self.device = cache.folds[0].y_train_transformed.device
        if any(f.y_train_transformed.device != self.device for f in cache.folds):
            raise ValueError("Paired optimization requires a single device.")
        self.sync = lambda: torch.cuda.synchronize(self.device) if self.device.type == "cuda" else None
        if self.profile_enabled:
            self.profile = SearchProfile(self.device)
        self.sync()
        self.started = perf_counter()

    def finish(self, journal):
        self.sync()
        journal.settings["search_timing"] = dict(arm=self.arm, identity=self.identity,
            seconds=perf_counter() - self.started, budget_seconds=self.budget)
        if self.profile is not None:
            journal.settings["search_timing"]["profile"] = self.profile.summary()
