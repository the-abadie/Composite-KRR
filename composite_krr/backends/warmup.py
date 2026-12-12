"""Device initialization for an allocated run."""
from time import perf_counter


def warm_up_execution(execution):
    """Initialize CUDA distance/solve operations without consuming random state."""
    if execution.backend != "pytorch" or not execution.torch.warmup_size:
        return {"seconds": 0.0, "devices": [], "matrix_size": 0}
    from composite_krr.backends.torch_runtime import require_torch
    torch = require_torch()
    requested = execution.torch.devices or [execution.torch.device or "auto"]
    if requested == "auto":
        requested = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    elif isinstance(requested, str):
        requested = [requested]
    devices = []
    for name in requested:
        if name == "auto":
            name = "cuda:0" if torch.cuda.is_available() else "cpu"
        device = torch.device(name)
        if device.type == "cuda" and str(device) not in devices:
            devices.append(str(device))
    for device in devices:
        torch.cuda.synchronize(device)
    started = perf_counter()
    size = execution.torch.warmup_size
    dtype = getattr(torch, execution.dtype)
    with torch.no_grad():
        for device in devices:
            x = (torch.arange(size * 32, dtype=dtype, device=device).reshape(size, 32) % 17) / 17
            distances = torch.cdist(x, x).square()
            kernel = torch.exp(-distances) + torch.eye(size, dtype=dtype, device=device)
            factor = torch.linalg.cholesky(kernel)
            solution = torch.cholesky_solve(torch.ones((size, 1), dtype=dtype, device=device), factor)
            _ = kernel @ solution
            torch.cuda.synchronize(device)
    return {"seconds": perf_counter() - started, "devices": devices, "matrix_size": size,
            "dtype": execution.dtype, "random_state_consumed": False}
