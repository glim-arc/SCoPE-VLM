import time, pynvml, multiprocessing as mp

def gpu_monitor(shared_dict,
                interval: float = 0.5,
                mode: str = "sum"):
    """
    mode explaination
    ----------
    "sum" : Total memory usage across all GPUs -> when device_map=auto in .sh
    "max" : VRAM usage of the single process that consumes the most memery among all processes running on all GPUs
    """
    import pynvml, time, collections

    pynvml.nvmlInit()
    dev_cnt = pynvml.nvmlDeviceGetCount()
    peak_val = 0.0
    def _get_proc_infos(handle):
        for fn_name in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetComputeRunningProcesses_v2",
            "nvmlDeviceGetComputeRunningProcesses_v3",
        ):
            if hasattr(pynvml, fn_name):
                return getattr(pynvml, fn_name)(handle)
        return []

    try:
        while shared_dict["run"]:
            if mode == "sum":
                usages = []
                for i in range(dev_cnt):
                    h = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(h).used / 1024**3
                    usages.append(0.0 if mem < 1.0 else mem)
                current = sum(usages)

            else:  # mode == "max" 
                max_proc_mem = 0.0
                for i in range(dev_cnt):
                    h = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(h).used / 1024**3
                    max_proc_mem = max(max_proc_mem, mem)


                current = max_proc_mem

            peak_val = max(peak_val, current)
            shared_dict["peak"] = peak_val
            time.sleep(interval)

    finally:
        pynvml.nvmlShutdown()
