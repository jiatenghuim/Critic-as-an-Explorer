"""Send learner metrics to SwanLab from the training process."""

import math


def start_swanlab(flags):
    if flags.swanlab_mode == "disabled":
        return None
    import swanlab

    config = {**vars(flags), "device": str(flags.device)}
    return swanlab.init(
        project="cae",
        workspace="wuzhe49",
        experiment_name=flags.xpid,
        group=flags.env,
        job_type=flags.model,
        config=config,
        logdir=flags.swanlab_logdir,
        mode=flags.swanlab_mode,
        on_online_error="raise",
    )


def log_metrics(run, stats, frames):
    if run is None:
        return
    metrics = {key: value for key, value in stats.items() if math.isfinite(value)}
    run.log(metrics, step=frames)
