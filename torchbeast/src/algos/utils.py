# Original code Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the original license in the LICENSE file.
#
# Modified in 2025
#   - Added CAE, CAE+, CAE+ w/o U algorithms
#   - Simplified unrelated parts
#
# Additional modifications are released under CC BY-NC 4.0


from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def get_maxframes(path, logger=None):
    try:
        events = EventAccumulator(path, size_guidance={"scalars": 1}).Reload()
        return max((events.Scalars(tag)[-1].step for tag in events.Tags()["scalars"]),
                   default=0)
    except (OSError, ValueError) as error:
        if logger is not None:
            logger.info("Could not read TensorBoard steps: %s", error)
        return 0
