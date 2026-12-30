"""Log PPO metrics to TensorBoard and optionally SwanLab."""

from torch.utils.tensorboard import SummaryWriter


class Logger:
    def __init__(self, writer: SummaryWriter, track: bool) -> None:
        self.writer = writer
        self.track = track

    def add_scalar(self, tag, scalar_value, step):
        if self.track:
            import swanlab

            swanlab.log({tag: scalar_value}, step=step)
        self.writer.add_scalar(tag, scalar_value, step)

    def close(self):
        self.writer.close()
