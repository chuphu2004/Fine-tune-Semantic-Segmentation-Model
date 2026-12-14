"""Vẽ lại lịch sử từ CSV đã lưu, kể cả khi tiếp tục phiên Colab."""

import csv

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display


class TrainHistory:
    def __init__(self, path, steps_per_epoch, epochs):
        self.path = path
        self.steps_per_epoch = steps_per_epoch
        self.epochs = epochs
        self.chart = self.table = None

    def refresh(self):
        if not self.path.is_file():
            return
        with self.path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            return
        positions, losses, summary = [], [], []
        previous, n, total_loss, seconds = 0, 0, 0.0, 0.0
        for row in rows:
            step, loss = int(row["iter"]), float(row["loss"])
            count = step - previous
            positions.append(min(step / self.steps_per_epoch, self.epochs))
            losses.append(loss)
            n += count
            total_loss += count * loss
            seconds += count * float(row["sec_per_iter"])
            previous = step
            if row["minival_miou"]:
                summary.append((len(summary) + 1, round(total_loss / n, 4),
                                f'{float(row["minival_miou"]):.2%}', round(seconds)))
                n, total_loss, seconds = 0, 0.0, 0.0

        fig, axis = plt.subplots(figsize=(7, 2.6))
        axis.plot(positions, losses)
        axis.set(xlabel="Epoch", ylabel="Train loss trung bình", xlim=(0, self.epochs))
        fig.tight_layout()
        if self.chart is None:
            self.chart = display(fig, display_id=True)
        else:
            self.chart.update(fig)
        plt.close(fig)
        if summary:
            frame = pd.DataFrame(summary, columns=["Epoch", "Train loss", "mIoU minival", "Giây train"])
            if self.table is None:
                self.table = display(frame, display_id=True)
            else:
                self.table.update(frame)
