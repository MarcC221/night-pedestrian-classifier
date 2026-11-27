"""Authors: Marc Chehwan, Joseph AbdelKarim"""
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .evaluation import binary_metrics


class Trainer:
    """Trains a network on the clean training crops.

    After every epoch it measures the network on the validation crops, and saves it
    whenever it is the best so far (the best checkpoint). At the end the network is
    put back in its best state.

    Training rule, the same for every network: clean images only. The only change to
    the crops is a left-right flip of about half of the pairs (the visible and the
    thermal crop together), so the network sees more variety.
    """

    def __init__(self, settings, seed, checkpoint_folder):
        """settings: the "trainer" part of an experiment file."""
        self.__epochs = settings["epochs"]
        self.__batch_size = settings["batch_size"]
        self.__learning_rate = settings["learning_rate"]
        self.__weight_decay = settings["weight_decay"]
        self.__flip = settings["flip"]
        self.__seed = seed
        self.__checkpoint_folder = Path(checkpoint_folder)
        self.__checkpoint_folder.mkdir(parents=True, exist_ok=True)
        self.__device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def checkpoint_file(self, model):
        return self.__checkpoint_folder / f"{model.get_name()}_seed{self.__seed}.pt"

    def train(self, model, train_set, val_set):
        """Train the model. Returns the history: one value per epoch for each curve."""
        torch.manual_seed(self.__seed)
        model.to(self.__device)
        train_loader = DataLoader(train_set, batch_size=self.__batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=256)
        optimiser = torch.optim.AdamW(model.parameters(), lr=self.__learning_rate,
                                      weight_decay=self.__weight_decay)
        loss_function = nn.BCEWithLogitsLoss()

        history = {"epoch": [], "train_loss": [], "val_loss": [], "val_balanced_accuracy": []}
        best_score = -1.0
        best_epoch = 0
        for epoch in range(1, self.__epochs + 1):
            train_loss = self.__train_one_epoch(model, train_loader, optimiser, loss_function)
            val_loss, val_score = self.__validate(model, val_loader, loss_function)
            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_balanced_accuracy"].append(val_score)

            message = (f"    {model.get_name()} seed {self.__seed} epoch {epoch}/{self.__epochs}: "
                       f"train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
                       f"val balanced accuracy {100 * val_score:.2f}%")
            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                model.save(self.checkpoint_file(model))
                message += "  <- best so far, saved"
            print(message)

        saved = torch.load(self.checkpoint_file(model), map_location=self.__device)
        model.load_state_dict(saved["weights"])
        history["best_epoch"] = best_epoch
        history["best_val_balanced_accuracy"] = best_score
        return history

    def __train_one_epoch(self, model, loader, optimiser, loss_function):
        """One pass over all the training crops. Returns the average loss."""
        model.train()
        total_loss = 0.0
        count = 0
        for visible, thermal, labels in loader:
            visible = visible.to(self.__device)
            thermal = thermal.to(self.__device)
            labels = labels.to(self.__device).float()
            if self.__flip:
                visible, thermal = self.__flip_pairs(visible, thermal)

            optimiser.zero_grad()
            scores = model.forward(visible, thermal)
            loss = loss_function(scores, labels)
            loss.backward()
            optimiser.step()

            total_loss += loss.item() * len(labels)
            count += len(labels)
        return total_loss / count

    def __validate(self, model, loader, loss_function):
        """Measure the model on all the validation crops. Returns (loss, balanced accuracy)."""
        model.eval()
        total_loss = 0.0
        all_scores = []
        all_labels = []
        with torch.no_grad():
            for visible, thermal, labels in loader:
                scores = model.forward(visible.to(self.__device), thermal.to(self.__device)).cpu()
                total_loss += loss_function(scores, labels.float()).item() * len(labels)
                all_scores.append(scores)
                all_labels.append(labels)
        scores = torch.cat(all_scores)
        labels = torch.cat(all_labels)
        metrics = binary_metrics(scores >= 0, labels)
        return total_loss / len(labels), metrics["balanced_accuracy"]

    def __flip_pairs(self, visible, thermal):
        """Mirror about half of the pairs left-right. A pair is always flipped together."""
        mirror = torch.rand(len(visible), 1, 1, 1).to(visible.device) < 0.5
        visible = torch.where(mirror, visible.flip(3), visible)
        thermal = torch.where(mirror, thermal.flip(3), thermal)
        return visible, thermal
