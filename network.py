"""The 5x7 Digit Lab classifier and its trainable state."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


# Three examples per digit. Each number encodes one five-bit row.
PATTERNS = [
  [[14,17,17,17,17,17,14], [14,17,19,21,25,17,14], [14,10,10,10,10,10,14]],
  [[4,12,4,4,4,4,14], [4,12,20,4,4,4,31], [4,4,4,4,4,4,4]],
  [[14,17,1,2,4,8,31], [30,1,1,14,16,16,31], [14,17,1,6,8,16,31]],
  [[30,1,1,14,1,1,30], [14,17,1,6,1,17,14], [31,2,4,2,1,17,14]],
  [[2,6,10,18,31,2,2], [17,17,17,31,1,1,1], [16,18,18,31,2,2,2]],
  [[31,16,16,30,1,1,30], [31,16,16,30,1,17,14], [31,16,30,1,1,1,30]],
  [[14,16,16,30,17,17,14], [6,8,16,30,17,17,14], [14,17,16,30,17,17,14]],
  [[31,1,2,4,8,8,8], [31,1,1,2,4,4,4], [31,17,2,4,14,8,8]],
  [[14,17,17,14,17,17,14], [14,10,10,14,10,10,14], [14,17,17,14,17,17,31]],
  [[14,17,17,15,1,1,14], [14,17,17,15,1,2,12], [14,17,17,15,1,1,1]]
]
EXAMPLES = [
    {"pixels": [(row >> shift) & 1 for row in rows for shift in range(4, -1, -1)],
     "label": label}
    for label, variants in enumerate(PATTERNS) for rows in variants
]
STARTER_EPOCHS = 28
TRAIN_EPOCHS = 12


def check_pixels(pixels):
    if (not isinstance(pixels, list) or len(pixels) != 35 or not any(pixels)
            or any(type(p) is not int or p not in (0, 1) for p in pixels)):
        raise ValueError("Draw a nonempty 5 by 7 binary grid.")


class DigitNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(35, 8)
        self.output = nn.Linear(8, 10)
        for layer in (self.hidden, self.output):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, pixels):
        hidden = self.hidden(pixels).sigmoid()
        return self.output(hidden), hidden


class Lab:
    def __init__(self, device, starter=True):
        self.device = torch.device(device)
        torch.manual_seed(183)
        self.model = DigitNetwork().to(self.device)
        self.samples = {}
        self.history = []
        self.epochs = 0
        if starter:
            for sample in EXAMPLES:
                self.remember(**sample)
            for _ in self.fit(STARTER_EPOCHS):
                pass

    def remember(self, pixels, label):
        check_pixels(pixels)
        if type(label) is not int or not 0 <= label <= 9:
            raise ValueError("Choose a label from 0 to 9.")
        self.samples[tuple(pixels)] = label

    def tensor(self, pixels):
        return torch.tensor(pixels, dtype=torch.float32, device=self.device)

    def fit(self, epochs):
        """One full-batch update per epoch. Start fresh Adam moments for each lesson."""
        x = self.tensor(list(self.samples))
        y = torch.tensor(list(self.samples.values()), dtype=torch.long, device=self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.1)
        if not self.history:
            with torch.no_grad():
                self.history.append(F.cross_entropy(self.model(x)[0], y).item())
        for step in range(1, epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = self.model(x)
            F.cross_entropy(logits, y).backward()
            optimizer.step()
            with torch.no_grad():
                loss = F.cross_entropy(self.model(x)[0], y).item()
            self.history = (self.history + [loss])[-100:]
            self.epochs += 1
            yield step

    @torch.inference_mode()
    def predict(self, pixels):
        check_pixels(pixels)
        logits, hidden = self.model(self.tensor(pixels))
        probabilities = logits.softmax(dim=-1).tolist()
        return {"output": probabilities, "hidden": hidden.tolist(),
                "winner": probabilities.index(max(probabilities))}

    def snapshot(self):
        return {
            "w1": self.model.hidden.weight.detach().tolist(),
            "w2": self.model.output.weight.detach().tolist(),
            "count": len(self.samples), "epochs": self.epochs, "history": self.history,
        }

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save({"weights": self.model.state_dict(), "epochs": self.epochs,
                    "history": self.history, "samples": self.samples}, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, device):
        saved = torch.load(path, map_location=device, weights_only=True)
        lab = cls(device, starter=False)
        lab.model.load_state_dict(saved["weights"])
        lab.epochs = saved["epochs"]
        lab.history = saved["history"]
        lab.samples = saved["samples"]
        return lab
