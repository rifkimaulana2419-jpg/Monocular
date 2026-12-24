import torch
import torch.nn as nn


class Pose3DLiftingNet(nn.Module):
    def __init__(self, in_features: int = 34, out_features: int = 51, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_lifting_net(checkpoint_path: str, device: torch.device) -> Pose3DLiftingNet:
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = Pose3DLiftingNet(
        in_features=ckpt.get("in_features", 34),
        out_features=ckpt.get("out_features", 51),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model