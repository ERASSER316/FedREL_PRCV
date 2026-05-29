import torch.nn.functional as F
from torch import nn

from experiments.FLHetero.Blocks import ConvREL, LinearREL


def calc_feat_size(input_size: int) -> int:
    """
    conv1(5x5, stride=1) -> pool(2x2) -> conv2(5x5, stride=1) -> pool(2x2)
    CIFAR: input=32 -> 5
    Tiny-ImageNet: input=64 -> 13
    """
    size = input_size
    size = (size) // 2
    size = (size) // 2
    return size

"""
Homogeneous original model for FedREL.
"""

class CNN_1(nn.Module): # large
    def __init__(self, in_channels=3, n_kernels=16, out_dim=10, input_size=32):
        super(CNN_1, self).__init__()
        feat_size = calc_feat_size(input_size)
        self.conv1 = nn.Conv2d(in_channels, n_kernels, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(n_kernels, 2* n_kernels, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(2* n_kernels * feat_size * feat_size, 2000)
        self.fc2 = nn.Linear(2000, 500)
        self.fc3 = nn.Linear(500, out_dim)

    def forward(self, x, m_rep_large=None):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.shape[0], -1)
        x = F.relu(self.fc1(x))
        rep_500 = F.relu(self.fc2(x))
        x = self.fc3(rep_500)
        return x, rep_500

class FedRELBlock1(nn.Module):
    def __init__(self, in_channels=3, n_kernels=16):
        super().__init__()
        self.layer1 = ConvREL(in_channels, n_kernels, kernel_size=5, stride=1, padding=2)
        self.layer2 = ConvREL(n_kernels, 2 * n_kernels, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.layer1(x)))
        x = self.pool(F.relu(self.layer2(x)))
        return x
    
class FedRELBlock2(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.fc1 = LinearREL(in_features=in_features, out_features=2000)
        self.fc2 = LinearREL(in_features=2000, out_features=500)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        rep = F.relu(self.fc2(x))
        return rep
    
class CNN_1_rep(nn.Module):
    def __init__(self, in_channels=3, n_kernels=16, out_dim=10, input_size=32):
        super().__init__()
        feat_size = calc_feat_size(input_size)
        self.Block1 = FedRELBlock1(in_channels=in_channels, n_kernels=n_kernels)
        self.Block2 = FedRELBlock2(in_features=2 * n_kernels * feat_size * feat_size)
        self.fc3 = nn.Linear(500, out_dim)

    def forward(self, x, m_rep_large=None):
        x = self.Block1(x)
        x = x.view(x.shape[0], -1)
        rep_500 = self.Block2(x)
        logits = self.fc3(rep_500)
        return logits, rep_500
    
"""
Ablation for testing the FedRELBlock2
"""
class CNN_1_rep_onlyLinear(nn.Module):
    def __init__(self, in_channels=3, n_kernels=16, out_dim=10, input_size=32):
        super().__init__()
        feat_size = calc_feat_size(input_size)
        self.Block1 = nn.Identity()
        self.conv1 = nn.Conv2d(in_channels, n_kernels, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(n_kernels, 2* n_kernels, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.Block2 = FedRELBlock2(in_features=2 * n_kernels * feat_size * feat_size)
        self.fc3 = nn.Linear(500, out_dim)

    def forward(self, x, m_rep_large=None):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.shape[0], -1)
        rep_500 = self.Block2(x)
        logits = self.fc3(rep_500)
        return logits, rep_500
"""
Ablation for testing the FedRELBlock1
"""
class CNN_1_rep_onlyConv(nn.Module):
    def __init__(self, in_channels=3, n_kernels=16, out_dim=10, input_size=32):
        super().__init__()
        feat_size = calc_feat_size(input_size)
        self.Block1 = FedRELBlock1(in_channels=in_channels, n_kernels=n_kernels)
        self.Block2 = nn.Identity()
        self.fc1 = nn.Linear(2* n_kernels * feat_size * feat_size, 2000)
        self.fc2 = nn.Linear(2000, 500)
        self.fc3 = nn.Linear(500, out_dim)

    def forward(self, x, m_rep_large=None):
        x = self.Block1(x)
        x = x.view(x.shape[0], -1)
        x = F.relu(self.fc1(x))
        rep_500 = F.relu(self.fc2(x))
        logits = self.fc3(rep_500)
        return logits, rep_500

class FederatedView(nn.Module):
    def __init__(self, **modules):
        super().__init__()
        for name, module in modules.items():
            if module is None or isinstance(module, nn.Identity):
                continue
            self.add_module(name, module)


def build_model_by_name(model_name, in_channels, n_kernels, out_dim, input_size):
    if model_name == "CNN_1":
        return CNN_1(in_channels=in_channels, n_kernels=n_kernels, out_dim=out_dim, input_size=input_size)
    if model_name == "CNN_1_rep":
        return CNN_1_rep(in_channels=in_channels, n_kernels=n_kernels, out_dim=out_dim, input_size=input_size)
    if model_name == "CNN_1_rep_onlyLinear":
        return CNN_1_rep_onlyLinear(in_channels=in_channels, n_kernels=n_kernels, out_dim=out_dim, input_size=input_size)
    if model_name == "CNN_1_rep_onlyConv":
        return CNN_1_rep_onlyConv(in_channels=in_channels, n_kernels=n_kernels, out_dim=out_dim, input_size=input_size)
    raise ValueError(f"Unsupported model_name: {model_name}")

def build_federated_view(model, model_name):
    """Build the FL synchronization view.
    model_name controls forward structure
    """
    if model_name == "CNN_1":
        return FederatedView(
            conv1=model.conv1,
            conv2=model.conv2,
            fc1=model.fc1,
            fc2=model.fc2,
            fc3=model.fc3,
        )
    if model_name == "CNN_1_rep":
        return FederatedView(
            Block1=model.Block1,
            Block2=model.Block2,
            fc3=model.fc3,
        )
    if model_name == "CNN_1_rel_onlyLinear":
        return FederatedView(
            Block2=model.Block2,
            fc3=model.fc3,
        )
    if model_name == "CNN_1_rel_onlyConv":
        return FederatedView(
            Block1=model.Block1,
            fc3=model.fc3,
        )
    raise ValueError(f"Unsupported model_name: {model_name}")
