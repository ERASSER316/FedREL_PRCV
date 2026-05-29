import torch
from torch import nn
from typing import Optional, Tuple
import math

class ConvREL(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.padding = (kernel_size // 2) if padding is None else padding

        self.branch_global_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=self.padding, bias=False
        )
        self.branch_global_bn = nn.BatchNorm2d(out_channels)
        #local branch1
        self.branch_local_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=self.padding, bias=False
        )
        self.branch_local_bn = nn.BatchNorm2d(out_channels)
        
        #add 1x1 conv branch for local branch
        self.branch_local_conv_1x1 = nn.Conv2d(
            out_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False
        )
        self.branch_local_bn_1x1 = nn.BatchNorm2d(out_channels)
        #local branch2
        self.branch_local2_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=self.padding, bias=False
        )
        self.branch_local2_bn = nn.BatchNorm2d(out_channels)

        self.branch_local2_conv_1x1 = nn.Conv2d(
            out_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False
        )
        self.branch_local2_bn_1x1 = nn.BatchNorm2d(out_channels)

        self.local_conv_bn = nn.BatchNorm2d(out_channels)

        self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)

        local = self.branch_local_bn(self.branch_local_conv(x))
        local = self.branch_local_bn_1x1(self.branch_local_conv_1x1(local))
        local2 = self.branch_local2_bn(self.branch_local2_conv(x))
        local2 = self.branch_local2_bn_1x1(self.branch_local2_conv_1x1(local2))
        locals = self.local_conv_bn(local + local2)
        out = self.branch_global_bn(self.branch_global_conv(x)) + locals + residual
        
        return out
    
    def _fuse_conv_bn(self, conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = (bn.weight / std).reshape(-1, 1, 1, 1)
        fused_weight = conv.weight * scale
        fused_bias = bn.bias - bn.running_mean * bn.weight / std
        return fused_weight, fused_bias
    
    def _fuse_bn_to_equivalent(
        self,
        weight: torch.Tensor,   # (O, I, k, k)
        bias: torch.Tensor,     # (O,)
        bn: nn.BatchNorm2d,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        std = torch.sqrt(bn.running_var + bn.eps)              # (O,)
        gamma_over_std = (bn.weight / std)                     # (O,)
        scale = gamma_over_std.reshape(-1, 1, 1, 1)            # (O,1,1,1)

        fused_weight = weight * scale
        fused_bias = bn.bias + (bias - bn.running_mean) * gamma_over_std
        return fused_weight, fused_bias

    def _pad_kernel_to_target(self, kernel: torch.Tensor, target_k: int) -> torch.Tensor:
        k = kernel.size(2)
        if k == target_k:
            return kernel
        if k > target_k:
            raise ValueError(f"kernel size {k} > target {target_k}")
        pad = (target_k - k) // 2
        return nn.functional.pad(kernel, [pad, pad, pad, pad])

    def get_equivalent_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        w_global, b_global = self._fuse_conv_bn(self.branch_global_conv, self.branch_global_bn)
        w_local, b_local = self._fuse_conv_bn(self.branch_local_conv, self.branch_local_bn)
        w_local_1x1, b_local_1x1 = self._fuse_conv_bn(self.branch_local_conv_1x1, self.branch_local_bn_1x1)
        w_local,b_local = self._fuse_sequential_1x1(w_local, b_local, w_local_1x1, b_local_1x1)
        
        w_local2, b_local2 = self._fuse_conv_bn(self.branch_local2_conv, self.branch_local2_bn)
        w_local2_1x1, b_local2_1x1 = self._fuse_conv_bn(self.branch_local2_conv_1x1, self.branch_local2_bn_1x1)
        w_local2,b_local2 = self._fuse_sequential_1x1(w_local2, b_local2, w_local2_1x1, b_local2_1x1)

        w_locals = w_local + w_local2
        b_locals = b_local + b_local2
        w_locals,b_locals = self._fuse_bn_to_equivalent(w_locals,b_locals,self.local_conv_bn)

        #fuse the residual branch
        w_residual, b_residual = self._fuse_conv_bn(self.residual[0], self.residual[1])
        w_residual = self._pad_kernel_to_target(w_residual, w_global.size(2))

        w_eq = w_global + w_locals + w_residual
        b_eq = b_global + b_locals + b_residual

    
        return w_eq, b_eq
    
    def _fuse_sequential_1x1(
        self,
        kernel1: torch.Tensor,
        bias1: torch.Tensor,
        kernel2: torch.Tensor,
        bias2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse two conv(+BN) blocks in sequence where the second conv is 1x1.
        Parameters
            kernel1, bias1:
                Equivalent (W, b) of the first block with shape (M, I, k, k) and (M,).
            kernel2, bias2:
                Equivalent (W, b) of the second block with shape (O, M, 1, 1) and (O,).
        Returns
            fused_kernel, fused_bias:
                Equivalent (W, b) for the composition with shape (O, I, k, k) and (O,).
        """
        k2 = kernel2[:, :, 0, 0]  # (O, M)
        fused_kernel = torch.einsum("om, mihw -> oihw", k2, kernel1)
        fused_bias = bias2 + torch.einsum("om, m -> o", k2, bias1)
        return fused_kernel, fused_bias

    def set_global_branch_from_equivalent(self, W_eq: torch.Tensor, b_eq: torch.Tensor) -> None:
        self.branch_global_conv.weight.data.copy_(0.5*W_eq)

class LinearREL(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.global_linear = nn.Linear(in_features, out_features, bias=True)
        self.local_linear = nn.Linear(in_features, out_features, bias=True)
        #maybe add LayerNorm in the end.
        self.LinearBlock_ln = nn.LayerNorm(out_features)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.global_linear(x) + self.local_linear(x)
        out = self.LinearBlock_ln(out)
        return out

    def get_equivalent_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        w_eq = self.global_linear.weight + self.local_linear.weight
        b_eq = self.global_linear.bias + self.local_linear.bias

        return w_eq, b_eq

    def set_global_branch_from_equivalent(self, W_eq: torch.Tensor, b_eq: torch.Tensor) -> None:
        self.global_linear.weight.data.copy_(0.5*W_eq)
        self.global_linear.bias.data.copy_(0.5*b_eq)
        self.local_linear.weight.data.copy_(0.5*W_eq)
        self.local_linear.bias.data.copy_(0.5*b_eq)
        
def build_fused_state_dict(model: nn.Module,) -> dict:
    fused_sd: dict[str, torch.Tensor] = {}
    fusable_prefixes = tuple(
        name + "."
        for name, module in model.named_modules()
        if callable(getattr(module, "get_equivalent_weight_bias", None))
    )
    for key, param in model.state_dict().items():
        if ".LinearBlock_ln." in key:
            fused_sd[key] = param.detach().clone()
            continue

        if fusable_prefixes and key.startswith(fusable_prefixes):
            continue
        fused_sd[key] = param.detach().clone()

    for name, module in model.named_modules():
        if callable(getattr(module, "get_equivalent_weight_bias", None)):
            weight, bias = module.get_equivalent_weight_bias()
            fused_sd[f"{name}.weight"] = weight.detach().clone()
            fused_sd[f"{name}.bias"] = bias.detach().clone()
    return fused_sd

def load_fused_weights_into_heteros(
    model: nn.Module,  
    fused_sd: dict,
) -> None:
    fusable_prefixes = tuple(
        name + "."
        for name, module in model.named_modules()
        if callable(getattr(module, "get_equivalent_weight_bias", None))
    )
    model_sd = model.state_dict()
    for name, param in model_sd.items(): 
        if name not in fused_sd : 
            continue
        if ".LinearBlock_ln." in name:
            param.copy_(fused_sd[name])
            continue
        if fusable_prefixes and name.startswith(fusable_prefixes): 
            continue
        param.copy_(fused_sd[name])
    for name, module in model.named_modules():
        if callable(getattr(module, "get_equivalent_weight_bias", None)):
            weight_key, bias_key = f"{name}.weight", f"{name}.bias"
            if hasattr(module, "set_global_branch_from_equivalent"):
                module.set_global_branch_from_equivalent(fused_sd[weight_key], fused_sd[bias_key])
