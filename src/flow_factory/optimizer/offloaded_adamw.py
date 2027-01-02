# Copyright 2026 Jayce-Ping
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AdamW with host-resident moments for large, independently sharded policies."""

from typing import Any

import torch
from torch.optim.adamw import adamw


class OffloadedAdamW(torch.optim.AdamW):
    """Stage one parameter's two moments on its device for the native update.

    Parameters and gradients keep the prepared model's placement. Moving the
    moments with Tensor.cpu() preserves DTensor placements for distributed
    checkpoints. Synchronous copies ensure that the host state is readable at
    every step boundary, including a checkpoint immediately after an update.
    """

    @torch.no_grad()
    def step(self, closure=None):
        """Update active groups only, without materializing an entire role's moments."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if any(
                group.get(k)
                for k in ("foreach", "amsgrad", "capturable", "differentiable", "fused")
            ):
                raise ValueError("CPU moment offload requires single-tensor AdamW")
            for parameter in group["params"]:
                if parameter.grad is not None:
                    self._update(parameter, group)
        return loss

    def _update(self, parameter: torch.Tensor, group: dict[str, Any]) -> None:
        if parameter.grad.is_sparse:
            raise RuntimeError("AdamW does not support sparse gradients")
        state = self.state[parameter]
        if not state:
            state["step"] = torch.zeros((), dtype=torch.float32, device="cpu")
            first = torch.zeros_like(parameter)
            second = torch.zeros_like(parameter)
        else:
            first = state["exp_avg"].to(parameter.device)
            second = state["exp_avg_sq"].to(parameter.device)
        beta1, beta2 = group["betas"]
        adamw(
            [parameter],
            [parameter.grad],
            [first],
            [second],
            [],
            [state["step"]],
            foreach=False,
            amsgrad=False,
            has_complex=parameter.is_complex(),
            beta1=beta1,
            beta2=beta2,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=group["maximize"],
        )
        state["exp_avg"] = first.cpu()
        state["exp_avg_sq"] = second.cpu()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore moments on the host without a transient copy of every state on CUDA."""
        # Optimizer.load_state_dict casts all floating tensors to the parameter
        # device. Delegate group and step handling, then attach host moments by ID.
        states = state_dict["state"]
        stripped = {}
        moments = {}
        for key, state in states.items():
            if not state:
                stripped[key] = {}
                continue
            if set(state) != {"exp_avg", "exp_avg_sq", "step"}:
                raise ValueError(f"Expected AdamW moments and step for parameter {key}")
            stripped[key] = {"step": state["step"]}
            moments[key] = {name: state[name].cpu() for name in ("exp_avg", "exp_avg_sq")}
        super().load_state_dict({**state_dict, "state": stripped})
        for saved, current in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for key, param in zip(saved["params"], current["params"], strict=True):
                if key in moments:
                    self.state[param].update(moments[key])
