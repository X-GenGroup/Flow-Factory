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

import importlib
import importlib.machinery
import sys
import types
from dataclasses import asdict
from types import MethodType, SimpleNamespace
from typing import Any, get_args, get_type_hints

import pytest
import torch

from flow_factory.models.context_parallel import ContextParallelLayout

_CLASSIC_ADAPTERS = (
    ("flow_factory.models.stable_diffusion.sd3_5", "SD3_5Adapter"),
    ("flow_factory.models.flux.flux1", "Flux1Adapter"),
    ("flow_factory.models.flux.flux1_kontext", "Flux1KontextAdapter"),
    ("flow_factory.models.flux.flux2", "Flux2Adapter"),
    ("flow_factory.models.flux.flux2_klein", "Flux2KleinAdapter"),
    ("flow_factory.models.qwen_image.qwen_image", "QwenImageAdapter"),
    (
        "flow_factory.models.qwen_image.qwen_image_edit_plus",
        "QwenImageEditPlusAdapter",
    ),
    ("flow_factory.models.qwen_image_21.qwen_image_21", "QwenImage21Adapter"),
    ("flow_factory.models.z_image.z_image", "ZImageAdapter"),
    ("flow_factory.models.wan.wan2_t2v", "Wan2_T2V_Adapter"),
    ("flow_factory.models.wan.wan2_i2v", "Wan2_I2V_Adapter"),
    ("flow_factory.models.ltx2.ltx2_t2av", "LTX2_T2AV_Adapter"),
    ("flow_factory.models.ltx2.ltx2_i2av", "LTX2_I2AV_Adapter"),
)


@pytest.mark.parametrize(("module_name", "adapter_name"), _CLASSIC_ADAPTERS)
def test_classic_adapter_loaders_delegate_to_shared_dtype_loader(
    module_name: str,
    adapter_name: str,
) -> None:
    adapter_class = getattr(importlib.import_module(module_name), adapter_name)
    assert not adapter_class.supports_fsdp2_cpu_efficient_loading
    expected_layout = {
        "ZImageAdapter": "z_image_unified_image_text",
        "SD3_5Adapter": "sd35_joint_image_text",
        "Wan2_T2V_Adapter": "wan_dense_video",
        "Wan2_I2V_Adapter": "wan_image_conditioned_video",
        "Flux1Adapter": "flux_joint_image_text",
        "Flux2Adapter": "flux2_target_reference_text",
        "Flux2KleinAdapter": "flux2_target_reference_text",
        "Flux1KontextAdapter": "flux_reference_image_text",
        "QwenImageAdapter": "qwen_joint_image_text",
        "QwenImageEditPlusAdapter": "qwen_edit_ordered_reference_image_text",
        "QwenImage21Adapter": "qwen21_prefix_block_causal",
        "LTX2_T2AV_Adapter": "ltx2_joint_audio_video",
        "LTX2_I2AV_Adapter": "ltx2_joint_audio_video",
    }.get(adapter_name)
    capability = adapter_class.context_parallel_capability
    if expected_layout is None:
        assert capability is None
    else:
        assert isinstance(capability.layout, ContextParallelLayout)
        assert asdict(capability) == {
            "layout": expected_layout,
            "transport": "ulysses",
            "output_gradient": "local_slice",
            "version": 1,
            "tensor_parallel": adapter_name
            in {
                "ZImageAdapter",
                "SD3_5Adapter",
                "Wan2_T2V_Adapter",
                "Wan2_I2V_Adapter",
                "Flux1Adapter",
                "Flux2Adapter",
                "Flux2KleinAdapter",
                "QwenImageAdapter",
                "Flux1KontextAdapter",
                "QwenImageEditPlusAdapter",
                "QwenImage21Adapter",
                "LTX2_T2AV_Adapter",
                "LTX2_I2AV_Adapter",
            },
            "required_precision_policy": (
                "cross_attention_fp32_v1"
                if adapter_name in {"Wan2_T2V_Adapter", "Wan2_I2V_Adapter"}
                else None
            ),
        }
    adapter = object.__new__(adapter_class)
    adapter.model_args = SimpleNamespace(model_name_or_path="model")
    adapter.config = SimpleNamespace(
        parallelism_args=SimpleNamespace(effective_context_parallel_size=1)
    )
    calls = []
    sentinel = object()

    def fake_loader(
        self: Any,
        pipeline_class: type,
        pretrained_model_name_or_path: str,
        **kwargs: Any,
    ) -> object:
        calls.append((pipeline_class, pretrained_model_name_or_path, kwargs))
        return sentinel

    adapter._load_diffusers_pipeline = MethodType(fake_loader, adapter)

    assert adapter.load_pipeline() is sentinel
    assert len(calls) == 1
    assert calls[0][1] == "model"


def test_sensenova_loader_forwards_custom_loader_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("flow_factory.models.sensenova.sensenova")
    adapter = object.__new__(module.SenseNovaAdapter)
    adapter.model_args = SimpleNamespace(
        model_name_or_path="model",
        extra_kwargs={"trust_remote_code": True},
    )
    sentinel = object()
    calls = []

    def fake_from_pretrained(model_name_or_path: str, **kwargs: Any) -> object:
        calls.append((model_name_or_path, kwargs))
        return sentinel

    monkeypatch.setattr(
        module.SenseNovaPseudoPipeline,
        "from_pretrained",
        fake_from_pretrained,
    )

    assert adapter.load_pipeline() is sentinel
    assert calls == [
        (
            "model",
            {"low_cpu_mem_usage": False, "trust_remote_code": True},
        )
    ]


def test_sensenova_loader_applies_transformer_load_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("flow_factory.models.sensenova.sensenova")
    adapter = object.__new__(module.SenseNovaAdapter)
    adapter.model_args = SimpleNamespace(model_name_or_path="model", extra_kwargs={})
    adapter._component_load_dtype_manifest = None
    adapter._component_load_dtype_overrides = {"transformers": torch.bfloat16}
    calls = []

    def fake_from_pretrained(model_name_or_path: str, **kwargs: Any) -> object:
        calls.append((model_name_or_path, kwargs))
        return object()

    monkeypatch.setattr(
        module.SenseNovaPseudoPipeline,
        "from_pretrained",
        fake_from_pretrained,
    )

    adapter.load_pipeline()

    assert calls == [
        (
            "model",
            {"low_cpu_mem_usage": False, "dtype": torch.bfloat16},
        )
    ]


def test_bagel_adapter_imports_with_its_optional_kernel_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flow_factory.utils.imports as import_utils

    flash_attn = types.ModuleType("flash_attn")
    flash_attn.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
    flash_attn.flash_attn_varlen_func = lambda *args, **kwargs: None
    cv2 = types.ModuleType("cv2")
    cv2.__spec__ = importlib.machinery.ModuleSpec("cv2", loader=None)
    monkeypatch.setitem(sys.modules, "flash_attn", flash_attn)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setattr(import_utils, "is_flash_attn_available", lambda *args: True)
    monkeypatch.setattr(import_utils, "get_flash_attn_version", lambda: "test")

    module = importlib.import_module("flow_factory.models.bagel.bagel")
    assert isinstance(module.BagelAdapter.context_parallel_capability.layout, ContextParallelLayout)
    assert module.BagelAdapter.context_parallel_capability.tensor_parallel is True
    assert module.BagelAdapter.sequence_parallel_by_default is False
    with pytest.raises(ValueError, match="model-owned packed boundaries"):
        module.BagelAdapter.compose_context_parallel_sequence_boundaries(torch.nn.Identity())
    rope_module = importlib.import_module("flow_factory.models.bagel.modeling.qwen2.modeling_qwen2")

    calls = []
    pipeline = SimpleNamespace(vae=SimpleNamespace(reg=SimpleNamespace(sample=True)))
    monkeypatch.setattr(
        module.BagelPseudoPipeline,
        "from_pretrained",
        lambda path, **kwargs: calls.append((path, kwargs)) or pipeline,
    )
    adapter = object.__new__(module.BagelAdapter)
    adapter._model_path = "model"
    adapter._tokenizer = SimpleNamespace(pad_token_id=151643)
    adapter.model_args = SimpleNamespace(extra_kwargs={})

    assert adapter.load_pipeline() is pipeline
    assert calls == [
        (
            "model",
            {
                "low_cpu_mem_usage": False,
                "component_dtypes": {},
                "pad_token_id": 151643,
            },
        )
    ]
    assert not pipeline.vae.reg.sample
    assert not module.BagelAdapter.supports_fsdp2_cpu_efficient_loading
    legacy_inv_freq, _ = rope_module.Qwen2RotaryEmbedding.compute_default_rope_parameters(
        None,
        dim=8,
        base=10_000.0,
    )
    partial_inv_freq, _ = rope_module.Qwen2RotaryEmbedding.compute_default_rope_parameters(
        SimpleNamespace(
            rope_theta=10_000.0,
            head_dim=8,
            hidden_size=8,
            num_attention_heads=1,
            partial_rotary_factor=0.5,
        )
    )
    assert legacy_inv_freq.shape == (4,)
    assert partial_inv_freq.shape == (2,)


def test_flux3_loader_builds_modular_pipeline_and_rewrites_local_specs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    module = importlib.import_module("flow_factory.models.flux.flux3")
    if module._FLUX3_IMPORT_ERROR is not None:
        # Without the pinned diffusers submodule the adapter deliberately binds
        # every FLUX.3 symbol to `typing.Any`, so `ModularPipeline` is not a class
        # and cannot be monkeypatched.
        pytest.skip(f"diffusers build without FLUX.3 support: {module._FLUX3_IMPORT_ERROR}")
    spec = SimpleNamespace(
        pretrained_model_name_or_path="black-forest-labs/flux-3-image-klein-base", revision="main"
    )
    pipeline = SimpleNamespace(
        pretrained_component_names=["transformer"],
        _component_specs={"transformer": spec},
    )
    calls = []

    monkeypatch.setattr(
        module.ModularPipeline,
        "from_pretrained",
        lambda path: calls.append(path) or pipeline,
    )
    adapter = object.__new__(module.Flux3Adapter)
    adapter.config = SimpleNamespace(
        parallelism_args=SimpleNamespace(effective_context_parallel_size=1)
    )
    assert adapter.context_parallel_capability.layout.value == "flux3_image_text_reference_modes"
    assert adapter.context_parallel_capability.tensor_parallel
    adapter.model_args = SimpleNamespace(model_name_or_path=str(tmp_path))

    assert adapter.load_pipeline() is pipeline
    assert calls == [str(tmp_path)]
    assert spec.pretrained_model_name_or_path == str(tmp_path)
    assert spec.revision is None
    assert module.Flux3Adapter.supports_fsdp2_cpu_efficient_loading
    assert module.Flux3Adapter.ddp_find_unused_parameters


def test_all_registered_adapters_have_an_audited_load_pipeline() -> None:
    from flow_factory.models.registry import list_registered_models

    registered_paths = set(list_registered_models().values())
    audited_paths = {
        f"{module_name}.{adapter_name}" for module_name, adapter_name in _CLASSIC_ADAPTERS
    } | {
        "flow_factory.models.flux.flux3.Flux3Adapter",
        "flow_factory.models.bagel.bagel.BagelAdapter",
        "flow_factory.models.sensenova.sensenova.SenseNovaAdapter",
        "flow_factory.models.magi2.adapter.Magi2Adapter",
        "flow_factory.models.minimax_h3.adapters.MiniMaxH3T2VAAdapter",
        "flow_factory.models.minimax_h3.adapters.MiniMaxH3FL2VAAdapter",
        "flow_factory.models.minimax_h3.adapters.MiniMaxH3Ref2VAAdapter",
    }

    assert audited_paths == registered_paths


def test_model_type_literal_matches_registered_model_keys() -> None:
    from flow_factory.hparams.model_args import ModelArguments
    from flow_factory.models.registry import list_registered_models

    model_type = get_type_hints(ModelArguments)["model_type"]

    assert set(get_args(model_type)) == set(list_registered_models())


def test_model_specific_load_dtype_defaults_are_explicit_and_narrow() -> None:
    from flow_factory.models.flux.flux3 import Flux3Adapter
    from flow_factory.models.minimax_h3.adapters import (
        MiniMaxH3FL2VAAdapter,
        MiniMaxH3Ref2VAAdapter,
        MiniMaxH3T2VAAdapter,
    )
    from flow_factory.models.wan.wan2_i2v import Wan2_I2V_Adapter
    from flow_factory.models.wan.wan2_t2v import Wan2_T2V_Adapter
    from flow_factory.models.z_image.z_image import ZImageAdapter

    assert {
        adapter.component_load_dtype_defaults
        for adapter in (
            MiniMaxH3T2VAAdapter,
            MiniMaxH3FL2VAAdapter,
            MiniMaxH3Ref2VAAdapter,
        )
    } == {torch.bfloat16}
    assert all(
        adapter.supports_fsdp2_cpu_efficient_loading
        for adapter in (
            Flux3Adapter,
            MiniMaxH3T2VAAdapter,
            MiniMaxH3FL2VAAdapter,
            MiniMaxH3Ref2VAAdapter,
        )
    )
    expected_wan_defaults = {
        "transformers": torch.bfloat16,
        "text_encoders": torch.bfloat16,
        "vae": torch.float32,
    }
    assert dict(Flux3Adapter.component_load_dtype_defaults) == expected_wan_defaults
    assert Wan2_T2V_Adapter.component_load_dtype_defaults == expected_wan_defaults
    assert Wan2_I2V_Adapter.component_load_dtype_defaults == {
        **expected_wan_defaults,
        "image_encoder": torch.float32,
    }
    assert ZImageAdapter.component_load_dtype_defaults == {"transformer": torch.float32}


def test_priority_model_loading_topologies_remain_explicit() -> None:
    from flow_factory.models.ltx2.ltx2_t2av import LTX2_T2AV_Adapter
    from flow_factory.models.qwen_image.qwen_image_edit_plus import (
        QwenImageEditPlusAdapter,
    )
    from flow_factory.models.sensenova.sensenova import SenseNovaAdapter
    from flow_factory.models.wan.wan2_t2v import Wan2_T2V_Adapter

    ltx2 = object.__new__(LTX2_T2AV_Adapter)
    assert {"vae", "audio_vae", "connectors", "vocoder"}.issubset(ltx2.inference_modules)
    assert Wan2_T2V_Adapter.component_load_dtype_defaults["transformers"] is torch.bfloat16
    assert Wan2_T2V_Adapter.ddp_find_unused_parameters
    assert QwenImageEditPlusAdapter.ddp_find_unused_parameters
    assert not SenseNovaAdapter.supports_fsdp2_cpu_efficient_loading
    assert SenseNovaAdapter.context_parallel_capability.layout == "sensenova_prefix_spatial_flow"
    assert SenseNovaAdapter.context_parallel_capability.tensor_parallel
