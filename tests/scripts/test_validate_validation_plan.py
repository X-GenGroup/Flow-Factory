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

"""Prove selected-plan coverage, evidence identity and minimum topology boundaries."""

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "validation_plan", ROOT / "scripts/validate_validation_plan.py"
)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)
COMMIT = "a" * 40


@pytest.fixture
def plan():
    return {
        "schema_version": 1,
        "base_commit": "b" * 40,
        "tested_commit": COMMIT,
        "risk": "R4",
        "owners": ["shared owner"],
        "facets": ["execution"],
        "artifacts": {"tests/example.py": "f" * 64},
        "obligations": [
            {"id": "contract", "description": "The affected contract", "required": True}
        ],
        "cases": [
            {
                "id": "contract-test",
                "selected": True,
                "covers": ["contract"],
                "reason": "Exercise the changed boundary",
                "fixture": "Controlled runtime",
                "command": ["python3", "-m", "pytest", "tests/example.py"],
                "qa": "Q0",
                "backend": "cpu",
                "topology": {
                    "nodes": 1,
                    "ranks_per_node": 1,
                    "dp_replicate": 1,
                    "dp_shard": 1,
                    "tp": 1,
                    "cp": 1,
                    "ep": 1,
                },
                "oracle": {
                    "kind": "assertions",
                    "description": "Explicit contract assertions",
                    "reward": "none",
                },
            }
        ],
    }


def results(plan):
    case = plan["cases"][0]
    world = case["topology"]["nodes"] * case["topology"]["ranks_per_node"]
    runtime = {
        "world_size": world,
        "ranks_completed": list(range(world)),
        "device": "cpu" if case["backend"] in {"cpu", "gloo"} else "cuda",
        "distributed_type": {
            "cpu": "NO",
            "cuda": "NO",
            "gloo": "PROCESS_GROUP",
            "nccl": "PROCESS_GROUP",
            "tp": "PROCESS_GROUP",
            "ddp": "MULTI_GPU",
            "zero1": "DEEPSPEED",
            "zero2": "DEEPSPEED",
            "fsdp1": "FSDP",
            "fsdp2": "FSDP",
        }[case["backend"]],
    }
    if case["backend"] in ("zero1", "zero2"):
        runtime["zero_stage"] = int(case["backend"][-1])
    if case["backend"] in ("fsdp1", "fsdp2"):
        runtime["fsdp_version"] = int(case["backend"][-1])
    if case["backend"] in {"gloo", "nccl", "tp"}:
        runtime["process_group_backend"] = "gloo" if case["backend"] == "gloo" else "nccl"
    return {
        "schema_version": 1,
        "tested_commit": plan["tested_commit"],
        "plan_sha256": validator.plan_sha256(plan),
        "artifacts": copy.deepcopy(plan["artifacts"]),
        "environment": {"python": "3.10", "hardware": "CPU", "packages": {"pytest": "9.0"}},
        "cases": [
            {
                "id": case["id"],
                "status": "pass",
                "execution_scope": case.get("execution_scope", "runtime"),
                "backend": case["backend"],
                "topology": copy.deepcopy(case["topology"]),
                "command": list(case["command"]),
                "runtime": runtime,
                "evidence": {".scratch/test.log": "e" * 64},
                "observations": {"exit_code": 0},
            }
        ],
    }


def check(plan, actual=None):
    return validator.validate_results(
        plan, results(plan) if actual is None else actual, expected_commit=COMMIT
    )


@pytest.mark.parametrize(
    "qa,backend,dimensions",
    [
        ("Q0", "cpu", {}),
        ("Q0", "gloo", {"ranks_per_node": 2, "dp_replicate": 2}),
        ("Q1", "cuda", {}),
        ("Q2", "ddp", {"ranks_per_node": 2, "dp_replicate": 2}),
        ("Q2", "ddp", {"nodes": 2, "dp_replicate": 2}),
        ("Q2", "zero2", {"ranks_per_node": 2, "dp_replicate": 2}),
        ("Q2", "fsdp2", {"ranks_per_node": 2, "dp_shard": 2}),
        ("Q2", "tp", {"ranks_per_node": 2, "tp": 2}),
        ("Q2", "fsdp2", {"ranks_per_node": 4, "dp_shard": 2, "tp": 2}),
        ("Q3", "cuda", {}),
    ],
)
def test_risk_does_not_force_qa_or_gpu_count(plan, qa, backend, dimensions):
    plan["cases"][0].update(qa=qa, backend=backend)
    plan["cases"][0]["topology"].update(dimensions)
    assert check(plan)["status"] == "pass"


@pytest.mark.parametrize(
    "backend,dimensions,match",
    [
        ("fsdp2", {"ranks_per_node": 2, "tp": 2}, "dp_shard"),
        ("ddp", {"ranks_per_node": 2, "tp": 2}, "DDP"),
        ("tp", {"ranks_per_node": 4, "tp": 2}, "placement"),
        ("fsdp2", {"ranks_per_node": 4, "dp_shard": 2, "cp": 2}, "CP/EP"),
        ("fsdp2", {"ranks_per_node": 4, "dp_shard": 2, "ep": 2}, "CP/EP"),
        ("zero2", {"ranks_per_node": 4, "dp_shard": 2, "tp": 2}, "unsupported"),
        ("zero2", {"ranks_per_node": 2, "dp_shard": 2}, "replicated data ranks"),
        ("zero2", {"ranks_per_node": 4, "dp_replicate": 2, "dp_shard": 2}, "unsupported"),
    ],
)
def test_invalid_or_unimplemented_mesh_is_rejected(plan, backend, dimensions, match):
    plan["cases"][0].update(qa="Q2", backend=backend)
    plan["cases"][0]["topology"].update(dimensions)
    with pytest.raises(ValueError, match=match):
        validator.validate_plan(plan)


@pytest.mark.parametrize("backend,qa", [("gloo", "Q0"), ("nccl", "Q2")])
def test_explicit_topology_probe_can_record_cp_groups_without_claiming_model_execution(
    plan, backend, qa
):
    case = plan["cases"][0]
    case.update(backend=backend, qa=qa, execution_scope="topology_only")
    case["topology"].update(ranks_per_node=8, dp_shard=2, tp=2, cp=2)
    assert check(plan)["status"] == "pass"
    observed = results(plan)
    observed["cases"][0].pop("execution_scope")
    with pytest.raises(ValueError, match="observed execution_scope"):
        check(plan, observed)
    observed = results(plan)
    observed["cases"][0]["runtime"]["process_group_backend"] = "wrong"
    with pytest.raises(ValueError, match="does not establish"):
        check(plan, observed)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"backend": "fsdp2"}, "raw Gloo or NCCL"),
        ({"qa": "Q3"}, "cannot qualify a real model"),
        ({"execution_scope": "model_probe"}, "bounded FSDP2 Q2"),
        ({"execution_scope": []}, "unknown execution_scope"),
        ({"oracle": {"kind": "numerical", "reward": "none"}}, "requires assertions"),
        ({"oracle": {"kind": "assertions", "reward": "varying"}}, "requires assertions"),
    ],
)
def test_topology_scope_does_not_weaken_production_capability_gates(plan, mutation, match):
    case = plan["cases"][0]
    case.update(backend="nccl", qa="Q2", execution_scope="topology_only")
    case["topology"].update(ranks_per_node=2, cp=2)
    case.update(mutation)
    with pytest.raises(ValueError, match=match):
        validator.validate_plan(plan)


def test_topology_scope_does_not_add_ep_or_unscoped_nccl(plan):
    case = plan["cases"][0]
    case.update(backend="nccl", qa="Q2")
    case["topology"].update(ranks_per_node=2, dp_replicate=2)
    with pytest.raises(ValueError, match="raw NCCL requires execution_scope"):
        validator.validate_plan(plan)
    case["execution_scope"] = "topology_only"
    case["topology"].update(dp_replicate=1, ep=2)
    with pytest.raises(ValueError, match="does not define EP ownership"):
        validator.validate_plan(plan)


def _model_probe(plan):
    case = plan["cases"][0]
    case.update(backend="fsdp2", qa="Q2", execution_scope="model_probe")
    case["topology"].update(ranks_per_node=4, dp_shard=2, cp=2)
    case["oracle"]["kind"] = "numerical"
    return case


def test_bounded_cp_model_probe_requires_explicit_numerical_evidence(plan):
    _model_probe(plan)
    observed = results(plan)
    with pytest.raises(ValueError, match="elementwise comparison"):
        check(plan, observed)
    observed["cases"][0]["observations"].update(elementwise_comparison=True, nonzero_gradients=True)
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["execution_scope"] = "runtime"
    with pytest.raises(ValueError, match="observed execution_scope"):
        check(plan, observed)


def test_wan_sft_cp_runtime_requires_matching_capability_observations(plan):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="wan-sft-ulysses-bf16-v1")
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(elementwise_comparison=True, nonzero_gradients=True)
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    observed["cases"][0]["observations"]["execution_capability"] = case["execution_capability"]
    assert check(plan, observed)["status"] == "pass"
    case["topology"].update(tp=2, ranks_per_node=8)
    with pytest.raises(ValueError, match="without TP/replication"):
        validator.validate_plan(plan)
    case["execution_capability"] = "wan-sft-tp-ulysses-bf16-fp32-sdpa-v1"
    validator.validate_plan(plan)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="requires TP>=2"):
        validator.validate_plan(plan)


def test_tp_cp_probe_requires_its_own_capability(plan):
    case = _model_probe(plan)
    case["topology"].update(tp=2, ranks_per_node=8)
    with pytest.raises(ValueError, match="declared numerical capability"):
        validator.validate_plan(plan)
    case["execution_capability"] = "wan-tp-ulysses-fp32-probe-v1"
    validator.validate_plan(plan)


@pytest.mark.parametrize("tp", [1, 2])
def test_cp_state_capability_requires_real_sharded_numerical_evidence(plan, tp):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="wan-cp-state-v1")
    case["topology"].update(tp=tp, ranks_per_node=4 * tp)
    validator.validate_plan(plan)
    case["oracle"]["kind"] = "assertions"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "trainer,reward",
    [("grpo", "varying"), ("dmd2", "none"), ("nft", "varying"), ("art", "varying")],
)
def test_cp_online_capability_enforces_its_feedback_contract(plan, trainer, reward):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability=f"wan-{trainer}-cp-v1")
    if trainer == "art":
        case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"].update(kind="numerical", reward=reward)
    validator.validate_plan(plan)
    case["oracle"]["reward"] = "none" if reward == "varying" else "varying"
    with pytest.raises(ValueError, match="numerical oracle with reward"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "capability",
    ["flux-grpo-guard-cp-v1", "flux-dppo-cp-v1", "flux-nft-cp-v1", "qwen-image-grpo-guard-cp-v1"],
)
def test_flux_cp_evidence_requires_its_actual_capability(plan, capability):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability=capability)
    case["oracle"].update(kind="numerical", reward="varying")
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability="wan-grpo-cp-v1",
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=True,
    )
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    observed["cases"][0]["observations"]["execution_capability"] = capability
    assert check(plan, observed)["status"] == "pass"


def test_flux_nft_evidence_still_requires_its_cp_only_topology(plan):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="flux-nft-cp-v1")
    case["oracle"].update(kind="numerical", reward="varying")
    case["topology"].update(tp=2, ranks_per_node=8)
    with pytest.raises(ValueError, match="Flux CP evidence requires TP=1"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "capability",
    ["flux-grpo-guard-cp-v1", "flux-dppo-cp-v1", "flux-nft-cp-v1"],
)
@pytest.mark.parametrize(
    "mutation,message",
    [
        ({"topology": {"tp": 4, "ranks_per_node": 16}}, "Flux .*CP evidence requires TP="),
        ({"topology": {"ep": 2, "ranks_per_node": 8}}, "declared supported capability"),
        ({"topology": {"dp_replicate": 2, "ranks_per_node": 8}}, "without replication"),
        ({"topology": {"dp_shard": 1, "ranks_per_node": 2}}, "dp_shard >= 2"),
        ({"backend": "ddp"}, "requires FSDP2 Q2"),
        ({"qa": "Q1"}, "requires FSDP2 Q2"),
        ({"oracle": {"reward": "none"}}, "numerical oracle with reward=varying"),
        ({"oracle": {"kind": "assertions"}}, "numerical oracle"),
        ({"execution_capability": "flux-grpo-cp-v1"}, "declared supported capability"),
    ],
)
def test_flux_cp_evidence_preserves_runtime_boundaries(plan, capability, mutation, message):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability=capability)
    case["oracle"].update(kind="numerical", reward="varying")
    for key, value in mutation.items():
        if isinstance(value, dict):
            case[key].update(value)
        else:
            case[key] = value
    with pytest.raises(ValueError, match=message):
        validator.validate_plan(plan)


@pytest.mark.parametrize("tp", [1, 2])
def test_cp_evaluation_requires_native_numerical_and_varying_reward_evidence(plan, tp):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="wan-cp-evaluation-v1")
    case["topology"].update(tp=tp, ranks_per_node=4 * tp)
    case["oracle"].update(kind="numerical", reward="varying")
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability="wan-cp-evaluation-v1",
        elementwise_comparison=True,
        nonzero_gradients=True,
    )
    with pytest.raises(ValueError, match="missing reward variation"):
        check(plan, observed)
    observed["cases"][0]["observations"]["varying_rewards"] = True
    assert check(plan, observed)["status"] == "pass"
    case["oracle"]["kind"] = "assertions"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


def test_feedback_probe_cannot_claim_a_model_update(plan):
    case = _model_probe(plan)
    case.update(execution_scope="feedback_probe", backend="gloo", qa="Q0")
    case["oracle"].update(kind="assertions", reward="varying")
    validator.validate_plan(plan)
    case["oracle"]["kind"] = "numerical"
    with pytest.raises(ValueError, match="not a model update claim"):
        validator.validate_plan(plan)
    case["oracle"].update(kind="assertions", reward="none")
    with pytest.raises(ValueError, match="varying reward assertions"):
        validator.validate_plan(plan)


def test_feedback_probe_accepts_tp_peers_and_requires_the_declared_cpu_ranks(plan):
    case = _model_probe(plan)
    case.update(execution_scope="feedback_probe", backend="gloo", qa="Q0")
    case["topology"].update(tp=2, cp=1)
    case["oracle"].update(kind="assertions", reward="varying")
    validator.validate_plan(plan)
    assert check(plan)["status"] == "pass"
    observed = results(plan)
    observed["cases"][0]["runtime"]["world_size"] = 1
    with pytest.raises(ValueError, match="world_size"):
        check(plan, observed)
    observed = results(plan)
    observed["cases"][0]["runtime"]["ranks_completed"] = [0]
    with pytest.raises(ValueError, match="rank"):
        check(plan, observed)


@pytest.mark.parametrize("invalid", ["no_model_peers", "backend", "ep", "qa"])
def test_feedback_probe_retains_model_peer_and_resource_restrictions(plan, invalid):
    case = _model_probe(plan)
    case.update(execution_scope="feedback_probe", backend="gloo", qa="Q0")
    case["topology"].update(tp=2, cp=1)
    case["oracle"].update(kind="assertions", reward="varying")
    if invalid == "no_model_peers":
        case["topology"].update(tp=1, ranks_per_node=2)
    elif invalid == "backend":
        case["backend"] = "nccl"
    elif invalid == "ep":
        case["topology"].update(ep=2, ranks_per_node=8)
    else:
        case["qa"] = "Q2"
    with pytest.raises(ValueError, match="CPU/Gloo model-parallel peers without EP"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"backend": "ddp"}, "bounded FSDP2 Q2"),
        ({"qa": "Q3"}, "bounded FSDP2 Q2"),
        ({"execution_scope": "runtime"}, "CP/EP execution"),
        ({"oracle": {"kind": "assertions", "reward": "none"}}, "numerical oracle"),
        ({"oracle": {"kind": "numerical", "reward": "varying"}}, "without reward"),
    ],
)
def test_model_probe_does_not_advertise_production_cp(plan, mutation, match):
    _model_probe(plan).update(mutation)
    with pytest.raises(ValueError, match=match):
        validator.validate_plan(plan)


@pytest.mark.parametrize("axis", ["tp", "ep", "dp_replicate"])
def test_model_probe_rejects_unqualified_compositions(plan, axis):
    case = _model_probe(plan)
    case["topology"].update(ranks_per_node=8)
    case["topology"][axis] = 2
    message = "declared numerical capability" if axis == "tp" else "without EP/replication"
    with pytest.raises(ValueError, match=message):
        validator.validate_plan(plan)


@pytest.mark.parametrize("target", ["cases", "obligations"])
def test_duplicate_plan_ids_are_rejected(plan, target):
    plan[target].append(copy.deepcopy(plan[target][0]))
    with pytest.raises(ValueError, match="duplicate"):
        validator.validate_plan(plan)


def test_unknown_and_uncovered_obligations_are_rejected(plan):
    plan["cases"][0]["covers"] = ["typo"]
    with pytest.raises(ValueError, match="unknown obligation"):
        validator.validate_plan(plan)
    plan["cases"][0]["covers"] = ["contract"]
    plan["cases"][0]["selected"] = False
    with pytest.raises(ValueError, match="uncovered"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("tested_commit", "c" * 40, "stale tested commit"),
        ("plan_sha256", "0" * 64, "stale plan"),
        ("artifacts", {"tests/example.py": "1" * 64}, "test/config"),
    ],
)
def test_stale_result_identity_is_rejected(plan, field, value, match):
    actual = results(plan)
    actual[field] = value
    with pytest.raises(ValueError, match=match):
        check(plan, actual)


def test_matching_stale_plan_and_results_do_not_evade_expected_commit(plan):
    plan["tested_commit"] = "c" * 40
    with pytest.raises(ValueError, match="plan: stale"):
        check(plan)


@pytest.mark.parametrize(
    "field,value",
    [
        ("backend", "ddp"),
        ("topology", {"nodes": 32}),
        ("command", ["true"]),
    ],
)
def test_backend_topology_and_command_are_observed_not_just_labels(plan, field, value):
    actual = results(plan)
    actual["cases"][0][field] = value
    with pytest.raises(ValueError, match=f"observed {field}"):
        check(plan, actual)


@pytest.mark.parametrize(
    "field,value",
    [
        ("distributed_type", "MULTI_GPU"),
        ("fsdp_version", 1),
        ("ranks_completed", [0]),
        ("world_size", 1),
    ],
)
def test_fsdp_label_cannot_replace_runtime_plugin_or_rank_completion(plan, field, value):
    plan["cases"][0].update(qa="Q2", backend="fsdp2")
    plan["cases"][0]["topology"].update(ranks_per_node=2, dp_shard=2)
    actual = results(plan)
    actual["cases"][0]["runtime"][field] = value
    with pytest.raises(ValueError, match="observed|rank completed"):
        check(plan, actual)


def test_missing_required_evidence_is_blocked_not_pass(plan):
    actual = results(plan)
    actual["cases"] = []
    report = check(plan, actual)
    assert report == {
        "status": "blocked",
        "cases": {"contract-test": "blocked"},
        "uncovered_obligations": ["contract"],
    }


@pytest.mark.parametrize("status", ["fail", "blocked"])
def test_failed_or_unavailable_required_case_does_not_pass(plan, status):
    actual = results(plan)
    actual["cases"] = [
        {"id": "contract-test", "status": status, "reason": "Observed failure or missing resource"}
    ]
    assert check(plan, actual)["status"] == status


def test_unselected_optional_experiment_is_not_a_gate(plan):
    plan["obligations"].append(
        {"id": "capacity", "description": "Unchanged capacity experiment", "required": False}
    )
    optional = copy.deepcopy(plan["cases"][0])
    optional.update(id="optional", covers=["capacity"], selected=False, reason="Outside this diff")
    plan["cases"].append(optional)
    actual = results(plan)
    actual["cases"].append(
        {"id": "optional", "status": "not_selected", "reason": "Outside this diff"}
    )
    assert check(plan, actual)["status"] == "pass"
    actual["cases"][0]["status"] = "not_selected"
    with pytest.raises(ValueError, match="disagrees"):
        check(plan, actual)


def test_duplicate_and_unknown_result_ids_are_rejected(plan):
    actual = results(plan)
    actual["cases"].append(copy.deepcopy(actual["cases"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        check(plan, actual)
    actual["cases"][1]["id"] = "unknown"
    with pytest.raises(ValueError, match="unknown result"):
        check(plan, actual)


def trace(overlap=True):
    steps = [
        ("a", "submit"),
        ("b", "submit"),
        ("a", "ready"),
        ("a", "optimize_start"),
        ("a", "optimize_end"),
        ("b", "ready"),
        ("b", "optimize_start"),
        ("b", "optimize_end"),
    ]
    if not overlap:
        steps.insert(3, steps.pop(5))
    return [{"unit": unit, "event": event} for unit, event in steps]


def test_overlap_requires_event_order_not_elapsed_time(plan):
    plan["cases"][0]["oracle"].update(kind="overlap_order", reward="constant")
    actual = results(plan)
    observed = actual["cases"][0]["observations"]
    observed["overlap_seconds"] = 5.0
    with pytest.raises(ValueError, match="ordered events"):
        check(plan, actual)
    observed["events"] = trace(False)
    with pytest.raises(ValueError, match="never started"):
        check(plan, actual)
    observed["events"] = trace()
    assert check(plan, actual)["status"] == "pass"
    observed["events"].pop()
    with pytest.raises(ValueError, match="no pending work"):
        check(plan, actual)


def test_controlled_overlap_does_not_claim_measured_performance(plan):
    plan["cases"][0]["oracle"]["kind"] = "overlap_timing"
    actual = results(plan)
    actual["cases"][0]["observations"].update(
        events=trace(), artificial_delay=True, overlap_seconds=1.0
    )
    with pytest.raises(ValueError, match="controlled delays"):
        check(plan, actual)


def test_constant_or_zero_gradient_fixture_does_not_prove_numerical_update(plan):
    plan["cases"][0]["oracle"].update(kind="numerical", reward="constant")
    with pytest.raises(ValueError, match="constant rewards"):
        validator.validate_plan(plan)
    plan["cases"][0]["oracle"]["reward"] = "varying"
    actual = results(plan)
    with pytest.raises(ValueError, match="elementwise"):
        check(plan, actual)
    actual["cases"][0]["observations"].update(
        elementwise_comparison=True, nonzero_gradients=True, varying_rewards=True
    )
    assert check(plan, actual)["status"] == "pass"


def test_source_artifacts_are_checked_against_git_not_only_result_echo(plan):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    plan.update(base_commit=commit, tested_commit=commit)
    content = subprocess.check_output(
        ["git", "show", f"{commit}:requirements/quality.txt"], cwd=ROOT
    )
    plan["artifacts"] = {"requirements/quality.txt": hashlib.sha256(content).hexdigest()}
    validator.verify_source(plan, ROOT)
    plan["artifacts"]["requirements/quality.txt"] = "0" * 64
    with pytest.raises(ValueError, match="differs from tested commit"):
        validator.verify_source(plan, ROOT)


def test_cli_distinguishes_structural_success_missing_evidence_and_real_source_identity(
    plan, tmp_path
):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    content = subprocess.check_output(
        ["git", "show", f"{commit}:requirements/quality.txt"], cwd=ROOT
    )
    plan.update(base_commit=commit, tested_commit=commit)
    plan["artifacts"] = {"requirements/quality.txt": hashlib.sha256(content).hexdigest()}
    plan_path, result_path = tmp_path / "plan.json", tmp_path / "results.json"
    plan_path.write_text(json.dumps(plan))
    command = [sys.executable, str(ROOT / "scripts/validate_validation_plan.py"), str(plan_path)]
    structural = subprocess.run(command, capture_output=True, text=True)
    assert structural.returncode == 0 and '"status": "plan_valid"' in structural.stdout
    actual = results(plan)
    result_path.write_text(json.dumps(actual))
    command += ["--results", str(result_path)]
    assert subprocess.run(command, capture_output=True).returncode == 2
    command += ["--expected-commit", commit]
    assert subprocess.run(command, capture_output=True).returncode == 0
    actual["cases"] = []
    result_path.write_text(json.dumps(actual))
    blocked = subprocess.run(command, capture_output=True, text=True)
    assert blocked.returncode == 1 and '"status": "blocked"' in blocked.stdout
    plan["artifacts"]["requirements/quality.txt"] = "0" * 64
    plan_path.write_text(json.dumps(plan))
    assert subprocess.run(command, capture_output=True).returncode == 2


@pytest.mark.parametrize("family,tp", [("flux", 1), ("wan", 1), ("wan", 2)])
def test_offline_dpo_cp_requires_reward_free_native_evidence(plan, family, tp):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability=f"{family}-offline-dpo-cp-v1")
    case["topology"].update(tp=tp, ranks_per_node=4 * tp)
    case["oracle"].update(kind="numerical", reward="none")
    validator.validate_plan(plan)
    case["oracle"]["reward"] = "varying"
    with pytest.raises(ValueError, match="numerical oracle with reward=none"):
        validator.validate_plan(plan)


def test_flux_offline_dpo_does_not_admit_tp_cp(plan):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="flux-offline-dpo-cp-v1")
    case["topology"].update(tp=2, ranks_per_node=8)
    with pytest.raises(ValueError, match="Flux CP evidence requires TP=1"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "mutation,message",
    [
        (
            {"topology": {"tp": 4, "ranks_per_node": 16}},
            "Qwen Guard CP evidence requires TP=1 or 2",
        ),
        ({"oracle": {"reward": "none"}}, "numerical oracle with reward=varying"),
        ({"execution_capability": "qwen-image-dppo-cp-v1"}, "declared supported capability"),
        ({"execution_capability": "qwen-grpo-guard-cp-v1"}, "declared supported capability"),
    ],
)
def test_qwen_cp_evidence_preserves_bounded_runtime(plan, mutation, message):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="qwen-image-grpo-guard-cp-v1")
    case["oracle"].update(kind="numerical", reward="varying")
    for key, value in mutation.items():
        if isinstance(value, dict):
            case[key].update(value)
        else:
            case[key] = value
    with pytest.raises(ValueError, match=message):
        validator.validate_plan(plan)


def test_dgpo_runtime_evidence_requires_varying_reward_and_exact_capability(plan):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="wan-dgpo-cp-v1")
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"].update(kind="numerical", reward="varying")
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability="wan-nft-cp-v1",
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=True,
    )
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    observed["cases"][0]["observations"]["execution_capability"] = "wan-dgpo-cp-v1"
    assert check(plan, observed)["status"] == "pass"
    case["oracle"]["reward"] = "none"
    with pytest.raises(ValueError, match="numerical oracle with reward=varying"):
        validator.validate_plan(plan)


def test_opd_runtime_evidence_requires_no_reward_and_exact_capability(plan):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="wan-opd-cp-v1")
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"].update(kind="numerical", reward="none")
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability="wan-opd-cp-v1",
        elementwise_comparison=True,
        nonzero_gradients=True,
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "wan-dmd2-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["oracle"]["reward"] = "varying"
    with pytest.raises(ValueError, match="numerical oracle with reward=none"):
        validator.validate_plan(plan)


def test_tdm_r1_evidence_requires_varying_feedback_and_exact_capability(plan):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="wan-tdm-r1-cp-v1")
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"].update(kind="numerical", reward="varying")
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability="wan-tdm-r1-cp-v1",
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=True,
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "wan-tdm-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["oracle"]["reward"] = "none"
    with pytest.raises(ValueError, match="numerical oracle with reward=varying"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "scope,capability",
    [
        ("model_probe", "wan-i2v-tp-ulysses-fp32-probe-v1"),
        ("runtime", "wan-i2v-tdm-cp-v1"),
    ],
)
def test_wan_i2v_evidence_requires_exact_capability_and_bounded_topology(plan, scope, capability):
    case = _model_probe(plan)
    case.update(execution_scope=scope, execution_capability=capability)
    case["topology"].update(tp=2, ranks_per_node=8)
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "wan-tdm-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="Wan I2V .* evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)


@pytest.mark.parametrize("tp", [1, 2])
def test_qwen_guard_tp_cp_evidence_is_bounded_to_native_topology(plan, tp):
    case = _model_probe(plan)
    case.update(execution_scope="runtime", execution_capability="qwen-image-grpo-guard-cp-v1")
    case["topology"].update(tp=tp, ranks_per_node=4 * tp)
    case["oracle"].update(kind="numerical", reward="varying")
    validator.validate_plan(plan)
    for capability in ("qwen-image-awm-cp-v1", "qwen-image-crd-cp-v1"):
        case["execution_capability"] = capability
        if tp == 2:
            with pytest.raises(ValueError, match="Qwen CP evidence requires TP=1"):
                validator.validate_plan(plan)
        else:
            validator.validate_plan(plan)


def test_qwen_reference_evidence_requires_exact_dp_tp_cp_mesh(plan):
    case = _model_probe(plan)
    case["execution_capability"] = "qwen-image-tp-ulysses-fp32-probe-v1"
    case["topology"].update(tp=2, ranks_per_node=8)
    validator.validate_plan(plan)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="Qwen reference evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "scope,capability,reward",
    [
        ("model_probe", "flux-kontext-tp-cp-fp32-probe-v1", "none"),
        ("runtime", "flux-kontext-grpo-guard-cp-v1", "varying"),
    ],
)
def test_kontext_evidence_rejects_other_layouts_and_topologies(plan, scope, capability, reward):
    case = _model_probe(plan)
    case.update(execution_scope=scope, execution_capability=capability)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = reward
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=reward == "varying",
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "flux-grpo-guard-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="Flux Kontext .* evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "scope,capability,reward",
    [
        ("model_probe", "qwen-edit-tp-ulysses-fp32-probe-v1", "none"),
        ("runtime", "qwen-image-edit-plus-grpo-guard-cp-v1", "varying"),
        ("model_probe", "qwen21-prefix-tp-ulysses-fp32-probe-v1", "none"),
        ("runtime", "qwen-image-2.1-grpo-guard-cp-v1", "varying"),
    ],
)
def test_qwen_prefix_and_edit_evidence_requires_exact_capability_and_topology(
    plan, scope, capability, reward
):
    case = _model_probe(plan)
    case.update(execution_scope=scope, execution_capability=capability)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = reward
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=reward == "varying",
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "qwen-image-grpo-guard-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="Qwen prefix/edit .* evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = "varying" if reward == "none" else "none"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


def _attention_probe(plan):
    case = plan["cases"][0]
    case.update(
        backend="nccl",
        qa="Q2",
        execution_scope="attention_probe",
        execution_capability="native-ring-bf16-attention-v1",
    )
    case["topology"].update(cp=2, ranks_per_node=2)
    case["oracle"].update(kind="numerical", reward="none")
    return case


def test_attention_probe_requires_real_derivatives_and_exact_transport_identity(plan):
    _attention_probe(plan)
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability="native-ring-bf16-attention-v1",
        elementwise_comparison=True,
        nonzero_gradients=True,
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["nonzero_gradients"] = False
    with pytest.raises(ValueError, match="nonzero"):
        check(plan, observed)
    observed["cases"][0]["observations"]["nonzero_gradients"] = True
    observed["cases"][0]["observations"]["execution_capability"] = "wan-sft-ulysses-bf16-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)


@pytest.mark.parametrize(
    "invalid",
    [
        "tp",
        "dp_shard",
        "dp_replicate",
        "ep",
        "cp",
        "qa",
        "backend",
        "capability",
        "oracle",
        "reward",
    ],
)
def test_attention_probe_cannot_qualify_a_model_or_other_transport(plan, invalid):
    case = _attention_probe(plan)
    if invalid in {"tp", "dp_shard", "dp_replicate", "ep"}:
        case["topology"].update({invalid: 2, "ranks_per_node": 4})
    elif invalid == "cp":
        case["topology"].update(cp=1, ranks_per_node=1)
    elif invalid == "qa":
        case["qa"] = "Q3"
    elif invalid == "backend":
        case["backend"] = "fsdp2"
    elif invalid == "capability":
        case["execution_capability"] = "unqualified"
    elif invalid == "oracle":
        case["oracle"]["kind"] = "assertions"
    else:
        case["oracle"]["reward"] = "varying"
    with pytest.raises(ValueError, match="attention_probe requires"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "capability",
    [
        "wan-remaining-tp-ulysses-fp32-probe-v1",
        "wan-i2v_dual-grpo-cp-v1",
        "wan-i2v_expanded-grpo-cp-v1",
        "wan-flf2v-grpo-cp-v1",
    ],
)
def test_wan_remaining_evidence_requires_exact_capability_topology_and_oracle(plan, capability):
    case = _model_probe(plan)
    probe = capability.endswith("probe-v1")
    case.update(
        execution_scope="model_probe" if probe else "runtime", execution_capability=capability
    )
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"].update(kind="numerical", reward="none" if probe else "varying")
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=not probe,
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "wan-grpo-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="Wan remaining .* evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = "varying" if probe else "none"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "capability",
    ["ltx2-joint-av-tp-ulysses-fp32-probe-v1", "ltx20_t2av-grpo-cp-v1", "ltx23_i2av-grpo-cp-v1"],
)
def test_ltx2_evidence_requires_exact_joint_av_topology_and_oracle(plan, capability):
    case = _model_probe(plan)
    probe = capability.endswith("probe-v1")
    case.update(
        execution_scope="model_probe" if probe else "runtime", execution_capability=capability
    )
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"].update(kind="numerical", reward="none" if probe else "varying")
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=not probe,
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "wan-grpo-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="LTX2 .* evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = "varying" if probe else "none"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "scope,capability,reward",
    [
        ("model_probe", "flux2-packed-tp-sp-cp-fp32-probe-v1", "none"),
        ("runtime", "flux2-grpo-guard-cp-v1", "varying"),
        ("runtime", "flux2-klein-dppo-cp-v1", "varying"),
    ],
)
def test_flux2_evidence_rejects_other_layouts_and_topologies(plan, scope, capability, reward):
    case = _model_probe(plan)
    case.update(execution_scope=scope, execution_capability=capability)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = reward
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=reward == "varying",
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "flux-grpo-guard-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="requires DP2 TP2 CP2"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "scope,capability,reward",
    [
        ("model_probe", "sd35-tp-ulysses-fp32-probe-v1", "none"),
        ("runtime", "sd3-5-dppo-cp-v1", "varying"),
    ],
)
def test_sd35_evidence_requires_declared_geometry_and_oracle(plan, scope, capability, reward):
    case = _model_probe(plan)
    case.update(execution_scope=scope, execution_capability=capability)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = reward
    validator.validate_plan(plan)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = "varying" if reward == "none" else "none"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "scope,capability,reward",
    [
        ("model_probe", "z-image-tp-ulysses-fp32-probe-v1", "none"),
        ("runtime", "z-image-grpo-guard-cp-v1", "varying"),
    ],
)
def test_z_image_evidence_requires_declared_geometry_and_oracle(plan, scope, capability, reward):
    case = _model_probe(plan)
    case.update(execution_scope=scope, execution_capability=capability)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = reward
    validator.validate_plan(plan)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = "varying" if reward == "none" else "none"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "scope,capability,reward",
    [
        ("model_probe", "flux3-packed-tp-sp-cp-fp32-probe-v1", "none"),
        ("runtime", "flux3-grpo-guard-cp-v1", "varying"),
        ("runtime", "flux3-dppo-cp-v1", "varying"),
    ],
)
def test_flux3_evidence_rejects_other_layouts_and_topologies(plan, scope, capability, reward):
    case = _model_probe(plan)
    case.update(execution_scope=scope, execution_capability=capability)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = reward
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=reward == "varying",
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "flux-grpo-guard-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="requires DP2 TP2 CP2"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "scope,capability,reward",
    [
        ("model_probe", "bagel-packed-prefix-tp-ulysses-bf16-probe-v1", "none"),
        ("runtime", "bagel-grpo-guard-cp-v1", "varying"),
    ],
)
def test_bagel_evidence_requires_exact_capability_and_topology(plan, scope, capability, reward):
    case = _model_probe(plan)
    case.update(execution_scope=scope, execution_capability=capability)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = reward
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=reward == "varying",
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "qwen-image-grpo-guard-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="Bagel .* evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = "varying" if reward == "none" else "none"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "capability",
    [
        "minimax-h3-packed-tp-ulysses-fp32-probe-v1",
        "minimax_h3_fl2va-grpo-cp-v1",
        "minimax_h3_ref2va-grpo-cp-v1",
    ],
)
def test_h3_evidence_requires_exact_joint_av_topology_and_oracle(plan, capability):
    case = _model_probe(plan)
    probe = capability.endswith("probe-v1")
    case.update(
        execution_scope="model_probe" if probe else "runtime", execution_capability=capability
    )
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"].update(kind="numerical", reward="none" if probe else "varying")
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=not probe,
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "wan-grpo-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="H3 .* evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = "varying" if probe else "none"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "scope,capability,reward",
    [
        ("model_probe", "sensenova-tp-sp-ulysses-fp32-prefix-probe-v1", "none"),
        ("runtime", "sensenova-grpo-guard-cp-v1", "varying"),
    ],
)
def test_sensenova_evidence_requires_exact_capability_and_topology(plan, scope, capability, reward):
    case = _model_probe(plan)
    case.update(execution_scope=scope, execution_capability=capability)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = reward
    validator.validate_plan(plan)
    observed = results(plan)
    observed["cases"][0]["observations"].update(
        execution_capability=capability,
        elementwise_comparison=True,
        nonzero_gradients=True,
        varying_rewards=reward == "varying",
    )
    assert check(plan, observed)["status"] == "pass"
    observed["cases"][0]["observations"]["execution_capability"] = "qwen-image-grpo-guard-cp-v1"
    with pytest.raises(ValueError, match="observed execution_capability"):
        check(plan, observed)
    case["topology"].update(tp=1, ranks_per_node=4)
    with pytest.raises(ValueError, match="SenseNova .* evidence requires DP2 TP2 CP2"):
        validator.validate_plan(plan)
    case["topology"].update(tp=2, ranks_per_node=8)
    case["oracle"]["reward"] = "varying" if reward == "none" else "none"
    with pytest.raises(ValueError, match="numerical oracle"):
        validator.validate_plan(plan)


@pytest.mark.parametrize(
    "capability",
    ["flux-refl-cp-v1", "ltx2-refl-cp-v1", "sd3-5-flowrdm-cp-v1", "flowrdm-backbone-tp-cp-v1"],
)
def test_reward_cp_evidence_requires_declared_eight_rank_numerical_case(plan, capability):
    case = plan["cases"][0]
    case.update(backend="fsdp2", qa="Q2", execution_capability=capability)
    case["topology"].update(ranks_per_node=8, dp_shard=2, tp=2, cp=2)
    case["oracle"].update(kind="numerical", reward="varying")
    validator.validate_plan(plan)
    case["topology"].update(ranks_per_node=4, tp=1)
    with pytest.raises(ValueError, match="DP2 TP2 CP2"):
        validator.validate_plan(plan)


@pytest.mark.parametrize("transport", ["torch", "deep_ep"])
def test_magi_ep_overlays_existing_ranks_and_requires_observed_ownership(plan, transport):
    case = plan["cases"][0]
    case.update(
        backend="fsdp2",
        qa="Q2",
        execution_capability="magi2-lora-ep-v1",
        ep_backend=transport,
        sequence_parallel=True,
    )
    case["topology"].update(ranks_per_node=8, dp_shard=2, tp=2, cp=2, ep=8)
    case["oracle"].update(kind="numerical")
    actual = results(plan)
    observed = actual["cases"][0]["observations"]
    observed.update(
        execution_capability=case["execution_capability"],
        elementwise_comparison=True,
        nonzero_gradients=True,
        ep_backend=transport,
        ep_size=8,
        sequence_parallel=True,
        expert_ownership=True,
        optimizer_update=True,
    )
    assert check(plan, actual)["status"] == "pass"
    for key in (
        "expert_ownership",
        "ep_backend",
        "ep_size",
        "sequence_parallel",
        "optimizer_update",
    ):
        invalid = copy.deepcopy(actual)
        del invalid["cases"][0]["observations"][key]
        with pytest.raises(ValueError, match="ownership"):
            check(plan, invalid)
    for change in ({"ep": 3}, {"ep": 16}, {"tp": 1}, {"dp_shard": 1}, {"ranks_per_node": 64}):
        invalid = copy.deepcopy(plan)
        invalid["cases"][0]["topology"].update(change)
        with pytest.raises(ValueError):
            validator.validate_plan(invalid)
    hybrid = copy.deepcopy(plan)
    test = hybrid["cases"][0]
    test["ep_backend"] = "deep_ep_hybrid"
    with pytest.raises(ValueError, match="complete nodes"):
        validator.validate_plan(hybrid)
    test["topology"].update(nodes=2, ranks_per_node=4)
    validator.validate_plan(hybrid)
    native = copy.deepcopy(hybrid)
    rdma = native["cases"][0]
    rdma["ep_backend"] = "deep_ep_internode"
    with pytest.raises(ValueError, match="eight-rank"):
        validator.validate_plan(native)
    rdma["topology"].update(ranks_per_node=8, ep=16, dp_shard=4)
    validator.validate_plan(native)
    test["ep_backend"] = "deep_ep"
    with pytest.raises(ValueError, match="node-local"):
        validator.validate_plan(hybrid)
    case["backend"] = "ddp"
    with pytest.raises(ValueError, match="requires FSDP2"):
        validator.validate_plan(plan)


def test_full_magi_ep_requires_updates_in_every_role(plan):
    case = plan["cases"][0]
    case.update(
        backend="fsdp2",
        qa="Q2",
        execution_capability="magi2-full-ep-v1",
        ep_backend="torch",
        expert_roles=["generator", "fake"],
        sequence_parallel=True,
    )
    case["topology"].update(ranks_per_node=8, dp_shard=2, tp=2, cp=2, ep=8)
    case["oracle"].update(kind="numerical")
    actual = results(plan)
    observed = actual["cases"][0]["observations"]
    changes = {
        f"{role}.{kind}": 0.1
        for role in case["expert_roles"]
        for kind in ("experts", "router", "dense")
    }
    observed.update(
        execution_capability=case["execution_capability"],
        ep_backend="torch",
        ep_size=8,
        sequence_parallel=True,
        expert_ownership=True,
        optimizer_update=True,
        elementwise_comparison=True,
        nonzero_gradients=True,
        deltas=changes,
    )
    assert check(plan, actual)["status"] == "pass"
    for bad in [0.0, float("inf"), True]:
        changes["fake.experts"] = bad
        with pytest.raises(ValueError, match="per-role"):
            check(plan, actual)
    case["topology"]["ep"] = 4
    with pytest.raises(ValueError, match="world-wide"):
        validator.validate_plan(plan)


@pytest.mark.parametrize("backend", ["ddp", "fsdp1", "zero1", "zero2"])
def test_local_magi_ep_requires_backend_identity_and_clipped_update_parity(plan, backend):
    case = plan["cases"][0]
    case.update(
        backend=backend,
        qa="Q2",
        execution_capability="magi2-full-local-ep-v1",
        expert_roles=["base"],
        ep_backend="deep_ep",
        sequence_parallel=False,
    )
    case["topology"].update(
        ranks_per_node=8,
        ep=8,
        dp_replicate=1 if backend == "fsdp1" else 8,
        dp_shard=8 if backend == "fsdp1" else 1,
    )
    case["oracle"].update(kind="numerical")
    actual = results(plan)
    result = actual["cases"][0]
    result["observations"].update(
        execution_capability=case["execution_capability"],
        ep_backend="deep_ep",
        ep_size=8,
        sequence_parallel=False,
        expert_ownership=True,
        optimizer_update=True,
        elementwise_comparison=True,
        nonzero_gradients=True,
        deltas={"base.router": 0.01, "base.dense": 0.02, "base.experts": 0.03},
        optimizer_reference_steps=3,
        optimizer_norm_tolerance_fraction=0.023,
        expert_update_parity=True,
    )
    assert check(plan, actual)["status"] == "pass"
    for key, bad in [
        ("optimizer_reference_steps", 1),
        ("expert_update_parity", False),
        ("optimizer_norm_tolerance_fraction", 1.5),
        ("optimizer_norm_tolerance_fraction", True),
        ("optimizer_norm_tolerance_fraction", float("nan")),
    ]:
        changed = copy.deepcopy(actual)
        changed["cases"][0]["observations"][key] = bad
        with pytest.raises(ValueError, match="EP1 optimizer"):
            check(plan, changed)
    field = {"ddp": "distributed_type", "fsdp1": "fsdp_version"}.get(backend, "zero_stage")
    del result["runtime"][field]
    with pytest.raises(ValueError, match="observed runtime"):
        check(plan, actual)
    case["topology"]["ep"] = 4
    with pytest.raises(ValueError, match="world-wide"):
        validator.validate_plan(plan)
    case["topology"]["ep"] = 8
    case["topology"]["tp"] = 2
    with pytest.raises(ValueError, match="requires FSDP2"):
        validator.validate_plan(plan)
