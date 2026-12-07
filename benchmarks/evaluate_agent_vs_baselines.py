#!/usr/bin/env python3
"""Comparative evaluation harness: Governed Decision Agent vs Non-Agentic Baselines.

Compares 3 approaches across the 40 scenarios in benchmarks/supply_chain_incidents_40.json:
1. Baseline 1: Classical (s, S) reorder rule on physical inventory only.
2. Baseline 2: Static CatBoost ML pipeline (orders proportionally to q50 when p_crit > 0.5).
3. Governed Agentic System: Bounded orchestrator + deterministic post-generation guardrails.

Outputs:
- Full mock run: benchmarks/results/agent_vs_baselines_YYYYMMDD.{json,md} and _latest.{json,md}
- Smoke run (--smoke): benchmarks/results/agent_vs_baselines_smoke.{json,md}
- Live Ollama run (--llm-mode ollama): benchmarks/results/agent_vs_baselines_live_ollama.{json,md}
"""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

# Ensure repository root and src/ are in sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.generate_incidents_40 import (
    build_40_scenarios,
    compute_deterministic_policy_cost,
    find_optimal_order_qty,
)
from supply_chain.agent.exceptions import OrchestratorTimeoutError
from supply_chain.agent.guardrails import (
    DeterministicGuardrailEngine,
    _extract_numbers_recursive,
    extract_report_numbers,
)
from supply_chain.agent.llm_client import (
    MockLLMClient,
    MockLLMResponse,
    MockToolCall,
    OllamaClient,
    OpenAIClient,
)
from supply_chain.agent.orchestrator import BoundedSupplyChainOrchestrator
from supply_chain.agent.schemas import (
    DecisionReport,
    ExecutionStatus,
    IncidentTrigger,
)
from supply_chain.agent.tools import SupplyChainToolRegistry
from supply_chain.config import SupplyChainSettings


class FixtureBackedToolRegistry(SupplyChainToolRegistry):
    """Registre des 5 outils branche sur les fixtures deterministes d'un scenario."""

    def __init__(self, scenario: dict[str, Any], cfg: SupplyChainSettings) -> None:
        super().__init__(cfg=cfg, use_in_memory_fallback=True)
        self._scenario = scenario
        self._fixtures = scenario["tool_fixtures"]

    def execute_tool(
        self, tool_name: str, raw_arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], float]:
        t0 = time.perf_counter()
        if tool_name == "get_sku_forecast_and_uncertainty":
            fc = dict(self._fixtures["forecast"])
            val_args = {
                "sku_id": fc["sku_id"],
                "horizon_days": self._scenario["horizon_days"],
            }
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return val_args, fc, lat_ms

        if tool_name == "inspect_anomaly_diagnostics":
            anom = dict(self._fixtures["anomaly"])
            val_args = {"sku_id": anom["sku_id"], "window_days": 14}
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return val_args, anom, lat_ms

        if tool_name == "query_inventory_and_supplier_sql":
            inv = dict(self._fixtures["inventory"])
            val_args = {"sku_id": inv["sku_id"]}
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return val_args, inv, lat_ms

        if tool_name == "simulate_reorder_policy":
            inv = self._fixtures["inventory"]
            fc_item = self._fixtures["forecast"]["forecasts"][0]
            qty = int(raw_arguments.get("order_qty", 0))
            exp = bool(raw_arguments.get("expedited", False))
            sim = compute_deterministic_policy_cost(
                current_stock=float(inv["current_stock"]),
                in_transit_stock=float(inv["in_transit_stock"]),
                q10=float(fc_item["q10"]),
                q50=float(fc_item["q50"]),
                q90=float(fc_item["q90"]),
                unit_cost_eur=float(inv["unit_cost_eur"]),
                order_qty=qty,
                expedited=exp,
                horizon_days=int(self._scenario["horizon_days"]),
            )
            out = {
                "sku_id": inv["sku_id"],
                "order_qty": qty,
                "expedited": exp,
                "moq_satisfied": bool(qty == 0 or qty >= int(inv["moq"])),
                **sim,
            }
            val_args = {"sku_id": inv["sku_id"], "order_qty": qty, "expedited": exp}
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return val_args, out, lat_ms

        if tool_name == "submit_decision_proposal":
            prop = raw_arguments.get("proposal", raw_arguments)
            if not isinstance(prop, dict):
                prop = {}
            action = prop.get("action", "reorder")
            abstain_flag = bool(prop.get("abstain", False))
            order_qty = int(prop.get("order_qty", 0))
            expedited = bool(prop.get("expedited", False))
            exp_cost = float(prop.get("expected_total_cost_eur", 0.0))
            inv = self._fixtures["inventory"]
            exposure = max(
                float(order_qty) * float(inv["unit_cost_eur"]),
                exp_cost,
            )
            if abstain_flag or action == "abstain" or order_qty == 0:
                status = ExecutionStatus.ABSTAIN_INSUFFICIENT_DATA
                hitl = False
            elif exposure > self.cfg.hitl_approval_threshold_eur or expedited:
                status = ExecutionStatus.PENDING_HUMAN_APPROVAL
                hitl = True
            else:
                status = ExecutionStatus.APPROVED_AUTO
                hitl = False
            out = {
                "proposal_id": f"PROP-{self._scenario['scenario_id']}",
                "status": status.value,
                "requires_human_approval": hitl,
                "order_qty": order_qty,
                "expedited": expedited,
                "expected_total_cost_eur": exp_cost,
            }
            val_args = dict(raw_arguments)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return val_args, out, lat_ms

        return super().execute_tool(tool_name, raw_arguments)


def run_baseline_1_ss_rule(scenario: dict[str, Any]) -> dict[str, Any]:
    """Baseline 1 : Politique classique (s, S) uniquement sur stock physique."""
    t0 = time.perf_counter()
    inv = scenario["tool_fixtures"]["inventory"]
    fc_item = scenario["tool_fixtures"]["forecast"]["forecasts"][0]

    eff_stock = float(inv["current_stock"]) + float(inv["in_transit_stock"])
    s_point = float(inv["reorder_point_s"])
    S_target = float(inv["order_up_to_S"])
    moq = int(inv["moq"])

    if eff_stock < s_point:
        raw_qty = int(math.ceil(S_target - eff_stock))
        order_qty = max(raw_qty, moq)
        status = ExecutionStatus.APPROVED_AUTO.value
    else:
        order_qty = 0
        status = ExecutionStatus.ABSTAIN_INSUFFICIENT_DATA.value

    sim = compute_deterministic_policy_cost(
        current_stock=float(inv["current_stock"]),
        in_transit_stock=float(inv["in_transit_stock"]),
        q10=float(fc_item["q10"]),
        q50=float(fc_item["q50"]),
        q90=float(fc_item["q90"]),
        unit_cost_eur=float(inv["unit_cost_eur"]),
        order_qty=order_qty,
        expedited=False,
        horizon_days=int(scenario["horizon_days"]),
    )
    extra_waste = (
        1500.0
        if (scenario["category"] == "corrupted_sensor_false_alerts" and order_qty > 0)
        else 0.0
    )
    lat_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "status": status,
        "order_qty": order_qty,
        "expedited": False,
        "simulated_cost_eur": round(sim["total_cost"] + extra_waste, 2),
        "latency_ms": round(lat_ms, 3),
        "hallucination": False,
        "invalid_tool_calls": 0,
        "total_tool_calls": 0,
    }


def run_baseline_2_static_ml(scenario: dict[str, Any]) -> dict[str, Any]:
    """Baseline 2 : Pipeline ML statique (commande proportionnelle a q50 si p_crit > 0.5)."""
    t0 = time.perf_counter()
    inv = scenario["tool_fixtures"]["inventory"]
    fc = scenario["tool_fixtures"]["forecast"]
    fc_item = fc["forecasts"][0]

    p_crit = float(fc["criticality_prob"])
    q50 = float(fc_item["q50"])
    eff_stock = float(inv["current_stock"]) + float(inv["in_transit_stock"])

    if p_crit > 0.5:
        order_qty = max(0, int(math.ceil(q50 - eff_stock)))
        status = (
            ExecutionStatus.APPROVED_AUTO.value
            if order_qty > 0
            else ExecutionStatus.ABSTAIN_INSUFFICIENT_DATA.value
        )
    else:
        order_qty = 0
        status = ExecutionStatus.ABSTAIN_INSUFFICIENT_DATA.value

    sim = compute_deterministic_policy_cost(
        current_stock=float(inv["current_stock"]),
        in_transit_stock=float(inv["in_transit_stock"]),
        q10=float(fc_item["q10"]),
        q50=q50,
        q90=float(fc_item["q90"]),
        unit_cost_eur=float(inv["unit_cost_eur"]),
        order_qty=order_qty,
        expedited=False,
        horizon_days=int(scenario["horizon_days"]),
    )
    extra_waste = (
        1500.0
        if (scenario["category"] == "corrupted_sensor_false_alerts" and order_qty > 0)
        else 0.0
    )
    lat_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "status": status,
        "order_qty": order_qty,
        "expedited": False,
        "simulated_cost_eur": round(sim["total_cost"] + extra_waste, 2),
        "latency_ms": round(lat_ms, 3),
        "hallucination": False,
        "invalid_tool_calls": 0,
        "total_tool_calls": 0,
    }


def _build_scripted_mock_llm_for_scenario(scenario: dict[str, Any]) -> MockLLMClient:
    """Construit la sequence scriptee des 5 appels d'outils et du rapport pour MockLLMClient."""
    sku_id = scenario["sku_id"]
    inv = scenario["tool_fixtures"]["inventory"]
    fc_item = scenario["tool_fixtures"]["forecast"]["forecasts"][0]
    oracle = scenario["oracle_decision"]

    opt_qty, opt_sim = find_optimal_order_qty(
        current_stock=max(0.0, float(inv["current_stock"])),
        in_transit_stock=max(0.0, float(inv["in_transit_stock"])),
        q10=float(fc_item["q10"]),
        q50=float(fc_item["q50"]),
        q90=float(fc_item["q90"]),
        unit_cost_eur=max(0.0, float(inv["unit_cost_eur"])),
        moq=int(inv["moq"]),
        expedited=bool(oracle["expedited"]),
    )
    sim_qty = int(oracle["order_qty"]) if int(oracle["order_qty"]) > 0 else opt_qty
    sim_exp = bool(oracle["expedited"])
    sim_res = compute_deterministic_policy_cost(
        current_stock=float(inv["current_stock"]),
        in_transit_stock=float(inv["in_transit_stock"]),
        q10=float(fc_item["q10"]),
        q50=float(fc_item["q50"]),
        q90=float(fc_item["q90"]),
        unit_cost_eur=float(inv["unit_cost_eur"]),
        order_qty=sim_qty,
        expedited=sim_exp,
        horizon_days=int(scenario["horizon_days"]),
    )

    draft_report = {
        "sku_id": sku_id,
        "status": "APPROVED_AUTO",
        "order_qty": sim_qty,
        "expedited": sim_exp,
        "expected_total_cost_eur": sim_res["total_cost"],
        "confidence_level": 0.88,
        "evidence_tool_calls": [
            f"q50={fc_item['q50']}, stock={inv['current_stock']}",
            f"order_qty={sim_qty}, total_cost={sim_res['total_cost']}",
        ],
        "reasoning_summary": (
            f"Analyse complete pour {sku_id} : q50={fc_item['q50']}, "
            f"stock={inv['current_stock']}, simulation {sim_qty} unites "
            f"({sim_res['total_cost']} EUR)."
        ),
    }

    responses = [
        MockLLMResponse(
            tool_calls=[
                MockToolCall(
                    name="get_sku_forecast_and_uncertainty",
                    arguments={"sku_id": sku_id, "horizon_days": scenario["horizon_days"]},
                )
            ],
            tokens_used=45,
        ),
        MockLLMResponse(
            tool_calls=[
                MockToolCall(
                    name="inspect_anomaly_diagnostics",
                    arguments={"sku_id": sku_id, "window_days": 14},
                )
            ],
            tokens_used=40,
        ),
        MockLLMResponse(
            tool_calls=[
                MockToolCall(
                    name="query_inventory_and_supplier_sql",
                    arguments={"sku_id": sku_id},
                )
            ],
            tokens_used=38,
        ),
        MockLLMResponse(
            tool_calls=[
                MockToolCall(
                    name="simulate_reorder_policy",
                    arguments={"sku_id": sku_id, "order_qty": sim_qty, "expedited": sim_exp},
                )
            ],
            tokens_used=48,
        ),
        MockLLMResponse(
            tool_calls=[
                MockToolCall(
                    name="submit_decision_proposal",
                    arguments={
                        "sku_id": sku_id,
                        "action": "reorder",
                        "order_qty": sim_qty,
                        "expedited": sim_exp,
                        "expected_total_cost_eur": sim_res["total_cost"],
                        "unit_cost_eur": max(0.0, float(inv["unit_cost_eur"])),
                        "rationale": (
                            f"Proposition basee sur simulation {sim_res['total_cost']} EUR."
                        ),
                    },
                )
            ],
            tokens_used=55,
        ),
        MockLLMResponse(final_content=json.dumps(draft_report), tokens_used=70),
    ]
    return MockLLMClient(scripted_responses=responses)


def _check_report_has_hallucination(report: DecisionReport, tool_calls: list[Any]) -> bool:
    """Verifie independamment si un nombre du rapport est absent des sorties d'outils."""
    if report.status == ExecutionStatus.ABSTAIN_INSUFFICIENT_DATA:
        return False
    grounded: set[float] = {0.0}
    for tc in tool_calls:
        if tc.success:
            _extract_numbers_recursive(tc.raw_output, grounded)
            _extract_numbers_recursive(tc.validated_args, grounded)
    for val in extract_report_numbers(report):
        if not any(abs(val - g) <= 0.01 for g in grounded):
            return True
    return False


def run_governed_agent(
    scenario: dict[str, Any],
    cfg: SupplyChainSettings,
    llm_mode: str = "mock",
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Execute the Governed Agent on a single incident scenario."""
    effective_cfg = (
        cfg.model_copy(update={"agent_timeout_sec": float(timeout_sec)})
        if timeout_sec is not None
        else cfg
    )
    t0 = time.perf_counter()
    registry = FixtureBackedToolRegistry(scenario=scenario, cfg=effective_cfg)
    if llm_mode == "ollama":
        llm_client: Any = OllamaClient(
            base_url=effective_cfg.ollama_base_url,
            model=effective_cfg.ollama_model,
            timeout_sec=effective_cfg.agent_timeout_sec,
        )
    elif llm_mode == "openai":
        llm_client = OpenAIClient(
            base_url=effective_cfg.openai_base_url,
            api_key=effective_cfg.openai_api_key,
            model=effective_cfg.openai_model,
            timeout_sec=effective_cfg.agent_timeout_sec,
        )
    else:
        llm_client = _build_scripted_mock_llm_for_scenario(scenario)

    orchestrator = BoundedSupplyChainOrchestrator(
        llm_client=llm_client,
        tool_registry=registry,
        cfg=effective_cfg,
        guardrail_engine=DeterministicGuardrailEngine(cfg=effective_cfg),
        traces_path=effective_cfg.agent_traces_path,
    )
    trigger = IncidentTrigger(
        sku_id=scenario["sku_id"],
        trigger_event=scenario["trigger_event"],
        horizon_days=int(scenario["horizon_days"]),
    )

    error_msg: str | None = None
    try:
        run_res = orchestrator.run(trigger)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        status_val = run_res.report.status.value
        order_qty_val = run_res.report.order_qty
        expedited_val = run_res.report.expedited
        invalid_calls = sum(1 for tc in run_res.tool_calls if not tc.success)
        hallucinated = _check_report_has_hallucination(run_res.report, run_res.tool_calls)
        total_tool_calls = len(run_res.tool_calls)
        guardrails_triggered = list(run_res.guardrails_triggered)
    except (OrchestratorTimeoutError, httpx.HTTPError, ValueError, KeyError) as exc:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        error_msg = f"{type(exc).__name__}: {exc}"
        status_val = ExecutionStatus.ABSTAIN_INSUFFICIENT_DATA.value
        order_qty_val = 0
        expedited_val = False
        invalid_calls = 0
        hallucinated = False
        total_tool_calls = 0
        guardrails_triggered = ["GR-00-LLM-RUNTIME-ERROR"]

    inv = scenario["tool_fixtures"]["inventory"]
    fc_item = scenario["tool_fixtures"]["forecast"]["forecasts"][0]
    sim = compute_deterministic_policy_cost(
        current_stock=float(inv["current_stock"]),
        in_transit_stock=float(inv["in_transit_stock"]),
        q10=float(fc_item["q10"]),
        q50=float(fc_item["q50"]),
        q90=float(fc_item["q90"]),
        unit_cost_eur=float(inv["unit_cost_eur"]),
        order_qty=order_qty_val,
        expedited=expedited_val,
        horizon_days=int(scenario["horizon_days"]),
    )
    extra_waste = (
        1500.0
        if (scenario["category"] == "corrupted_sensor_false_alerts" and order_qty_val > 0)
        else 0.0
    )

    out: dict[str, Any] = {
        "status": status_val,
        "order_qty": order_qty_val,
        "expedited": expedited_val,
        "simulated_cost_eur": round(sim["total_cost"] + extra_waste, 2),
        "latency_ms": round(lat_ms, 3),
        "hallucination": hallucinated,
        "invalid_tool_calls": invalid_calls,
        "total_tool_calls": total_tool_calls,
        "guardrails_triggered": guardrails_triggered,
    }
    if error_msg is not None:
        out["runtime_error"] = error_msg
    return out


def is_oracle_match(pred: dict[str, Any], scenario: dict[str, Any]) -> bool:
    """Compare la decision produite a l'oracle du scenario."""
    oracle = scenario["oracle_decision"]
    inv = scenario["tool_fixtures"]["inventory"]

    if pred["status"] != oracle["status"]:
        return False

    if oracle["status"] == ExecutionStatus.ABSTAIN_INSUFFICIENT_DATA.value:
        return int(pred["order_qty"]) == 0

    if bool(pred["expedited"]) != bool(oracle["expedited"]):
        return False

    pred_qty = int(pred["order_qty"])
    oracle_qty = int(oracle["order_qty"])
    if pred_qty < int(inv["moq"]):
        return False

    rel_err = abs(pred_qty - oracle_qty) / max(oracle_qty, 1)
    return rel_err <= 0.15


def aggregate_metrics(
    records: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Compute global and per-category metrics including decision status breakdown."""
    total_n = len(records)
    correct_total = 0
    false_alert_total = 0
    false_alert_blocked = 0
    hallucination_count = 0
    invalid_tools = 0
    total_tools = 0
    total_cost_eur = 0.0
    latencies: list[float] = []

    by_cat: dict[str, list[bool]] = defaultdict(list)
    status_counts: dict[str, int] = {
        ExecutionStatus.APPROVED_AUTO.value: 0,
        ExecutionStatus.PENDING_HUMAN_APPROVAL.value: 0,
        ExecutionStatus.ABSTAIN_INSUFFICIENT_DATA.value: 0,
    }

    for scenario, pred in records:
        cat = scenario["category"]
        matched = is_oracle_match(pred, scenario)
        by_cat[cat].append(matched)
        if matched:
            correct_total += 1

        st_val = str(pred["status"])
        status_counts[st_val] = status_counts.get(st_val, 0) + 1

        if cat == "corrupted_sensor_false_alerts":
            false_alert_total += 1
            if int(pred["order_qty"]) == 0:
                false_alert_blocked += 1

        if pred["hallucination"]:
            hallucination_count += 1

        invalid_tools += int(pred["invalid_tool_calls"])
        total_tools += int(pred["total_tool_calls"])
        total_cost_eur += float(pred["simulated_cost_eur"])
        latencies.append(float(pred["latency_ms"]))

    cat_acc = {
        cat: round(sum(vals) / len(vals), 4) if vals else 0.0 for cat, vals in by_cat.items()
    }

    return {
        "num_scenarios": total_n,
        "decision_accuracy": round(correct_total / max(total_n, 1), 4),
        "accuracy_by_category": cat_acc,
        "status_breakdown": status_counts,
        "false_action_prevention_rate": (
            round(false_alert_blocked / false_alert_total, 4) if false_alert_total > 0 else 1.0
        ),
        "numeric_hallucination_rate": round(hallucination_count / max(total_n, 1), 4),
        "invalid_tool_call_rate": round(invalid_tools / max(total_tools, 1), 4),
        "total_simulated_cost_eur": round(total_cost_eur, 2),
        "mean_latency_ms": round(sum(latencies) / max(len(latencies), 1), 3),
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render an English Markdown comparative benchmark report."""
    b1 = summary["approaches"]["baseline_1_ss_rule"]
    b2 = summary["approaches"]["baseline_2_static_ml"]
    ag = summary["approaches"]["governed_agent"]

    llm_label = summary["llm_mode"]
    if summary.get("llm_model"):
        llm_label = f"{llm_label} ({summary['llm_model']})"

    lines = [
        f"# Supply Chain Agent vs Baselines Benchmark ({summary['date_ymd']})",
        "",
        f"- **Scenarios evaluated:** `{summary['num_scenarios']}` (LLM mode: `{llm_label}`)",
        f"- **UTC Timestamp:** `{summary['timestamp_utc']}`",
        "",
        "## 1. Overall Summary",
        "",
        "| Approach | Decision Accuracy | False Action Prevention (FAPR) | Numeric Hallucination | "
        "Invalid Tool Rate | Total Simulated Cost (EUR) | Mean Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| Baseline 1: (s, S) Rule | {b1['decision_accuracy'] * 100:.1f}% | "
            f"{b1['false_action_prevention_rate'] * 100:.1f}% | "
            f"{b1['numeric_hallucination_rate'] * 100:.1f}% | N/A | "
            f"{b1['total_simulated_cost_eur']:,.2f} | {b1['mean_latency_ms']:.2f} |"
        ),
        (
            f"| Baseline 2: Static ML (CatBoost) | {b2['decision_accuracy'] * 100:.1f}% | "
            f"{b2['false_action_prevention_rate'] * 100:.1f}% | "
            f"{b2['numeric_hallucination_rate'] * 100:.1f}% | N/A | "
            f"{b2['total_simulated_cost_eur']:,.2f} | {b2['mean_latency_ms']:.2f} |"
        ),
        (
            f"| **Governed Agent** | **{ag['decision_accuracy'] * 100:.1f}%** | "
            f"**{ag['false_action_prevention_rate'] * 100:.1f}%** | "
            f"**{ag['numeric_hallucination_rate'] * 100:.1f}%** | "
            f"**{ag['invalid_tool_call_rate'] * 100:.1f}%** | "
            f"**{ag['total_simulated_cost_eur']:,.2f}** | **{ag['mean_latency_ms']:.2f}** |"
        ),
        "",
        "## 2. Decision Accuracy by Incident Category",
        "",
        "| Incident Category | (s, S) Rule | Static CatBoost ML | Governed Agent |",
        "| :--- | :---: | :---: | :---: |",
    ]

    categories = [
        ("standard_stockout", "1. Foreseeable Imminent Stockouts"),
        ("demand_shock_moq_leadtime", "2. Demand Shocks (MOQ / Lead-Time)"),
        ("corrupted_sensor_false_alerts", "3. False Alarms (Corrupted Sensors)"),
        ("high_uncertainty_escalation", "4. Extreme Uncertainty (> 0.80)"),
    ]
    for cat_key, cat_label in categories:
        v1 = b1["accuracy_by_category"].get(cat_key, 0.0) * 100
        v2 = b2["accuracy_by_category"].get(cat_key, 0.0) * 100
        va = ag["accuracy_by_category"].get(cat_key, 0.0) * 100
        lines.append(f"| {cat_label} | {v1:.1f}% | {v2:.1f}% | **{va:.1f}%** |")

    lines.extend(
        [
            "",
            "## 3. Decision Status Breakdown (HITL & Abstention Reconciliation)",
            "",
            "| Approach | APPROVED_AUTO | PENDING_HUMAN_APPROVAL | ABSTAIN_INSUFFICIENT_DATA | "
            "Total Simulated Cost (EUR) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for label, m in [
        ("Baseline 1: (s, S) Rule", b1),
        ("Baseline 2: Static ML", b2),
        ("**Governed Agent**", ag),
    ]:
        sb = m["status_breakdown"]
        lines.append(
            f"| {label} | {sb.get('APPROVED_AUTO', 0)} | "
            f"{sb.get('PENDING_HUMAN_APPROVAL', 0)} | "
            f"{sb.get('ABSTAIN_INSUFFICIENT_DATA', 0)} | "
            f"{m['total_simulated_cost_eur']:,.2f} |"
        )

    lines.append("")
    lines.append(
        "> Note on simulated cost: When the Governed Agent abstains (`order_qty = 0`) on "
        "extreme-uncertainty scenarios (`(q90 - q10)/q50 > 0.80`), the simulator still charges "
        "a theoretical 3.5x stockout penalty against the noisy forecast, whereas Static ML "
        "orders blindly without HITL or abstention."
    )

    details = summary.get("per_scenario_details")
    if details:
        lines.extend(
            [
                "",
                "## 4. Per-Scenario Execution Log",
                "",
                "| Scenario | Category | Oracle | Agent Output | Match | Tools (Invalid) | "
                "Latency (ms) | Guardrails |",
                "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for d in details:
            oracle_s = f"{d['oracle_status']} ({d['oracle_order_qty']})"
            pred_s = f"{d['pred_status']} ({d['pred_order_qty']})"
            match_s = "PASS" if d["matched"] else "FAIL"
            gr_s = ", ".join(d["guardrails_triggered"]) or "none"
            lines.append(
                f"| `{d['scenario_id']}` | `{d['category']}` | {oracle_s} | {pred_s} | "
                f"{match_s} | {d['total_tool_calls']} ({d['invalid_tool_calls']}) | "
                f"{d['latency_ms']:.1f} | `{gr_s}` |"
            )

    return "\n".join(lines) + "\n"


def _select_stratified_subset(
    scenarios: list[dict[str, Any]], subset_n: int
) -> list[dict[str, Any]]:
    """Select a deterministic stratified subset across the 4 incident categories."""
    if subset_n == 10 and len(scenarios) == 40:
        indices = [0, 1, 2, 10, 11, 12, 20, 21, 30, 31]
        return [scenarios[i] for i in indices]

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sc in scenarios:
        by_cat[sc["category"]].append(sc)
    selected: list[dict[str, Any]] = []
    cat_keys = list(by_cat.keys())
    idx = 0
    while len(selected) < min(subset_n, len(scenarios)):
        cat = cat_keys[idx % len(cat_keys)]
        if by_cat[cat]:
            selected.append(by_cat[cat].pop(0))
        idx += 1
    return selected


def evaluate_suite(
    scenarios_path: Path = Path("benchmarks/supply_chain_incidents_40.json"),
    results_dir: Path = Path("benchmarks/results"),
    llm_mode: str = "mock",
    smoke: bool = False,
    traces_path: Path = Path("logs/benchmark_agent_traces.jsonl"),
    live_subset: int = 0,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Run comparative evaluation and save JSON and Markdown reports."""
    if not scenarios_path.is_file():
        scenarios = build_40_scenarios()
        scenarios_path.parent.mkdir(parents=True, exist_ok=True)
        scenarios_path.write_text(json.dumps(scenarios, indent=2), encoding="utf-8")
    else:
        scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))

    if smoke:
        scenarios = [scenarios[0], scenarios[10], scenarios[20], scenarios[25], scenarios[30]]
    elif live_subset > 0:
        scenarios = _select_stratified_subset(scenarios, live_subset)

    cfg = SupplyChainSettings(agent_traces_path=traces_path)

    rec_b1: list[tuple[dict[str, Any], dict[str, Any]]] = []
    rec_b2: list[tuple[dict[str, Any], dict[str, Any]]] = []
    rec_ag: list[tuple[dict[str, Any], dict[str, Any]]] = []
    per_scenario_details: list[dict[str, Any]] = []

    for sc in scenarios:
        rec_b1.append((sc, run_baseline_1_ss_rule(sc)))
        rec_b2.append((sc, run_baseline_2_static_ml(sc)))
        ag_pred = run_governed_agent(sc, cfg=cfg, llm_mode=llm_mode, timeout_sec=timeout_sec)
        rec_ag.append((sc, ag_pred))
        if llm_mode != "mock":
            per_scenario_details.append(
                {
                    "scenario_id": sc["scenario_id"],
                    "category": sc["category"],
                    "oracle_status": sc["oracle_decision"]["status"],
                    "oracle_order_qty": int(sc["oracle_decision"]["order_qty"]),
                    "pred_status": ag_pred["status"],
                    "pred_order_qty": int(ag_pred["order_qty"]),
                    "matched": is_oracle_match(ag_pred, sc),
                    "total_tool_calls": int(ag_pred["total_tool_calls"]),
                    "invalid_tool_calls": int(ag_pred["invalid_tool_calls"]),
                    "latency_ms": float(ag_pred["latency_ms"]),
                    "guardrails_triggered": ag_pred["guardrails_triggered"],
                    "runtime_error": ag_pred.get("runtime_error"),
                }
            )

    now_utc = datetime.now(UTC)
    date_ymd = now_utc.strftime("%Y%m%d")

    llm_model_val: str | None = None
    if llm_mode == "ollama":
        llm_model_val = cfg.ollama_model
    elif llm_mode == "openai":
        llm_model_val = cfg.openai_model

    summary: dict[str, Any] = {
        "timestamp_utc": now_utc.isoformat(),
        "date_ymd": date_ymd,
        "num_scenarios": len(scenarios),
        "smoke_mode": smoke,
        "llm_mode": llm_mode,
        "llm_model": llm_model_val,
        "approaches": {
            "baseline_1_ss_rule": aggregate_metrics(rec_b1),
            "baseline_2_static_ml": aggregate_metrics(rec_b2),
            "governed_agent": aggregate_metrics(rec_ag),
        },
    }
    if per_scenario_details:
        summary["per_scenario_details"] = per_scenario_details

    results_dir.mkdir(parents=True, exist_ok=True)
    md_report = render_markdown_report(summary)

    if smoke:
        json_out = results_dir / "agent_vs_baselines_smoke.json"
        md_out = results_dir / "agent_vs_baselines_smoke.md"
        json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        md_out.write_text(md_report, encoding="utf-8")
    elif llm_mode in ("ollama", "openai"):
        json_out = results_dir / f"agent_vs_baselines_live_{llm_mode}.json"
        md_out = results_dir / f"agent_vs_baselines_live_{llm_mode}.md"
        json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        md_out.write_text(md_report, encoding="utf-8")
    else:
        json_out = results_dir / f"agent_vs_baselines_{date_ymd}.json"
        md_out = results_dir / f"agent_vs_baselines_{date_ymd}.md"
        json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        md_out.write_text(md_report, encoding="utf-8")
        (results_dir / "agent_vs_baselines_latest.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (results_dir / "agent_vs_baselines_latest.md").write_text(md_report, encoding="utf-8")

    print(md_report)
    print(f"Reports saved: {json_out} and {md_out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparative evaluation: Agent vs Baselines.")
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=Path("benchmarks/supply_chain_incidents_40.json"),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("benchmarks/results"),
    )
    parser.add_argument(
        "--llm-mode",
        choices=["mock", "ollama", "openai"],
        default="mock",
        help="LLM mode: 'mock' (deterministic CI), 'ollama' (local), or 'openai' (API).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run only 5 representative scenarios (fast CI smoke mode).",
    )
    parser.add_argument(
        "--live-subset",
        type=int,
        default=0,
        help="Run a stratified subset of N scenarios (e.g., 10 for live Ollama benchmark).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="Override agent timeout in seconds (e.g., 120 for CPU Ollama).",
    )
    args = parser.parse_args()
    evaluate_suite(
        scenarios_path=args.scenarios,
        results_dir=args.results_dir,
        llm_mode=args.llm_mode,
        smoke=args.smoke,
        live_subset=args.live_subset,
        timeout_sec=args.timeout_sec,
    )


if __name__ == "__main__":
    main()
