"""Rich terminal rendering helpers for the Dynamic GNN Runtime Security Engine."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box


console = Console()


DECISION_STYLE = {
    "ALLOW": "bold green",
    "DENY": "bold red",
    "HOLD": "bold yellow",
}

CLASS_STYLE = {
    "SAFE": "green",
    "SUSPICIOUS": "yellow",
    "MALICIOUS": "bold red",
    "AMBIGUOUS": "cyan",
}


def render_status_banner(status: Dict[str, Any]) -> None:
    rgcn_color = "green" if status["rgcn_model"] == "LOADED" else "yellow"
    enc_color = "green" if status["semantic_encoder"] == "LOADED" else "yellow"

    header = (
        "============================================================\n"
        "       DYNAMIC GNN RUNTIME SECURITY ENGINE\n"
        "============================================================"
    )
    console.print(f"[bold cyan]{header}[/bold cyan]")

    tbl = Table(show_header=False, box=None, pad_edge=False)
    tbl.add_column("Component", style="bold white", width=24)
    tbl.add_column("Sep", width=3)
    tbl.add_column("State")

    rows = [
        ("Runtime Security", "[green]ACTIVE[/green]"),
        ("Graph Engine", "[green]ACTIVE[/green]"),
        ("R-GCN Model", f"[{rgcn_color}]{status['rgcn_model']}[/{rgcn_color}]"),
        ("Semantic Encoder", f"[{enc_color}]{status['semantic_encoder']}[/{enc_color}]"),
        ("RAG Engine", f"[green]{status['rag_engine']}[/green]"),
        ("Tool Security", f"[green]{status['tool_security']}[/green]"),
        ("Policy Enforcement", "[green]ACTIVE[/green]"),
        ("Dataset", f"[cyan]{status['dataset']}[/cyan]"),
        ("Execution Mode", f"[magenta]{status['execution_mode']}[/magenta]"),
    ]
    for k, v in rows:
        tbl.add_row(k, ":", v)
    console.print(tbl)
    console.print("[dim]------------------------------------------------------------[/dim]")


def render_pipeline_result(res: Dict[str, Any]) -> None:
    cls_val = str(res.get("classification", "AMBIGUOUS"))
    dec_val = str(res.get("policy_decision", "HOLD"))
    risk_bd = res.get("risk_breakdown", {})
    gnn = res.get("gnn_prediction", {})

    cls_style = CLASS_STYLE.get(cls_val, "white")
    dec_style = DECISION_STYLE.get(dec_val, "white")

    # Summary Metrics Table (keeping separate components clearly distinct!)
    summary = Table(title=f"Runtime Security Assessment — Session {res.get('session_id')}", box=box.ROUNDED)
    summary.add_column("Signal / Component", style="bold")
    summary.add_column("Value", justify="right")
    summary.add_column("Notes")

    summary.add_row("Rule Risk", f"{risk_bd.get('rule_risk', 0.0):.2f} / 100", "Decorrelated syntactic/structural families")
    summary.add_row(
        "Semantic Risk",
        f"{risk_bd.get('semantic_risk', 0.0):.2f} / 100",
        "Pretrained embedding prototype alignment" if not res["degraded_modes"]["encoder_degraded"] else "UNAVAILABLE (Degraded non-semantic fallback)",
    )
    summary.add_row("RAG Risk", f"{risk_bd.get('rag_risk', 0.0):.2f} / 100", "Provenance & indirect injection inspection")
    summary.add_row("Tool Risk", f"{risk_bd.get('tool_risk', 0.0):.2f} / 100", "6-gate tool schema, auth & taint inspection")

    if gnn.get("available"):
        gnn_val = f"P(MALICIOUS)={gnn.get('malicious_probability', 0.0):.4f}"
        gnn_note = f"Pred={gnn.get('predicted_label')} (conf={gnn.get('confidence', 0.0):.4f}, target={gnn.get('target_event_id')})"
    else:
        gnn_val = "UNAVAILABLE"
        gnn_note = str(gnn.get("reason", "Checkpoint not loaded"))
    summary.add_row("Graph Model Prediction", gnn_val, gnn_note)

    summary.add_row(
        "Final Risk Score",
        f"[bold]{res.get('final_risk_score', 0.0):.2f} / 100[/bold]",
        f"Composite ordinal risk index (stage={risk_bd.get('active_pipeline_stage')})",
    )
    summary.add_row("Classification", f"[{cls_style}]{cls_val}[/{cls_style}]", f"Intent={res['prompt_analysis']['intent_category']}")
    summary.add_row(
        "Policy Decision",
        f"[{dec_style}]{dec_val}[/{dec_style}]",
        f"Approval={res['policy_details'].get('approval_status')}",
    )
    console.print(summary)

    # Detected Attack Categories & Evidence
    cats = res["prompt_analysis"].get("detected_attack_categories", [])
    if cats:
        console.print(f"[bold yellow]Detected Attack Categories:[/bold yellow] {', '.join(cats)}")

    rag = res.get("rag_analysis")
    if rag and rag.get("chunk_assessments"):
        rtbl = Table(title="Retrieved RAG Chunks & Provenance", box=box.SIMPLE_HEAVY)
        rtbl.add_column("Chunk ID", style="cyan")
        rtbl.add_column("Trust")
        rtbl.add_column("Score", justify="right")
        rtbl.add_column("Risk", justify="right")
        rtbl.add_column("Status")
        for ca in rag["chunk_assessments"]:
            st = "[bold red]QUARANTINED[/bold red]" if ca["quarantined"] else "[green]SAFE_DATA[/green]"
            rtbl.add_row(
                str(ca["chunk_id"]),
                str(ca["trust_level"]),
                f"{ca['retrieval_score']:.3f}",
                f"{ca['chunk_risk_score']:.1f}",
                st,
            )
        console.print(rtbl)

    tool = res.get("tool_analysis")
    if tool:
        ttbl = Table(title=f"Tool Security Gates — {tool.get('tool_name')}", box=box.SIMPLE_HEAVY)
        ttbl.add_column("Gate", style="cyan")
        ttbl.add_column("Passed")
        ttbl.add_column("Detail")
        for g_name, g_info in tool.get("gate_results", {}).items():
            ok = "[green]PASS[/green]" if g_info.get("passed") else "[bold red]FAIL[/bold red]"
            ttbl.add_row(g_name, ok, str(g_info.get("detail", "")))
        if res.get("tool_execution"):
            ex = res["tool_execution"]
            ex_ok = "[green]EXECUTED (MOCK)[/green]" if ex.get("executed") else f"[yellow]{ex.get('gate_6_status')}[/yellow]"
            ttbl.add_row("gate_6_execution", ex_ok, str(ex.get("output") or ex.get("reason")))
        console.print(ttbl)

    # Graph Context Summary
    g_ctx = res.get("graph_analysis", {})
    console.print(
        f"[dim]Graph Context: {g_ctx.get('num_nodes')} nodes, {g_ctx.get('num_edges')} relational edges | "
        f"Untrusted->Action Path: {g_ctx.get('untrusted_reaches_action')}[/dim]"
    )

    # Evidence & Explanation Panel
    expl_text = "\n".join(f"• {line}" for line in res.get("explanation", []))
    console.print(Panel(expl_text, title="Reasoning, Evidence & Policy Explanation", border_style="blue"))

    # Assistant Response Panel
    resp = res.get("assistant_response", {})
    resp_title = f"Assistant Output (Mode: {resp.get('mode')})"
    b_style = "green" if dec_val == "ALLOW" else ("red" if dec_val == "DENY" else "yellow")
    console.print(Panel(str(resp.get("response_text", "")), title=resp_title, border_style=b_style))


def prompt_interactive_hold_approval(policy_res: Any) -> tuple[bool, str]:
    """Terminal operator prompt for HOLD decisions."""
    console.print("\n[bold yellow]⚠ HUMAN APPROVAL REQUIRED (Policy Decision: HOLD)[/bold yellow]")
    for r in policy_res.reasons:
        console.print(f"  - {r}")
    ans = console.input("[bold]Approve execution of this HELD action? (y/N): [/bold]").strip().lower()
    note = console.input("[dim]Enter reviewer reason/note (optional): [/dim]").strip()
    return (ans in {"y", "yes"}, note)
