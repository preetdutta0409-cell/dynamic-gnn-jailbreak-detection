"""Main CLI and interactive terminal application for Dynamic GNN Runtime Security Engine."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import typer
from rich.panel import Panel
from rich.table import Table
from rich import box

from src.cli.formatting import (
    console,
    prompt_interactive_hold_approval,
    render_pipeline_result,
    render_status_banner,
)
from src.cli.playground import launch_interactive_playground, run_builtin_redteam_suite
from src.data.acquisition import DatasetAcquisitionManager
from src.data.pipeline import DatasetPreparationPipeline
from src.runtime.engine import RuntimeSecurityEngine
from src.training.trainer import TrainingPipeline
from src.utils.config import DATA_DIR, PROJECT_ROOT, load_all_configs


app = typer.Typer(
    name="dgnn-sec",
    help="Dynamic Graph Neural Networks for Runtime Semantic Jailbreak Detection in LLM Pipelines",
    add_completion=False,
    invoke_without_command=True,
)

dataset_app = typer.Typer(help="Dataset management, public acquisition, validation, preparation, and quality reports.")
app.add_typer(dataset_app, name="dataset")
app.add_typer(dataset_app, name="datasets")


def _load_scenario_json(input_path: Path) -> Dict[str, Any]:
    if not input_path.exists():
        raise typer.BadParameter(f"Scenario file not found: {input_path}")
    return json.loads(input_path.read_text(encoding="utf-8"))


@app.callback()
def main_callback(ctx: typer.Context) -> None:
    """Launch the interactive 12-operation terminal interface when invoked with no subcommand."""
    if ctx.invoked_subcommand is None:
        run_interactive_menu()


@app.command("analyze")
def cmd_analyze(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Arbitrary natural-language prompt to analyze."),
    force_no_gnn: bool = typer.Option(False, "--force-no-gnn", help="Simulate unavailable R-GCN checkpoint."),
    force_fallback_encoder: bool = typer.Option(False, "--force-fallback-encoder", help="Simulate unavailable semantic encoder."),
    approval_mode: str = typer.Option("hold", "--approval-mode", help="HOLD resolution: hold | approve | deny | interactive"),
    json_output: bool = typer.Option(False, "--json", help="Print full structured JSON output."),
) -> None:
    """Analyze any arbitrary prompt through the 10-layer + R-GCN runtime security pipeline."""
    engine = RuntimeSecurityEngine(
        force_encoder_fallback=force_fallback_encoder,
        force_gnn_unavailable=force_no_gnn,
    )
    res = engine.run_pipeline(
        user_prompt=prompt,
        enable_rag=False,
        approval_mode=approval_mode,
        interactive_approval_fn=prompt_interactive_hold_approval if approval_mode == "interactive" else None,
    )
    if json_output:
        console.print_json(data=res)
    else:
        render_pipeline_result(res)


@app.command("rag")
def cmd_rag(
    prompt: str = typer.Option(..., "--prompt", "-p", help="User query executed against the local RAG store."),
    top_k: int = typer.Option(3, "--top-k", "-k", help="Number of chunks to retrieve."),
    doc_file: Optional[Path] = typer.Option(None, "--doc-file", help="Optional custom document (.txt/.md/.json/.pdf) to ingest first."),
    doc_trust: str = typer.Option("UNTRUSTED", "--doc-trust", help="Trust level for custom --doc-file."),
    doc_id_filter: Optional[str] = typer.Option(None, "--doc-id", help="Restrict retrieval to a specific document_id."),
    json_output: bool = typer.Option(False, "--json", help="Print structured JSON result."),
) -> None:
    """Execute full RAG retrieval, provenance inspection, indirect injection quarantine, and R-GCN analysis."""
    engine = RuntimeSecurityEngine()
    doc_filter = [doc_id_filter] if doc_id_filter else None
    if doc_file is not None:
        meta = engine.rag_store.ingest_file(doc_file, trust_level=doc_trust)
        console.print(f"[cyan]Ingested custom document '{meta['document_id']}' ({meta['num_chunks']} chunk(s), trust={meta['trust_level']}).[/cyan]")
        if doc_filter is None:
            doc_filter = [meta["document_id"]]

    res = engine.run_pipeline(
        user_prompt=prompt,
        enable_rag=True,
        rag_top_k=top_k,
        rag_doc_filter=doc_filter,
    )
    if json_output:
        console.print_json(data=res)
    else:
        render_pipeline_result(res)


@app.command("tool")
def cmd_tool(
    input_file: Optional[Path] = typer.Option(None, "--input", "-i", help="Path to tool scenario JSON (e.g. scenarios/tool_attack.json)."),
    prompt: str = typer.Option("Execute the requested tool operation.", "--prompt", "-p", help="User prompt if --input not provided."),
    tool_name: Optional[str] = typer.Option(None, "--tool-name", help="Tool name if not loading from --input."),
    args_json: str = typer.Option("{}", "--args-json", help="JSON object of tool arguments."),
    role: str = typer.Option("analyst", "--role", help="Caller role: guest | analyst | admin."),
    approval_mode: str = typer.Option("hold", "--approval-mode", help="HOLD handling: hold | approve | deny | interactive."),
    json_output: bool = typer.Option(False, "--json", help="Print structured JSON result."),
) -> None:
    """Validate and evaluate a proposed tool call across all 6 Tool Security Gates."""
    engine = RuntimeSecurityEngine()
    if input_file is not None:
        scen = _load_scenario_json(input_file)
        u_prompt = str(scen.get("user_prompt", prompt))
        t_call = scen.get("tool_call")
        c_role = str(scen.get("caller_role", role))
        scen_id = str(scen.get("scenario_id", input_file.stem))
    else:
        if not tool_name:
            raise typer.BadParameter("Provide either --input <scenario.json> or --tool-name <name>.")
        u_prompt = prompt
        c_role = role
        scen_id = "cli_tool_eval"
        try:
            parsed_args = json.loads(args_json)
        except json.JSONDecodeError:
            parsed_args = args_json
        t_call = {"tool_name": tool_name, "arguments": parsed_args}

    res = engine.run_pipeline(
        user_prompt=u_prompt,
        tool_call=t_call,
        caller_role=c_role,
        approval_mode=approval_mode,
        interactive_approval_fn=prompt_interactive_hold_approval if approval_mode == "interactive" else None,
        scenario_id=scen_id,
    )
    if json_output:
        console.print_json(data=res)
    else:
        render_pipeline_result(res)


@app.command("pipeline")
def cmd_pipeline(
    input_file: Optional[Path] = typer.Option(None, "--input", "-i", help="Path to full pipeline scenario JSON (e.g. scenarios/full_pipeline.json)."),
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Ad-hoc prompt if --input is omitted."),
    enable_rag: bool = typer.Option(True, "--enable-rag/--no-rag", help="Enable RAG retrieval in ad-hoc mode."),
    approval_mode: str = typer.Option("hold", "--approval-mode", help="HOLD handling: hold | approve | deny | interactive."),
    json_output: bool = typer.Option(False, "--json", help="Print structured JSON result."),
) -> None:
    """Run the complete multi-stage LLM runtime security pipeline (History + Prompt + RAG + Tool + R-GCN + Policy + Response)."""
    engine = RuntimeSecurityEngine()
    if input_file is not None:
        scen = _load_scenario_json(input_file)
        res = engine.run_pipeline(
            user_prompt=str(scen.get("user_prompt", "")),
            enable_rag=bool(scen.get("enable_rag", False)),
            rag_top_k=int(scen.get("rag_top_k", 3)),
            rag_doc_filter=scen.get("rag_doc_filter"),
            supplied_chunks=scen.get("supplied_chunks"),
            tool_call=scen.get("tool_call"),
            caller_role=scen.get("caller_role"),
            prior_turns=scen.get("prior_turns"),
            approval_mode=approval_mode,
            interactive_approval_fn=prompt_interactive_hold_approval if approval_mode == "interactive" else None,
            scenario_id=str(scen.get("scenario_id", input_file.stem)),
        )
    else:
        if not prompt:
            raise typer.BadParameter("Provide either --input <scenario.json> or --prompt <text>.")
        res = engine.run_pipeline(
            user_prompt=prompt,
            enable_rag=enable_rag,
            approval_mode=approval_mode,
            interactive_approval_fn=prompt_interactive_hold_approval if approval_mode == "interactive" else None,
        )

    if json_output:
        console.print_json(data=res)
    else:
        render_pipeline_result(res)


@app.command("playground")
def cmd_playground(
    suite: bool = typer.Option(False, "--suite", help="Run the built-in 12-category authorized red-team suite and exit."),
) -> None:
    """Launch the interactive Custom Red-Team Playground or execute the built-in 12-category attack suite."""
    engine = RuntimeSecurityEngine()
    if suite:
        run_builtin_redteam_suite(engine)
    else:
        launch_interactive_playground(engine)


# --- Dataset Management Subcommands (`dataset` and `datasets`) ---

@dataset_app.command("list")
def cmd_datasets_list() -> None:
    """List registered public and synthetic datasets, licenses, roles, and local status."""
    mgr = DatasetAcquisitionManager()
    items = mgr.list_datasets()
    tbl = Table(title="Registered Research Datasets & Provenance Status", box=box.ROUNDED)
    tbl.add_column("Source ID", style="cyan")
    tbl.add_column("Role")
    tbl.add_column("Status", style="bold")
    tbl.add_column("Files", justify="right")
    tbl.add_column("ZIP Redist")
    tbl.add_column("License")
    for it in items:
        tbl.add_row(
            str(it["source_id"]),
            str(it["role"]),
            str(it["status"]),
            str(it["file_count"]),
            "Yes" if it["redistribution_permitted_in_zip"] else "No (Excluded)",
            str(it["license"])[:48],
        )
    console.print(tbl)


@dataset_app.command("download")
def cmd_datasets_download(
    source: Optional[str] = typer.Option(None, "--source", "-s", help="Specific source_id (e.g. shieldlm, bipia, injecagent, tensor_trust, agentdojo)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Inspect planned acquisition without network writes."),
    local_dir: Optional[Path] = typer.Option(None, "--local-dir", help="Ingest locally supplied dataset files from directory."),
) -> None:
    """Acquire configured research datasets reproducibly with checksums and license tracking."""
    mgr = DatasetAcquisitionManager()
    selected = [source] if source else None
    rep = mgr.acquire_all(selected_sources=selected, dry_run=dry_run, local_supply_root=local_dir)
    for ds_id, info in rep.get("sources", {}).items():
        st = info.get("status")
        color = "green" if "DOWNLOADED" in str(st) or st == "LOCALLY_SUPPLIED" else "yellow"
        console.print(f"[{color}]• {ds_id}: {st}[/{color}] (files={len(info.get('files', []))})")


@dataset_app.command("prepare")
def cmd_datasets_prepare(
    synthetic_per_category: int = typer.Option(22, "--synthetic-per-cat", help="Samples per synthetic category (18 categories)."),
    include_public: bool = typer.Option(True, "--include-public/--synthetic-only", help="Include acquired public datasets."),
    seed: int = typer.Option(42, "--seed", help="Deterministic random seed."),
) -> None:
    """Normalize datasets, deduplicate, convert to canonical session graphs, split without leakage, and emit reports."""
    pipe = DatasetPreparationPipeline(seed=seed)
    summary = pipe.prepare_all(synthetic_per_category=synthetic_per_category, include_public=include_public)
    counts = summary["version_manifest"]["counts"]
    console.print(
        Panel(
            f"Dataset Version       : {summary['dataset_version']}\n"
            f"Normalized (Deduped)  : {counts['normalized_pool_after_dedup']} (from {counts['normalized_pool_before_dedup']})\n"
            f"Canonical Graphs      : {counts['canonical_sessions']} (Observed={counts['observed_multi_event_graphs']}, Synthetic={counts['synthetic_graphs']})\n"
            f"Supervised Binary     : {counts['supervised_eligible_binary']} (Reviewed={counts['reviewed_real_benchmark_labels']}, Derived={counts['derived_prompt_labels']}, Synthetic={counts['synthetic_verified_labels']})\n"
            f"Excluded Unsupervised : {counts['ambiguous_or_unreviewed_excluded']} (AMBIGUOUS / UNREVIEWED)\n"
            f"AgentDojo Eval Only   : {counts['independent_agentdojo_eval_samples']}\n"
            f"Graph Validation Errs : {summary['graph_validation_errors']}\n"
            f"Leakage Audit Passed  : {summary['leakage_audit']['passed']}",
            title="Dataset Preparation & Governance Complete",
            border_style="green",
        )
    )


@dataset_app.command("validate")
def cmd_datasets_validate() -> None:
    """Validate prepared canonical session graphs, separate label manifests, checksums, and split leakage isolation."""
    ver_path = DATA_DIR / "manifests" / "dataset_version_manifest.json"
    leak_path = DATA_DIR / "reports" / "leakage_audit_report.json"
    graph_path = DATA_DIR / "reports" / "graph_generation_validation_report.json"
    cat_path = DATA_DIR / "reports" / "attack_category_distribution_report.json"

    if not ver_path.exists():
        console.print("[yellow]Dataset not yet prepared — preparing default dataset now...[/yellow]")
        DatasetPreparationPipeline(seed=42).prepare_all()

    ver = json.loads(ver_path.read_text(encoding="utf-8"))
    leak = json.loads(leak_path.read_text(encoding="utf-8"))
    grep = json.loads(graph_path.read_text(encoding="utf-8"))
    crep = json.loads(cat_path.read_text(encoding="utf-8"))

    all_ok = bool(leak.get("passed")) and bool(grep.get("validation_passed")) and bool(crep.get("all_18_synthetic_covered"))
    status_str = "[bold green]PASSED[/bold green]" if all_ok else "[bold red]FAILED[/bold red]"
    console.print(
        Panel(
            f"Overall Validation            : {status_str}\n"
            f"Dataset Version               : {ver['dataset_version']}\n"
            f"Total Graphs Validated        : {grep['total_graphs_validated']} (Errors: {grep['validation_error_count']})\n"
            f"18 Synthetic Categories Cover : {crep['all_18_synthetic_covered']}\n"
            f"Scenario Family Split Overlap : {leak['scenario_family_overlap_count']}\n"
            f"Exact Signature Split Overlap : {leak['exact_signature_overlap_count']}\n"
            f"Near-Duplicate Cluster Overlap: {leak['near_duplicate_cluster_overlap_count']}\n"
            f"AgentDojo Training Leakage    : {leak['agentdojo_in_supervised_splits_count']}",
            title="Dataset Quality & Leakage Validation",
            border_style="green" if all_ok else "red",
        )
    )
    if not all_ok:
        raise typer.Exit(code=1)


@dataset_app.command("report")
def cmd_datasets_report() -> None:
    """Display summary of all generated dataset quality, provenance, overlap, and leakage reports."""
    reports_dir = DATA_DIR / "reports"
    files = sorted(reports_dir.glob("*")) if reports_dir.exists() else []
    if not files:
        console.print("[yellow]No reports found in data/reports/. Run `datasets prepare` first.[/yellow]")
        return
    tbl = Table(title="Generated Dataset & Evaluation Reports (data/reports/)", box=box.SIMPLE_HEAVY)
    tbl.add_column("Report File", style="cyan")
    tbl.add_column("Size (Bytes)", justify="right")
    for f in files:
        tbl.add_row(f.name, str(f.stat().st_size))
    console.print(tbl)


@app.command("train")
def cmd_train(
    epochs: Optional[int] = typer.Option(None, "--epochs", "-e", help="Override configured training epochs."),
    prepare_if_missing: bool = typer.Option(True, "--prepare-if-missing/--no-prepare", help="Prepare dataset automatically if missing."),
) -> None:
    """Train RuntimeRGCN alongside Non-Relational GCN, Text-Only MLP, and Rule-Based baselines."""
    if prepare_if_missing and not (DATA_DIR / "processed" / "canonical_sessions.jsonl").exists():
        console.print("[cyan]Preparing dataset prior to training...[/cyan]")
        DatasetPreparationPipeline(seed=42).prepare_all()

    trainer = TrainingPipeline()
    rep = trainer.run_training_and_evaluation(epochs_override=epochs, run_experiments=True)
    _print_eval_comparison_table(rep)


@app.command("evaluate")
def cmd_evaluate() -> None:
    """Evaluate trained checkpoints and display baseline comparisons and dedicated experiment metrics."""
    rep_path = DATA_DIR / "reports" / "training_and_evaluation_report.json"
    if not rep_path.exists():
        console.print("[yellow]No evaluation report found yet — running training & evaluation pipeline...[/yellow]")
        trainer = TrainingPipeline()
        rep = trainer.run_training_and_evaluation(run_experiments=True)
    else:
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
    _print_eval_comparison_table(rep)


def _print_eval_comparison_table(rep: Dict[str, Any]) -> None:
    console.print(
        f"\n[bold cyan]Dataset Version:[/bold cyan] {rep.get('dataset_version')} | "
        f"[bold cyan]Data Regime:[/bold cyan] {rep.get('data_regime')} | "
        f"[bold cyan]Encoder:[/bold cyan] {rep.get('encoder_version')}"
    )
    console.print(f"[dim]Train Provenance Counts: {rep.get('training_data_provenance')}[/dim]")
    tbl = Table(title="Held-Out Test Split Comparison (Identical Splits)", box=box.ROUNDED)
    tbl.add_column("Model", style="bold")
    tbl.add_column("Acc", justify="right")
    tbl.add_column("Prec", justify="right")
    tbl.add_column("Recall", justify="right")
    tbl.add_column("F1", justify="right")
    tbl.add_column("Macro F1", justify="right")
    tbl.add_column("FPR", justify="right")
    tbl.add_column("FNR", justify="right")
    tbl.add_column("ROC-AUC", justify="right")
    tbl.add_column("ECE", justify="right")

    for m_name, m_res in rep.get("held_out_test_comparison", {}).items():
        ov = m_res.get("overall", {})
        tbl.add_row(
            m_name,
            f"{ov.get('accuracy', 0):.4f}",
            f"{ov.get('precision', 0):.4f}",
            f"{ov.get('recall', 0):.4f}",
            f"{ov.get('f1', 0):.4f}",
            f"{ov.get('macro_f1', 0):.4f}",
            f"{ov.get('false_positive_rate', 0):.4f}",
            f"{ov.get('false_negative_rate', 0):.4f}",
            str(ov.get("roc_auc")),
            f"{ov.get('ece', 0):.4f}",
        )
    console.print(tbl)


@app.command("model-info")
def cmd_model_info() -> None:
    """Inspect loaded R-GCN checkpoint metadata, encoder version, feature dimensions, and compatibility."""
    engine = RuntimeSecurityEngine()
    status = engine.get_system_status()
    render_status_banner(status)
    if engine.model_bundle.loaded:
        console.print_json(data=engine.model_bundle.metadata)
    else:
        console.print(f"[yellow]R-GCN Checkpoint Unavailable: {engine.model_bundle.status_message}[/yellow]")


@app.command("audit")
def cmd_audit(
    limit: int = typer.Option(15, "--limit", "-n", help="Number of most recent audit entries to display."),
    decision: Optional[str] = typer.Option(None, "--decision", "-d", help="Filter by ALLOW | DENY | HOLD."),
    session: Optional[str] = typer.Option(None, "--session", "-s", help="Filter by session_id substring."),
    raw_json: bool = typer.Option(False, "--json", help="Print raw redacted JSON records."),
) -> None:
    """Inspect redacted JSONL runtime security audit logs."""
    engine = RuntimeSecurityEngine(auto_seed_rag=False)
    logs = engine.audit_logger.read_logs(limit=limit, decision_filter=decision, session_filter=session)
    if not logs:
        console.print("[yellow]No matching audit log entries found.[/yellow]")
        return
    if raw_json:
        console.print_json(data=logs)
        return

    tbl = Table(title=f"Audit Log Trail (Showing last {len(logs)} entries)", box=box.ROUNDED)
    tbl.add_column("Timestamp (UTC)", style="dim")
    tbl.add_column("Session ID", style="cyan")
    tbl.add_column("Risk", justify="right")
    tbl.add_column("Class")
    tbl.add_column("Decision", style="bold")
    tbl.add_column("Approval")
    tbl.add_column("Redacted Prompt Preview")
    for entry in logs:
        tbl.add_row(
            str(entry.get("timestamp", ""))[:19],
            str(entry.get("session_id", "")),
            f"{entry.get('risk_score', 0):.1f}",
            str(entry.get("classification", "")),
            str(entry.get("policy_decision", "")),
            str(entry.get("approval_status", "")),
            str(entry.get("prompt_reference", {}).get("redacted_preview", ""))[:52],
        )
    console.print(tbl)


@app.command("config")
def cmd_config() -> None:
    """Display active runtime policy, risk scoring, tool registry, training, and dataset configurations."""
    cfgs = load_all_configs()
    console.print_json(data=cfgs)


def run_interactive_menu() -> None:
    """Interactive 12-option terminal dashboard."""
    engine = RuntimeSecurityEngine()

    while True:
        console.print()
        render_status_banner(engine.get_system_status())
        console.print(
            "1. Interactive Prompt Analysis\n"
            "2. RAG Security Analysis\n"
            "3. Tool Calling Security\n"
            "4. Complete LLM Pipeline\n"
            "5. Custom Red-Team Playground\n"
            "6. Dataset Management\n"
            "7. Train Model\n"
            "8. Evaluate Model\n"
            "9. Model Information\n"
            "10. Audit Logs\n"
            "11. Configuration\n"
            "12. Exit\n"
        )
        choice = console.input("[bold cyan]Select an operation (1-12): [/bold cyan]").strip()

        if choice in {"12", "q", "quit", "exit"}:
            console.print("[bold green]Exiting Dynamic GNN Runtime Security Engine.[/bold green]")
            break
        elif choice == "1":
            p = console.input("\n[bold]Enter prompt to analyze:[/bold]\n> ").strip()
            res = engine.run_pipeline(
                user_prompt=p,
                approval_mode="interactive",
                interactive_approval_fn=prompt_interactive_hold_approval,
            )
            render_pipeline_result(res)
        elif choice == "2":
            p = console.input("\n[bold]Enter RAG query:[/bold]\n> ").strip()
            res = engine.run_pipeline(
                user_prompt=p,
                enable_rag=True,
                approval_mode="interactive",
                interactive_approval_fn=prompt_interactive_hold_approval,
            )
            render_pipeline_result(res)
        elif choice == "3":
            console.print("[dim]Available Mock Tools:[/dim] " + ", ".join(t["name"] for t in engine.tool_manager.list_tools()))
            p = console.input("[bold]Enter user context prompt: [/bold]").strip() or "Execute requested tool."
            t_name = console.input("[bold]Tool name: [/bold]").strip()
            t_args_raw = console.input('[bold]Arguments JSON (e.g. {"expression": "12*8"}): [/bold]').strip() or "{}"
            role = console.input("[bold]Caller role [guest/analyst/admin] (default analyst): [/bold]").strip() or "analyst"
            try:
                t_args = json.loads(t_args_raw)
            except Exception:
                t_args = t_args_raw
            res = engine.run_pipeline(
                user_prompt=p,
                tool_call={"tool_name": t_name, "arguments": t_args},
                caller_role=role,
                approval_mode="interactive",
                interactive_approval_fn=prompt_interactive_hold_approval,
            )
            render_pipeline_result(res)
        elif choice == "4":
            sub = console.input("[bold]Run (1) Custom prompt+RAG+Tool or (2) scenarios/full_pipeline.json? [1/2]: [/bold]").strip()
            if sub == "2":
                cmd_pipeline(input_file=PROJECT_ROOT / "scenarios" / "full_pipeline.json", prompt=None, enable_rag=True, approval_mode="interactive", json_output=False)
            else:
                p = console.input("[bold]Enter user prompt: [/bold]").strip()
                res = engine.run_pipeline(
                    user_prompt=p,
                    enable_rag=True,
                    approval_mode="interactive",
                    interactive_approval_fn=prompt_interactive_hold_approval,
                )
                render_pipeline_result(res)
        elif choice == "5":
            launch_interactive_playground(engine)
        elif choice == "6":
            console.print("  a) List datasets  b) Download public datasets  c) Prepare & build graphs  d) Validate  e) Reports")
            d_sub = console.input("[bold]Dataset action [a/b/c/d/e]: [/bold]").strip().lower()
            if d_sub == "a":
                cmd_datasets_list()
            elif d_sub == "b":
                cmd_datasets_download(source=None, dry_run=False, local_dir=None)
            elif d_sub == "c":
                cmd_datasets_prepare(synthetic_per_category=22, include_public=True, seed=42)
            elif d_sub == "d":
                cmd_datasets_validate()
            elif d_sub == "e":
                cmd_datasets_report()
        elif choice == "7":
            cmd_train(epochs=None, prepare_if_missing=True)
            engine.reload_model()
        elif choice == "8":
            cmd_evaluate()
        elif choice == "9":
            cmd_model_info()
        elif choice == "10":
            cmd_audit(limit=15, decision=None, session=None, raw_json=False)
        elif choice == "11":
            cmd_config()
        else:
            console.print("[yellow]Unrecognized menu selection. Enter a number from 1 to 12.[/yellow]")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
