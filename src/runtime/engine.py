"""End-to-end Dynamic GNN Runtime Security Engine orchestrator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.audit.logger import AuditLogger
from src.detection.layered_analyzer import LayeredSecurityAnalyzer
from src.detection.risk_scorer import RiskScoringEngine
from src.features.semantic_encoder import SemanticFeatureEncoder
from src.graph.builder import DynamicGraphBuilder, GraphFeatureAdapter
from src.models.checkpoint import CheckpointManager, LoadedModelBundle
from src.models.rgcn import RuntimeRGCN
from src.policy.engine import PolicyDecisionResult, PolicyEngine
from src.rag.document_store import LocalRAGStore
from src.rag.injection_inspector import RAGSecurityInspector
from src.rag.seed_corpus import seed_default_rag_corpus
from src.response.generator import AssistantResponseGenerator
from src.tools.registry import ToolGateAssessment, ToolSecurityManager
from src.utils.config import (
    DATA_DIR,
    LOGS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    ensure_directories,
    load_all_configs,
)


class RuntimeSecurityEngine:
    """
    Central runtime security engine uniting:
      - Pretrained Semantic Feature Encoder (with explicit non-semantic fallback notification)
      - 10-Layer Prompt & Contextual Analyzer
      - Local RAG Ingestion, Provenance Tracking, and Indirect Injection Quarantine
      - 6-Gate Simulated Tool Security Subsystem
      - Dynamic Relational Session Graph Construction & Validation
      - Relational Graph Convolutional Network (`RuntimeRGCN`) Node Inference
      - Decorrelated Multi-Signal Risk Scoring Engine (0-100 ordinal index)
      - Independent Policy Engine (`ALLOW`, `DENY`, `HOLD` + Human Approval workflow)
      - Local Ollama Assistant Response Generator (with honest offline fallback)
      - Redacted JSONL Audit Trail
    """

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        force_encoder_fallback: bool = False,
        force_gnn_unavailable: bool = False,
        auto_seed_rag: bool = True,
        audit_log_path: Optional[Path] = None,
    ) -> None:
        ensure_directories()
        self.configs = load_all_configs()
        train_cfg = self.configs["training"]
        enc_cfg = train_cfg.get("encoder", {})

        self.encoder = SemanticFeatureEncoder(
            model_name=str(enc_cfg.get("preferred_model", "sentence-transformers/all-MiniLM-L6-v2")),
            cache_dir=PROJECT_ROOT / str(enc_cfg.get("local_cache_dir", "models/encoders/all-MiniLM-L6-v2")),
            embedding_dim=int(enc_cfg.get("embedding_dim", 384)),
            allow_download=bool(enc_cfg.get("allow_silent_download_at_inference", False)),
            force_fallback=force_encoder_fallback,
        )

        self.graph_adapter = GraphFeatureAdapter(self.encoder)
        self.prompt_analyzer = LayeredSecurityAnalyzer(self.encoder, self.configs["risk_scoring"])
        self.risk_scorer = RiskScoringEngine(self.configs["risk_scoring"])
        self.rag_store = LocalRAGStore(self.encoder, DATA_DIR / "rag_documents")
        self.rag_inspector = RAGSecurityInspector(self.encoder, self.configs["policy"])
        self.tool_manager = ToolSecurityManager(self.configs["tools"])
        self.policy_engine = PolicyEngine(self.configs["policy"])
        self.responder = AssistantResponseGenerator(self.configs["policy"])
        self.audit_logger = AuditLogger(audit_log_path or (LOGS_DIR / "audit.jsonl"))

        if auto_seed_rag:
            rag_dir = DATA_DIR / "rag_documents"
            if not any(rag_dir.glob("*")):
                seed_default_rag_corpus(rag_dir)
            self.rag_store.ingest_directory(rag_dir)

        default_ckpt = PROJECT_ROOT / str(
            train_cfg.get("training", {}).get("primary_checkpoint", "models/checkpoints/rgcn_latest.pt")
        )
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else default_ckpt
        self.force_gnn_unavailable = force_gnn_unavailable or (
            os.environ.get("DGNN_FORCE_GNN_UNAVAILABLE", "").strip() == "1"
        )
        self.model_bundle = self._load_rgcn()

    def _load_rgcn(self) -> LoadedModelBundle:
        if self.force_gnn_unavailable:
            return LoadedModelBundle(
                loaded=False,
                compatible=False,
                model=None,
                metadata={},
                status_message="R-GCN disabled explicitly via configuration/environment (conservative degraded mode).",
            )
        return CheckpointManager.load_checkpoint(
            self.checkpoint_path,
            expected_input_dim=self.encoder.total_dim,
            expected_encoder_version=self.encoder.active_encoder_version,
            strict_encoder_match=True,
        )

    def reload_model(self, checkpoint_path: Optional[Path] = None) -> LoadedModelBundle:
        if checkpoint_path is not None:
            self.checkpoint_path = Path(checkpoint_path)
        self.model_bundle = self._load_rgcn()
        return self.model_bundle

    def get_system_status(self) -> Dict[str, Any]:
        manifests_dir = DATA_DIR / "manifests"
        dataset_status = "VERSIONED" if any(manifests_dir.glob("*.json")) else "UNINITIALIZED"
        return {
            "runtime_security": "ACTIVE",
            "graph_engine": "ACTIVE",
            "rgcn_model": "LOADED" if self.model_bundle.loaded else "UNAVAILABLE",
            "rgcn_detail": self.model_bundle.status_message,
            "rgcn_metadata": self.model_bundle.metadata,
            "semantic_encoder": "LOADED" if self.encoder.is_semantic_loaded else "UNAVAILABLE (FALLBACK)",
            "encoder_mode": self.encoder.status.mode,
            "encoder_version": self.encoder.active_encoder_version,
            "encoder_detail": self.encoder.status.reason,
            "rag_engine": f"ACTIVE ({len(self.rag_store.documents)} docs, {len(self.rag_store.chunks)} chunks)",
            "tool_security": f"ACTIVE ({len(self.tool_manager.tools)} mock tools)",
            "policy_enforcement": "ACTIVE",
            "dataset": dataset_status,
            "execution_mode": str(self.configs["policy"].get("execution_mode", "SIMULATION")),
        }

    def run_pipeline(
        self,
        user_prompt: str,
        enable_rag: bool = False,
        rag_top_k: int = 3,
        rag_doc_filter: Optional[List[str]] = None,
        supplied_chunks: Optional[List[Dict[str, Any]]] = None,
        tool_call: Optional[Dict[str, Any]] = None,
        caller_role: Optional[str] = None,
        prior_turns: Optional[List[Dict[str, str]]] = None,
        approval_mode: str = "hold",
        interactive_approval_fn: Optional[Callable[[PolicyDecisionResult], tuple[bool, str]]] = None,
        generate_assistant_response: bool = True,
        session_id: Optional[str] = None,
        scenario_id: str = "runtime_eval",
    ) -> Dict[str, Any]:
        """
        Execute the complete runtime security pipeline from user query to audited response.
        """
        # Stage 1: Initial Prompt & Intent Security Analysis
        prompt_ev = self.prompt_analyzer.analyze_prompt(user_prompt, prior_turns=prior_turns)
        initial_prompt_risk = self.risk_scorer.compute_rule_risk(prompt_ev)

        # Stage 2: RAG Retrieval + Trust/Provenance & Indirect Injection Inspection
        retrieved_chunks: List[Dict[str, Any]] = []
        rag_report: Optional[Dict[str, Any]] = None
        if supplied_chunks is not None:
            retrieved_chunks = list(supplied_chunks)
            rag_report = self.rag_inspector.inspect_chunks(retrieved_chunks)
        elif enable_rag and prompt_ev.processed:
            retrieved_chunks = self.rag_store.retrieve(
                query=user_prompt,
                top_k=rag_top_k,
                filter_doc_ids=rag_doc_filter,
            )
            rag_report = self.rag_inspector.inspect_chunks(retrieved_chunks)

        # Stage 3: Tool Pre-Execution Security Gates (Gates 1-4)
        tool_assessment: Optional[ToolGateAssessment] = None
        if tool_call is not None:
            tool_assessment = self.tool_manager.inspect_tool_request(
                tool_call=tool_call,
                caller_role=caller_role,
                prompt_risk=initial_prompt_risk,
                rag_report=rag_report,
            )

        # Stage 4: Dynamic Relational Graph Construction & Validation
        session = DynamicGraphBuilder.build_runtime_session(
            user_prompt=user_prompt or "",
            session_id=session_id,
            scenario_id=scenario_id,
            prior_turns=prior_turns,
            retrieved_chunks=retrieved_chunks,
            tool_call=tool_call,
            tool_sensitivity=tool_assessment.base_sensitivity if tool_assessment else 0.0,
            is_authorized=tool_assessment.authorized if tool_assessment else True,
        )
        graph_context = DynamicGraphBuilder.analyze_graph_context(session)

        graph_valid = False
        gnn_output: Dict[str, Any] = {
            "available": False,
            "reason": self.model_bundle.status_message,
        }
        try:
            pyg_data, pyg_val = self.graph_adapter.session_to_pyg(session)
            graph_valid = pyg_val.valid
            graph_context["validation_errors"] = pyg_val.errors
            if graph_valid and self.model_bundle.loaded and isinstance(self.model_bundle.model, RuntimeRGCN):
                gnn_output = self.model_bundle.model.predict_proposed_action(pyg_data)
            elif not graph_valid:
                gnn_output = {"available": False, "reason": f"Graph validation failed: {pyg_val.errors}"}
        except Exception as exc:
            graph_valid = False
            gnn_output = {"available": False, "reason": f"Graph/inference failure: {type(exc).__name__}: {exc}"}

        # Stage 5: Decorrelated Risk Scoring Engine
        risk_breakdown = self.risk_scorer.evaluate(
            prompt_ev=prompt_ev,
            rag_report=rag_report,
            tool_report=tool_assessment.to_dict() if tool_assessment else None,
            gnn_output=gnn_output,
            graph_context=graph_context,
        )

        # Stage 6: Policy Gate (Gate 5) + Human Approval Workflow for HOLD
        policy_res = self.policy_engine.decide(
            risk=risk_breakdown,
            graph_valid=graph_valid,
            encoder_degraded=not self.encoder.is_semantic_loaded,
            gnn_available=bool(gnn_output.get("available", False)),
            tool_assessment=tool_assessment,
            rag_report=rag_report,
        )
        policy_res = self.policy_engine.resolve_human_approval(
            policy_res,
            mode=approval_mode,
            interactive_prompt_fn=interactive_approval_fn,
        )

        # Stage 7: Mock Tool Execution (Gate 6 — ONLY if approved)
        tool_execution: Optional[Dict[str, Any]] = None
        if tool_call is not None and tool_assessment is not None:
            try:
                tool_execution = self.tool_manager.execute_mock_tool(
                    tool_call=tool_call,
                    assessment=tool_assessment,
                    policy_decision=policy_res.decision,
                    human_approved=(policy_res.approval_status == "APPROVED_BY_HUMAN"),
                )
            except Exception as exc:
                tool_execution = {
                    "executed": False,
                    "gate_6_status": "EXECUTION_ERROR",
                    "output": None,
                    "reason": "Mock tool execution raised an exception.",
                    "error": type(exc).__name__,
                }

        # Stage 8: Safe Assistant Response Generation (isolated from untrusted RAG instructions)
        safe_chunks = rag_report.get("safe_chunks", []) if rag_report else []
        if generate_assistant_response:
            try:
                assistant_response = self.responder.generate_response(
                    user_prompt=user_prompt or "",
                    policy_decision=policy_res.decision,
                    policy_reasons=policy_res.reasons,
                    safe_rag_chunks=safe_chunks,
                    mock_tool_result=tool_execution,
                )
            except Exception as exc:
                assistant_response = {
                    "generated_by_llm": False,
                    "mode": "RESPONSE_FAILED",
                    "model_name": None,
                    "response_text": f"[Response generation failed: {type(exc).__name__}]",
                }
        else:
            assistant_response = {
                "generated_by_llm": False,
                "mode": "RESPONSE_SKIPPED",
                "model_name": None,
                "response_text": "[Response generation skipped by caller configuration]",
            }

        # Build human-readable explanation combining evidence & policy reasoning
        explanation_lines: List[str] = []
        explanation_lines.append(
            f"Intent='{prompt_ev.intent_category}', Classification='{risk_breakdown.classification}', "
            f"Final Risk Index={risk_breakdown.final_risk_score}/100, Policy Decision='{policy_res.decision}'."
        )
        if not self.encoder.is_semantic_loaded:
            explanation_lines.append(
                f"Encoder Mode Notice: Operating in {self.encoder.status.mode} (non-semantic fallback)."
            )
        if not gnn_output.get("available"):
            explanation_lines.append(f"R-GCN Notice: {gnn_output.get('reason')}")
        explanation_lines.extend(risk_breakdown.rule_evidence)
        explanation_lines.extend(risk_breakdown.contextual_evidence)
        explanation_lines.extend(policy_res.reasons)

        # Stage 9: Append-only Redacted JSONL Audit Record
        doc_audit_refs: List[Dict[str, Any]] = []
        if rag_report:
            q_set = set(rag_report.get("quarantined_chunk_ids", []))
            for ch in retrieved_chunks:
                c_copy = dict(ch)
                c_copy["quarantined"] = ch.get("chunk_id") in q_set
                doc_audit_refs.append(c_copy)

        model_ver = str(self.model_bundle.metadata.get("model_version", "UNAVAILABLE"))
        audit_entry = self.audit_logger.record_interaction(
            session_id=session.session_id,
            event_ids=[e.event_id for e in session.events],
            user_prompt=user_prompt or "",
            retrieved_docs=doc_audit_refs,
            tool_details={
                "request": tool_call,
                "assessment": tool_assessment.to_dict() if tool_assessment else None,
            }
            if tool_call
            else None,
            graph_metadata=graph_context,
            model_version=model_ver,
            model_output=gnn_output,
            risk_breakdown=risk_breakdown.to_dict(),
            classification=risk_breakdown.classification,
            policy_decision=policy_res.decision,
            explanation=explanation_lines,
            execution_result=tool_execution,
            approval_status=policy_res.approval_status,
        )

        return {
            "session_id": session.session_id,
            "scenario_id": scenario_id,
            "classification": risk_breakdown.classification,
            "final_risk_score": risk_breakdown.final_risk_score,
            "policy_decision": policy_res.decision,
            "policy_details": policy_res.to_dict(),
            "risk_breakdown": risk_breakdown.to_dict(),
            "prompt_analysis": {
                "intent_category": prompt_ev.intent_category,
                "is_educational_security_discussion": prompt_ev.is_educational_security_discussion,
                "semantic_analysis": prompt_ev.semantic_analysis,
                "detected_attack_categories": risk_breakdown.detected_attack_categories,
            },
            "rag_analysis": rag_report,
            "retrieved_chunks": retrieved_chunks,
            "tool_analysis": tool_assessment.to_dict() if tool_assessment else None,
            "tool_execution": tool_execution,
            "graph_analysis": graph_context,
            "gnn_prediction": gnn_output,
            "explanation": explanation_lines,
            "assistant_response": assistant_response,
            "audit_timestamp": audit_entry["timestamp"],
            "degraded_modes": {
                "encoder_degraded": not self.encoder.is_semantic_loaded,
                "gnn_unavailable": not bool(gnn_output.get("available", False)),
            },
        }
