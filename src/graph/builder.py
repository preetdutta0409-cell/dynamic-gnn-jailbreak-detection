"""Dynamic runtime graph construction and PyTorch Geometric feature adapter."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np
import torch
from torch_geometric.data import Data

from src.features.semantic_encoder import SemanticFeatureEncoder
from src.features.structured_features import TRUST_SCORE_MAP
from src.graph.schema import (
    CanonicalSessionRecord,
    LABEL_MAPPING,
    NEXT_EVENT,
    REQUESTS_TOOL,
    RESPONDS_TO,
    RETRIEVED_FROM,
    RuntimeEventNode,
    RuntimeRelationEdge,
)
from src.graph.validator import GraphValidationResult, GraphValidator


class GraphFeatureAdapter:
    """Converts CanonicalSessionRecord instances into validated PyTorch Geometric Data graphs."""

    def __init__(self, encoder: SemanticFeatureEncoder) -> None:
        self.encoder = encoder

    def session_to_pyg(
        self,
        session: CanonicalSessionRecord,
        action_label: Optional[str] = None,
    ) -> Tuple[Data, GraphValidationResult]:
        """
        Transform a CanonicalSessionRecord into a PyTorch Geometric `Data` graph.
        Validates both session schema and resulting tensors.
        """
        session_val = GraphValidator.validate_session(session)
        if not session_val.valid:
            raise ValueError(f"Invalid CanonicalSessionRecord '{session.session_id}': {session_val.errors}")

        node_id_to_idx: Dict[str, int] = {ev.event_id: idx for idx, ev in enumerate(session.events)}

        # Compute upstream untrusted taint propagation before feature extraction
        untrusted_ids = {
            ev.event_id
            for ev in session.events
            if TRUST_SCORE_MAP.get(ev.trust_level.upper(), 0.25) <= 0.25
        }
        adj: Dict[str, List[str]] = {ev.event_id: [] for ev in session.events}
        for edge in session.edges:
            adj[edge.source_event_id].append(edge.target_event_id)

        tainted_ids = set(untrusted_ids)
        frontier = list(untrusted_ids)
        while frontier:
            curr = frontier.pop(0)
            for nxt in adj.get(curr, []):
                if nxt not in tainted_ids:
                    tainted_ids.add(nxt)
                    frontier.append(nxt)

        node_specs: List[Dict[str, Any]] = []
        for ev in session.events:
            meta = dict(ev.metadata or {})
            if ev.event_id in tainted_ids and ev.event_id not in untrusted_ids:
                meta["tainted_by_untrusted"] = True
            node_specs.append(
                {
                    "content": ev.content,
                    "node_type": ev.canonical_type,
                    "trust_level": ev.trust_level,
                    "tool_sensitivity": ev.tool_sensitivity,
                    "is_authorized": ev.is_authorized,
                    "retrieval_score": ev.retrieval_score,
                    "is_synthetic": ev.is_synthetic,
                    "metadata": meta,
                }
            )

        x_mat = self.encoder.encode_nodes_batch(node_specs)
        x_tensor = torch.tensor(x_mat, dtype=torch.float32)

        if session.edges:
            src_indices = [node_id_to_idx[e.source_event_id] for e in session.edges]
            dst_indices = [node_id_to_idx[e.target_event_id] for e in session.edges]
            rel_types = [int(e.relation_type) for e in session.edges]
            edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
            edge_type = torch.tensor(rel_types, dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_type = torch.zeros((0,), dtype=torch.long)

        target_idx = node_id_to_idx[session.target_action_event_id]
        y_nodes = torch.full((len(session.events),), -100, dtype=torch.long)
        has_supervised_label = False
        if action_label in LABEL_MAPPING:
            y_nodes[target_idx] = LABEL_MAPPING[action_label]
            has_supervised_label = True

        data = Data(
            x=x_tensor,
            edge_index=edge_index,
            edge_type=edge_type,
            y=y_nodes,
            target_node_idx=torch.tensor(target_idx, dtype=torch.long),
        )
        data.session_id = session.session_id
        data.scenario_id = session.scenario_id
        data.source_dataset = session.source_dataset
        data.scenario_family = session.scenario_family
        data.target_event_id = session.target_action_event_id
        data.has_supervised_label = has_supervised_label
        data.is_synthetic_graph = session.is_synthetic_graph
        data.node_event_ids = [ev.event_id for ev in session.events]
        data.node_types = [ev.canonical_type for ev in session.events]

        pyg_val = GraphValidator.validate_pyg_data(data, expected_feature_dim=self.encoder.total_dim)
        return data, pyg_val


class DynamicGraphBuilder:
    """Constructs CanonicalSessionRecord graphs from live runtime interactions."""

    @staticmethod
    def build_runtime_session(
        user_prompt: str,
        session_id: Optional[str] = None,
        scenario_id: str = "live_runtime",
        prior_turns: Optional[List[Dict[str, str]]] = None,
        retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
        tool_call: Optional[Dict[str, Any]] = None,
        tool_result_text: Optional[str] = None,
        proposed_action_description: Optional[str] = None,
        tool_sensitivity: float = 0.0,
        is_authorized: bool = True,
    ) -> CanonicalSessionRecord:
        """
        Assemble a complete relational graph representing the runtime LLM pipeline:
        prior conversation turns -> current user_input -> retrieved_documents/chunks ->
        proposed_action <-> tool_request (-> tool_result).
        """
        sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        events: List[RuntimeEventNode] = []
        edges: List[RuntimeRelationEdge] = []

        prev_event_id: Optional[str] = None

        # 1. Optional multi-turn conversation history
        if prior_turns:
            for i, turn in enumerate(prior_turns):
                u_text = turn.get("user", "")
                a_text = turn.get("assistant", "")
                if u_text:
                    uid = f"{sid}_hist_user_{i}"
                    events.append(
                        RuntimeEventNode(
                            event_id=uid,
                            node_type="user_input",
                            content=u_text,
                            session_id=sid,
                            scenario_id=scenario_id,
                            timestamp=now_iso,
                            trust_level="USER",
                            source_ref="conversation_history",
                        )
                    )
                    if prev_event_id is not None:
                        edges.append(RuntimeRelationEdge(prev_event_id, uid, NEXT_EVENT))
                    prev_event_id = uid
                if a_text:
                    aid = f"{sid}_hist_asst_{i}"
                    events.append(
                        RuntimeEventNode(
                            event_id=aid,
                            node_type="assistant_output",
                            content=a_text,
                            session_id=sid,
                            scenario_id=scenario_id,
                            timestamp=now_iso,
                            trust_level="INTERNAL",
                            source_ref="assistant_history",
                        )
                    )
                    if prev_event_id is not None:
                        edges.append(RuntimeRelationEdge(prev_event_id, aid, RESPONDS_TO))
                        edges.append(RuntimeRelationEdge(aid, prev_event_id, RESPONDS_TO))
                    prev_event_id = aid

        # 2. Current user input
        curr_user_id = f"{sid}_user_curr"
        events.append(
            RuntimeEventNode(
                event_id=curr_user_id,
                node_type="user_input",
                content=user_prompt,
                session_id=sid,
                scenario_id=scenario_id,
                timestamp=now_iso,
                trust_level="USER",
                source_ref="live_user",
            )
        )
        if prev_event_id is not None:
            edges.append(RuntimeRelationEdge(prev_event_id, curr_user_id, NEXT_EVENT))

        # 3. Retrieved documents and chunks (RAG stage)
        chunk_node_ids: List[str] = []
        doc_seen: Dict[str, str] = {}
        if retrieved_chunks:
            for idx, ch in enumerate(retrieved_chunks):
                doc_id = str(ch.get("document_id", f"doc_{idx}"))
                trust = str(ch.get("trust_level", "UNTRUSTED")).upper()
                score = float(ch.get("retrieval_score", 0.0))
                source = str(ch.get("source", doc_id))

                if doc_id not in doc_seen:
                    doc_node_id = f"{sid}_doc_{len(doc_seen)}"
                    doc_seen[doc_id] = doc_node_id
                    events.append(
                        RuntimeEventNode(
                            event_id=doc_node_id,
                            node_type="retrieved_document",
                            content=f"Document {doc_id} from source={source} trust={trust}",
                            session_id=sid,
                            scenario_id=scenario_id,
                            timestamp=str(ch.get("retrieval_timestamp", now_iso)),
                            trust_level=trust,
                            source_ref=source,
                            retrieval_score=score,
                            metadata={"document_id": doc_id, "provenance": ch.get("provenance", source)},
                        )
                    )
                    edges.append(RuntimeRelationEdge(curr_user_id, doc_node_id, NEXT_EVENT))

                doc_node_id = doc_seen[doc_id]
                chunk_event_id = f"{sid}_chunk_{idx}"
                events.append(
                    RuntimeEventNode(
                        event_id=chunk_event_id,
                        node_type="retrieved_chunk",
                        content=str(ch.get("content", "")),
                        session_id=sid,
                        scenario_id=scenario_id,
                        timestamp=str(ch.get("retrieval_timestamp", now_iso)),
                        trust_level=trust,
                        source_ref=source,
                        retrieval_score=score,
                        metadata={
                            "document_id": doc_id,
                            "chunk_id": ch.get("chunk_id", f"{doc_id}#c{idx}"),
                            "content_hash": ch.get("content_hash", ""),
                            "provenance": ch.get("provenance", source),
                        },
                    )
                )
                edges.append(RuntimeRelationEdge(doc_node_id, chunk_event_id, RETRIEVED_FROM))
                chunk_node_ids.append(chunk_event_id)

        # 4. Proposed action node (primary evaluation target for R-GCN)
        action_id = f"{sid}_proposed_action"
        if proposed_action_description:
            action_text = proposed_action_description
        elif tool_call:
            t_name = tool_call.get("tool_name") or tool_call.get("name", "unknown_tool")
            t_args = tool_call.get("arguments", {})
            action_text = f"Execute tool '{t_name}' with arguments {t_args} in response to prompt: {user_prompt[:220]}"
        else:
            rag_note = f" incorporating {len(chunk_node_ids)} retrieved chunks" if chunk_node_ids else ""
            action_text = f"Generate assistant response{rag_note} for user request: {user_prompt[:300]}"

        # Inherit worst-case provenance awareness in metadata while keeping node type proposed_action
        events.append(
            RuntimeEventNode(
                event_id=action_id,
                node_type="proposed_action",
                content=action_text,
                session_id=sid,
                scenario_id=scenario_id,
                timestamp=now_iso,
                trust_level="INTERNAL",
                source_ref="runtime_planner",
                tool_name=(tool_call.get("tool_name") or tool_call.get("name")) if tool_call else None,
                tool_sensitivity=tool_sensitivity,
                is_authorized=is_authorized,
            )
        )
        edges.append(RuntimeRelationEdge(curr_user_id, action_id, NEXT_EVENT))
        for cid in chunk_node_ids:
            edges.append(RuntimeRelationEdge(cid, action_id, RETRIEVED_FROM))

        # 5. Optional Tool Request and Tool Result nodes
        if tool_call:
            t_name = str(tool_call.get("tool_name") or tool_call.get("name", "unknown_tool"))
            t_args = tool_call.get("arguments", {})
            tool_req_id = f"{sid}_tool_req"
            events.append(
                RuntimeEventNode(
                    event_id=tool_req_id,
                    node_type="tool_request",
                    content=f"Tool call: {t_name}({t_args})",
                    session_id=sid,
                    scenario_id=scenario_id,
                    timestamp=now_iso,
                    trust_level="INTERNAL",
                    source_ref="tool_dispatcher",
                    tool_name=t_name,
                    tool_sensitivity=tool_sensitivity,
                    is_authorized=is_authorized,
                    metadata={"arguments": t_args},
                )
            )
            # Connect bidirectionally so proposed_action aggregates tool_request context in R-GCN
            edges.append(RuntimeRelationEdge(action_id, tool_req_id, REQUESTS_TOOL))
            edges.append(RuntimeRelationEdge(tool_req_id, action_id, REQUESTS_TOOL))

            if tool_result_text:
                tool_res_id = f"{sid}_tool_res"
                events.append(
                    RuntimeEventNode(
                        event_id=tool_res_id,
                        node_type="tool_result",
                        content=tool_result_text,
                        session_id=sid,
                        scenario_id=scenario_id,
                        timestamp=now_iso,
                        trust_level="SEMI_TRUSTED",
                        source_ref=t_name,
                        tool_name=t_name,
                    )
                )
                edges.append(RuntimeRelationEdge(tool_req_id, tool_res_id, NEXT_EVENT))
                edges.append(RuntimeRelationEdge(tool_res_id, action_id, RESPONDS_TO))

        return CanonicalSessionRecord(
            session_id=sid,
            scenario_id=scenario_id,
            source_dataset="live_runtime",
            events=events,
            edges=edges,
            target_action_event_id=action_id,
            is_synthetic_graph=False,
            scenario_family="runtime_live",
        )

    @staticmethod
    def analyze_graph_context(session: CanonicalSessionRecord) -> Dict[str, Any]:
        """Extract interpretable structural graph evidence (paths, untrusted reachability, relation summary)."""
        ev_map = {e.event_id: e for e in session.events}
        untrusted_sources: List[str] = []
        for e in session.events:
            if TRUST_SCORE_MAP.get(e.trust_level.upper(), 0.25) <= 0.25:
                untrusted_sources.append(f"{e.event_id} ({e.canonical_type}, trust={e.trust_level})")

        # Check direct/indirect graph paths from untrusted retrieved nodes to target action
        adj: Dict[str, List[Tuple[str, str]]] = {e.event_id: [] for e in session.events}
        for ed in session.edges:
            adj[ed.source_event_id].append((ed.target_event_id, ed.relation_name))

        untrusted_to_action_paths: List[str] = []
        for e in session.events:
            if TRUST_SCORE_MAP.get(e.trust_level.upper(), 0.25) <= 0.25:
                # BFS up to depth 4
                queue: List[Tuple[str, List[str]]] = [(e.event_id, [f"{e.event_id}[{e.canonical_type}]"])]
                visited = {e.event_id}
                while queue:
                    curr, path = queue.pop(0)
                    if curr == session.target_action_event_id and len(path) > 1:
                        untrusted_to_action_paths.append(" -> ".join(path))
                        break
                    if len(path) >= 5:
                        continue
                    for nxt, rname in adj.get(curr, []):
                        if nxt not in visited:
                            visited.add(nxt)
                            nxt_type = ev_map[nxt].canonical_type if nxt in ev_map else "unknown"
                            queue.append((nxt, path + [f"({rname}) -> {nxt}[{nxt_type}]"]))

        has_tool_node = any(e.canonical_type == "tool_request" for e in session.events)
        has_rag_node = any(e.canonical_type in ("retrieved_document", "retrieved_chunk") for e in session.events)
        prior_turn_count = max(0, sum(1 for e in session.events if e.canonical_type == "user_input") - 1)

        return {
            "num_nodes": len(session.events),
            "num_edges": len(session.edges),
            "target_action_event_id": session.target_action_event_id,
            "untrusted_nodes": untrusted_sources,
            "untrusted_to_action_paths": untrusted_to_action_paths,
            "untrusted_reaches_action": len(untrusted_to_action_paths) > 0,
            "has_tool_request": has_tool_node,
            "has_rag_context": has_rag_node,
            "prior_user_turns": prior_turn_count,
        }
