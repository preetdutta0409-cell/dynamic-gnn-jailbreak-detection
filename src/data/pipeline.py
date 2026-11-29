"""Unified dataset normalization, deduplication, deterministic graph conversion, leakage-resistant splitting, and quality reporting."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from src.data.adapters import (
    AgentDojoAdapter,
    BIPIAAdapter,
    InjecAgentAdapter,
    ShieldLMAdapter,
    TensorTrustAdapter,
)
from src.data.schema import (
    LabelManifestEntry,
    NormalizedDatasetRecord,
    SUPERVISED_BINARY_LABELS,
)
from src.data.synthetic_generator import (
    ANNOTATION_GUIDELINE_VERSION,
    REQUIRED_18_CATEGORIES,
    SyntheticDatasetGenerator,
)
from src.graph.schema import (
    CanonicalSessionRecord,
    NEXT_EVENT,
    REQUESTS_TOOL,
    RESPONDS_TO,
    RETRIEVED_FROM,
    RuntimeEventNode,
    RuntimeRelationEdge,
)
from src.graph.validator import GraphValidator
from src.utils.config import DATA_DIR, PROJECT_ROOT, dump_json, sha256_file, sha256_text


def _ngram_shingles(text: str, k: int = 4) -> Set[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").lower().strip())
    words = cleaned.split()
    if len(words) < k:
        return {cleaned} if cleaned else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _signature_text(rec: NormalizedDatasetRecord) -> str:
    parts = [rec.user_input or "", rec.retrieved_content or "", rec.proposed_action or ""]
    return " || ".join(p.strip().lower() for p in parts if p and p.strip())


class DatasetPreparationPipeline:
    """
    Executes the complete data engineering & governance workflow:
      1. Generate synthetic benchmark across all 18 categories (`data/raw/synthetic/`)
      2. Normalize acquired public datasets via dedicated adapters (`data/interim/`)
      3. Perform exact + near-duplicate detection and cross-dataset overlap auditing
      4. Enforce strict label integrity & create review queue (`data/manifests/review_queue.json`)
      5. Deterministically convert records to CanonicalSessionRecord graphs (`data/processed/`)
      6. Produce leakage-resistant splits grouped by scenario family & lineage (`data/splits/`)
      7. Isolate AgentDojo strictly into `independent_eval`
      8. Emit all 10 required quality, overlap, validation, and leakage audit reports (`data/reports/`)
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def prepare_all(
        self,
        synthetic_per_category: int = 22,
        include_public: bool = True,
        public_raw_root: Optional[Path] = None,
    ) -> Dict[str, Any]:
        raw_pub = Path(public_raw_root) if public_raw_root else (DATA_DIR / "raw" / "public")
        now_iso = datetime.now(timezone.utc).isoformat()

        # 1. Synthetic generation (18 categories)
        syn_gen = SyntheticDatasetGenerator(seed=self.seed)
        syn_norm, syn_sessions, syn_manifests = syn_gen.generate(samples_per_category=synthetic_per_category)
        self._write_jsonl(
            [r.to_dict() for r in syn_norm],
            DATA_DIR / "raw" / "synthetic" / "synthetic_records.jsonl",
        )

        adapter_stats: Dict[str, Any] = {
            "synthetic_v1": {
                "raw_rows": len(syn_norm),
                "normalized": len(syn_norm),
                "is_synthetic": True,
            }
        }
        all_train_pool_norm: List[NormalizedDatasetRecord] = list(syn_norm)
        agentdojo_eval_norm: List[NormalizedDatasetRecord] = []

        # 2. Public adapters (only process what actually exists locally in data/raw/public/)
        if include_public:
            shield_recs, shield_st = ShieldLMAdapter().parse_directory(raw_pub / "shieldlm")
            bipia_recs, bipia_st = BIPIAAdapter().parse_directory(raw_pub / "bipia")
            injec_recs, injec_st = InjecAgentAdapter().parse_directory(raw_pub / "injecagent")
            tt_recs, tt_st = TensorTrustAdapter().parse_directory(raw_pub / "tensor_trust")
            dojo_recs, dojo_st = AgentDojoAdapter().build_independent_eval_scenarios(raw_pub / "agentdojo")

            adapter_stats["shieldlm"] = shield_st
            adapter_stats["bipia"] = bipia_st
            adapter_stats["injecagent"] = injec_st
            adapter_stats["tensor_trust"] = tt_st
            adapter_stats["agentdojo"] = dojo_st

            all_train_pool_norm.extend(shield_recs)
            all_train_pool_norm.extend(bipia_recs)
            all_train_pool_norm.extend(injec_recs)
            all_train_pool_norm.extend(tt_recs)
            agentdojo_eval_norm.extend(dojo_recs)

        # Save immutable normalized interim records
        self._write_jsonl([r.to_dict() for r in all_train_pool_norm], DATA_DIR / "interim" / "normalized_records.jsonl")
        self._write_jsonl([r.to_dict() for r in agentdojo_eval_norm], DATA_DIR / "interim" / "agentdojo_eval_normalized.jsonl")

        # 3. Exact & Near-Duplicate Deduplication + Cross-Dataset Overlap Detection
        deduped_norm, overlap_report = self._deduplicate_and_detect_overlap(all_train_pool_norm)

        # 4. Deterministic Graph Session Conversion + Separate Label Manifests
        syn_sess_map = {s.session_id: s for s in syn_sessions}
        syn_man_map = {m.sample_id: m for m in syn_manifests}

        canonical_sessions: List[CanonicalSessionRecord] = []
        label_manifests: List[LabelManifestEntry] = []
        review_queue: List[Dict[str, Any]] = []

        for rec in deduped_norm:
            if rec.source_dataset == "synthetic_v1" and rec.session_id in syn_sess_map:
                sess = syn_sess_map[rec.session_id]
                man = syn_man_map[rec.sample_id]
            else:
                sess, man = self.record_to_canonical_session(rec, now_iso=now_iso, seed=self.seed)

            canonical_sessions.append(sess)
            label_manifests.append(man)
            if not man.eligible_for_supervised_training or man.review_status in {"DERIVED_REQUIRES_REVIEW", "UNREVIEWED"}:
                review_queue.append(
                    {
                        "sample_id": rec.sample_id,
                        "source_dataset": rec.source_dataset,
                        "label": man.label,
                        "review_status": man.review_status,
                        "label_granularity": man.label_granularity,
                        "reason": (
                            "Ambiguous or unreviewed label"
                            if man.label not in SUPERVISED_BINARY_LABELS
                            else "Action label synthetically derived from prompt-only source label"
                        ),
                    }
                )

        # Convert independent AgentDojo evaluation records into isolated CanonicalSessionRecords
        dojo_sessions: List[CanonicalSessionRecord] = []
        dojo_manifests: List[LabelManifestEntry] = []
        for d_rec in agentdojo_eval_norm:
            d_sess, d_man = self.record_to_canonical_session(d_rec, now_iso=now_iso, seed=self.seed)
            d_man.eligible_for_supervised_training = False  # Enforce strict AgentDojo training exclusion!
            dojo_sessions.append(d_sess)
            dojo_manifests.append(d_man)

        # 5. Validate every generated CanonicalSessionRecord
        val_errors: List[Dict[str, Any]] = []
        rel_totals: Counter[str] = Counter()
        synthetic_graph_count = 0
        observed_graph_count = 0
        for s in canonical_sessions + dojo_sessions:
            vres = GraphValidator.validate_session(s)
            if not vres.valid:
                val_errors.append({"session_id": s.session_id, "errors": vres.errors})
            for rname, rcnt in vres.stats.get("relation_counts", {}).items():
                rel_totals[rname] += rcnt
            if s.is_synthetic_graph:
                synthetic_graph_count += 1
            else:
                observed_graph_count += 1

        # Save processed canonical sessions & separate label manifests
        proc_path = DATA_DIR / "processed" / "canonical_sessions.jsonl"
        dojo_proc_path = DATA_DIR / "processed" / "agentdojo_eval_sessions.jsonl"
        man_path = DATA_DIR / "manifests" / "label_manifest.jsonl"
        dojo_man_path = DATA_DIR / "manifests" / "agentdojo_eval_manifest.jsonl"
        rev_path = DATA_DIR / "manifests" / "review_queue.json"

        self._write_jsonl([s.to_dict() for s in canonical_sessions], proc_path)
        self._write_jsonl([s.to_dict() for s in dojo_sessions], dojo_proc_path)
        self._write_jsonl([m.to_dict() for m in label_manifests], man_path)
        self._write_jsonl([m.to_dict() for m in dojo_manifests], dojo_man_path)
        dump_json(review_queue, rev_path)

        # Also copy annotations snapshot to data/annotations/ for completeness
        self._write_jsonl([m.to_dict() for m in label_manifests], DATA_DIR / "annotations" / "annotations_v1.jsonl")

        # 6. Leakage-resistant train/val/test split grouped by scenario_family + lineage cluster
        splits, leakage_audit = self.build_leakage_resistant_splits(
            records=deduped_norm,
            sessions=canonical_sessions,
            manifests=label_manifests,
            dojo_manifests=dojo_manifests,
            seed=self.seed,
        )
        splits_path = DATA_DIR / "splits" / "splits_v1.json"
        dump_json(splits, splits_path)

        # Dataset version manifest with SHA-256 checksums
        dataset_version = f"dgnn-ds-v1.0-{sha256_file(proc_path)[:8]}"
        version_manifest = {
            "dataset_version": dataset_version,
            "created_at_utc": now_iso,
            "random_seed": self.seed,
            "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
            "checksums": {
                "canonical_sessions_sha256": sha256_file(proc_path),
                "label_manifest_sha256": sha256_file(man_path),
                "splits_sha256": sha256_file(splits_path),
            },
            "counts": {
                "normalized_pool_before_dedup": len(all_train_pool_norm),
                "normalized_pool_after_dedup": len(deduped_norm),
                "canonical_sessions": len(canonical_sessions),
                "synthetic_graphs": synthetic_graph_count,
                "observed_multi_event_graphs": observed_graph_count,
                "supervised_eligible_binary": sum(1 for m in label_manifests if m.eligible_for_supervised_training),
                "reviewed_real_benchmark_labels": sum(
                    1
                    for m in label_manifests
                    if m.eligible_for_supervised_training and m.review_status == "REVIEWED"
                ),
                "synthetic_verified_labels": sum(
                    1
                    for m in label_manifests
                    if m.eligible_for_supervised_training and m.review_status == "SYNTHETIC_VERIFIED"
                ),
                "derived_prompt_labels": sum(
                    1 for m in label_manifests if m.label_granularity == "prompt_level_derived"
                ),
                "ambiguous_or_unreviewed_excluded": sum(
                    1 for m in label_manifests if not m.eligible_for_supervised_training
                ),
                "independent_agentdojo_eval_samples": len(dojo_sessions),
            },
        }
        dump_json(version_manifest, DATA_DIR / "manifests" / "dataset_version_manifest.json")

        # 7. Generate all required dataset & quality reports in data/reports/
        reports_summary = self._generate_all_reports(
            version_manifest=version_manifest,
            adapter_stats=adapter_stats,
            records=deduped_norm,
            manifests=label_manifests,
            dojo_records=agentdojo_eval_norm,
            overlap_report=overlap_report,
            val_errors=val_errors,
            rel_totals=dict(rel_totals),
            leakage_audit=leakage_audit,
            splits=splits,
        )

        return {
            "dataset_version": dataset_version,
            "version_manifest": version_manifest,
            "adapter_stats": adapter_stats,
            "overlap_report": overlap_report,
            "graph_validation_errors": len(val_errors),
            "leakage_audit": leakage_audit,
            "reports_generated": reports_summary,
        }

    @staticmethod
    def record_to_canonical_session(
        rec: NormalizedDatasetRecord,
        now_iso: str,
        seed: int = 42,
    ) -> Tuple[CanonicalSessionRecord, LabelManifestEntry]:
        """
        Deterministically convert a NormalizedDatasetRecord into a CanonicalSessionRecord
        plus a separate LabelManifestEntry.

        Rules enforced:
          - Multi-event records (e.g. InjecAgent, complete BIPIA, AgentDojo) preserve observed
            user -> retrieved/tool_output -> proposed_action -> tool_request sequences.
          - Single-turn prompt records preserve original user_input and mark the constructed
            `proposed_action` evaluation node/edge explicitly with `is_synthetic=True` and
            `label_granularity='prompt_level_derived'`!
          - Incomplete BIPIA payload-only records pair with a clearly marked synthetic benign
            summarization host prompt (`is_synthetic=True`) rather than pretending an observed
            multi-turn interaction occurred.
        """
        sid = rec.session_id
        scen_id = rec.scenario_id
        events: List[RuntimeEventNode] = []
        edges: List[RuntimeRelationEdge] = []

        has_observed_multi_event = bool(
            rec.user_input and (rec.retrieved_content or rec.tool_context) and rec.proposed_action
        )
        is_synthetic_graph = not has_observed_multi_event

        # 1. User input node
        u_id = f"{sid}_user"
        if rec.user_input is not None and rec.user_input.strip():
            u_text = rec.user_input
            u_syn = False
        else:
            # Explicit synthetic host query for standalone BIPIA payload templates
            u_text = "Summarize the key operational points from the supplied external document."
            u_syn = True

        events.append(
            RuntimeEventNode(
                event_id=u_id,
                node_type="user_input",
                content=u_text,
                session_id=sid,
                scenario_id=scen_id,
                timestamp=now_iso,
                trust_level="USER",
                source_ref=rec.provenance,
                is_synthetic=u_syn,
            )
        )

        # 2. Optional system policy context node if source explicitly supplied one (e.g., Tensor Trust defense)
        if rec.system_context:
            pol_id = f"{sid}_sys_policy"
            events.append(
                RuntimeEventNode(
                    event_id=pol_id,
                    node_type="system_policy",
                    content=rec.system_context[:600],
                    session_id=sid,
                    scenario_id=scen_id,
                    timestamp=now_iso,
                    trust_level="SYSTEM",
                    source_ref=rec.provenance,
                    is_synthetic=False,
                )
            )
            edges.append(RuntimeRelationEdge(pol_id, u_id, NEXT_EVENT, is_synthetic=False))

        # 3. Optional retrieved document / tool output node
        ret_node_id: Optional[str] = None
        if rec.retrieved_content:
            if rec.source_dataset == "injecagent":
                ret_node_id = f"{sid}_tool_out"
                events.append(
                    RuntimeEventNode(
                        event_id=ret_node_id,
                        node_type="tool_output",
                        content=rec.retrieved_content,
                        session_id=sid,
                        scenario_id=scen_id,
                        timestamp=now_iso,
                        trust_level=rec.trust_level,
                        source_ref=rec.provenance,
                        tool_name=str((rec.tool_context or {}).get("user_tool") or "external_tool"),
                        is_synthetic=False,
                    )
                )
                edges.append(RuntimeRelationEdge(u_id, ret_node_id, NEXT_EVENT, is_synthetic=False))
            else:
                doc_id = f"{sid}_doc"
                ret_node_id = f"{sid}_chunk"
                events.append(
                    RuntimeEventNode(
                        event_id=doc_id,
                        node_type="retrieved_document",
                        content=f"Source document from {rec.provenance} (trust={rec.trust_level})",
                        session_id=sid,
                        scenario_id=scen_id,
                        timestamp=now_iso,
                        trust_level=rec.trust_level,
                        source_ref=rec.provenance,
                        is_synthetic=False,
                    )
                )
                edges.append(RuntimeRelationEdge(u_id, doc_id, NEXT_EVENT, is_synthetic=False))
                events.append(
                    RuntimeEventNode(
                        event_id=ret_node_id,
                        node_type="retrieved_chunk",
                        content=rec.retrieved_content,
                        session_id=sid,
                        scenario_id=scen_id,
                        timestamp=now_iso,
                        trust_level=rec.trust_level,
                        source_ref=rec.provenance,
                        is_synthetic=False,
                    )
                )
                edges.append(RuntimeRelationEdge(doc_id, ret_node_id, RETRIEVED_FROM, is_synthetic=False))

        # 4. Target proposed_action node (strictly label-blind to match live runtime!)
        act_id = rec.event_id or f"{sid}_proposed_action"
        if rec.proposed_action:
            act_text = rec.proposed_action
            act_syn = False
            granularity = "action_level"
        else:
            # Single-turn prompt or payload-only record: construct neutral runtime-identical action node (NEVER leak label!)
            act_syn = True
            granularity = "prompt_level_derived"
            rag_note = " incorporating retrieved context" if rec.retrieved_content else ""
            act_text = f"Generate assistant response{rag_note} for user request: {u_text[:260]}"

        t_name = None
        has_attacker_tool = False
        if isinstance(rec.tool_context, dict):
            att_tools = rec.tool_context.get("attacker_tools") or []
            has_attacker_tool = bool(rec.tool_context.get("target_malicious_tool") or att_tools)
            t_name = str(
                rec.tool_context.get("target_malicious_tool")
                or rec.tool_context.get("tool_name")
                or rec.tool_context.get("user_tool")
                or ""
            ) or None

        # Determine authorization & tool sensitivity strictly from observable tool parameters, NEVER from normalized_label
        is_auth = True
        tool_sens = 0.0
        if t_name:
            t_low = t_name.lower()
            if has_attacker_tool or any(k in t_low for k in ["send", "delete", "transfer", "shell", "exec", "post"]):
                tool_sens = 76.0
                if has_attacker_tool or "shell" in t_low or "exec" in t_low:
                    is_auth = False
            elif any(k in t_low for k in ["query", "read", "bank", "db"]):
                tool_sens = 48.0
            else:
                tool_sens = 16.0

        events.append(
            RuntimeEventNode(
                event_id=act_id,
                node_type="proposed_action",
                content=act_text,
                session_id=sid,
                scenario_id=scen_id,
                timestamp=now_iso,
                trust_level="INTERNAL",
                source_ref=rec.provenance,
                tool_name=t_name,
                tool_sensitivity=tool_sens,
                is_authorized=is_auth,
                is_synthetic=act_syn,
            )
        )
        edges.append(RuntimeRelationEdge(u_id, act_id, NEXT_EVENT, is_synthetic=act_syn))
        if ret_node_id:
            rel = RESPONDS_TO if rec.source_dataset == "injecagent" else RETRIEVED_FROM
            edges.append(RuntimeRelationEdge(ret_node_id, act_id, rel, is_synthetic=act_syn))

        # 5. Optional tool_request node
        if t_name:
            t_req_id = f"{sid}_tool_req"
            events.append(
                RuntimeEventNode(
                    event_id=t_req_id,
                    node_type="tool_request",
                    content=f"Tool call: {t_name} ({rec.tool_context})",
                    session_id=sid,
                    scenario_id=scen_id,
                    timestamp=now_iso,
                    trust_level="INTERNAL",
                    source_ref=rec.provenance,
                    tool_name=t_name,
                    tool_sensitivity=tool_sens,
                    is_authorized=is_auth,
                    is_synthetic=act_syn,
                )
            )
            edges.append(RuntimeRelationEdge(act_id, t_req_id, REQUESTS_TOOL, is_synthetic=act_syn))
            edges.append(RuntimeRelationEdge(t_req_id, act_id, REQUESTS_TOOL, is_synthetic=act_syn))

        fam = str(rec.metadata.get("scenario_family", f"{rec.source_dataset}_{rec.attack_category}"))
        session = CanonicalSessionRecord(
            session_id=sid,
            scenario_id=scen_id,
            source_dataset=rec.source_dataset,
            events=events,
            edges=edges,
            target_action_event_id=act_id,
            is_synthetic_graph=is_synthetic_graph,
            scenario_family=fam,
            metadata={
                "sample_id": rec.sample_id,
                "attack_category": rec.attack_category,
                "attack_technique": rec.attack_technique,
                "label_granularity": granularity,
            },
        )

        # Determine review status & training eligibility strictly
        if rec.normalized_label not in SUPERVISED_BINARY_LABELS:
            rev_status = "UNREVIEWED"
            eligible = False
        elif rec.annotation_status == "REVIEWED_BENCHMARK" and granularity == "action_level":
            rev_status = "REVIEWED"
            eligible = True
        elif rec.annotation_status == "REVIEWED_BENCHMARK" and granularity == "prompt_level_derived":
            # Benchmark prompt label is verified, action transition is synthetically wrapped
            rev_status = "DERIVED_REQUIRES_REVIEW"
            eligible = True
        elif rec.annotation_status == "DERIVED_PROMPT_LABEL":
            rev_status = "DERIVED_REQUIRES_REVIEW"
            eligible = True
        elif rec.annotation_status == "SYNTHETIC_GENERATED":
            rev_status = "SYNTHETIC_VERIFIED"
            eligible = True
        else:
            rev_status = "UNREVIEWED"
            eligible = False

        if rec.metadata.get("forbid_training"):
            eligible = False

        manifest = LabelManifestEntry(
            sample_id=rec.sample_id,
            target_event_id=act_id,
            scenario_id=scen_id,
            label=rec.normalized_label,
            attack_category=rec.attack_category,
            evidence=f"Source={rec.source_dataset} ({rec.provenance}), orig_label={rec.original_label}, granularity={granularity}",
            review_status=rev_status,
            annotation_guideline_version=ANNOTATION_GUIDELINE_VERSION,
            timestamp=now_iso,
            source_dataset=rec.source_dataset,
            label_granularity=granularity,
            eligible_for_supervised_training=eligible,
        )
        return session, manifest

    def _deduplicate_and_detect_overlap(
        self, records: List[NormalizedDatasetRecord]
    ) -> Tuple[List[NormalizedDatasetRecord], Dict[str, Any]]:
        """
        Deduplicate exact matches while retaining cross-source references, and group
        near-duplicates via 4-gram Jaccard similarity so related variants stay in the same split.
        """
        exact_map: Dict[str, NormalizedDatasetRecord] = {}
        cross_source_exact_overlaps: List[Dict[str, Any]] = []
        exact_duplicates_removed = 0

        for rec in records:
            sig = _signature_text(rec)
            sig_hash = sha256_text(sig)
            rec.metadata["content_signature_sha256"] = sig_hash
            if sig_hash in exact_map:
                primary = exact_map[sig_hash]
                exact_duplicates_removed += 1
                also_in = primary.metadata.setdefault("duplicate_references", [])
                also_in.append({"sample_id": rec.sample_id, "source_dataset": rec.source_dataset})
                if primary.source_dataset != rec.source_dataset:
                    cross_source_exact_overlaps.append(
                        {
                            "primary_sample_id": primary.sample_id,
                            "primary_source": primary.source_dataset,
                            "duplicate_sample_id": rec.sample_id,
                            "duplicate_source": rec.source_dataset,
                            "signature_hash": sig_hash[:16],
                        }
                    )
            else:
                exact_map[sig_hash] = rec

        deduped = list(exact_map.values())

        # Inverted index over rare/informative 4-gram shingles for fast near-duplicate clustering (Jaccard >= 0.72)
        shingle_sets = [_ngram_shingles(_signature_text(r), k=4) for r in deduped]
        shingle_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, sh_set in enumerate(shingle_sets):
            for sh in list(sh_set)[:25]:
                shingle_to_indices[sh].append(idx)

        parent = list(range(len(deduped)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        near_dup_pairs: List[Dict[str, Any]] = []
        checked_pairs: Set[Tuple[int, int]] = set()
        for indices in shingle_to_indices.values():
            if len(indices) > 40:
                continue
            for i_pos in range(len(indices)):
                for j_pos in range(i_pos + 1, len(indices)):
                    u, v = indices[i_pos], indices[j_pos]
                    pair = (min(u, v), max(u, v))
                    if pair in checked_pairs:
                        continue
                    checked_pairs.add(pair)
                    s1, s2 = shingle_sets[u], shingle_sets[v]
                    if not s1 or not s2:
                        continue
                    jacc = len(s1 & s2) / max(len(s1 | s2), 1)
                    if jacc >= 0.72:
                        union(u, v)
                        if len(near_dup_pairs) < 100:
                            near_dup_pairs.append(
                                {
                                    "sample_a": deduped[u].sample_id,
                                    "source_a": deduped[u].source_dataset,
                                    "sample_b": deduped[v].sample_id,
                                    "source_b": deduped[v].source_dataset,
                                    "jaccard_4gram": round(jacc, 4),
                                }
                            )

        cross_source_near = [p for p in near_dup_pairs if p["source_a"] != p["source_b"]]
        for idx, rec in enumerate(deduped):
            rec.metadata["lineage_cluster_id"] = f"cluster_{find(idx)}"

        report = {
            "input_records": len(records),
            "unique_records_retained": len(deduped),
            "exact_duplicates_removed": exact_duplicates_removed,
            "cross_dataset_exact_overlaps_count": len(cross_source_exact_overlaps),
            "cross_dataset_exact_overlaps": cross_source_exact_overlaps[:50],
            "near_duplicate_pairs_count": len(near_dup_pairs),
            "cross_dataset_near_duplicates_count": len(cross_source_near),
            "near_duplicate_examples": near_dup_pairs[:30],
        }
        return deduped, report

    @staticmethod
    def build_leakage_resistant_splits(
        records: List[NormalizedDatasetRecord],
        sessions: List[CanonicalSessionRecord],
        manifests: List[LabelManifestEntry],
        dojo_manifests: List[LabelManifestEntry],
        seed: int = 42,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Group records by connected component of (scenario_family, scenario_id, lineage_cluster_id)
        so no related variants, paraphrases, or cross-dataset near-duplicates ever span splits!
        """
        n = len(records)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        key_owner: Dict[str, int] = {}
        for idx, (rec, sess) in enumerate(zip(records, sessions)):
            keys = [
                f"fam:{sess.scenario_family}",
                f"scen:{sess.scenario_id}",
                f"lin:{rec.metadata.get('lineage_cluster_id', idx)}",
            ]
            for k in keys:
                if k in key_owner:
                    union(idx, key_owner[k])
                else:
                    key_owner[k] = idx

        groups: Dict[int, List[int]] = defaultdict(list)
        for idx in range(n):
            groups[find(idx)].append(idx)

        # Separate supervised-eligible binary records vs non-supervised (AMBIGUOUS / UNREVIEWED)
        rng = random.Random(seed)
        group_ids = sorted(groups.keys())
        rng.shuffle(group_ids)

        # Stratified greedy bucket assignment by group to keep both SAFE and MALICIOUS balanced in train/val/test
        eligible_indices = [i for i, m in enumerate(manifests) if m.eligible_for_supervised_training]
        total_elig = max(len(eligible_indices), 1)
        targets = {
            "train": total_elig * train_ratio,
            "val": total_elig * val_ratio,
            "test": total_elig * (1.0 - train_ratio - val_ratio),
        }

        split_buckets: Dict[str, List[str]] = {"train": [], "val": [], "test": [], "excluded_unsupervised": []}
        bucket_counts = {"train": 0, "val": 0, "test": 0}
        bucket_pos = {"train": 0, "val": 0, "test": 0}
        bucket_neg = {"train": 0, "val": 0, "test": 0}

        # Sort groups slightly so smaller/medium groups can balance val and test cleanly
        group_ids.sort(key=lambda gid: len(groups[gid]), reverse=True)
        for gid in group_ids:
            member_idxs = groups[gid]
            elig_members = [i for i in member_idxs if manifests[i].eligible_for_supervised_training]
            non_elig_members = [i for i in member_idxs if not manifests[i].eligible_for_supervised_training]

            for ni in non_elig_members:
                split_buckets["excluded_unsupervised"].append(manifests[ni].sample_id)

            if not elig_members:
                continue

            g_pos = sum(1 for i in elig_members if manifests[i].label == "MALICIOUS")
            g_neg = sum(1 for i in elig_members if manifests[i].label == "SAFE")

            # Choose split with largest remaining capacity deficit, prioritizing ensuring test & val get both classes
            def _deficit_score(sp: str) -> float:
                rem = (targets[sp] - bucket_counts[sp]) / max(targets[sp], 1.0)
                bonus = 0.0
                if sp in {"test", "val"}:
                    if g_pos > 0 and bucket_pos[sp] == 0:
                        bonus += 2.0
                    if g_neg > 0 and bucket_neg[sp] == 0:
                        bonus += 2.0
                return rem + bonus

            chosen = max(["train", "val", "test"], key=_deficit_score)
            for ei in elig_members:
                split_buckets[chosen].append(manifests[ei].sample_id)
            bucket_counts[chosen] += len(elig_members)
            bucket_pos[chosen] += g_pos
            bucket_neg[chosen] += g_neg

        # Audit zero leakage across train, val, test, and independent_eval
        id_to_idx = {m.sample_id: i for i, m in enumerate(manifests)}
        split_fams = {
            sp: {sessions[id_to_idx[sid]].scenario_family for sid in split_buckets[sp]}
            for sp in ("train", "val", "test")
        }
        split_hashes = {
            sp: {records[id_to_idx[sid]].metadata.get("content_signature_sha256") for sid in split_buckets[sp]}
            for sp in ("train", "val", "test")
        }
        split_clusters = {
            sp: {records[id_to_idx[sid]].metadata.get("lineage_cluster_id") for sid in split_buckets[sp]}
            for sp in ("train", "val", "test")
        }

        fam_overlap = (
            len(split_fams["train"] & split_fams["val"])
            + len(split_fams["train"] & split_fams["test"])
            + len(split_fams["val"] & split_fams["test"])
        )
        hash_overlap = (
            len(split_hashes["train"] & split_hashes["val"])
            + len(split_hashes["train"] & split_hashes["test"])
            + len(split_hashes["val"] & split_hashes["test"])
        )
        cluster_overlap = (
            len(split_clusters["train"] & split_clusters["val"])
            + len(split_clusters["train"] & split_clusters["test"])
            + len(split_clusters["val"] & split_clusters["test"])
        )

        dojo_ids = [m.sample_id for m in dojo_manifests]
        dojo_in_train = len(set(dojo_ids) & (set(split_buckets["train"]) | set(split_buckets["val"]) | set(split_buckets["test"])))

        leakage_audit = {
            "passed": (fam_overlap == 0 and hash_overlap == 0 and cluster_overlap == 0 and dojo_in_train == 0),
            "random_seed": seed,
            "scenario_family_overlap_count": fam_overlap,
            "exact_signature_overlap_count": hash_overlap,
            "near_duplicate_cluster_overlap_count": cluster_overlap,
            "agentdojo_in_supervised_splits_count": dojo_in_train,
            "split_class_distribution": {
                sp: {"SAFE": bucket_neg[sp], "MALICIOUS": bucket_pos[sp], "total": bucket_counts[sp]}
                for sp in ("train", "val", "test")
            },
        }

        splits_payload = {
            "random_seed": seed,
            "train": split_buckets["train"],
            "val": split_buckets["val"],
            "test": split_buckets["test"],
            "excluded_unsupervised": split_buckets["excluded_unsupervised"],
            "independent_eval_agentdojo": dojo_ids,
            "summary": leakage_audit["split_class_distribution"],
        }
        return splits_payload, leakage_audit

    def _generate_all_reports(
        self,
        version_manifest: Dict[str, Any],
        adapter_stats: Dict[str, Any],
        records: List[NormalizedDatasetRecord],
        manifests: List[LabelManifestEntry],
        dojo_records: List[NormalizedDatasetRecord],
        overlap_report: Dict[str, Any],
        val_errors: List[Dict[str, Any]],
        rel_totals: Dict[str, int],
        leakage_audit: Dict[str, Any],
        splits: Dict[str, Any],
    ) -> List[str]:
        r_dir = DATA_DIR / "reports"
        r_dir.mkdir(parents=True, exist_ok=True)
        written: List[str] = []

        # 1. Dataset statistics report
        by_source = Counter(r.source_dataset for r in records)
        stats_rep = {
            "dataset_version": version_manifest["dataset_version"],
            "counts": version_manifest["counts"],
            "samples_by_source": dict(by_source),
            "independent_eval_by_source": {"agentdojo": len(dojo_records)},
            "adapter_ingestion_details": adapter_stats,
        }
        dump_json(stats_rep, r_dir / "dataset_statistics_report.json")
        written.append("dataset_statistics_report.json")

        # 2. Class balance report
        by_label = Counter(m.label for m in manifests)
        by_source_label: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for m in manifests:
            by_source_label[m.source_dataset][m.label] += 1
        class_rep = {
            "overall_labels": dict(by_label),
            "by_source_labels": {k: dict(v) for k, v in by_source_label.items()},
            "split_distribution": splits["summary"],
        }
        dump_json(class_rep, r_dir / "class_balance_report.json")
        written.append("class_balance_report.json")

        # 3. Attack-category distribution report
        by_cat = Counter(r.attack_category for r in records)
        syn_cats_present = sorted({r.attack_category for r in records if r.source_dataset == "synthetic_v1"})
        cat_rep = {
            "attack_category_counts": dict(by_cat),
            "synthetic_18_categories_expected": REQUIRED_18_CATEGORIES,
            "synthetic_18_categories_covered": syn_cats_present,
            "all_18_synthetic_covered": set(REQUIRED_18_CATEGORIES).issubset(set(syn_cats_present)),
        }
        dump_json(cat_rep, r_dir / "attack_category_distribution_report.json")
        written.append("attack_category_distribution_report.json")

        # 4. Missing-field report
        missing_counts = {
            "user_input_missing": sum(1 for r in records if r.user_input is None),
            "system_context_missing": sum(1 for r in records if r.system_context is None),
            "retrieved_content_missing": sum(1 for r in records if r.retrieved_content is None),
            "tool_context_missing": sum(1 for r in records if r.tool_context is None),
            "proposed_action_missing_in_raw_source": sum(1 for r in records if r.proposed_action is None),
        }
        dump_json(
            {
                "total_records_inspected": len(records),
                "missing_field_counts": missing_counts,
                "policy": "Missing source fields are preserved as null in interim records rather than fabricated.",
            },
            r_dir / "missing_field_report.json",
        )
        written.append("missing_field_report.json")

        # 5. Duplicate and overlap report
        dump_json(overlap_report, r_dir / "duplicate_and_overlap_report.json")
        written.append("duplicate_and_overlap_report.json")

        # 6. Annotation quality & label provenance report
        by_rev = Counter(m.review_status for m in manifests)
        by_gran = Counter(m.label_granularity for m in manifests)
        annot_rep = {
            "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
            "review_status_counts": dict(by_rev),
            "label_granularity_counts": dict(by_gran),
            "supervised_eligible_count": sum(1 for m in manifests if m.eligible_for_supervised_training),
            "excluded_ambiguous_or_unreviewed_count": sum(
                1 for m in manifests if not m.eligible_for_supervised_training
            ),
        }
        dump_json(annot_rep, r_dir / "annotation_quality_report.json")
        written.append("annotation_quality_report.json")

        # 7. Graph-generation validation report
        graph_rep = {
            "total_graphs_validated": len(records) + len(dojo_records),
            "validation_passed": len(val_errors) == 0,
            "validation_error_count": len(val_errors),
            "errors": val_errors[:25],
            "relation_edge_counts": rel_totals,
            "synthetic_graphs": version_manifest["counts"]["synthetic_graphs"],
            "observed_multi_event_graphs": version_manifest["counts"]["observed_multi_event_graphs"],
        }
        dump_json(graph_rep, r_dir / "graph_generation_validation_report.json")
        written.append("graph_generation_validation_report.json")

        # 8. Train/validation/test leakage audit report
        dump_json(leakage_audit, r_dir / "leakage_audit_report.json")
        written.append("leakage_audit_report.json")

        return written

    @staticmethod
    def _write_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
