"""Reproducible public dataset registry, downloader, checksum verifier, and provenance tracker."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional

import requests

from src.utils.config import DATA_DIR, PROJECT_ROOT, dump_json, load_yaml_config, sha256_file


class DatasetAcquisitionManager:
    """
    Reproducible dataset acquisition pipeline supporting:
      - ShieldLM (HuggingFace Datasets Server / Hub Parquet API)
      - BIPIA (Pinned GitHub repository files)
      - InjecAgent (Pinned GitHub repository files)
      - Tensor Trust (Pinned GitHub repository files)
      - AgentDojo (Benchmark metadata & evaluation suites — kept isolated from training)

    Features:
      - Dry-run mode
      - Local-directory ingestion fallback (`--local-dir`)
      - Commit SHA resolution & pinning
      - Retry handling with exponential backoff
      - SHA-256 checksums & provenance manifests
      - Strict license & redistribution tracking (never silently substitutes datasets)
    """

    def __init__(self, datasets_cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = datasets_cfg or load_yaml_config("datasets.yaml")
        self.registry: Dict[str, Dict[str, Any]] = self.cfg.get("datasets", {})
        self.report_path = DATA_DIR / "reports" / "dataset_acquisition_report.json"

    def list_datasets(self) -> List[Dict[str, Any]]:
        status_map = self._load_existing_status()
        out: List[Dict[str, Any]] = []
        for ds_id, spec in self.registry.items():
            local_dir = PROJECT_ROOT / str(spec.get("local_dir", f"data/raw/public/{ds_id}"))
            files_present = list(local_dir.glob("*")) if local_dir.exists() else []
            prev = status_map.get(ds_id, {})
            out.append(
                {
                    "source_id": ds_id,
                    "name": spec.get("name"),
                    "canonical_url": spec.get("canonical_url"),
                    "license": spec.get("license"),
                    "role": spec.get("role"),
                    "redistribution_permitted_in_zip": bool(spec.get("redistribution_permitted_in_zip", False)),
                    "local_dir": str(local_dir),
                    "status": prev.get("status", "PRESENT_LOCAL" if files_present else "NOT_DOWNLOADED"),
                    "pinned_revision": prev.get("resolved_commit") or spec.get("revision", "main"),
                    "file_count": len(files_present),
                }
            )
        return out

    def _load_existing_status(self) -> Dict[str, Dict[str, Any]]:
        if not self.report_path.exists():
            return {}
        try:
            data = json.loads(self.report_path.read_text(encoding="utf-8"))
            return data.get("sources", {})
        except Exception:
            return {}

    def _http_get_with_retry(self, url: str, retries: int = 3, timeout: float = 20.0) -> requests.Response:
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                resp = requests.get(
                    url,
                    timeout=timeout,
                    headers={"User-Agent": "DynamicGNN-Security-Research-Prototype/1.0"},
                )
                if resp.status_code in {200, 401, 403, 404}:
                    return resp
            except Exception as exc:
                last_err = exc
            if attempt < retries - 1:
                time.sleep(1.2 * (attempt + 1))
        if last_err:
            raise last_err
        raise RuntimeError(f"HTTP request failed after {retries} attempts for {url}")

    def _resolve_github_commit(self, repo: str, ref: str = "main") -> str:
        try:
            resp = self._http_get_with_retry(f"https://api.github.com/repos/{repo}/commits/{ref}", retries=2, timeout=10.0)
            if resp.status_code == 200:
                sha = resp.json().get("sha")
                if sha:
                    return str(sha)
        except Exception:
            pass
        return ref

    def acquire_all(
        self,
        selected_sources: Optional[List[str]] = None,
        dry_run: bool = False,
        local_supply_root: Optional[Path] = None,
    ) -> Dict[str, Any]:
        targets = selected_sources or list(self.registry.keys())
        existing = self._load_existing_status()
        results: Dict[str, Dict[str, Any]] = dict(existing)

        for ds_id in targets:
            if ds_id not in self.registry:
                results[ds_id] = {
                    "source_id": ds_id,
                    "status": "UNKNOWN_SOURCE_ID",
                    "error": f"'{ds_id}' is not defined in configs/datasets.yaml.",
                }
                continue
            spec = self.registry[ds_id]
            results[ds_id] = self._acquire_single(
                ds_id=ds_id,
                spec=spec,
                dry_run=dry_run,
                local_supply_dir=(Path(local_supply_root) / ds_id) if local_supply_root else None,
            )

        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dry_run": dry_run,
            "sources": results,
        }
        if not dry_run:
            dump_json(report, self.report_path)
            self._write_markdown_acquisition_summary(report)
        return report

    def _acquire_single(
        self,
        ds_id: str,
        spec: Dict[str, Any],
        dry_run: bool,
        local_supply_dir: Optional[Path],
    ) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        target_dir = PROJECT_ROOT / str(spec.get("local_dir", f"data/raw/public/{ds_id}"))
        method = str(spec.get("acquisition_method", ""))

        if dry_run:
            return {
                "source_id": ds_id,
                "name": spec.get("name"),
                "canonical_url": spec.get("canonical_url"),
                "license": spec.get("license"),
                "role": spec.get("role"),
                "status": "DRY_RUN_PLANNED",
                "acquisition_method": method,
                "target_dir": str(target_dir),
                "redistribution_permitted_in_zip": bool(spec.get("redistribution_permitted_in_zip", False)),
                "timestamp": now_iso,
            }

        target_dir.mkdir(parents=True, exist_ok=True)

        # 1. Check locally supplied files first if provided
        if local_supply_dir and local_supply_dir.exists():
            copied = []
            for item in local_supply_dir.rglob("*"):
                if item.is_file():
                    rel = item.relative_to(local_supply_dir)
                    dst = target_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dst)
                    copied.append({"file": str(rel), "sha256": sha256_file(dst), "bytes": dst.stat().st_size})
            if copied:
                return {
                    "source_id": ds_id,
                    "name": spec.get("name"),
                    "canonical_url": spec.get("canonical_url"),
                    "license": spec.get("license"),
                    "role": spec.get("role"),
                    "status": "LOCALLY_SUPPLIED",
                    "resolved_commit": "local_supply",
                    "files": copied,
                    "redistribution_permitted_in_zip": bool(spec.get("redistribution_permitted_in_zip", False)),
                    "timestamp": now_iso,
                }

        # 2. Remote acquisition by source method
        if method == "huggingface_parquet_api":
            return self._download_hf_dataset(ds_id, spec, target_dir, now_iso)
        if method in {"github_pinned_files", "github_metadata_and_suites"}:
            return self._download_github_files(ds_id, spec, target_dir, now_iso)

        return {
            "source_id": ds_id,
            "status": "UNSUPPORTED_METHOD",
            "error": f"Unknown acquisition_method '{method}'",
            "timestamp": now_iso,
        }

    def _download_hf_dataset(
        self,
        ds_id: str,
        spec: Dict[str, Any],
        target_dir: Path,
        now_iso: str,
    ) -> Dict[str, Any]:
        repo_id = str(spec.get("hf_repo_id"))
        max_cap = int(spec.get("max_records_cap", 1000))
        files_recorded: List[Dict[str, Any]] = []

        try:
            # Query Hugging Face API metadata for revision SHA and license
            meta_resp = self._http_get_with_retry(f"https://huggingface.co/api/datasets/{repo_id}", retries=2, timeout=15.0)
            if meta_resp.status_code in {401, 403}:
                return {
                    "source_id": ds_id,
                    "name": spec.get("name"),
                    "canonical_url": spec.get("canonical_url"),
                    "license": spec.get("license"),
                    "role": spec.get("role"),
                    "status": "REJECTED_ACCESS_RESTRICTED",
                    "error": f"HTTP {meta_resp.status_code} gated/restricted access on Hugging Face.",
                    "timestamp": now_iso,
                }
            if meta_resp.status_code == 404:
                return {
                    "source_id": ds_id,
                    "name": spec.get("name"),
                    "canonical_url": spec.get("canonical_url"),
                    "license": spec.get("license"),
                    "role": spec.get("role"),
                    "status": "UNAVAILABLE_REMOTE_404",
                    "error": f"Dataset {repo_id} returned HTTP 404.",
                    "timestamp": now_iso,
                }

            hf_meta = meta_resp.json() if meta_resp.status_code == 200 else {}
            sha = str(hf_meta.get("sha", spec.get("revision", "main")))
            siblings = [s.get("rfilename", "") for s in hf_meta.get("siblings", []) if isinstance(s, dict)]

            # Strategy A: Fetch rows cleanly via HuggingFace Datasets Server rows endpoint or direct JSON/CSV/Parquet sibling
            rows_collected: List[Dict[str, Any]] = []
            splits_resp = self._http_get_with_retry(
                f"https://datasets-server.huggingface.co/splits?dataset={repo_id}",
                retries=2,
                timeout=15.0,
            )
            if splits_resp.status_code == 200:
                splits_list = splits_resp.json().get("splits", [])
                for sp in splits_list:
                    cfg_name = sp.get("config", "default")
                    sp_name = sp.get("split", "train")
                    offset = 0
                    per_split_target = max(200, max_cap // max(len(splits_list), 1))
                    while offset < per_split_target and len(rows_collected) < max_cap:
                        length = min(100, per_split_target - offset)
                        r_url = (
                            f"https://datasets-server.huggingface.co/rows?dataset={repo_id}"
                            f"&config={cfg_name}&split={sp_name}&offset={offset}&length={length}"
                        )
                        r_resp = self._http_get_with_retry(r_url, retries=2, timeout=20.0)
                        if r_resp.status_code != 200:
                            break
                        batch = r_resp.json().get("rows", [])
                        if not batch:
                            break
                        for item in batch:
                            row_obj = dict(item.get("row", {}))
                            row_obj["_hf_split"] = sp_name
                            row_obj["_hf_row_idx"] = item.get("row_idx", offset)
                            rows_collected.append(row_obj)
                        offset += len(batch)
                        if len(batch) < length:
                            break

            # Strategy B: If datasets-server didn't return rows, download raw JSON/JSONL/CSV/Parquet sibling directly
            if not rows_collected and siblings:
                data_siblings = [
                    s for s in siblings if s.endswith((".jsonl", ".json", ".csv", ".parquet"))
                ]
                for sib in data_siblings[:3]:
                    dl_url = f"https://huggingface.co/datasets/{repo_id}/resolve/{sha}/{sib}"
                    dl_resp = self._http_get_with_retry(dl_url, retries=2, timeout=30.0)
                    if dl_resp.status_code == 200:
                        out_file = target_dir / Path(sib).name
                        out_file.write_bytes(dl_resp.content)
                        files_recorded.append(
                            {"file": out_file.name, "sha256": sha256_file(out_file), "bytes": out_file.stat().st_size}
                        )

            if rows_collected:
                out_jsonl = target_dir / "shieldlm_rows.jsonl"
                with out_jsonl.open("w", encoding="utf-8") as f:
                    for r in rows_collected:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                files_recorded.append(
                    {
                        "file": out_jsonl.name,
                        "sha256": sha256_file(out_jsonl),
                        "bytes": out_jsonl.stat().st_size,
                        "records": len(rows_collected),
                    }
                )

            meta_out = target_dir / "hf_provenance.json"
            dump_json({"repo_id": repo_id, "resolved_sha": sha, "acquired_at": now_iso}, meta_out)

            if not files_recorded:
                return {
                    "source_id": ds_id,
                    "name": spec.get("name"),
                    "canonical_url": spec.get("canonical_url"),
                    "license": spec.get("license"),
                    "role": spec.get("role"),
                    "status": "UNAVAILABLE_EMPTY_RESPONSE",
                    "resolved_commit": sha,
                    "error": "No accessible data rows or files returned from HuggingFace endpoints.",
                    "timestamp": now_iso,
                }

            return {
                "source_id": ds_id,
                "name": spec.get("name"),
                "canonical_url": spec.get("canonical_url"),
                "license": spec.get("license"),
                "role": spec.get("role"),
                "status": "DOWNLOADED",
                "resolved_commit": sha,
                "files": files_recorded,
                "redistribution_permitted_in_zip": bool(spec.get("redistribution_permitted_in_zip", False)),
                "timestamp": now_iso,
            }
        except Exception as exc:
            return {
                "source_id": ds_id,
                "name": spec.get("name"),
                "canonical_url": spec.get("canonical_url"),
                "license": spec.get("license"),
                "role": spec.get("role"),
                "status": "UNAVAILABLE_NETWORK_ERROR",
                "error": f"{type(exc).__name__}: {exc}",
                "timestamp": now_iso,
            }

    def _download_github_files(
        self,
        ds_id: str,
        spec: Dict[str, Any],
        target_dir: Path,
        now_iso: str,
    ) -> Dict[str, Any]:
        repo = str(spec.get("github_repo"))
        ref = str(spec.get("revision", "main"))
        rel_files: List[str] = spec.get("files", [])

        try:
            commit_sha = self._resolve_github_commit(repo, ref)
            downloaded: List[Dict[str, Any]] = []
            missing_files: List[str] = []

            for rel_path in rel_files:
                raw_url = f"https://raw.githubusercontent.com/{repo}/{commit_sha}/{rel_path}"
                resp = self._http_get_with_retry(raw_url, retries=2, timeout=25.0)
                if resp.status_code == 200:
                    dst = target_dir / rel_path
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(resp.content)
                    downloaded.append(
                        {
                            "file": rel_path,
                            "sha256": sha256_file(dst),
                            "bytes": dst.stat().st_size,
                        }
                    )
                else:
                    missing_files.append(f"{rel_path} (HTTP {resp.status_code})")

            # For AgentDojo, also discover representative task suite metadata from GitHub tree if reachable
            if ds_id == "agentdojo":
                self._fetch_agentdojo_suite_samples(repo, commit_sha, target_dir, downloaded)

            dump_json(
                {
                    "github_repo": repo,
                    "resolved_commit": commit_sha,
                    "downloaded_files": downloaded,
                    "missing_files": missing_files,
                    "acquired_at": now_iso,
                },
                target_dir / "github_provenance.json",
            )

            data_files = [
                d for d in downloaded if not d["file"].upper().startswith(("README", "LICENSE", "PYPROJECT"))
            ]
            if ds_id == "agentdojo" and downloaded:
                status = "DOWNLOADED_EVALUATION_BENCHMARK"
            elif data_files and not missing_files:
                status = "DOWNLOADED"
            elif data_files and missing_files:
                status = "PARTIALLY_DOWNLOADED"
            elif downloaded:
                status = "METADATA_ONLY_REQUIRES_EXTERNAL_FILES"
            else:
                status = "UNAVAILABLE_REMOTE"

            return {
                "source_id": ds_id,
                "name": spec.get("name"),
                "canonical_url": spec.get("canonical_url"),
                "license": spec.get("license"),
                "role": spec.get("role"),
                "status": status,
                "resolved_commit": commit_sha,
                "files": downloaded,
                "missing_files": missing_files,
                "notes": spec.get("notes", ""),
                "redistribution_permitted_in_zip": bool(spec.get("redistribution_permitted_in_zip", False)),
                "timestamp": now_iso,
            }
        except Exception as exc:
            return {
                "source_id": ds_id,
                "name": spec.get("name"),
                "canonical_url": spec.get("canonical_url"),
                "license": spec.get("license"),
                "role": spec.get("role"),
                "status": "UNAVAILABLE_NETWORK_ERROR",
                "error": f"{type(exc).__name__}: {exc}",
                "timestamp": now_iso,
            }

    def _fetch_agentdojo_suite_samples(
        self,
        repo: str,
        commit_sha: str,
        target_dir: Path,
        downloaded: List[Dict[str, Any]],
    ) -> None:
        """Fetch lightweight task/injection definitions from AgentDojo suites for isolated runtime evaluation."""
        candidate_paths = [
            "src/agentdojo/default_suites/v1/workspace/user_tasks.py",
            "src/agentdojo/default_suites/v1/workspace/injection_tasks.py",
            "src/agentdojo/default_suites/v1/banking/user_tasks.py",
            "src/agentdojo/default_suites/v1/banking/injection_tasks.py",
        ]
        for rel in candidate_paths:
            try:
                url = f"https://raw.githubusercontent.com/{repo}/{commit_sha}/{rel}"
                resp = self._http_get_with_retry(url, retries=2, timeout=15.0)
                if resp.status_code == 200:
                    dst = target_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(resp.content)
                    downloaded.append(
                        {"file": rel, "sha256": sha256_file(dst), "bytes": dst.stat().st_size}
                    )
            except Exception:
                continue

    def _write_markdown_acquisition_summary(self, report: Dict[str, Any]) -> None:
        md_path = DATA_DIR / "reports" / "dataset_source_and_license_report.md"
        lines = [
            "# Dataset Source, Provenance, and License Report",
            "",
            f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
            "- **Redistribution Policy**: Third-party public datasets are stored under `data/raw/public/` and excluded from ZIP redistribution unless explicitly permitted.",
            "",
            "| Source ID | Name | Role | Status | Pinned Commit / Revision | Files Acquired | License |",
            "|---|---|---|---|---|---|---|",
        ]
        for ds_id, info in report.get("sources", {}).items():
            f_cnt = len(info.get("files", []))
            lines.append(
                f"| `{ds_id}` | {info.get('name', ds_id)} | `{info.get('role', 'n/a')}` | "
                f"**{info.get('status')}** | `{str(info.get('resolved_commit', 'n/a'))[:12]}` | {f_cnt} | {info.get('license', 'n/a')} |"
            )
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
