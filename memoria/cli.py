"""
CLI interface for memoria.

Usage:
  memoria remember "We switched auth from JWT to OAuth2 because of the SSO requirement"
  memoria recall "what auth method do we use"
  memoria entity "OAuth2"
  memoria history "auth" --predicate "method"
  memoria consolidate
  memoria stats
  memoria serve   # start MCP server
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time

from .core import Memoria


def make_llm_call():
    """Create an LLM call function using the Anthropic SDK if available."""
    try:
        import anthropic
        client = anthropic.Anthropic()

        def call(prompt: str) -> str:
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=2048,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text

        return call
    except (ImportError, Exception):
        return None


def _main():
    parser = argparse.ArgumentParser(
        prog="memoria",
        description="Spectral memory architecture with CAG-informed retrieval",
    )
    parser.add_argument("--db", default=os.environ.get("MEMORIA_DB", "~/.memoria/memoria.db"), help="Database path")
    parser.add_argument(
        "--scope",
        default=os.environ.get("MEMORIA_SCOPE", "global"),
        help="Memory scope: global, auto, project, or project:/path",
    )
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM extraction (heuristic only)")
    parser.add_argument("--no-models", action="store_true", help="Use graph and lexical search without downloading models")
    sub = parser.add_subparsers(dest="command")

    # remember
    p_rem = sub.add_parser("remember", help="Store information in memory")
    p_rem.add_argument("text", help="Text to remember")
    p_rem.add_argument("--role", default="user", choices=["user", "assistant", "system"])
    p_rem.add_argument("--session", default=None, help="Session ID")

    # recall
    p_rec = sub.add_parser("recall", help="Retrieve relevant memories")
    p_rec.add_argument("query", help="Query to search for")
    p_rec.add_argument("-k", "--top-k", type=int, default=10, help="Max results")
    p_rec.add_argument("-m", "--mode", default="balanced",
                       choices=["speed", "balanced", "quality"],
                       help="Retrieval mode (default: balanced)")

    p_rec.add_argument("--json", action="store_true", help="Return structured facts and provenance")
    p_rec.add_argument("--as-of", type=float, default=None, help="Recall facts valid at this Unix timestamp")
    p_rec.add_argument("--passages", type=int, default=None,
                       help="Original notes to return with the facts (default 3; 0 = facts only)")

    # entity
    p_ent = sub.add_parser("entity", help="Get everything about an entity")
    p_ent.add_argument("name", help="Entity name")

    # history
    p_hist = sub.add_parser("history", help="Temporal history of an entity")
    p_hist.add_argument("name", help="Entity name")
    p_hist.add_argument("--predicate", default=None, help="Filter by predicate")

    # consolidate
    p_con = sub.add_parser("consolidate", help="Run memory consolidation")
    p_con.add_argument("--prune-threshold", type=float, default=0.05)
    p_con.add_argument("--half-life", type=float, default=30.0, help="Half-life in days")

    # stats
    sub.add_parser("stats", help="Show system statistics")

    # storage
    p_storage = sub.add_parser("storage", help="Inspect and maintain memory storage")
    storage_sub = p_storage.add_subparsers(dest="storage_action", required=True)
    p_backup = storage_sub.add_parser("backup", help="Save a complete verified SQLite snapshot")
    p_backup.add_argument("destination", help="New backup file; existing files are never overwritten")
    p_backup.add_argument("--json", action="store_true")
    p_check = storage_sub.add_parser("check", help="Check SQLite, foreign keys, and FTS integrity")
    p_check.add_argument("--json", action="store_true")
    p_storage_status = storage_sub.add_parser("status", help="Show database and hook-state usage")
    p_storage_status.add_argument(
        "--all-scopes", action="store_true", help="Include global and every project database"
    )
    p_storage_status.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    p_storage_retain = storage_sub.add_parser(
        "retain", help="Archive old raw provenance and remove its local copy"
    )
    p_storage_retain.add_argument("--older-than-days", type=float, default=None)
    p_storage_retain.add_argument("--keep-latest", type=int, default=None)
    p_storage_retain.add_argument("--limit", type=int, default=None)
    p_storage_retain.add_argument("--archive", default=None, help="JSONL archive path")
    p_storage_retain.add_argument(
        "--apply", action="store_true", help="Apply the archive and deletion; default is dry-run"
    )
    p_storage_retain.add_argument("--json", action="store_true")
    p_storage_restore = storage_sub.add_parser(
        "restore", help="Validate or restore a raw-provenance JSONL archive"
    )
    p_storage_restore.add_argument("archive", help="Archive JSONL path")
    p_storage_restore.add_argument("--limit", type=int, default=None)
    p_storage_restore.add_argument(
        "--apply", action="store_true", help="Restore records; default is validation-only"
    )
    p_storage_restore.add_argument("--json", action="store_true")
    p_storage_compact = storage_sub.add_parser(
        "compact", help="Checkpoint WAL and optionally rebuild the database"
    )
    p_storage_compact.add_argument(
        "--vacuum", action="store_true", help="Run SQLite VACUUM after checkpointing"
    )
    p_storage_compact.add_argument(
        "--stale-pending-days", type=float, default=7,
        help="Find temporary hook prompts older than this many days",
    )
    p_storage_compact.add_argument(
        "--apply-stale-cleanup", action="store_true",
        help="Delete identified stale temporary hook prompts",
    )
    p_storage_compact.add_argument("--json", action="store_true")

    # compress
    p_comp = sub.add_parser("compress", help="Compress memory into a token budget")
    p_comp.add_argument("-b", "--budget", type=int, default=200, help="Token budget")

    # budget
    sub.add_parser("budget", help="Show compression at each tier (L0/L1/L2/L3)")

    # serve
    sub.add_parser("serve", help="Start MCP server (stdio)")

    # install
    p_install = sub.add_parser("install", help="Install an agent integration")
    p_install.add_argument("integration", choices=["claude", "codex"])
    p_install.add_argument("--project", action="store_true", help="Install for the current project only")
    p_install.add_argument("--settings", default=None, help=argparse.SUPPRESS)

    # doctor
    p_doctor = sub.add_parser("doctor", help="Check Memoria integration health")
    p_doctor.add_argument(
        "integration", nargs="?", choices=["claude", "codex"], default="claude"
    )
    p_doctor.add_argument("--project", action="store_true", help="Check project-local settings")
    p_doctor.add_argument("--settings", default=None, help=argparse.SUPPRESS)
    p_doctor.add_argument("--json", action="store_true", help="Print machine-readable JSON")

    # daemon
    p_daemon = sub.add_parser("daemon", help="Manage the local hook daemon")
    p_daemon.add_argument("action", choices=["start", "status", "stop"])

    # export
    p_export = sub.add_parser("export", help="Export memory as portable context for Codex/remote agents")
    p_export.add_argument("-o", "--output", default=None,
                          help="Output file path (default: MEMORIA_CONTEXT.md in current dir)")
    p_export.add_argument("-b", "--budget", type=int, default=4000,
                          help="Token budget for export (default: 4000)")
    p_export.add_argument("--format", choices=["markdown", "json"], default="markdown",
                          help="Export format (default: markdown)")

    # serve-http
    p_http = sub.add_parser("serve-http", help="Start HTTP REST API server")
    p_http.add_argument("--port", type=int, default=7437, help="Port (default: 7437)")
    p_http.add_argument("--host", default="127.0.0.1", help="Host (default: 127.0.0.1)")

    # cleanup
    p_clean = sub.add_parser("cleanup", help="Clean up the knowledge graph")
    p_clean.add_argument("action",
                         choices=["list-entities", "list-triples", "delete-entity",
                                  "delete-triple", "merge", "find-duplicates", "resolve-duplicates",
                                  "find-orphans", "purge-orphans", "purge-expired",
                                  "reextract-hook-facts"],
                         help="Cleanup action")
    p_clean.add_argument("--name", default=None, help="Entity name (for delete-entity, merge source)")
    p_clean.add_argument("--id", default=None, help="Entity or triple ID")
    p_clean.add_argument("--into", default=None, help="Target entity name for merge")
    p_clean.add_argument("--apply", action="store_true",
                         help="For resolve-duplicates and reextract-hook-facts: change data instead of previewing")

    # ingest (batch)
    p_ingest = sub.add_parser("ingest", help="Ingest a text file or directory")
    p_ingest.add_argument("path", help="File or directory to ingest")
    p_ingest.add_argument("--session", default=None, help="Session ID for all ingested content")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    if args.no_models:
        os.environ["MEMORIA_NO_MODELS"] = "1"
    if args.no_llm:
        os.environ["MEMORIA_NO_LLM"] = "1"
    if args.command in {"serve", "serve-http"}:
        os.environ["MEMORIA_DB"] = args.db
        os.environ["MEMORIA_SCOPE"] = args.scope

    if args.command == "serve":
        from .mcp_server import run_mcp_server
        run_mcp_server()
        return

    if args.command == "serve-http":
        from .http_server import run_http_server
        run_http_server(port=args.port, host=args.host)
        return

    if args.command == "install":
        from .integrations import install_claude_hooks, install_codex_hooks

        installer = install_codex_hooks if args.integration == "codex" else install_claude_hooks
        result = installer(
            settings_path=args.settings,
            project=args.project,
        )
        agent_name = "Codex" if args.integration == "codex" else "Claude Code"
        print(f"Installed {agent_name} hooks in {result['settings_path']}")
        if result["backup_path"]:
            print(f"Backup: {result['backup_path']}")
        print("Events: UserPromptSubmit (recall), Stop (async save)")
        if result.get("trust_required"):
            print("Next: restart Codex, open /hooks, and trust the Memoria hooks.")
        return

    if args.command == "doctor":
        from .integrations import doctor_report

        result = doctor_report(
            settings_path=args.settings,
            project=args.project,
            db_path=args.db,
            integration=args.integration,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            for check in result["checks"]:
                marker = "ok" if check["ok"] else "FAIL"
                print(f"[{marker}] {check['name']}: {check['detail']}")
        if not result["ok"]:
            raise SystemExit(1)
        return

    if args.command == "daemon":
        from .daemon import daemon_status, start_daemon, stop_daemon

        if args.action == "start":
            ok = start_daemon()
            print("Memoria daemon running" if ok else "Memoria daemon failed to start")
        elif args.action == "status":
            ok = daemon_status()
            print("Memoria daemon running" if ok else "Memoria daemon stopped")
        else:
            was_running = daemon_status()
            ok = stop_daemon() if was_running else True
            print("Memoria daemon stopped" if ok else "Memoria daemon failed to stop")
        if not ok:
            raise SystemExit(1)
        return

    use_llm = not args.no_llm and os.environ.get("MEMORIA_NO_LLM", "").lower() not in {"1", "true", "yes"}
    llm_call = make_llm_call() if use_llm and args.command in {"remember", "ingest", "consolidate"} else None

    with Memoria(
        db_path=args.db,
        llm_call=llm_call,
        scope=args.scope,
        model_name=os.environ.get("MEMORIA_MODEL", "all-MiniLM-L6-v2"),
        enable_embeddings=False if args.command == "storage" else None,
    ) as m:
        if args.command == "remember":
            result = m.remember(args.text, role=args.role, session_id=args.session)
            print(json.dumps(result, indent=2, default=str))

        elif args.command == "recall":
            recall = m.recall_json if args.json else m.recall_formatted
            result = recall(args.query, top_k=args.top_k, mode=args.mode, as_of=args.as_of,
                            passages=args.passages)
            print(json.dumps(result, indent=2) if args.json else result)

        elif args.command == "entity":
            result = m.entity_context(args.name)
            print(json.dumps(result, indent=2, default=str))

        elif args.command == "history":
            result = m.history(args.name, predicate=args.predicate)
            for r in result:
                status = "ACTIVE" if not r.get("valid_until") else "SUPERSEDED"
                ts = time.strftime("%Y-%m-%d", time.localtime(r.get("created_at", 0)))
                obj = r.get("object_value") or r.get("object_id", "")[:8]
                print(f"  [{status}] {ts}: {r['predicate']} → {obj} (conf={r['confidence']:.2f})")

        elif args.command == "consolidate":
            result = m.consolidate(
                prune_threshold=args.prune_threshold,
                half_life_days=args.half_life,
            )
            print(json.dumps(result, indent=2, default=str))

        elif args.command == "stats":
            result = m.graph_stats()
            print(f"Database: {result['db_path']}")
            print(f"Conversations: {result['conversations']}")
            print(f"Entities: {result['entities']}")
            print(f"Triples: {result['triples_active']} active / {result['triples_total']} total")
            print(f"Superseded: {result['triples_superseded']}")
            print(f"Clusters: {result['clusters']}")
            print(f"Spectral gap: {result['spectral_gap']:.6f}")
            print(f"Screening radius: {result['screening_radius']} hops")
            if result["eigenvalues"]:
                print(f"Eigenvalues: {[f'{e:.4f}' for e in result['eigenvalues'][:6]]}")

        elif args.command == "storage":
            if args.storage_action == "backup":
                result = m.backup(args.destination)
            elif args.storage_action == "check":
                result = m.check_storage()
                print(json.dumps(result, indent=2))
                if not result["ok"]:
                    raise SystemExit(1)
                return
            elif args.storage_action == "status":
                result = m.storage_status(all_scopes=args.all_scopes)
            elif args.storage_action == "retain":
                if args.older_than_days is None and args.keep_latest is None:
                    p_storage_retain.error(
                        "provide --older-than-days, --keep-latest, or both"
                    )
                result = m.retain_raw_history(
                    older_than_days=args.older_than_days,
                    keep_latest=args.keep_latest,
                    limit=args.limit,
                    archive_path=args.archive,
                    apply=args.apply,
                )
            elif args.storage_action == "restore":
                result = m.restore_raw_history(
                    args.archive,
                    limit=args.limit,
                    apply=args.apply,
                )
            else:
                result = m.maintain_storage(
                    vacuum=args.vacuum,
                    stale_pending_days=args.stale_pending_days,
                    apply_stale_cleanup=args.apply_stale_cleanup,
                )

            if args.json:
                print(json.dumps(result, indent=2, default=str))
            else:
                print(json.dumps(result, indent=2, default=str))

        elif args.command == "compress":
            result = m.compress(budget_tokens=args.budget)
            print(f"Tier: {result.tier}")
            print(f"Tokens: ~{result.token_estimate} (budget: {args.budget})")
            print(f"Entities: {result.entities_included}/{result.entities_total} ({result.compression_ratio:.1%})")
            print(f"Eigenvectors used: {result.eigenvectors_used}")
            print(f"\n{result.text}")

        elif args.command == "budget":
            report = m.budget_report()
            for tier, info in report.items():
                print(f"\n{'='*40}")
                print(f"{tier} (budget: {info['budget']} tokens)")
                print(f"  Entities: {info['entities_included']}/{info['entities_total']} ({info['compression_ratio']:.1%})")
                print(f"  Tokens: ~{info['token_estimate']}")
                print(f"  Preview: {info['preview']}")

        elif args.command == "cleanup":
            action_map = {
                "list-entities": "list_entities",
                "list-triples": "list_triples",
                "delete-entity": "delete_entity",
                "delete-triple": "delete_triple",
                "merge": "merge_entities",
                "find-duplicates": "find_duplicates",
                "resolve-duplicates": "resolve_duplicates",
                "find-orphans": "find_orphans",
                "purge-orphans": "purge_orphans",
                "purge-expired": "purge_expired",
                "reextract-hook-facts": "reextract_hook_facts",
            }
            result = m.cleanup(
                action=action_map[args.action],
                entity_name=args.name,
                entity_id=args.id,
                triple_id=args.id,
                merge_into=args.into,
                apply=args.apply,
            )
            if "error" in result:
                print(f"Error: {result['error']}", file=sys.stderr)
                if "candidates" in result:
                    for c in result["candidates"]:
                        print(f"  {c['id'][:12]}  {c['name']}")
            elif args.action == "list-entities":
                for e in result["entities"]:
                    print(f"  {e['name']:45s} triples={e['active_triples']}  conf={e['confidence']}")
                print(f"  ({result['count']} total)")
            elif args.action == "list-triples":
                for t in result["triples"]:
                    print(f"  {t['subject']:30s} --{t['predicate']:25s}--> {t['object']}")
                print(f"  ({result['count']} total)")
            elif args.action == "find-duplicates":
                for d in result["duplicates"]:
                    print(f"  {d[0]['name']!r} <-> {d[1]['name']!r}")
                print(f"  ({result['count']} duplicate pairs)")
            elif args.action == "find-orphans":
                for o in result["orphans"]:
                    print(f"  {o['name']:45s} conf={o['confidence']:.3f}")
                print(f"  ({result['count']} orphans)")
            else:
                print(json.dumps(result, indent=2, default=str))

        elif args.command == "export":
            from pathlib import Path
            import time as _time

            # Get full L3 compression for the export
            result = m.compress(budget_tokens=args.budget)

            if args.format == "json":
                # Structured export with metadata
                export_data = {
                    "exported_at": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
                    "tier": result.tier,
                    "token_estimate": result.token_estimate,
                    "entities_included": result.entities_included,
                    "entities_total": result.entities_total,
                    "compression_ratio": result.compression_ratio,
                    "content": result.text,
                }
                output_text = json.dumps(export_data, indent=2)
                default_name = "MEMORIA_CONTEXT.json"
            else:
                # Markdown export — ready to drop into CLAUDE.md or Codex context
                lines = [
                    "# Memoria Context (Portable Memory Export)",
                    "",
                    f"*Exported: {_time.strftime('%Y-%m-%d %H:%M UTC', _time.gmtime())}*  ",
                    f"*Entities: {result.entities_included}/{result.entities_total} "
                    f"| Tokens: ~{result.token_estimate} | Tier: {result.tier}*",
                    "",
                    "---",
                    "",
                    result.text,
                    "",
                    "---",
                    "*Generated by `memoria export`. This is a compressed snapshot of the "
                    "full knowledge graph — use it as context for remote/async agents.*",
                ]
                output_text = "\n".join(lines)
                default_name = "MEMORIA_CONTEXT.md"

            out_path = Path(args.output) if args.output else Path.cwd() / default_name
            out_path.write_text(output_text)
            print(f"Exported to {out_path}")
            print(f"  Tier: {result.tier}")
            print(f"  Tokens: ~{result.token_estimate} (budget: {args.budget})")
            print(f"  Entities: {result.entities_included}/{result.entities_total}")

        elif args.command == "ingest":
            from pathlib import Path
            p = Path(args.path).expanduser()
            if p.is_file():
                files = [p]
            elif p.is_dir():
                files = sorted(p.glob("**/*.txt")) + sorted(p.glob("**/*.md")) + sorted(p.glob("**/*.json"))
            else:
                raise ValueError(f"Not found: {p}")

            total = {"entities_added": 0, "triples_added": 0, "files": 0}
            for f in files:
                text = f.read_text(errors="ignore")
                if not text.strip():
                    continue
                result = m.remember(text, session_id=args.session or f.stem)
                total["entities_added"] += result.get("entities_added", 0)
                total["triples_added"] += result.get("triples_added", 0)
                total["files"] += 1
                print(f"  Ingested {f.name}: +{result.get('entities_added', 0)} entities, +{result.get('triples_added', 0)} triples")

            print(f"\nTotal: {total['files']} files, {total['entities_added']} entities, {total['triples_added']} triples")


def main():
    try:
        _main()
    except (ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
        print(f"memoria: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
