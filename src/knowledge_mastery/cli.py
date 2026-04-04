"""Interactive CLI demo for the Knowledge Mastery system."""

from __future__ import annotations

import sys
from pathlib import Path

from knowledge_mastery.engine import KnowledgeMasteryEngine


DEFAULT_OBS_NOTE_DIR = Path.home() / "obs_note"


def main() -> None:
    graphs_dir = Path(__file__).parent.parent.parent / "graphs"
    if not graphs_dir.exists():
        print(f"Error: graphs directory not found at {graphs_dir}")
        sys.exit(1)

    engine = KnowledgeMasteryEngine(graph_dir=graphs_dir, db_path="km_demo.db")
    user_id = "demo_user"

    print("=" * 60)
    print("  Knowledge Mastery Agent - Interactive Demo")
    print("=" * 60)
    print()
    print("Commands:")
    print("  (type naturally to simulate conversation)")
    print()
    print("  /profile          Show mastery profile")
    print("  /explain <concept> Get explanation strategy")
    print("  /export           Export for system prompt")
    print("  /cold-start       Run cold start profiling")
    print("  /search <q>       Search knowledge graph")
    print("  /scan-git <path>  Analyze git repo history")
    print("  /scan-project <p> Scan project files")
    print("  /set <node> <0-1> Manually set mastery level")
    print("  /remove <node>    Remove a mastery entry")
    print("  /sync [project]   Sync profile into Claude Code memory")
    print("  /save [dir]       Save profile as Markdown to obs_note (or dir)")
    print("  /load [file]      Load edited Markdown profile from obs_note")
    print("  /edit             Export editable YAML profile")
    print("  /import           Import edited YAML profile")
    print("  /ai <text>        Simulate AI response (for context)")
    print("  /quit             Exit")
    print()

    while True:
        try:
            text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not text:
            continue

        if text == "/quit":
            break

        if text == "/profile":
            _show_profile(engine, user_id)
            continue

        if text.startswith("/explain "):
            _explain(engine, user_id, text[9:].strip())
            continue

        if text == "/export":
            print()
            print(engine.export_profile(user_id))
            print()
            continue

        if text == "/cold-start":
            _cold_start(engine, user_id)
            continue

        if text.startswith("/search "):
            _search(engine, text[8:].strip())
            continue

        if text.startswith("/scan-git "):
            _scan_git(engine, user_id, text[10:].strip())
            continue

        if text.startswith("/scan-project "):
            _scan_project(engine, user_id, text[14:].strip())
            continue

        if text.startswith("/set "):
            _set_mastery(engine, user_id, text[5:].strip())
            continue

        if text.startswith("/remove "):
            _remove_mastery(engine, user_id, text[8:].strip())
            continue

        if text.startswith("/sync"):
            _sync_claude(engine, user_id, text[5:].strip())
            continue

        if text.startswith("/save"):
            _save_md(engine, user_id, text[5:].strip())
            continue

        if text.startswith("/load"):
            _load_md(engine, user_id, text[5:].strip())
            continue

        if text == "/edit":
            print()
            print(engine.export_editable(user_id))
            print("  (Copy, edit, then use /import to apply)")
            print()
            continue

        if text == "/import":
            _import_profile(engine, user_id)
            continue

        if text.startswith("/ai "):
            # Simulate AI response for context tracking
            ai_text = text[4:].strip()
            engine.observe(user_id, ai_text, role="assistant")
            print(f"  [AI context recorded: {ai_text[:80]}...]")
            print()
            continue

        # Normal text — run through observer
        events = engine.observe(user_id, text)
        if events:
            print(f"  Detected {len(events)} signal(s):")
            for e in events:
                direction = "knows" if e.signal_direction.value == "knows" else "doesn't know"
                nodes = ", ".join(e.node_ids)
                print(f"     [{e.signal_strength.value}] {direction}: {nodes}")
                print(f"     Type: {e.evidence_type}")
        else:
            print("  (No knowledge signals detected)")
        print()


def _show_profile(engine: KnowledgeMasteryEngine, user_id: str) -> None:
    profile = engine.get_profile(user_id)
    if not profile.mastery:
        print("  (No mastery data yet. Start chatting!)")
    else:
        print(f"\n  Mastery Profile ({len(profile.mastery)} concepts):")
        print(f"  {'Concept':<35} {'Score':>6} {'Conf':>6} {'Source':<12}")
        print("  " + "-" * 65)
        for nid, entry in sorted(
            profile.mastery.items(), key=lambda x: x[1].score, reverse=True
        ):
            node = engine.graph.nodes.get(nid)
            name = node.name if node else nid
            print(f"  {name:<35} {entry.score:>6.3f} {entry.confidence:>6.3f} {entry.source:<12}")
    print()


def _explain(engine: KnowledgeMasteryEngine, user_id: str, concept: str) -> None:
    node_id = engine.graph.resolve_alias(concept)
    if not node_id:
        results = engine.search_nodes(concept, limit=1)
        if results:
            node_id = results[0]["id"]
    if not node_id:
        print(f"  Concept '{concept}' not found in knowledge graph.")
    else:
        plan = engine.decide_explanation(user_id, node_id)
        print(f"\n  Strategy: {plan.strategy.value.upper()}")
        if plan.anchor_node_id:
            print(f"  Anchor:   {plan.anchor_node_id}")
            if plan.anchor_path:
                print(f"  Path:     {' -> '.join(plan.anchor_path)}")
        print(f"  Hint:     {plan.context_hint}")
    print()


def _cold_start(engine: KnowledgeMasteryEngine, user_id: str) -> None:
    questions = engine.get_cold_start_questions(user_id)
    if not questions:
        print("  No more cold start questions available.")
    else:
        print(f"\n  Cold Start Profiling ({len(questions)} questions):")
        for q in questions:
            answer = input(f"  {q.prompt} (y/n) ").strip().lower()
            knows = answer in ("y", "yes")
            engine.submit_cold_start_answer(user_id, q.node_id, knows)
            print(f"    Recorded: {'knows' if knows else 'does not know'} {q.node_name}")
        print("  Cold start complete!")
    print()


def _search(engine: KnowledgeMasteryEngine, query: str) -> None:
    results = engine.search_nodes(query)
    if not results:
        print(f"  No results for '{query}'")
    else:
        for r in results:
            print(f"  [{r['domain']}] {r['name']} (id: {r['id']}, level {r['level']})")
    print()


def _scan_git(engine: KnowledgeMasteryEngine, user_id: str, path: str) -> None:
    if not path:
        path = "."
    print(f"  Scanning git history at {path}...")
    events = engine.analyze_git(user_id, path)
    print(f"  Found {len(events)} knowledge signal(s) from git history.")
    for e in events:
        nodes = ", ".join(e.node_ids)
        print(f"     [{e.signal_strength.value}] {nodes} (confidence: {e.confidence_modifier:.2f})")
    print()


def _scan_project(engine: KnowledgeMasteryEngine, user_id: str, path: str) -> None:
    if not path:
        path = "."
    print(f"  Scanning project files at {path}...")
    events = engine.analyze_project(user_id, path)
    print(f"  Found {len(events)} knowledge signal(s) from project files.")
    for e in events:
        nodes = ", ".join(e.node_ids)
        print(f"     [{e.signal_strength.value}] {nodes}")
    print()


def _set_mastery(engine: KnowledgeMasteryEngine, user_id: str, args: str) -> None:
    parts = args.split()
    if len(parts) < 2:
        print("  Usage: /set <node_id> <score 0-1>")
        print("  Example: /set ml.python 0.9")
        return
    node_id = parts[0]
    try:
        score = float(parts[1])
    except ValueError:
        print(f"  Invalid score: {parts[1]}")
        return

    # Try to resolve alias
    resolved = engine.graph.resolve_alias(node_id)
    if resolved:
        node_id = resolved
    elif node_id not in engine.graph.nodes:
        results = engine.search_nodes(node_id, limit=1)
        if results:
            node_id = results[0]["id"]
        else:
            print(f"  Node '{node_id}' not found.")
            return

    entry = engine.set_mastery(user_id, node_id, score)
    node = engine.graph.nodes.get(node_id)
    name = node.name if node else node_id
    print(f"  Set {name} = {entry.score:.2f} (source: user_edit)")
    print()


def _remove_mastery(engine: KnowledgeMasteryEngine, user_id: str, node_id: str) -> None:
    resolved = engine.graph.resolve_alias(node_id)
    if resolved:
        node_id = resolved

    if engine.remove_mastery(user_id, node_id):
        print(f"  Removed mastery entry for {node_id}")
    else:
        print(f"  No mastery entry found for {node_id}")
    print()


def _import_profile(engine: KnowledgeMasteryEngine, user_id: str) -> None:
    print("  Paste YAML profile (end with a line containing only 'END'):")
    lines = []
    while True:
        try:
            line = input()
        except (EOFError, KeyboardInterrupt):
            break
        if line.strip() == "END":
            break
        lines.append(line)

    if not lines:
        print("  No input received.")
        return

    yaml_text = "\n".join(lines)
    try:
        profile = engine.import_edited(user_id, yaml_text)
        print(f"  Imported {len(profile.mastery)} mastery entries.")
    except Exception as e:
        print(f"  Import error: {e}")
    print()


def _sync_claude(engine: KnowledgeMasteryEngine, user_id: str, args: str) -> None:
    project_dir = args if args else None
    try:
        path = engine.sync_to_claude_memory(user_id, project_dir)
        print(f"  Profile synced to Claude Code memory: {path}")
        if not project_dir:
            print("  (Home scope — active in all projects)")
        else:
            print(f"  (Scoped to project: {project_dir})")
    except Exception as e:
        print(f"  Sync error: {e}")
    print()


def _save_md(engine: KnowledgeMasteryEngine, user_id: str, args: str) -> None:
    output_dir = Path(args) if args else DEFAULT_OBS_NOTE_DIR
    try:
        path = engine.save_profile_md(user_id, output_dir)
        print(f"  Profile saved to: {path}")
    except Exception as e:
        print(f"  Save error: {e}")
    print()


def _load_md(engine: KnowledgeMasteryEngine, user_id: str, args: str) -> None:
    if args:
        file_path = Path(args)
    else:
        file_path = DEFAULT_OBS_NOTE_DIR / f"knowledge_profile_{user_id}.md"

    try:
        profile = engine.load_profile_md(file_path)
        print(f"  Loaded {len(profile.mastery)} mastery entries from: {file_path}")
    except FileNotFoundError:
        print(f"  File not found: {file_path}")
    except Exception as e:
        print(f"  Load error: {e}")
    print()


if __name__ == "__main__":
    main()
