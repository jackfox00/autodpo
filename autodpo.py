"""
autodpo plugin — Generate fresh DPO pairs by re-querying the model with
existing prompts and keeping your original "chosen" rewrites.

Workflow:
  For each record in an input JSONL file with `prompt` and `chosen` fields,
  the plugin clears conversation, sends the prompt to the current model
  endpoint, captures the response as a new "rejected", and writes a fresh
  pair to the output JSONL.

This is useful when:
  - Your model has been updated since you collected the original pairs, and
    you want fresh rejections reflecting current failure modes
  - You want to expand a small "chosen" corpus into a fresh DPO dataset
    without re-doing the hand-rating work
  - You want to verify which prompts the model has actually improved on
    (identical chosen and new-rejected = the model now does the right thing)

Usage in chat:
  /autodpo                         -> show status and usage
  /autodpo run <input> <output>    -> run generation
  /autodpo run <input> <output> --limit 20  -> only process first 20 records
  /autodpo run <input> <output> --resume    -> skip prompts already in output
  /autodpo stop                    -> noop placeholder (Ctrl-C during run works too)

Input format (one JSON object per line):
  {"prompt": "...", "chosen": "...", ...other fields ignored...}

Output format (one JSON object per line):
  {"prompt": "...", "chosen": "<your original>", "rejected": "<model output>",
   "history": [], "source": "autodpo", "model": "...", "ts": "..."}

Quality filters reject pairs where:
  - The model's response is identical to chosen (no preference signal)
  - The model's response is empty or unparsable
  - Either field is missing or empty in the input
"""

import os
import json
import time
import argparse
import shlex
from typing import Optional


class AutoDPOPlugin(Plugin):  # noqa: F821 — Plugin is injected by the loader
    name = "autodpo"
    description = (
        "Generate fresh DPO pairs by re-querying the model with existing prompts "
        "and keeping your original 'chosen' rewrites. Type /autodpo for usage."
    )
    commands = ["/autodpo"]

    def help_text(self) -> str:
        return (
            "Generate fresh DPO pairs by re-querying the current model.\n"
            "\n"
            "Usage:\n"
            "  /autodpo                                  show this help and current state\n"
            "  /autodpo run <input.jsonl> <output.jsonl> process all records\n"
            "  /autodpo run <in> <out> --limit N         process only first N records\n"
            "  /autodpo run <in> <out> --resume          skip prompts already in output\n"
            "  /autodpo run <in> <out> --delay 0.5       wait 0.5s between requests\n"
            "\n"
            "Input  : JSONL with at least 'prompt' and 'chosen' fields per line\n"
            "Output : JSONL with prompt/chosen/rejected per accepted record\n"
            "\n"
            "During the run:\n"
            "  Press Ctrl-C to stop. Output is appended live, so partial progress\n"
            "  is preserved. Use --resume on a re-run to continue where you left off.\n"
        )

    def handle(self, cmd: str, args, ctx) -> None:
        if not args or args[0] == "help":
            ctx.print(self.help_text(), color=Color.DIM)  # noqa: F821
            return

        action = args[0]

        if action == "run":
            self._run(args[1:], ctx)
        elif action == "stop":
            ctx.print("  Use Ctrl-C during a run to stop it.", color=Color.DIM)  # noqa: F821
        else:
            ctx.print(f"  Unknown subcommand: {action}. Try /autodpo help.",
                      color=Color.YELLOW)  # noqa: F821

    # ──────────────────────────────────────────────────────
    #  Run implementation
    # ──────────────────────────────────────────────────────

    def _parse_run_args(self, args):
        """Parse the args to `/autodpo run ...`. Returns argparse Namespace or None."""
        parser = argparse.ArgumentParser(prog="/autodpo run", add_help=False)
        parser.add_argument("input")
        parser.add_argument("output")
        parser.add_argument("--limit", type=int, default=None,
                            help="Process only the first N records")
        parser.add_argument("--resume", action="store_true",
                            help="Skip prompts already present in output")
        parser.add_argument("--delay", type=float, default=0.0,
                            help="Seconds to wait between requests (rate-limit politeness)")
        parser.add_argument("--min-bot", type=int, default=4,
                            help="Reject if model reply shorter than this (default 4)")
        parser.add_argument("--max-bot", type=int, default=4000,
                            help="Reject if model reply longer than this (default 4000)")
        try:
            return parser.parse_args(args)
        except SystemExit:
            # argparse calls sys.exit on error; catch to keep the chat alive
            return None

    def _load_input(self, path):
        """Load and validate input JSONL."""
        if not os.path.exists(path):
            return None, f"Input file not found: {path}"
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    return None, f"Parse error on line {i}: {e}"
                prompt = obj.get("prompt", "").strip()
                chosen = obj.get("chosen", "").strip()
                if not prompt or not chosen:
                    continue
                records.append({"prompt": prompt, "chosen": chosen})
        return records, None

    def _load_existing_prompts(self, output_path):
        """Read output file and return set of prompts already processed."""
        if not os.path.exists(output_path):
            return set()
        seen = set()
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    p = obj.get("prompt", "").strip()
                    if p:
                        seen.add(p)
                except Exception:
                    continue
        return seen

    def _run(self, args, ctx):
        ns = self._parse_run_args(args)
        if ns is None:
            ctx.print("  Bad arguments. Try /autodpo help.", color=Color.YELLOW)  # noqa: F821
            return

        # Load input
        records, err = self._load_input(ns.input)
        if err:
            ctx.print(f"  {err}", color=Color.RED)  # noqa: F821
            return
        if not records:
            ctx.print(f"  No valid records in {ns.input}", color=Color.YELLOW)  # noqa: F821
            return

        # Resume support
        already_done = set()
        if ns.resume:
            already_done = self._load_existing_prompts(ns.output)
            if already_done:
                ctx.print(f"  Resume: skipping {len(already_done)} prompt(s) already in output",
                          color=Color.DIM)  # noqa: F821

        # Apply limit and resume filtering
        work = [r for r in records if r["prompt"] not in already_done]
        if ns.limit is not None:
            work = work[:ns.limit]

        if not work:
            ctx.print("  Nothing to do.", color=Color.DIM)  # noqa: F821
            return

        # Output directory
        out_dir = os.path.dirname(ns.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        ctx.print(f"  Input  : {ns.input} ({len(records)} valid records)",
                  color=Color.DIM)  # noqa: F821
        ctx.print(f"  Output : {ns.output}", color=Color.DIM)  # noqa: F821
        ctx.print(f"  To process: {len(work)}", color=Color.DIM)  # noqa: F821
        ctx.print(f"  Filter : reply length [{ns.min_bot}, {ns.max_bot}] chars",
                  color=Color.DIM)  # noqa: F821
        if ns.delay > 0:
            ctx.print(f"  Delay  : {ns.delay}s between requests", color=Color.DIM)  # noqa: F821
        ctx.print("  Press Ctrl-C to stop.\n", color=Color.DIM)  # noqa: F821

        # Get model name for provenance
        try:
            health_url = ctx.server_url.rstrip("/") + "/api/health"
            import urllib.request
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            model_name = health.get("model", "unknown")
        except Exception:
            model_name = "unknown"

        # Process
        accepted = 0
        rejected = 0
        rejection_reasons = {"identical": 0, "too_short": 0, "too_long": 0,
                              "empty": 0, "error": 0}
        start = time.time()

        try:
            for i, rec in enumerate(work, 1):
                prompt = rec["prompt"]
                chosen = rec["chosen"]

                # Send to model with empty history (clears between samples)
                reply = ctx.chat(prompt, history=[])

                # Quality filters
                if reply is None or not reply.strip():
                    rejection_reasons["empty"] += 1
                    rejected += 1
                elif len(reply) < ns.min_bot:
                    rejection_reasons["too_short"] += 1
                    rejected += 1
                elif len(reply) > ns.max_bot:
                    rejection_reasons["too_long"] += 1
                    rejected += 1
                elif reply.strip() == chosen.strip():
                    # Model already produces the right answer — no preference signal
                    rejection_reasons["identical"] += 1
                    rejected += 1
                else:
                    # Write the new pair
                    out_rec = {
                        "prompt": prompt,
                        "chosen": chosen,
                        "rejected": reply,
                        "history": [],
                        "source": "autodpo",
                        "model": model_name,
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    with open(ns.output, "a", encoding="utf-8") as f:
                        f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    accepted += 1

                # Progress
                if i % 5 == 0 or i == len(work):
                    elapsed = time.time() - start
                    rate = i / elapsed if elapsed > 0 else 0
                    eta = (len(work) - i) / rate if rate > 0 else 0
                    ctx.print(
                        f"  [{i}/{len(work)}] accepted={accepted} rejected={rejected} "
                        f"| {rate:.1f} req/s | ETA {eta/60:.1f}m",
                        color=Color.DIM,  # noqa: F821
                    )

                if ns.delay > 0:
                    time.sleep(ns.delay)

        except KeyboardInterrupt:
            ctx.print(f"\n  Interrupted at record {i}/{len(work)}. Partial output saved.",
                      color=Color.YELLOW)  # noqa: F821

        # Summary
        elapsed = time.time() - start
        ctx.print(f"\n  === autodpo complete ===", color=Color.GREEN)  # noqa: F821
        ctx.print(f"  Accepted: {accepted}", color=Color.DIM)  # noqa: F821
        ctx.print(f"  Rejected: {rejected}", color=Color.DIM)  # noqa: F821
        for reason, n in rejection_reasons.items():
            if n > 0:
                ctx.print(f"    {reason}: {n}", color=Color.DIM)  # noqa: F821
        ctx.print(f"  Wall time: {elapsed/60:.1f} minutes", color=Color.DIM)  # noqa: F821
        ctx.print(f"  Output  : {ns.output}", color=Color.DIM)  # noqa: F821
