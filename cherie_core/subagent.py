"""Multi-agent execution tracking and split-screen canvas rendering."""

import time

from . import ui

try:
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table
except ImportError:
    escape = ui.escape
    Panel = ui.Panel
    Table = ui.Table

# =====================================================================
# Multi-Agent Canvas & Subagent Manager
# =====================================================================
class SubagentManager:
    def __init__(self):
        self.invocations = []

    def record(self, role, title, model, origin_step, origin_prompt, task_given, output_summary, tokens, duration):
        self.invocations.append({
            "id": f"sub-{len(self.invocations) + 1}",
            "role": role,
            "title": title,
            "model": model,
            "origin_step": origin_step,
            "origin_prompt": origin_prompt,
            "task_given": task_given,
            "output_summary": output_summary,
            "tokens": tokens,
            "duration": duration,
            "timestamp": time.strftime("%H:%M:%S")
        })

    def render_split_view(self, current_origin_prompt="", current_step=1):
        if not self.invocations:
            ui.console.print("[dim yellow]No subagents have been invoked in this session yet.[/dim yellow]")
            return

        term_width = ui.console.width or 100
        recent = self.invocations[-2:]
        num_cols = 1 + len(recent)

        table = Table.grid(expand=True)
        col_width = max(28, (term_width - 8) // num_cols)
        for _ in range(num_cols):
            table.add_column(width=col_width)

        prompt_preview = current_origin_prompt or (self.invocations[0]["origin_prompt"] if self.invocations else "Autonomous Task")
        if len(prompt_preview) > 130:
            prompt_preview = prompt_preview[:125] + "..."

        main_body = [
            f"[bold cyan]Main Orchestrator (Cherie)[/bold cyan]",
            f"[dim]Role: Coordinator & Flagship Coder[/dim]\n",
            f"[bold white]Origin Prompt (Step {current_step}):[/bold white]",
            f"\"{escape(prompt_preview)}\"\n",
            f"[bold yellow]Multi-Agent Plan:[/bold yellow]",
            f"• Orchestrator directs workflow",
            f"• Specialist subagents audit & verify",
            f"• Flagship model commits code"
        ]
        p_main = Panel(
            "\n".join(main_body),
            title="[bold cyan]Main Agent Block[/bold cyan]",
            border_style="cyan",
            padding=(0, 1)
        )
        panels = [p_main]

        for idx, sub in enumerate(recent, 1):
            sub_color = "magenta" if sub["role"] == "bug_hunter" else "green" if "coder" in sub["role"] else "yellow"
            summary_clean = sub["output_summary"]
            bullet_lines = [l.strip() for l in summary_clean.splitlines() if l.strip().startswith(("-", "*", "•", "1.", "2.", "3.", "4."))][:4]
            findings_str = "\n".join(bullet_lines) if bullet_lines else summary_clean[:160] + "..."

            sub_body = [
                f"[bold {sub_color}]{sub['title']}[/]",
                f"[dim]Model: {sub['model']}[/dim]\n",
                f"[bold white]Spawned at:[/bold white] Step {sub['origin_step']} [dim]({sub['timestamp']})[/dim]",
                f"[bold green]Status: Completed[/bold green] [dim]({sub['tokens']:,} tokens | {sub['duration']:.1f}s)[/dim]\n",
                f"[bold white]Findings / Output:[/bold white]",
                escape(findings_str)
            ]
            p_sub = Panel(
                "\n".join(sub_body),
                title=f"[bold {sub_color}]Subagent {idx}: {sub['role']}[/]",
                border_style=sub_color,
                padding=(0, 1)
            )
            panels.append(p_sub)

        table.add_row(*panels)
        title_text = f"[bold white]Multi-Agent Split Execution View ({num_cols} Columns)[/bold white]"
        ui.console.print(Panel(table, title=title_text, border_style="dim white", padding=(0, 1)))
