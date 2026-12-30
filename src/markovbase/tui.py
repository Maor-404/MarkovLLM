"""Owner-only dark TUI dashboard for Google Colab HTML output and terminal ANSI mode.

Displays live:
  1. Runtime stats & routing share (Markov vs Tiny LM vs Qwen fallback).
  2. List of anonymous visitors currently connected to the website (NO raw IPs).
  3. Dedicated "Qwen Helping the Student" spotlight feed (why Qwen stepped in,
     what the Student tried, decision, quality score, and Qwen's response).
  4. Full rolling log of every chat stored in SQLite (HTML-escaped strictly).

Security boundary: NEVER mount these helpers on a public HTTP/WebSocket route.
"""

from __future__ import annotations

import html
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _format_duration(seconds: int) -> str:
    s = max(0, int(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


def _short_ts(iso: str) -> str:
    if not iso:
        return "--:--:--"
    if "T" in iso:
        return iso.split("T", 1)[1][:8]
    return iso[:8]


def _trunc(text: Any, max_len: int = 120) -> str:
    s = str(text or "").replace("\n", " ").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"


def _badge_label_for_chat(row: Dict[str, Any]) -> tuple[str, str]:
    resp = row.get("responder", "SYSTEM")
    status = row.get("moderation_status", "")
    if resp == "STUDENT_MARKOV":
        if status == "markov_babble":
            return "STUDENT · BABBLE", "#7C83FD"
        return "STUDENT · MARKOV", "#7C83FD"
    if resp == "STUDENT_LM":
        return "STUDENT · TINY LM", "#7C83FD"
    if resp == "HELPER_AI":
        return "QWEN HELPER", "#E6B566"
    return "SYSTEM", "#AAAAAA"


def build_tui_snapshot(
    app: Any,
    *,
    public_url: Optional[str] = None,
    tunnel_provider: str = "local_only",
    chat_limit: int = 40,
    helper_limit: int = 15,
    include_seed: bool = False,
) -> Dict[str, Any]:
    """Collect an owner-only snapshot of visitors, chats, stats, and Qwen help events."""
    visitors: List[Dict[str, Any]] = app.state.ws_manager.get_connected_visitors()
    stats: Dict[str, Any] = app.state.router.build_public_stats(len(visitors))
    chats: List[Dict[str, Any]] = app.state.db.get_recent_chats_admin(
        limit=chat_limit, include_seed=include_seed
    )
    # Build quick session -> visitor_tag lookup for active users
    tag_by_short = {v["session_short"]: v["visitor_tag"] for v in visitors}
    for row in chats:
        row["visitor_tag"] = tag_by_short.get(row["session_short"], row["session_short"])

    helper_events: List[Dict[str, Any]] = app.state.router.get_helper_events(limit=helper_limit)
    return {
        "captured_at": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        "public_url": public_url or f"http://127.0.0.1:{app.state.config.port}",
        "tunnel_provider": tunnel_provider,
        "stats": stats,
        "visitors": visitors,
        "chats": chats,
        "helper_events": helper_events,
    }


def render_ansi_tui(snapshot: Dict[str, Any]) -> str:
    """Render a crisp dark ANSI/box-drawing TUI string for terminals, SSH, or tmux."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ACCENT = "\033[38;2;124;131;253m"
    SUCCESS = "\033[38;2;101;201;138m"
    WARN = "\033[38;2;230;181;102m"
    ERR = "\033[38;2;224;108;117m"
    FG = "\033[38;2;238;238;238m"
    MUTED = "\033[38;2;170;170;170m"

    st = snapshot["stats"]
    visitors = snapshot["visitors"]
    helper_events = snapshot["helper_events"]
    chats = snapshot["chats"]

    w = 96
    bar = "─" * w
    lines = [
        f"{ACCENT}┌{bar}┐{RESET}",
        f"{ACCENT}│{RESET} {BOLD}{FG}M> MarkovBase Owner TUI{RESET}  "
        f"{SUCCESS}● ONLINE{RESET}  {MUTED}Updated {snapshot['captured_at']}{RESET}",
        f"{ACCENT}│{RESET} {MUTED}URL:{RESET} {FG}{snapshot['public_url']}{RESET} {DIM}({snapshot['tunnel_provider']}){RESET}",
        f"{ACCENT}│{RESET} {MUTED}Vocab:{RESET} {ACCENT}{st.get('vocab_size', 0)}{RESET}  "
        f"{MUTED}Pairs:{RESET} {SUCCESS}{st.get('training_pairs', 0)}{RESET}  "
        f"{MUTED}LoRA:{RESET} {FG}{st.get('lora_steps', 0)}{RESET}  "
        f"{MUTED}Loss:{RESET} {FG}{st.get('last_loss', 0.0):.4f}{RESET}  "
        f"{MUTED}Online:{RESET} {ACCENT}{st.get('online_users', 0)}{RESET}  "
        f"{MUTED}Queue:{RESET} {FG}{st.get('queue_depth', 0)}/{st.get('queue_capacity', 24)}{RESET}  "
        f"{MUTED}Student:{RESET} {SUCCESS}{st.get('student_share_pct', 100):.0f}%{RESET} "
        f"{DIM}(M:{st.get('markov_hits', 0)} LM:{st.get('lm_hits', 0)} B:{st.get('helper_hits', 0)}){RESET}",
        f"{ACCENT}├{bar}┤{RESET}",
        f"{ACCENT}│{RESET} {BOLD}{FG}PEOPLE ON THE WEBSITE ({len(visitors)} connected — no raw IPs stored){RESET}",
    ]

    if not visitors:
        lines.append(f"{ACCENT}│{RESET}   {MUTED}(no active WebSocket visitors yet){RESET}")
    else:
        for v in visitors[:12]:
            opt = f"{SUCCESS}ON{RESET}" if v["opt_in_learn"] else f"{MUTED}OFF{RESET}"
            st_col = WARN if v["status"] == "QUEUED" else SUCCESS
            lines.append(
                f"{ACCENT}│{RESET}   {ACCENT}{v['visitor_tag']:<11}{RESET} "
                f"{st_col}{v['status']:<7}{RESET} "
                f"{MUTED}sess:{RESET}{v['session_short']:<12} "
                f"{MUTED}ip#:{RESET}{v['ip_hash_short']:<9} "
                f"{MUTED}msgs:{RESET}{v['messages_sent']:<3} "
                f"{MUTED}learn:{RESET}{opt} "
                f"{DIM}up {_format_duration(v['connected_sec'])}{RESET}"
            )

    lines.append(f"{ACCENT}├{bar}┤{RESET}")
    lines.append(
        f"{ACCENT}│{RESET} {BOLD}{WARN}QWEN HELPING THE STUDENT ({len(helper_events)} recent interventions){RESET}"
    )
    if not helper_events:
        lines.append(
            f"{ACCENT}│{RESET}   {MUTED}(No Qwen interventions yet — Student Markov/LM is handling everything!){RESET}"
        )
    else:
        for ev in helper_events[:6]:
            d_col = SUCCESS if ev["decision"] == "APPROVE" else (ERR if ev["decision"] in {"REJECT", "MODERATE"} else WARN)
            lines.append(
                f"{ACCENT}│{RESET}   {MUTED}{_short_ts(ev['timestamp'])}{RESET} "
                f"{d_col}[{ev['decision']}]{RESET} "
                f"{MUTED}q={ev['quality_score']:.2f}{RESET} "
                f"{FG}{ev['visitor_tag']}{RESET} · {WARN}{_trunc(ev['student_issue_label'], 48)}{RESET}"
            )
            lines.append(f"{ACCENT}│{RESET}     {MUTED}User   :{RESET} {_trunc(ev['user_message'], 78)}")
            lines.append(f"{ACCENT}│{RESET}     {MUTED}Student:{RESET} {_trunc(ev['student_attempt'] or '(none)', 78)}")
            lines.append(f"{ACCENT}│{RESET}     {WARN}Qwen   :{RESET} {_trunc(ev['helper_reply'], 78)} {DIM}[{ev['learned_label']}]{RESET}")

    lines.append(f"{ACCENT}├{bar}┤{RESET}")
    lines.append(f"{ACCENT}│{RESET} {BOLD}{FG}LIVE CHAT LOG ({len(chats)} latest messages){RESET}")
    if not chats:
        lines.append(f"{ACCENT}│{RESET}   {MUTED}(no visitor chats recorded yet){RESET}")
    else:
        for c in chats[:15]:
            badge, _ = _badge_label_for_chat(c)
            learn_col = SUCCESS if c["learned"] else MUTED
            learn_txt = "Learned ✓" if c["learned"] else "Skipped"
            b_col = WARN if "QWEN" in badge else (ACCENT if "STUDENT" in badge else MUTED)
            lines.append(
                f"{ACCENT}│{RESET}   {DIM}{_short_ts(c['created_at'])}{RESET} "
                f"{ACCENT}{_trunc(c['visitor_tag'], 11):<11}{RESET} "
                f"{b_col}[{badge}]{RESET} "
                f"{learn_col}{learn_txt}{RESET}"
            )
            lines.append(f"{ACCENT}│{RESET}     {MUTED}U>{RESET} {_trunc(c['user_message'], 82)}")
            lines.append(f"{ACCENT}│{RESET}     {FG}A>{RESET} {_trunc(c['assistant_reply'], 82)}")

    lines.append(f"{ACCENT}└{bar}┘{RESET}")
    return "\n".join(lines)


def render_colab_tui_html(snapshot: Dict[str, Any]) -> str:
    """Render a self-contained dark #1F1F1F TUI dashboard for Google Colab cell outputs.

    All untrusted strings (messages, replies, tags, reasons) are strictly HTML-escaped.
    """
    esc = html.escape
    st = snapshot["stats"]
    visitors = snapshot["visitors"]
    helper_events = snapshot["helper_events"]
    chats = snapshot["chats"]

    total_vram = float(st.get("gpu_vram_total_gb", 0.0))
    used_vram = float(st.get("gpu_vram_used_gb", 0.0))
    vram_txt = f"{used_vram:.1f}/{total_vram:.0f} GB" if total_vram > 0 else "CPU"
    steps = int(st.get("lora_steps", 0))
    loss_txt = f"{float(st.get('last_loss', 0.0)):.4f}" if steps > 0 else "—"
    url = str(snapshot["public_url"])

    # Build visitor rows
    if visitors:
        visitor_rows = "".join(
            f"""
            <tr>
              <td style="color:#7C83FD;font-weight:700;">{esc(str(v['visitor_tag']))}</td>
              <td><span style="color:{'#E6B566' if v['status']=='QUEUED' else '#65C98A'};font-weight:700;">● {esc(str(v['status']))}</span></td>
              <td style="color:#AAAAAA;">{esc(str(v['session_short']))}</td>
              <td style="color:#AAAAAA;">{esc(str(v['ip_hash_short']))}</td>
              <td style="text-align:right;font-variant-numeric:tabular-nums;">{int(v['messages_sent'])}</td>
              <td style="color:{'#65C98A' if v['opt_in_learn'] else '#AAAAAA'};">{'ON' if v['opt_in_learn'] else 'OFF'}</td>
              <td style="color:#AAAAAA;text-align:right;">{_format_duration(v['connected_sec'])}</td>
            </tr>
            """
            for v in visitors
        )
    else:
        visitor_rows = '<tr><td colspan="7" style="color:#AAAAAA;padding:12px 8px;text-align:center;">Waiting for visitors to open the website…</td></tr>'

    # Build Qwen Helping Student spotlight cards
    if helper_events:
        qwen_cards = ""
        for ev in helper_events:
            dec = str(ev["decision"])
            dec_color = "#65C98A" if dec == "APPROVE" else ("#E06C75" if dec in {"REJECT", "MODERATE"} else "#E6B566")
            learn_color = "#65C98A" if ev["learned"] else "#AAAAAA"
            qwen_cards += f"""
            <div style="border:1px solid {dec_color};background:#1F1F1F;border-radius:5px;padding:10px 12px;margin-bottom:8px;">
              <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;margin-bottom:6px;font-size:11px;">
                <div>
                  <span style="color:{dec_color};font-weight:700;border:1px solid {dec_color};padding:1px 6px;border-radius:3px;">[{esc(dec)}]</span>
                  <span style="color:#E6B566;font-weight:700;margin-left:6px;">{esc(str(ev['helper_model']))}</span>
                  <span style="color:#AAAAAA;margin-left:6px;">q={float(ev['quality_score']):.2f}</span>
                  <span style="color:{learn_color};margin-left:6px;font-weight:700;">{esc(str(ev['learned_label']))}</span>
                </div>
                <span style="color:#AAAAAA;">{esc(_short_ts(str(ev['timestamp'])))} · {esc(str(ev['visitor_tag']))}</span>
              </div>
              <div style="font-size:11px;color:#E6B566;margin-bottom:6px;">Why Qwen stepped in: <strong>{esc(str(ev['student_issue_label']))}</strong> — {esc(str(ev['reason']))}</div>
              <div style="font-size:12px;color:#EEEEEE;margin-bottom:3px;"><span style="color:#AAAAAA;">Visitor :</span> {esc(str(ev['user_message']))}</div>
              <div style="font-size:12px;color:#AAAAAA;margin-bottom:3px;"><span style="color:#7C83FD;">Student :</span> {esc(str(ev['student_attempt'] or '(none generated)'))}</div>
              <div style="font-size:12px;color:#EEEEEE;"><span style="color:#E6B566;">Qwen    :</span> {esc(str(ev['helper_reply']))}</div>
            </div>
            """
    else:
        qwen_cards = (
            '<div style="color:#AAAAAA;font-size:12px;padding:12px;border:1px dashed #3F3F3F;border-radius:5px;text-align:center;">'
            "No Qwen interventions yet — Student (Markov + Tiny Base LM) is handling every message on its own!"
            "</div>"
        )

    # Build full chat log rows
    if chats:
        chat_items = ""
        for c in chats:
            badge_txt, badge_color = _badge_label_for_chat(c)
            learn_txt = "Learned ✓" if c["learned"] else "Skipped"
            learn_col = "#65C98A" if c["learned"] else "#AAAAAA"
            q_val = c.get("quality_score")
            q_str = f"q={float(q_val):.2f}" if q_val is not None else ""
            chat_items += f"""
            <div style="border-bottom:1px solid #333333;padding:8px 6px;">
              <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;font-size:11px;margin-bottom:4px;">
                <div>
                  <span style="color:#7C83FD;font-weight:700;">{esc(str(c['visitor_tag']))}</span>
                  <span style="color:{badge_color};border:1px solid {badge_color};padding:0 5px;border-radius:3px;margin-left:6px;font-weight:700;">[{esc(badge_txt)}]</span>
                  <span style="color:{learn_col};margin-left:6px;font-weight:700;">{esc(learn_txt)}</span>
                  <span style="color:#AAAAAA;margin-left:6px;">{esc(q_str)}</span>
                </div>
                <span style="color:#AAAAAA;">{esc(_short_ts(str(c['created_at'])))}</span>
              </div>
              <div style="font-size:12px;color:#EEEEEE;margin-bottom:2px;word-break:break-word;"><span style="color:#7C83FD;">U&gt;</span> {esc(str(c['user_message']))}</div>
              <div style="font-size:12px;color:#CCCCCC;word-break:break-word;"><span style="color:{badge_color};">A&gt;</span> {esc(str(c['assistant_reply']))}</div>
            </div>
            """
    else:
        chat_items = '<div style="color:#AAAAAA;font-size:12px;padding:12px;text-align:center;">No visitor chats yet. Share the public URL above and watch messages stream in here!</div>'

    return f"""
    <div style="font-family:ui-monospace,'JetBrains Mono','Cascadia Code',Menlo,Consolas,monospace;background:#1F1F1F;color:#EEEEEE;border:1px solid #6A6A6A;border-radius:8px;padding:14px;max-width:1100px;line-height:1.45;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;border-bottom:1px solid #3F3F3F;padding-bottom:10px;margin-bottom:12px;">
        <div>
          <span style="color:#7C83FD;border:1px solid #7C83FD;padding:2px 6px;border-radius:4px;font-weight:700;margin-right:8px;">M&gt;</span>
          <strong style="font-size:16px;color:#EEEEEE;">MarkovBase Owner TUI</strong>
          <span style="color:#AAAAAA;font-size:12px;margin-left:8px;">(Colab-only — never exposed publicly)</span>
        </div>
        <div style="font-size:11px;">
          <span style="color:#65C98A;border:1px solid #65C98A;padding:2px 8px;border-radius:999px;font-weight:700;">● LIVE</span>
          <span style="color:#AAAAAA;margin-left:8px;">{esc(str(snapshot['captured_at']))}</span>
        </div>
      </div>

      <div style="background:#292929;border:1px solid #3F3F3F;border-radius:5px;padding:8px 10px;margin-bottom:12px;font-size:12px;display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;">
        <div><span style="color:#AAAAAA;">Public URL:</span> <a href="{esc(url)}" target="_blank" rel="noopener noreferrer" style="color:#7C83FD;text-decoration:none;font-weight:700;">{esc(url)}</a> <span style="color:#AAAAAA;">({esc(str(snapshot['tunnel_provider']))})</span></div>
        <div><span style="color:#AAAAAA;">Routing:</span> <strong style="color:#65C98A;">Student {float(st.get('student_share_pct', 100)):.0f}%</strong> <span style="color:#AAAAAA;">(M:{int(st.get('markov_hits', 0))} · LM:{int(st.get('lm_hits', 0))} · Qwen:{int(st.get('helper_hits', 0))})</span></div>
      </div>

      <div style="display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:6px;margin-bottom:12px;">
        <div style="background:#292929;border:1px solid #3F3F3F;border-radius:4px;padding:6px 8px;"><div style="font-size:10px;color:#AAAAAA;">VOCAB SIZE</div><div style="font-size:15px;font-weight:700;color:#7C83FD;">{int(st.get('vocab_size', 0))}</div></div>
        <div style="background:#292929;border:1px solid #3F3F3F;border-radius:4px;padding:6px 8px;"><div style="font-size:10px;color:#AAAAAA;">TRAINING PAIRS</div><div style="font-size:15px;font-weight:700;color:#65C98A;">{int(st.get('training_pairs', 0))}</div></div>
        <div style="background:#292929;border:1px solid #3F3F3F;border-radius:4px;padding:6px 8px;"><div style="font-size:10px;color:#AAAAAA;">LORA STEPS</div><div style="font-size:15px;font-weight:700;color:#EEEEEE;">{steps}</div></div>
        <div style="background:#292929;border:1px solid #3F3F3F;border-radius:4px;padding:6px 8px;"><div style="font-size:10px;color:#AAAAAA;">LAST LOSS</div><div style="font-size:15px;font-weight:700;color:#EEEEEE;">{esc(loss_txt)}</div></div>
        <div style="background:#292929;border:1px solid #3F3F3F;border-radius:4px;padding:6px 8px;"><div style="font-size:10px;color:#AAAAAA;">ONLINE USERS</div><div style="font-size:15px;font-weight:700;color:#7C83FD;">{int(st.get('online_users', 0))}</div></div>
        <div style="background:#292929;border:1px solid #3F3F3F;border-radius:4px;padding:6px 8px;"><div style="font-size:10px;color:#AAAAAA;">GPU VRAM</div><div style="font-size:15px;font-weight:700;color:#EEEEEE;">{esc(vram_txt)}</div></div>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px;">
        <div style="background:#292929;border:1px solid #3F3F3F;border-radius:5px;padding:10px;min-width:0;">
          <div style="font-size:11px;font-weight:700;color:#EEEEEE;margin-bottom:6px;letter-spacing:0.04em;">PEOPLE ON THE WEBSITE ({len(visitors)}) <span style="color:#AAAAAA;font-weight:400;">— HMAC IP hashes</span></div>
          <div style="max-height:220px;overflow-y:auto;">
            <table style="width:100%;border-collapse:collapse;font-size:11px;">
              <thead>
                <tr style="color:#AAAAAA;border-bottom:1px solid #3F3F3F;text-align:left;">
                  <th style="padding:3px 4px;">Visitor</th>
                  <th style="padding:3px 4px;">Status</th>
                  <th style="padding:3px 4px;">Session</th>
                  <th style="padding:3px 4px;">IP Hash</th>
                  <th style="padding:3px 4px;text-align:right;">Msgs</th>
                  <th style="padding:3px 4px;">Learn</th>
                  <th style="padding:3px 4px;text-align:right;">Up</th>
                </tr>
              </thead>
              <tbody>{visitor_rows}</tbody>
            </table>
          </div>
        </div>

        <div style="background:#292929;border:1px solid #E6B566;border-radius:5px;padding:10px;min-width:0;">
          <div style="font-size:11px;font-weight:700;color:#E6B566;margin-bottom:6px;letter-spacing:0.04em;">QWEN HELPING THE STUDENT ({len(helper_events)})</div>
          <div style="max-height:220px;overflow-y:auto;">{qwen_cards}</div>
        </div>
      </div>

      <div style="background:#292929;border:1px solid #3F3F3F;border-radius:5px;padding:10px;">
        <div style="font-size:11px;font-weight:700;color:#EEEEEE;margin-bottom:6px;letter-spacing:0.04em;">LOG OF EVERY CHAT ({len(chats)} latest)</div>
        <div style="max-height:300px;overflow-y:auto;background:#1F1F1F;border:1px solid #333333;border-radius:4px;padding:4px 8px;">{chat_items}</div>
      </div>
    </div>
    """


class LiveColabTUI:
    """Non-blocking background refresher updating a dark HTML TUI inside a Colab cell."""

    def __init__(
        self,
        app: Any,
        *,
        public_url: Optional[str] = None,
        tunnel_provider: str = "local_only",
        refresh_sec: float = 2.0,
    ) -> None:
        self.app = app
        self.public_url = public_url
        self.tunnel_provider = tunnel_provider
        self.refresh_sec = max(1.0, float(refresh_sec))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._handle: Any = None

    def render_once(self) -> str:
        snap = build_tui_snapshot(
            self.app,
            public_url=self.public_url,
            tunnel_provider=self.tunnel_provider,
        )
        return render_colab_tui_html(snap)

    def start(self) -> None:
        from IPython.display import HTML, display, update_display

        display_id = f"markovbase-tui-{id(self)}"
        self._handle = display(HTML(self.render_once()), display_id=display_id)
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self.refresh_sec):
                try:
                    update_display(HTML(self.render_once()), display_id=display_id)
                except Exception:
                    break

        self._thread = threading.Thread(target=_loop, daemon=True, name="markovbase-live-tui")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
