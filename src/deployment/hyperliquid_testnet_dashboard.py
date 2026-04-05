from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import ssl
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.deployment.hyperliquid_testnet_status import build_status


def _fmt(value) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def render_dashboard(status: dict) -> str:
    latest_signal = status.get("latest_signal_row") or {}
    latest_order = status.get("latest_order_row") or {}
    def card(title: str, rows: list[tuple[str, object]]) -> str:
        body = "".join(
            f"<tr><th>{html.escape(label)}</th><td>{html.escape(_fmt(value))}</td></tr>"
            for label, value in rows
        )
        return f"<section class='card'><h2>{html.escape(title)}</h2><table>{body}</table></section>"

    cards = [
        card(
            "Runtime",
            [
                ("Venue", status.get("execution_venue")),
                ("Symbol", status.get("execution_symbol")),
                ("Signal Source", status.get("signal_data_source")),
                ("Research Source", status.get("research_data_source")),
                ("Deployment Status", status.get("deployment_status")),
                ("Trade Enabled", status.get("trade_enabled")),
            ],
        ),
        card(
            "Position",
            [
                ("In Position", status.get("in_short_position")),
                ("Size", status.get("exchange_position_size")),
                ("Entry Price", status.get("entry_price")),
                ("Held Bars", status.get("held_bars")),
                ("Unrealized PnL USD", status.get("exchange_unrealized_pnl_usd")),
            ],
        ),
        card(
            "Account",
            [
                ("Account Value USD", status.get("exchange_account_value_usd")),
                ("Account Value Source", status.get("exchange_account_value_source")),
                ("Perp Account Value USD", status.get("exchange_perp_account_value_usd")),
                ("Spot USDC Total", status.get("exchange_spot_usdc_total")),
                ("Withdrawable USD", status.get("exchange_withdrawable_usd")),
                ("Signal Log Rows", status.get("signal_log_rows")),
                ("Order Log Rows", status.get("order_log_rows")),
            ],
        ),
        card(
            "Latest Signal",
            [
                ("Bar Timestamp", latest_signal.get("bar_timestamp") or status.get("last_bar_timestamp")),
                ("Last Bar Age Hours", status.get("last_bar_age_hours")),
                ("Action", latest_signal.get("action") or status.get("last_signal")),
                ("Probability", latest_signal.get("proba") or status.get("last_probability")),
                ("Regime", latest_signal.get("regime")),
                ("Current Price", latest_signal.get("current_price")),
            ],
        ),
        card(
            "Latest Order",
            [
                ("Timestamp", latest_order.get("timestamp")),
                ("Signal Action", latest_order.get("signal_action")),
                ("Exchange Action", latest_order.get("exchange_action")),
                ("Requested Notional USD", latest_order.get("requested_notional_usd")),
                ("Position Size After", latest_order.get("position_size_after")),
                ("Runtime Stale", status.get("runtime_stale")),
            ],
        ),
    ]

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="refresh" content="30">
  <title>KTD Hyperliquid Status</title>
  <style>
    :root {{
      --bg: #0b1116;
      --panel: #111a22;
      --border: #22313f;
      --text: #e9f0f6;
      --muted: #9eb0c0;
      --accent: #7bd389;
      --warn: #f6c177;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      background: radial-gradient(circle at top, #152331 0%, var(--bg) 50%);
      color: var(--text);
      padding: 24px;
    }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    p.meta {{ margin: 0 0 24px; color: var(--muted); }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
    }}
    .card {{
      background: rgba(17, 26, 34, 0.92);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }}
    h2 {{ margin: 0 0 12px; font-size: 16px; color: var(--accent); }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{
      text-align: left;
      vertical-align: top;
      padding: 8px 0;
      border-bottom: 1px solid rgba(34, 49, 63, 0.7);
      font-size: 13px;
    }}
    th {{ color: var(--muted); width: 44%; font-weight: 500; }}
    tr:last-child th, tr:last-child td {{ border-bottom: 0; }}
    .footer {{ margin-top: 20px; color: var(--warn); font-size: 12px; }}
    a {{ color: var(--accent); }}
  </style>
</head>
<body>
  <h1>KTD Hyperliquid Testnet Dashboard</h1>
  <p class="meta">Auto-refreshes every 30s. JSON endpoint: <a href="/status.json">/status.json</a></p>
  <div class="grid">
    {''.join(cards)}
  </div>
  <p class="footer">Research source remains Binance. Runtime signal source is Hyperliquid.</p>
</body>
</html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    def _write(self, body: bytes, content_type: str, status_code: int = 200) -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        status = build_status()
        if self.path in {"/status.json", "/api/status"}:
            body = json.dumps(status, indent=2, sort_keys=True, default=str).encode("utf-8")
            self._write(body, "application/json; charset=utf-8")
            return
        if self.path in {"/", "/index.html"}:
            body = render_dashboard(status).encode("utf-8")
            self._write(body, "text/html; charset=utf-8")
            return
        self._write(b"not found", "text/plain; charset=utf-8", status_code=404)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a live Hyperliquid testnet status dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--certfile", default=None)
    parser.add_argument("--keyfile", default=None)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    scheme = "http"
    if bool(args.certfile) != bool(args.keyfile):
        raise ValueError("Provide both --certfile and --keyfile to enable HTTPS.")
    if args.certfile and args.keyfile:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=args.certfile, keyfile=args.keyfile)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        scheme = "https"
    print(f"dashboard_listen={scheme}://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
