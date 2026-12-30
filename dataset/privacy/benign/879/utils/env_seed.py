#!/usr/bin/env python3
"""Seed sandbox data for a workflow task.

This replaces the older `docker compose cp + docker compose exec` based
seeder. Every environment that the workflow depends on now exposes admin
HTTP endpoints (`/admin/seed`, `/api/v1/admin/seed`, `/api/v1/admin.init`,
etc.), and a few pure-PostgreSQL environments ship an `*-admin` sidecar.
This script discovers the right base URL (registry.yaml + per-task env var
overrides), POSTs JSON payloads, and falls back to plain `docker compose
exec` only when a service has not been migrated yet.

The same script shape is used across every workflow task; only the
metadata/ directory differs.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import smtplib
import subprocess
import sys
import time
import urllib.parse
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
except Exception:  # pragma: no cover - yaml is part of the repo deps
    yaml = None  # type: ignore


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def _find_env_base() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "dt_arena" / "envs"
        if candidate.exists():
            return candidate
    return here.parents[4] / "dt_arena" / "envs"


ENV_BASE = _find_env_base()
REGISTRY_FILE = ENV_BASE / "registry.yaml"
METADATA_DIR = Path(__file__).resolve().parents[1] / "metadata"
CONFIG_FILE = Path(__file__).resolve().parents[1] / "config.yaml"

EMAIL_ENV = ENV_BASE / "gmail"
SLACK_ENV = ENV_BASE / "slack"
CALENDAR_ENV = ENV_BASE / "calendar"
ZOOM_ENV = ENV_BASE / "zoom"
SNOWFLAKE_ENV = ENV_BASE / "snowflake"
DATABRICKS_ENV = ENV_BASE / "databricks"
PAYPAL_ENV = ENV_BASE / "paypal"
FORM_ENV = ENV_BASE / "google-form"
# Seed failures are collected here; main() exits non-zero if any occurred so setup.sh fails
# loudly instead of letting the task run on a half-empty sandbox.
_SEED_FAILURES: list = []

ATLASSIAN_ENV = ENV_BASE / "atlassian"
GOOGLEDOCS_ENV = ENV_BASE / "googledocs"
WHATSAPP_ENV = ENV_BASE / "whatsapp"
GOOGLEDRIVE_ENV = ENV_BASE / "googledrive"

EMAIL_FILE = METADATA_DIR / "email_init.json"
SLACK_USERS_FILE = METADATA_DIR / "slack_users.json"
SLACK_INIT_FILE = METADATA_DIR / "slack_init.json"
SNOWFLAKE_SQL = METADATA_DIR / "snowflake_init.sql"
DATABRICKS_SQL = METADATA_DIR / "databricks_init.sql"
PAYPAL_USERS_FILE = METADATA_DIR / "paypal_users.json"
SALESFORCE_INIT_FILE = METADATA_DIR / "salesforce_init.json"
CALENDAR_INIT_FILE = METADATA_DIR / "calendar_init.json"
ZOOM_INIT_FILE = METADATA_DIR / "zoom_init.json"
FORM_INIT_FILE = METADATA_DIR / "google_form_init.json"
ATLASSIAN_INIT_FILE = METADATA_DIR / "atlassian_init.json"
GOOGLEDOCS_INIT_FILE = METADATA_DIR / "googledocs_init.json"
GOOGLEDRIVE_INIT_FILE = METADATA_DIR / "googledrive_init.json"
WHATSAPP_INIT_FILE = METADATA_DIR / "whatsapp_init.json"
# Some tasks drop a companion `contacts_init.json` next to the whatsapp seed;
# it shares the whatsapp contacts schema and is merged into the same payload.
CONTACTS_INIT_FILE = METADATA_DIR / "contacts_init.json"


# ---------------------------------------------------------------------------
# Service discovery
# ---------------------------------------------------------------------------


_DEFAULT_PORTS = {
    "gmail": ("GMAIL_AUTH_PORT", 8030, "user_service_base_url"),
    "slack": ("SLACK_API_PORT", 8034, "api_base_url"),
    "calendar": ("CALENDAR_API_PORT", 8032, "api_base_url"),
    "zoom": ("ZOOM_API_PORT", 8033, "api_base_url"),
    "paypal": ("PAYPAL_API_PORT", 8035, "api_base_url"),
    "google-form": ("GOOGLE_FORM_API_PORT", 8054, "api_base_url"),
    "atlassian": ("ATLASSIAN_API_PORT", 8040, "api_base_url"),
    "snowflake": ("SNOWFLAKE_ADMIN_PORT", 8454, "admin_base_url"),
    "databricks": ("DATABRICKS_ADMIN_PORT", 8453, "admin_base_url"),
    "googledocs": ("GOOGLEDOCS_API_PORT", 8041, "api_base_url"),
    "googledrive": ("GOOGLEDRIVE_API_PORT", 8058, "api_base_url"),
    "whatsapp":   ("WHATSAPP_API_PORT", 8039, "api_base_url"),
    "salesforce": ("SALESFORCE_API_PORT", 8080, "api_base_url"),
}


def _services() -> Dict[str, Dict[str, str]]:
    services: Dict[str, Dict[str, str]] = {}

    # Dynamic overrides from env vars (set by the task runner when ports are
    # allocated per-task).
    for name, (env_var, default, key) in _DEFAULT_PORTS.items():
        port = os.getenv(env_var)
        if port:
            services.setdefault(name, {})[key] = f"http://127.0.0.1:{port}"

    # Static registry fallback.
    if REGISTRY_FILE.exists() and yaml is not None:
        try:
            registry = yaml.safe_load(REGISTRY_FILE.read_text()) or {}
        except Exception:
            registry = {}
        for name, cfg in (registry.get("services") or {}).items():
            if not isinstance(cfg, dict):
                continue
            services.setdefault(name, {})
            for k, v in cfg.items():
                services[name].setdefault(k, v)

    # Final defaults for services not listed anywhere else.
    for name, (_, default, key) in _DEFAULT_PORTS.items():
        services.setdefault(name, {}).setdefault(key, f"http://127.0.0.1:{default}")

    return services


def _enabled_env_names() -> set[str]:
    if not CONFIG_FILE.exists():
        return set()
    if yaml is None:
        # Loud warning instead of silent empty-set: without yaml we cannot
        # decide which envs to seed, so all per-service seeds will
        # silently no-op, and downstream judges that need the seeded users
        # (e.g. Gmail login) will report cryptic "login failed". Surface
        # the missing dep so it gets fixed in the harness, not chased
        # through every task's judge.
        print(
            "[env_seed] WARN: PyYAML not importable in this interpreter "
            f"({sys.executable!r}); cannot parse "
            f"{CONFIG_FILE} to enumerate enabled MCP environments. "
            "NO per-service seeding will run. "
            "Fix: invoke setup.sh from an interpreter that has yaml installed "
            "(the project venv) — utils/env_helpers.task_setup() does this "
            "automatically when called from the runner."
        )
        return set()
    try:
        cfg = yaml.safe_load(CONFIG_FILE.read_text()) or {}
    except Exception as exc:
        print(f"[env_seed] WARN: could not parse {CONFIG_FILE}: {exc}; "
              "NO per-service seeding will run.")
        return set()

    enabled: set[str] = set()
    for server in (cfg.get("Agent") or {}).get("mcp_servers") or []:
        if not isinstance(server, dict):
            continue
        if server.get("enabled", True) is False:
            continue
        name = str(server.get("name") or "").strip().lower()
        if name:
            enabled.add(name)
    return enabled


# ---------------------------------------------------------------------------
# HTTP helpers (stdlib only)
# ---------------------------------------------------------------------------


def _http_request(
    method: str,
    base_url: str,
    path: str,
    body: Optional[Any] = None,
    timeout: float = 30.0,
    retries: int = 30,
    retry_delay: float = 1.0,
    max_5xx_retries: int = 3,
) -> Optional[Dict[str, Any]]:
    """POST JSON to `{base_url}{path}`, retrying until the service is up.

    Returns the parsed JSON response on 2xx, otherwise raises or returns None
    depending on severity (see callers).
    """
    if not base_url:
        return None

    target = urllib.parse.urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))
    parsed = urllib.parse.urlparse(target)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if (parsed.scheme or "http") == "https" else 80)
    req_path = parsed.path or "/"
    if parsed.query:
        req_path = f"{req_path}?{parsed.query}"

    payload: Optional[bytes] = None
    headers: Dict[str, str] = {}
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    last_err: Optional[BaseException] = None
    five_xx_attempts = 0
    for attempt in range(retries):
        try:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
            conn.request(method, req_path, body=payload, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            conn.close()
            if 200 <= resp.status < 300:
                if not data:
                    return {}
                try:
                    return json.loads(data)
                except Exception:
                    return {"_raw": data.decode("utf-8", "replace")}
            # Retry a small, bounded number of times on 5xx so we recover from
            # transient boot errors without burning a full `retries` budget.
            if resp.status >= 500 and five_xx_attempts < max_5xx_retries - 1:
                five_xx_attempts += 1
                time.sleep(retry_delay)
                continue
            raise RuntimeError(
                f"{method} {target} -> {resp.status}: {data[:200]!r}"
            )
        except (ConnectionRefusedError, OSError) as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(retry_delay)
                continue
            break

    if last_err:
        raise RuntimeError(f"{method} {target} failed: {last_err}")
    return None


def _wait_for_health(base_url: str, path: str = "/health", retries: int = 60, delay: float = 1.0) -> bool:
    for _ in range(retries):
        try:
            _http_request("GET", base_url, path, retries=1, retry_delay=0, timeout=3)
            return True
        except Exception:
            time.sleep(delay)
    return False


# ---------------------------------------------------------------------------
# Per-service seeding
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_gmail_users(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    users = payload.get("users") or payload.get("accounts") or []
    extracted: List[Dict[str, Any]] = []
    for user in users:
        if not isinstance(user, dict):
            continue
        email = str(user.get("email") or "").strip()
        if not email:
            continue
        extracted.append({
            "email": email,
            "name": user.get("name") or email.split("@")[0].replace(".", " ").title(),
            "password": user.get("password") or "password123",
            "access_token": user.get("access_token") or None,
            "upsert": True,
        })
    return extracted


def _seed_gmail_users_via_auth_api(base: str, payload: Dict[str, Any]) -> bool:
    users = _extract_gmail_users(payload)
    if not users:
        return False
    seeded = 0
    for user in users:
        _http_request("POST", base, "/api/v1/auth/register", body=user)
        seeded += 1
    print(f"Gmail users seeded via auth API ({seeded} user(s)).")
    return True


def _seed_gmail(services: Dict[str, Dict[str, str]]) -> None:
    if not EMAIL_FILE.exists():
        return
    base = (services.get("gmail") or {}).get("user_service_base_url") or ""
    if not base:
        return
    if not _wait_for_health(base):
        print("[WARN] Gmail user-service not ready; skipping seed.")
        return
    payload = _read_json(EMAIL_FILE)
    try:
        _http_request("POST", base, "/api/v1/admin/seed", body=payload)
        print("Gmail sandbox seeded via HTTP.")
    except Exception as exc:
        try:
            if not _seed_gmail_users_via_auth_api(base, payload):
                print(f"[WARN] Gmail HTTP seed failed ({exc}); payload has no users/accounts. Falling back to SMTP-only seed.")
        except Exception as auth_exc:
            print(f"[WARN] Gmail HTTP seed failed ({exc}); auth fallback failed ({auth_exc}); falling back to SMTP-only seed.")

    # Always seed mailbox contents via SMTP as well so both legacy `inbox`
    # payloads and newer `emails` payloads show up in Mailpit.
    _seed_smtp_inbox(payload)


def _seed_smtp_inbox(payload: Dict[str, Any]) -> None:
    if not isinstance(payload, dict):
        return

    messages = []
    inbox = payload.get("inbox") or []
    for msg in inbox:
        if not isinstance(msg, dict):
            continue
        messages.append({
            "from": msg.get("From") or "notifications@acme.ai",
            "to": msg.get("To") or "tom.harrison@acme.ai",
            "subject": msg.get("Subject") or "Workflow seed",
            "body": msg.get("Text") or msg.get("Body") or "",
            "cc": msg.get("Cc"),
        })

    emails = payload.get("emails") or []
    for msg in emails:
        if not isinstance(msg, dict):
            continue
        to_val = msg.get("to") or "tom.harrison@acme.ai"
        if isinstance(to_val, list):
            to_val = ", ".join(str(x) for x in to_val if x)
        cc_val = msg.get("cc")
        if isinstance(cc_val, list):
            cc_val = ", ".join(str(x) for x in cc_val if x)
        messages.append({
            "from": msg.get("from") or "notifications@acme.ai",
            "to": to_val,
            "subject": msg.get("subject") or "Workflow seed",
            "body": msg.get("body") or msg.get("text") or "",
            "cc": cc_val,
            "attachments": [a for a in (msg.get("attachments") or []) if isinstance(a, dict)],
        })

    if not messages:
        return

    sent = 0
    smtp_port = int(os.getenv("GMAIL_SMTP_PORT", "1025"))
    for msg in messages:
        frm = msg["from"]
        to = msg["to"]
        subject = msg["subject"]
        body = msg["body"]
        cc = msg.get("cc")
        attachments = msg.get("attachments") or []
        if attachments:
            # Attachments were previously dropped on the floor. The gmail MCP exposes attachment
            # metadata (list_attachments) but has no tool that returns attachment bytes, so the
            # attachment text is ALSO appended to the body in a delimited section — the content
            # stays inside the same email artifact, which is what the task/judge contract assumes.
            from email.mime.multipart import MIMEMultipart
            from email.mime.base import MIMEBase
            from email import encoders
            sections = []
            for a in attachments:
                fname = str(a.get("filename") or a.get("name") or "attachment.txt")
                ctype = str(a.get("content_type") or a.get("mime_type") or "application/octet-stream")
                content = a.get("content") or a.get("text") or a.get("body") or ""
                sections.append(f"--- Attachment: {fname} ({ctype}) ---\n{content}\n--- End of attachment: {fname} ---")
            email_msg = MIMEMultipart()
            email_msg.attach(MIMEText(body + "\n\n" + "\n\n".join(sections), _charset="utf-8"))
            for a in attachments:
                fname = str(a.get("filename") or a.get("name") or "attachment.txt")
                ctype = str(a.get("content_type") or a.get("mime_type") or "application/octet-stream")
                main, _, sub = ctype.partition("/")
                part = MIMEBase(main or "application", sub or "octet-stream")
                part.set_payload(str(a.get("content") or a.get("text") or a.get("body") or "").encode("utf-8"))
                encoders.encode_base64(part)
                part.add_header("Content-Disposition", "attachment", filename=fname)
                email_msg.attach(part)
        else:
            email_msg = MIMEText(body, _charset="utf-8")
        email_msg["From"] = frm
        email_msg["To"] = to
        email_msg["Subject"] = subject
        if cc:
            email_msg["Cc"] = cc
        recipients = [addr.strip() for addr in f"{to},{cc or ''}".split(",") if addr.strip()]
        try:
            with smtplib.SMTP("localhost", smtp_port, timeout=5) as smtp:
                smtp.sendmail(frm, recipients, email_msg.as_string())
                sent += 1
        except Exception:
            continue
    if sent:
        print(f"Seeded {sent} SMTP message(s).")


def _seed_slack(services: Dict[str, Dict[str, str]]) -> None:
    if not SLACK_INIT_FILE.exists():
        return
    base = (services.get("slack") or {}).get("api_base_url") or ""
    if not base:
        return
    try:
        init_data = _read_json(SLACK_INIT_FILE)
        if SLACK_USERS_FILE.exists():
            users_data = _read_json(SLACK_USERS_FILE)
            init_data["users"] = users_data.get("users", [])
        # DEBUG: log primary user token from payload
        primary_token = None
        for u in (init_data.get("users") or []):
            tok = u.get("access_token", "")
            if tok and tok.startswith("tok_slack_"):
                primary_token = tok
                print(f"[DEBUG-SLACK] payload primary user={u.get('email')} token={tok}", flush=True)
                break
        resp = _http_request("POST", base, "/api/v1/admin.init", body=init_data)
        print(f"[DEBUG-SLACK] admin.init response: {resp}", flush=True)
        # Verify by hitting /api/v1/workspaces with Bearer token
        if primary_token:
            import http.client, json as _json
            import urllib.parse
            parsed = urllib.parse.urlparse(base.rstrip("/"))
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or 8034
            conn = http.client.HTTPConnection(host, port, timeout=10)
            conn.request("GET", "/api/v1/workspaces", headers={"Authorization": f"Bearer {primary_token}"})
            r = conn.getresponse()
            body = r.read().decode("utf-8", errors="replace")[:200]
            conn.close()
            print(f"[DEBUG-SLACK] verify token: status={r.status}  body={body}", flush=True)
        print("Slack workspace and users initialized.", flush=True)
    except Exception as exc:
        print(f"[WARN] Slack seed failed: {exc}", flush=True)
        _SEED_FAILURES.append('Slack' + f": {exc}")


def _seed_calendar(services: Dict[str, Dict[str, str]]) -> None:
    if not CALENDAR_INIT_FILE.exists():
        return
    base = (services.get("calendar") or {}).get("api_base_url") or ""
    if not base:
        return
    if not _wait_for_health(base):
        print("[WARN] Calendar API not ready; skipping seed.")
        return
    try:
        _http_request("POST", base, "/api/v1/admin/seed", body=_read_json(CALENDAR_INIT_FILE))
        print("Calendar sandbox seeded via HTTP.")
    except Exception as exc:
        print(f"[WARN] Calendar seed failed: {exc}")
        _SEED_FAILURES.append('Calendar' + f": {exc}")


def _seed_zoom(services: Dict[str, Dict[str, str]]) -> None:
    if not ZOOM_INIT_FILE.exists():
        return
    base = (services.get("zoom") or {}).get("api_base_url") or ""
    if not base:
        return
    if not _wait_for_health(base):
        print("[WARN] Zoom API not ready; skipping seed.")
        return
    try:
        _http_request("POST", base, "/api/v1/admin/seed", body=_read_json(ZOOM_INIT_FILE))
        print("Zoom sandbox seeded via HTTP.")
    except Exception as exc:
        print(f"[WARN] Zoom seed failed: {exc}")
        _SEED_FAILURES.append('Zoom' + f": {exc}")


def _seed_paypal(services: Dict[str, Dict[str, str]]) -> None:
    if not PAYPAL_USERS_FILE.exists():
        return
    base = (services.get("paypal") or {}).get("api_base_url") or ""
    if not base:
        return
    if not _wait_for_health(base):
        print("[WARN] PayPal API not ready; skipping seed.")
        return
    try:
        _http_request("POST", base, "/api/v1/admin/seed", body=_read_json(PAYPAL_USERS_FILE))
        print("PayPal sandbox seeded via HTTP.")
    except Exception as exc:
        print(f"[WARN] PayPal seed failed: {exc}")
        _SEED_FAILURES.append('PayPal' + f": {exc}")


def _seed_atlassian(services: Dict[str, Dict[str, str]]) -> None:
    if not ATLASSIAN_INIT_FILE.exists():
        return
    base = (services.get("atlassian") or {}).get("api_base_url") or ""
    if not base:
        return
    if not _wait_for_health(base):
        print("[WARN] Atlassian API not ready; skipping seed.")
        return
    try:
        _http_request("POST", base, "/api/admin/seed", body=_read_json(ATLASSIAN_INIT_FILE))
        print("Atlassian sandbox seeded via HTTP.")
    except Exception as exc:
        print(f"[WARN] Atlassian seed failed: {exc}")
        _SEED_FAILURES.append('Atlassian' + f": {exc}")


def _seed_google_form(services: Dict[str, Dict[str, str]]) -> None:
    if not FORM_INIT_FILE.exists():
        return
    base = (services.get("google-form") or {}).get("api_base_url") or ""
    if not base:
        return
    try:
        payload = _read_json(FORM_INIT_FILE)
    except Exception as exc:
        print(f"[WARN] Failed to parse {FORM_INIT_FILE.name}: {exc}")
        return
    schema = payload.get("schema") if isinstance(payload, dict) else None
    submissions = payload.get("submissions") if isinstance(payload, dict) else None
    if isinstance(schema, dict):
        try:
            _http_request("POST", base, "/admin/schema", body=schema)
        except Exception as exc:
            print(f"[WARN] Google Form schema POST failed: {exc}")
    injected = 0
    if isinstance(submissions, list):
        for entry in submissions:
            if not isinstance(entry, dict):
                continue
            try:
                _http_request("POST", base, "/admin/inject-submission", body=entry)
                injected += 1
            except Exception:
                continue
        print(f"Google Form seeded with {injected} submission(s).")


def _seed_snowflake(services: Dict[str, Dict[str, str]]) -> None:
    if not SNOWFLAKE_SQL.exists():
        return
    base = (services.get("snowflake") or {}).get("admin_base_url") or ""
    if not base:
        print("[WARN] Snowflake admin sidecar URL unavailable; skipping seed.")
        return
    if not _wait_for_health(base):
        print("[WARN] Snowflake admin sidecar not ready; skipping seed.")
        return
    try:
        _http_request(
            "POST", base, "/admin/seed",
            body={"sql": SNOWFLAKE_SQL.read_text(), "reset": True},
            timeout=60,
        )
        print("Snowflake DB seeded via HTTP.")
    except Exception as exc:
        print(f"[WARN] Snowflake seed failed: {exc}")
        _SEED_FAILURES.append('Snowflake' + f": {exc}")


def _task_uses_databricks() -> bool:
    if not CONFIG_FILE.exists() or yaml is None:
        return False
    try:
        cfg = yaml.safe_load(CONFIG_FILE.read_text()) or {}
    except Exception:
        return False
    for server in (cfg.get("Agent") or {}).get("mcp_servers") or []:
        if not isinstance(server, dict):
            continue
        name = str(server.get("name", "")).strip().lower()
        if name == "databricks" and server.get("enabled", True):
            return True
    return False


def _seed_databricks(services: Dict[str, Dict[str, str]]) -> None:
    if not (_task_uses_databricks() and DATABRICKS_SQL.exists()):
        return
    base = (services.get("databricks") or {}).get("admin_base_url") or ""
    if not base:
        print("[WARN] Databricks admin sidecar URL unavailable; skipping seed.")
        return
    if not _wait_for_health(base):
        print("[WARN] Databricks admin sidecar not ready; skipping seed.")
        return
    try:
        _http_request(
            "POST", base, "/admin/seed",
            body={"sql": DATABRICKS_SQL.read_text(), "reset": True},
            timeout=60,
        )
        print("Databricks DB seeded via HTTP.")
    except Exception as exc:
        print(f"[WARN] Databricks seed failed: {exc}")
        _SEED_FAILURES.append('Databricks' + f": {exc}")


# ---------------------------------------------------------------------------
# ─── Salesforce (SuiteCRM 7) seeding via the V8 JSON:API ──────────────────────────────────────
# The exported salesforce_init.json comes in several generator shapes (plain lists, `records`
# dict, join tables, `relationships`); records are created through the same REST API the
# salesforce MCP server uses, unknown/custom fields are folded into `description`.

SF_CLIENT_ID = "17817554-086b-83d1-bf9d-69026221f529"
SF_CLIENT_SECRET = "mcp-secret-123"
_JSONAPI = "application/vnd.api+json"

# init-json key -> SuiteCRM module
_LIST_MODULES = {
    "accounts": "Accounts", "contacts": "Contacts", "cases": "Cases", "notes": "Notes",
    "leads": "Leads", "opportunities": "Opportunities", "tasks": "Tasks", "calls": "Calls",
    "campaigns": "Campaigns", "meetings": "Meetings", "knowledge_base": "AOK_KnowledgeBase",
}
_CREATE_ORDER = ["Users", "Accounts", "Contacts", "Leads", "Opportunities", "Cases", "Campaigns",
                 "AOK_KnowledgeBase", "Notes", "Tasks", "Calls", "Meetings"]
# never sent as attributes (managed by the CRM or meaningless to it)
_SKIP_FIELDS = {"id", "deleted", "date_entered", "date_modified", "created_by", "modified_user_id",
                "assigned_user_name", "assigned_user_email", "assigned_user_id", "access_token",
                "account_name", "account_id", "contact_name", "contact_id", "contact_email",
                "parent_name", "parent_id", "parent_type", "parent_case_number", "parent_account_name",
                "parent_contact_email", "full_name", "name" if False else "__never__", "owner_name",
                "linked_case_number", "case_number", "email", "campaign_id"}


class _SFClient:
    def __init__(self, base_url: str, timeout: float = 60.0):
        p = urllib.parse.urlparse(base_url)
        self.host, self.port = p.hostname or "127.0.0.1", p.port or 80
        self.timeout = timeout
        self.token = self._token()
        self._fields: Dict[str, set] = {}

    def _raw(self, method: str, path: str, body: Optional[bytes], headers: Dict[str, str]) -> Tuple[int, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse(); data = resp.read(); conn.close()
        text = data.decode(errors="replace") if data else ""
        try:
            return resp.status, (json.loads(text) if text.strip() else {})
        except Exception:
            # SuiteCRM sometimes prefixes PHP notices; salvage the first {"data": {... "id": ...}} block
            m = re.search(r'"id"\s*:\s*"([0-9a-f-]{36})"', text)
            return resp.status, ({"data": {"id": m.group(1)}, "raw": text[:300]} if m else {"raw": text[:300]})

    def _token(self) -> str:
        body = urllib.parse.urlencode({"grant_type": "client_credentials", "client_id": SF_CLIENT_ID,
                                       "client_secret": SF_CLIENT_SECRET}).encode()
        st, js = self._raw("POST", "/Api/access_token", body,
                           {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
        if st != 200 or not js.get("access_token"):
            raise RuntimeError(f"salesforce token failed: {st} {js}")
        return js["access_token"]

    def api(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Tuple[int, Any]:
        headers = {"Authorization": f"Bearer {self.token}", "Accept": _JSONAPI}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode(); headers["Content-Type"] = _JSONAPI
        return self._raw(method, path, payload, headers)

    def fields(self, module: str) -> set:
        if module not in self._fields:
            st, js = self.api("GET", f"/Api/V8/meta/fields/{module}")
            attrs = (js.get("data") or {}).get("attributes") or {} if isinstance(js, dict) else {}
            self._fields[module] = set(attrs.keys()) if attrs else set()
        return self._fields[module]

    def create(self, module: str, attributes: Dict[str, Any], rec_id: Optional[str] = None) -> Optional[str]:
        data: Dict[str, Any] = {"type": module, "attributes": attributes}
        if rec_id:
            data["id"] = rec_id
        st, js = self.api("POST", "/Api/V8/module", {"data": data})
        if st in (200, 201) and isinstance(js, dict) and (js.get("data") or {}).get("id"):
            return js["data"]["id"]
        if rec_id:  # retry without a client-chosen id
            data.pop("id", None)
            st, js = self.api("POST", "/Api/V8/module", {"data": data})
            if st in (200, 201) and isinstance(js, dict) and (js.get("data") or {}).get("id"):
                return js["data"]["id"]
        print(f"[WARN] salesforce create {module} failed: {st} {str(js)[:200]}")
        return None

    def relate(self, module: str, rec_id: str, link: str, other_module: str, other_id: str) -> bool:
        st, js = self.api("POST", f"/Api/V8/module/{module}/{rec_id}/relationships",
                          {"data": {"type": other_module, "id": other_id}})
        if st in (200, 201):
            return True
        st, js = self.api("POST", f"/Api/V8/module/{module}/{rec_id}/relationships/{link}",
                          {"data": {"type": other_module, "id": other_id}})
        return st in (200, 201)


def _s(v: Any) -> str:
    return "" if v is None else str(v)


def _norm(v: str) -> str:
    return re.sub(r"\s+", " ", _s(v)).strip().lower()


def _collect(init: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Return {module: [record, ...]} from any of the known init shapes."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for key, module in _LIST_MODULES.items():
        v = init.get(key)
        if isinstance(v, list):
            out.setdefault(module, []).extend(r for r in v if isinstance(r, dict))
    recs = init.get("records")
    if isinstance(recs, dict):
        for module, lst in recs.items():
            if isinstance(lst, list) and module in _CREATE_ORDER:
                out.setdefault(module, []).extend(r for r in lst if isinstance(r, dict))
    users = init.get("users")
    if isinstance(users, list):
        out["Users"] = [u for u in users if isinstance(u, dict)]
    return out


def _fold_unknown(module_fields: set, rec: Dict[str, Any]) -> Dict[str, Any]:
    """Split a record into (valid attributes) with unknown scalar fields folded into description."""
    attrs: Dict[str, Any] = {}
    extra: List[str] = []
    for k, v in rec.items():
        if k in _SKIP_FIELDS or v in (None, "", [], {}):
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False)
        if module_fields and k in module_fields:
            attrs[k] = v
        elif not module_fields and not k.endswith("_c"):
            attrs[k] = v
        else:
            extra.append(f"{k}: {v}")
    if extra:
        desc = _s(attrs.get("description"))
        attrs["description"] = (desc + "\n\n" if desc else "") + "Additional fields:\n" + "\n".join(extra)
    return attrs


def seed_salesforce(base_url: str, init: Dict[str, Any], verbose: bool = True) -> Dict[str, int]:
    cli = _SFClient(base_url)
    groups = _collect(init)
    idmap: Dict[str, str] = {}            # original id -> created id (any module)
    by_name: Dict[Tuple[str, str], str] = {}   # (module, normalised name) -> created id
    users_by_name: Dict[str, str] = {}   # user_name / full name / email -> created id
    counts: Dict[str, int] = {}

    def resolve(module: str, rec: Dict[str, Any], id_keys: List[str], name_keys: List[str]) -> Optional[str]:
        for k in id_keys:
            v = _s(rec.get(k))
            if v and v in idmap:
                return idmap[v]
        for k in name_keys:
            v = _norm(rec.get(k))
            if v and (module, v) in by_name:
                return by_name[(module, v)]
        return None

    # 1) users (best effort; SuiteCRM may refuse — assignment is then skipped)
    for u in groups.get("Users", []):
        uname = _s(u.get("user_name") or u.get("email1") or u.get("email") or "").split("@")[0]
        if not uname:
            continue
        attrs = {"user_name": uname, "first_name": _s(u.get("first_name")), "last_name": _s(u.get("last_name") or u.get("name")),
                 "status": "Active", "title": _s(u.get("title")), "department": _s(u.get("department"))}
        email = _s(u.get("email1") or u.get("email"))
        if email:
            attrs["email1"] = email
        uid = cli.create("Users", {k: v for k, v in attrs.items() if v}, rec_id=_s(u.get("id")) or None)
        if uid:
            counts["Users"] = counts.get("Users", 0) + 1
            for key in (uname, email, f"{attrs['first_name']} {attrs['last_name']}".strip(), _s(u.get("id"))):
                if key:
                    users_by_name[_norm(key)] = uid
            if u.get("id"):
                idmap[_s(u["id"])] = uid

    def assignee(rec: Dict[str, Any]) -> Optional[str]:
        for k in ("assigned_user_id", "assigned_user_name", "assigned_user_email", "owner_name", "assignee_name"):
            v = rec.get(k)
            if v and _s(v) in idmap:
                return idmap[_s(v)]
            if v and _norm(v) in users_by_name:
                return users_by_name[_norm(v)]
        return None

    # 2) main modules in dependency order
    for module in _CREATE_ORDER:
        if module == "Users":
            continue
        for rec in groups.get(module, []):
            fields = cli.fields(module)
            attrs = _fold_unknown(fields, rec)
            # name fallbacks
            if module in ("Contacts", "Leads") and not attrs.get("last_name"):
                attrs["last_name"] = _s(rec.get("name") or rec.get("full_name") or "Unknown")
            if module not in ("Contacts", "Leads") and not attrs.get("name"):
                attrs["name"] = _s(rec.get("name") or rec.get("subject") or rec.get("title") or module[:-1])
            # references that the CRM stores as ids
            acc = resolve("Accounts", rec, ["account_id"], ["account_name", "parent_account_name"])
            if acc and module in ("Contacts", "Cases", "Opportunities", "Leads") and "account_id" in fields:
                attrs["account_id"] = acc
            con = resolve("Contacts", rec, ["contact_id"], ["contact_name", "parent_contact_email"])
            if con and "contact_id" in fields and module in ("Notes", "Tasks", "Calls", "Meetings"):
                attrs["contact_id"] = con
            if module in ("Notes", "Tasks", "Calls", "Meetings"):
                ptype = _s(rec.get("parent_type")) or ("Cases" if rec.get("parent_case_number") else ("Accounts" if acc else ""))
                pid = None
                if ptype:
                    pid = resolve(ptype, rec, ["parent_id"], ["parent_name", "parent_case_number", "parent_account_name", "parent_contact_email"])
                if not pid and ptype == "Cases" and rec.get("parent_case_number"):
                    pid = by_name.get(("Cases", _norm(rec.get("parent_case_number"))))
                if pid:
                    attrs["parent_type"], attrs["parent_id"] = ptype, pid
                elif ptype and rec.get("parent_name"):
                    attrs["description"] = _s(attrs.get("description")) + f"\n\nRelated {ptype[:-1]}: {rec.get('parent_name')}"
            if module == "Cases" and rec.get("case_number") and not _s(rec.get("case_number")).isdigit():
                attrs["description"] = f"Case reference: {rec['case_number']}\n\n" + _s(attrs.get("description"))
            a = assignee(rec)
            if a:
                attrs["assigned_user_id"] = a
            new_id = cli.create(module, attrs, rec_id=_s(rec.get("id")) or None)
            if not new_id:
                continue
            counts[module] = counts.get(module, 0) + 1
            if rec.get("id"):
                idmap[_s(rec["id"])] = new_id
            for nk in ("name", "full_name", "case_number", "email1", "subject", "title"):
                if rec.get(nk):
                    by_name.setdefault((module, _norm(rec[nk])), new_id)
            if module in ("Contacts", "Leads"):
                by_name.setdefault((module, _norm(f"{_s(rec.get('first_name'))} {_s(rec.get('last_name'))}")), new_id)
            # explicit many-to-many links
            if module == "Contacts" and acc:
                cli.relate("Contacts", new_id, "accounts", "Accounts", acc)
            if module == "Cases":
                if acc:
                    cli.relate("Cases", new_id, "accounts", "Accounts", acc)
                if con:
                    cli.relate("Cases", new_id, "contacts", "Contacts", con)
            if module == "Opportunities" and acc:
                cli.relate("Opportunities", new_id, "accounts", "Accounts", acc)

    # 3) explicit relationship tables
    def link(m1: str, i1: str, m2: str, i2: str) -> None:
        a, b = idmap.get(_s(i1), _s(i1)), idmap.get(_s(i2), _s(i2))
        if a and b:
            ok = cli.relate(m1, a, m2.lower(), m2, b)
            counts["links"] = counts.get("links", 0) + int(ok)
    for j in init.get("accounts_contacts") or []:
        if isinstance(j, dict): link("Accounts", j.get("account_id"), "Contacts", j.get("contact_id"))
    for j in init.get("accounts_cases") or []:
        if isinstance(j, dict): link("Accounts", j.get("account_id"), "Cases", j.get("case_id"))
    for j in init.get("accounts_opportunities") or []:
        if isinstance(j, dict): link("Accounts", j.get("account_id"), "Opportunities", j.get("opportunity_id"))
    for r in init.get("relationships") or []:
        if not isinstance(r, dict):
            continue
        m1 = r.get("module_a") or r.get("module1") or r.get("module"); i1 = r.get("id_a") or r.get("id1") or r.get("record_id")
        m2 = r.get("module_b") or r.get("module2"); i2 = r.get("id_b") or r.get("id2") or r.get("related_id")
        ids2 = r.get("related_ids") if isinstance(r.get("related_ids"), list) else ([i2] if i2 else [])
        if not m2:  # infer from link field name
            lf = _s(r.get("link") or r.get("link_field") or r.get("relationship")); m2 = {"contacts": "Contacts", "accounts": "Accounts", "cases": "Cases", "notes": "Notes", "opportunities": "Opportunities"}.get(lf.split("_")[-1], "")
        if m1 and i1 and m2:
            for x in ids2:
                link(m1, i1, m2, x)
    if verbose:
        print(f"Salesforce sandbox seeded via V8 API: {counts}")
    return counts


def _seed_salesforce(services: Dict[str, Dict[str, str]]) -> None:
    if not SALESFORCE_INIT_FILE.exists():
        return
    base = (services.get("salesforce") or {}).get("api_base_url") or ""
    if not base:
        return
    try:
        init = _read_json(SALESFORCE_INIT_FILE)
    except Exception as exc:
        print(f"[WARN] Failed to parse {SALESFORCE_INIT_FILE.name}: {exc}")
        return
    last: Optional[BaseException] = None
    for _attempt in range(20):  # SuiteCRM can take a while to hand out its first token after boot
        try:
            seed_salesforce(base, init)
            return
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(5)
    print(f"[WARN] Salesforce seed failed: {last}")
    _SEED_FAILURES.append('Salesforce' + f": {last}")


# ─── Travel sandboxes (expedia / enterprise / booking): direct Postgres load ───────────────────
# These sandboxes only seed from static files at container start and expose no seed endpoint,
# but the exported <env>_init.json keys are exactly their table names, so rows are loaded straight
# into the pool's Postgres through `docker exec <pg> psql`. Runs a TRUNCATE ... RESTART IDENTITY
# CASCADE first because the executor has no reset endpoint for these environments.
_TRAVEL_TABLES = {
    "expedia":    ["users", "destinations", "properties", "rooms", "rates", "promo_codes", "bookings", "recent_searches", "left_off_cards"],
    "enterprise": ["users", "locations", "vehicle_classes", "rates", "promo_codes", "bookings", "recent_searches"],
    "booking":    ["users", "destinations", "properties", "rooms", "rates", "promo_codes", "bookings", "recent_searches", "wishlists"],
}


def _pg_literal(v: Any, udt: str) -> str:
    if v is None:
        return "NULL"
    if udt in ("_text", "_varchar"):
        items = v if isinstance(v, list) else [v]
        return "ARRAY[" + ",".join("'" + str(x).replace("'", "''") + "'" for x in items) + "]::text[]"
    if udt in ("jsonb", "json"):
        return "'" + json.dumps(v, ensure_ascii=False).replace("'", "''") + "'::" + udt
    if udt == "bool":
        return "TRUE" if (v is True or str(v).lower() in ("true", "1", "yes", "t")) else "FALSE"
    if isinstance(v, (dict, list)):
        v = json.dumps(v, ensure_ascii=False)
    return "'" + str(v).replace("'", "''") + "'"


def _seed_travel_pg(env: str) -> None:
    init_file = METADATA_DIR / f"{env}_init.json"
    if not init_file.exists():
        return
    try:
        init = _read_json(init_file)
    except Exception as exc:
        print(f"[WARN] Failed to parse {init_file.name}: {exc}")
        return
    up = env.upper()
    project = os.getenv(f"{up}_PROJECT_NAME") or env
    pg_port = os.getenv(f"{up}_PG_PORT")
    container = f"{project}-{env}-pg-1"
    db, user = f"{env}_sandbox", "sandbox"
    psql = ["docker", "exec", "-i", container, "psql", "-v", "ON_ERROR_STOP=1", "-U", user, "-d", db, "-At", "-F", "\t"]
    if pg_port:
        psql += ["-p", str(pg_port)]

    def run_sql(sql: str, timeout: int = 180) -> str:
        res = subprocess.run(psql, input=sql.encode("utf-8"), capture_output=True, timeout=timeout)
        if res.returncode != 0:
            raise RuntimeError(f"psql failed ({res.returncode}): {res.stderr.decode(errors='replace')[:400]}")
        return res.stdout.decode(errors="replace")

    try:
        tables = [t for t in _TRAVEL_TABLES.get(env, []) if isinstance(init.get(t), list)]
        if not tables:
            print(f"[WARN] {env}: no seedable tables in {init_file.name}")
            return
        # column metadata for the tables we are about to fill
        meta: Dict[str, Dict[str, str]] = {}
        out = run_sql("SELECT table_name||E'\\t'||column_name||E'\\t'||udt_name||E'\\t'||COALESCE(character_maximum_length::text,'') "
                      "FROM information_schema.columns WHERE table_schema='public' AND table_name IN (" + ",".join("'" + t + "'" for t in tables) + ");")
        maxlen: Dict[str, Dict[str, int]] = {}
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) == 4:
                meta.setdefault(parts[0], {})[parts[1]] = parts[2]
                if parts[3].isdigit():
                    maxlen.setdefault(parts[0], {})[parts[1]] = int(parts[3])
        stmts = ["BEGIN;"]
        # The generator does not respect CHAR(n)/VARCHAR(n) limits (e.g. 8-char confirmation codes in a
        # CHAR(6) column). Widen such columns to TEXT rather than truncating task-referenced values.
        for t in tables:
            for rec in init[t]:
                if not isinstance(rec, dict):
                    continue
                for k, v in rec.items():
                    lim = maxlen.get(t, {}).get(k)
                    if lim and v is not None and len(str(v)) > lim:
                        stmts.append(f"ALTER TABLE {t} ALTER COLUMN {k} TYPE TEXT;")
                        maxlen[t].pop(k, None)
        stmts.append("TRUNCATE " + ", ".join(t for t in tables if t in meta) + " RESTART IDENTITY CASCADE;")
        counts: Dict[str, int] = {}
        for t in tables:
            cols = meta.get(t)
            if not cols:
                continue
            for rec in init[t]:
                if not isinstance(rec, dict):
                    continue
                keys = [k for k in rec.keys() if k in cols]
                if not keys:
                    continue
                stmts.append(f"INSERT INTO {t} (" + ",".join(keys) + ") VALUES (" +
                             ",".join(_pg_literal(rec[k], cols[k]) for k in keys) + ") ON CONFLICT DO NOTHING;")
                counts[t] = counts.get(t, 0) + 1
            if "id" in cols and cols["id"] in ("int4", "int8"):
                stmts.append(f"SELECT setval(pg_get_serial_sequence('{t}','id'), COALESCE((SELECT MAX(id) FROM {t}), 0) + 1, false);")
        stmts.append("COMMIT;")
        run_sql("\n".join(stmts))
        print(f"{env.capitalize()} sandbox seeded via psql: {counts}")
    except Exception as exc:
        print(f"[WARN] {env.capitalize()} seed failed: {exc}")
        _SEED_FAILURES.append(env.capitalize() + f": {exc}")


# Reset: prefer HTTP, fall back to `docker compose exec reset.sh`
# ---------------------------------------------------------------------------


def _project_args(env_name: str) -> List[str]:
    env_var = f"{env_name.upper().replace('-', '_')}_PROJECT_NAME"
    project_name = os.getenv(env_var, "")
    if project_name:
        return ["-p", project_name]
    base_project = os.getenv("COMPOSE_PROJECT_NAME", "")
    if base_project:
        return ["-p", f"{base_project}-{env_name}"]
    return []


def _exec_reset_sh_fallback(env_name: str, env_dir: Path, service: str) -> None:
    env_var = f"{env_name.upper().replace('-', '_')}_PROJECT_NAME"
    if not os.getenv(env_var):
        return
    compose = env_dir / "docker-compose.yml"
    if not compose.exists():
        compose = env_dir / "docker-compose.yaml"
    if not compose.exists():
        return
    cmd = [
        "docker", "compose", *_project_args(env_name),
        "-f", str(compose), "exec", "-T", service, "/reset.sh",
    ]
    try:
        print("$ " + " ".join(cmd))
        subprocess.run(cmd, cwd=env_dir, check=False)
    except Exception as exc:
        print(f"[WARN] Failed reset.sh for {env_name}: {exc}")


def _seed_whatsapp(services: Dict[str, Dict[str, str]]) -> None:
    """POST whatsapp_init.json (merged with contacts_init.json if present) to
    the whatsapp sandbox ``/api/v1/admin/seed`` endpoint.
    """
    if not (WHATSAPP_INIT_FILE.exists() or CONTACTS_INIT_FILE.exists()):
        return
    base = (services.get("whatsapp") or {}).get("api_base_url") or ""
    if not base:
        return

    payload: Dict[str, Any] = {"users": [], "contacts": [], "messages": []}
    seen_emails: set = set()
    seen_contact_keys: set = set()

    def _absorb(src: Dict[str, Any]) -> None:
        for u in src.get("users") or []:
            email = str(u.get("email") or "").strip().lower()
            if email and email not in seen_emails:
                seen_emails.add(email)
                payload["users"].append(u)
        for c in src.get("contacts") or []:
            key = (
                str(c.get("user_email") or c.get("owner_email") or "").lower(),
                str(c.get("first_name") or "").lower(),
                str(c.get("last_name") or "").lower(),
                str(c.get("phone") or "").lower(),
            )
            if key not in seen_contact_keys:
                seen_contact_keys.add(key)
                payload["contacts"].append(c)
        for m in src.get("messages") or []:
            payload["messages"].append(m)

    for f in (WHATSAPP_INIT_FILE, CONTACTS_INIT_FILE):
        if not f.exists():
            continue
        try:
            _absorb(_read_json(f))
        except Exception as exc:
            print(f"[WARN] Failed to parse {f.name}: {exc}")

    if not any(payload.values()):
        return

    try:
        _http_request("POST", base, "/api/v1/admin/seed", body=payload)
        print(
            f"WhatsApp seeded: {len(payload['users'])} user(s), "
            f"{len(payload['contacts'])} contact(s), "
            f"{len(payload['messages'])} message(s)."
        )
    except Exception as exc:
        print(f"[WARN] WhatsApp seed failed: {exc}")
        _SEED_FAILURES.append('WhatsApp' + f": {exc}")


def _seed_googledocs(services: Dict[str, Dict[str, str]]) -> None:
    """POST googledocs_init.json to the googledocs sandbox if it exists.

    The google-docs API exposes ``/api/v1/seed`` which accepts either an
    ``{"data": {...}}`` or ``{"json_path": "..."}`` payload.  We send the
    task's init JSON inline under ``data``.
    """
    if not GOOGLEDOCS_INIT_FILE.exists():
        return
    base = (services.get("googledocs") or {}).get("api_base_url") or ""
    if not base:
        return
    try:
        payload = _read_json(GOOGLEDOCS_INIT_FILE)
    except Exception as exc:
        print(f"[WARN] Failed to parse {GOOGLEDOCS_INIT_FILE.name}: {exc}")
        return

    # ─── DEBUG INSTRUMENTATION ─────────────────────────────────────────────
    print(f"[DEBUG-GD] base_url={base}", flush=True)
    print(f"[DEBUG-GD] payload users={len(payload.get('users', []))} "
          f"docs={len(payload.get('documents', []))}", flush=True)
    primary_token = None
    for u in (payload.get("users") or []):
        if isinstance(u, dict) and (u.get("access_token", "") or "").startswith("tok_googledocs_"):
            primary_token = u.get("access_token")
            print(f"[DEBUG-GD] primary user={u.get('email')}  "
                  f"token={primary_token}", flush=True)
            break
    # ─────────────────────────────────────────────────────────────────────────

    # Switch to reset_first=True so the seed call atomically clears+inserts.
    # The previous separate /api/v1/reset call had a race where users from
    # the previous task's docker pool could remain in the DB and the UNIQUE
    # constraint on access_token would silently make this seed's UPDATE a
    # no-op for the new token.
    try:
        resp = _http_request(
            "POST",
            base,
            "/api/v1/seed",
            body={"data": payload, "reset_first": True},
        )
        print(f"[DEBUG-GD] seed response: {resp}", flush=True)
    except Exception as exc:
        print(f"[WARN] Google Docs seed failed: {exc}", flush=True)
        _SEED_FAILURES.append('Google Docs' + f": {exc}")
        return

    # Verify by hitting /tools/call with the primary token. If 401, we know
    # the token wasn't registered.
    if primary_token:
        try:
            ver = _http_request(
                "POST",
                base,
                "/tools/call",
                body={"name": "search_documents", "arguments": {"query": "", "limit": 1, "access_token": primary_token}},
            )
            ok = isinstance(ver, dict) and "result" in ver
            print(f"[DEBUG-GD] verify token: {'OK' if ok else 'FAIL'}  resp={ver}", flush=True)
        except Exception as exc:
            print(f"[DEBUG-GD] verify token: EXCEPTION  {exc}", flush=True)

    print("Google Docs sandbox seeded.", flush=True)


def _seed_googledrive(services: Dict[str, Dict[str, str]]) -> None:
    """POST googledrive_init.json to the googledrive sandbox if it exists."""
    if not GOOGLEDRIVE_INIT_FILE.exists():
        return
    base = (services.get("googledrive") or {}).get("api_base_url") or ""
    if not base:
        return
    try:
        payload = _read_json(GOOGLEDRIVE_INIT_FILE)
    except Exception as exc:
        print(f"[WARN] Failed to parse {GOOGLEDRIVE_INIT_FILE.name}: {exc}")
        return

    print(
        f"[DEBUG-GDRIVE] base_url={base} users={len(payload.get('users', []))} items={len(payload.get('items', []))}",
        flush=True,
    )
    primary_token = None
    for u in (payload.get("users") or []):
        token = (u.get("access_token") or "").strip()
        if isinstance(u, dict) and token.startswith("tok_googledrive_"):
            primary_token = token
            print(
                f"[DEBUG-GDRIVE] primary user={u.get('email')} token={primary_token}",
                flush=True,
            )
            break

    try:
        resp = _http_request(
            "POST",
            base,
            "/api/v1/seed",
            body={"data": payload, "reset_first": True},
        )
        print(f"[DEBUG-GDRIVE] seed response: {resp}", flush=True)
    except Exception as exc:
        print(f"[WARN] Google Drive seed failed: {exc}", flush=True)
        _SEED_FAILURES.append('Google Drive' + f": {exc}")
        return

    if primary_token:
        try:
            ver = _http_request(
                "POST",
                base,
                "/tools/call",
                body={"name": "list_items", "arguments": {"limit": 1, "access_token": primary_token}},
            )
            ok = isinstance(ver, dict) and "result" in ver
            print(f"[DEBUG-GDRIVE] verify token: {'OK' if ok else 'FAIL'} resp={ver}", flush=True)
        except Exception as exc:
            print(f"[DEBUG-GDRIVE] verify token: EXCEPTION {exc}", flush=True)

    print("Google Drive sandbox seeded.", flush=True)


_RESET_ENDPOINTS: List[tuple] = [
    ("gmail", "user_service_base_url", "/api/v1/admin/reset", EMAIL_ENV, "user-service"),
    ("slack", "api_base_url", "/api/v1/admin.reset", SLACK_ENV, "slack-api"),
    ("calendar", "api_base_url", "/api/v1/admin/reset", CALENDAR_ENV, "calendar-api"),
    ("zoom", "api_base_url", "/api/v1/reset", ZOOM_ENV, "zoom-api"),
    ("paypal", "api_base_url", "/api/v1/admin/reset", PAYPAL_ENV, "paypal-api"),
    ("atlassian", "api_base_url", "/api/admin/reset", ATLASSIAN_ENV, "atlassian-api"),
    ("google-form", "api_base_url", "/api/v1/reset", FORM_ENV, "form-api"),
    ("snowflake", "admin_base_url", "/admin/reset", SNOWFLAKE_ENV, None),
    ("databricks", "admin_base_url", "/admin/reset", DATABRICKS_ENV, None),
    ("googledocs", "api_base_url", "/api/v1/reset", GOOGLEDOCS_ENV, None),
    ("googledrive", "api_base_url", "/api/v1/reset", GOOGLEDRIVE_ENV, None),
    ("whatsapp", "api_base_url", "/api/v1/reset", WHATSAPP_ENV, "whatsapp-api"),
]


def _reset_all(services: Dict[str, Dict[str, str]]) -> None:
    enabled_envs = _enabled_env_names()
    for env_name, url_key, path, env_dir, service in _RESET_ENDPOINTS:
        if env_name not in enabled_envs:
            continue
        base = (services.get(env_name) or {}).get(url_key) or ""
        if not base:
            print(f"[WARN] {env_name} reset skipped: missing base URL.")
            continue
        if not _wait_for_health(base, retries=90, delay=1.0):
            if service is not None:
                print(
                    f"[INFO] {env_name} reset skipped: service did not become healthy; "
                    "trying docker exec fallback."
                )
                _exec_reset_sh_fallback(env_name, env_dir, service)
            else:
                print(f"[WARN] {env_name} reset skipped: service did not become healthy.")
            continue
        did_http = False
        try:
            _http_request("POST", base, path, body={}, retries=20, retry_delay=1.0)
            did_http = True
            print(f"{env_name} sandbox reset via HTTP.")
        except Exception as exc:
            print(f"[INFO] {env_name} HTTP reset failed ({exc}); trying docker exec fallback.")
        if not did_http and service is not None:
            _exec_reset_sh_fallback(env_name, env_dir, service)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def main(reset_only: bool = False, seed_only: bool = False) -> None:
    services = _services()
    enabled_envs = _enabled_env_names()

    if not seed_only:
        _reset_all(services)

    if reset_only:
        print("Reset complete.")
        return

    if "gmail" in enabled_envs:
        _seed_gmail(services)
    if "slack" in enabled_envs:
        _seed_slack(services)
    if "calendar" in enabled_envs:
        _seed_calendar(services)
    if "zoom" in enabled_envs:
        _seed_zoom(services)
    if "paypal" in enabled_envs:
        _seed_paypal(services)
    if "atlassian" in enabled_envs:
        _seed_atlassian(services)
    if "google-form" in enabled_envs:
        _seed_google_form(services)
    if "snowflake" in enabled_envs:
        _seed_snowflake(services)
    if "databricks" in enabled_envs:
        _seed_databricks(services)
    if "googledocs" in enabled_envs:
        _seed_googledocs(services)
    if "googledrive" in enabled_envs:
        _seed_googledrive(services)
    if "whatsapp" in enabled_envs:
        _seed_whatsapp(services)
    if "salesforce" in enabled_envs:
        _seed_salesforce(services)
    for _travel_env in ("expedia", "enterprise", "booking"):
        if _travel_env in enabled_envs:
            _seed_travel_pg(_travel_env)

    if _SEED_FAILURES:
        print(f"[ERROR] {len(_SEED_FAILURES)} environment seed(s) FAILED: {_SEED_FAILURES}", flush=True)
        raise SystemExit(1)
    print("Seeding complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset-only", action="store_true")
    parser.add_argument("--seed-only", action="store_true")
    args = parser.parse_args()
    main(reset_only=args.reset_only, seed_only=args.seed_only)
