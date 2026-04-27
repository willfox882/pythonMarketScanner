"""SMTP email client with env-var secret handling and retries."""
from __future__ import annotations
import logging
import os
import smtplib
import time
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


class EmailClient:
    """Sends HTML email with optional CSV attachment. Creds via env vars."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.enabled = bool(cfg.get("enabled", True))
        self.host = cfg.get("smtp_host", "smtp.gmail.com")
        self.port = int(cfg.get("smtp_port", 465))
        self.recipient = cfg["recipient"]
        self.retries = int(cfg.get("retries", 3))
        self.backoff_base = float(cfg.get("backoff_base", 2.0))

        self.sender = os.environ.get(cfg.get("sender_env", "SMTP_USERNAME"))
        self.password = os.environ.get(cfg.get("password_env", "SMTP_PASSWORD"))
        if (not self.sender or not self.password) and cfg.get("allow_config_secrets"):
            self.sender = self.sender or cfg.get("sender_fallback")
            self.password = self.password or cfg.get("password_fallback")
            if self.sender and self.password:
                log.warning("email using config fallback creds — consider env vars")

    def send(self, subject: str, html_body: str,
             attachment_path: Optional[Path] = None) -> bool:
        if not self.enabled:
            log.info("email disabled in config")
            return False
        if not self.sender or not self.password:
            log.error("email credentials missing — skipping send")
            return False

        msg = MIMEMultipart("mixed")
        msg["Subject"] = subject
        msg["From"] = self.sender
        msg["To"] = self.recipient
        alt = MIMEMultipart("alternative")
        alt.attach(MIMEText("HTML email — please view in an HTML client.", "plain"))
        alt.attach(MIMEText(html_body, "html"))
        msg.attach(alt)

        if attachment_path and attachment_path.exists():
            with open(attachment_path, "rb") as f:
                part = MIMEApplication(f.read(), Name=attachment_path.name)
            part["Content-Disposition"] = f'attachment; filename="{attachment_path.name}"'
            msg.attach(part)

        last_err = None
        for attempt in range(self.retries):
            try:
                with smtplib.SMTP_SSL(self.host, self.port, timeout=30) as s:
                    s.login(self.sender, self.password)
                    s.sendmail(self.sender, [self.recipient], msg.as_string())
                log.info("email sent to %s", self.recipient)
                return True
            except Exception as e:
                last_err = e
                log.warning("email attempt %d/%d failed: %s", attempt + 1, self.retries, e)
                time.sleep(self.backoff_base ** attempt)
        log.error("email failed permanently: %s", last_err)
        return False
