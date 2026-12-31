"""
Customers, conversations and requests, in SQLite.

This is the only place where an action can happen. The language model has no
access to it: requests are created by the workflow and decided by a supervisor.
"""

import hashlib
import secrets
import sqlite3
import threading
from datetime import date, datetime, timezone

from app.policy import Assessment, Customer, days_ago

_SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id TEXT PRIMARY KEY, name TEXT, plan TEXT, billing TEXT, price REAL,
    started_on TEXT, renewed_on TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, token_hash TEXT NOT NULL, customer_id TEXT NOT NULL REFERENCES customers(id)
);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id),
    action TEXT NOT NULL, message TEXT NOT NULL, within_policy INTEGER, explanation TEXT NOT NULL,
    amount REAL NOT NULL, status TEXT NOT NULL DEFAULT 'pending', note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL, decided_at TEXT
);
-- One open request of each kind per conversation.
CREATE UNIQUE INDEX IF NOT EXISTS one_open ON requests(conversation_id, action) WHERE status = 'pending';
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, path: str, today: date | None = None):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)
            self._seed(today or date.today())

    def _seed(self, today: date) -> None:
        """Fictional customers, dated so that each refund rule can be tried."""
        rows = [
            ("asha", "Asha Rao", "Basic", "monthly", 19, 5, 5),
            ("dev", "Dev Menon", "Professional", "annual", 490, 380, 15),
            ("mira", "Mira Shah", "Professional", "monthly", 49, 200, 20),
            ("kabir", "Kabir Sethi", "Enterprise", "annual", 1990, 150, 150),
        ]
        for id_, name, plan, billing, price, started, renewed in rows:
            self._db.execute(
                "INSERT OR IGNORE INTO customers VALUES (?,?,?,?,?,?,?,'active')",
                (id_, name, plan, billing, price, str(days_ago(started, today)), str(days_ago(renewed, today))),
            )

    def _one(self, sql: str, *args) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    def _all(self, sql: str, *args) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    # -- customers and conversations -------------------------------------------

    @staticmethod
    def _customer(row: sqlite3.Row) -> Customer:
        dates = {k: date.fromisoformat(row[k]) for k in ("started_on", "renewed_on")}
        return Customer(**{**dict(row), **dates})

    def customers(self) -> list[Customer]:
        return [self._customer(r) for r in self._all("SELECT * FROM customers ORDER BY name")]

    def start_conversation(self, customer_id: str) -> tuple[str, str]:
        """Return a new conversation id and the secret token needed to use it."""
        if not self._one("SELECT 1 FROM customers WHERE id = ?", customer_id):
            raise KeyError(customer_id)
        conversation_id, token = secrets.token_hex(8), secrets.token_urlsafe(24)
        with self._lock, self._db:
            self._db.execute("INSERT INTO conversations VALUES (?,?,?)", (conversation_id, _hash(token), customer_id))
        return conversation_id, token

    def owns(self, conversation_id: str, token: str) -> bool:
        row = self._one("SELECT token_hash FROM conversations WHERE id = ?", conversation_id)
        return bool(row) and secrets.compare_digest(row["token_hash"], _hash(token))

    def customer_for(self, conversation_id: str) -> Customer:
        return self._customer(
            self._one(
                "SELECT c.* FROM customers c JOIN conversations v ON v.customer_id = c.id WHERE v.id = ?",
                conversation_id,
            )
        )

    # -- requests ----------------------------------------------------------------

    def open_request(self, conversation_id: str, action: str, message: str, a: Assessment) -> bool:
        """Record a request. Returns False if the same one is already open."""
        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO requests (conversation_id, action, message, within_policy, explanation, amount, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (conversation_id, action, message, a.within_policy, a.explanation, a.amount, _now()),
            )
            return cursor.rowcount == 1

    def requests(self, conversation_id: str | None = None, status: str | None = None) -> list[dict]:
        rows = self._all(
            "SELECT r.*, c.name AS customer, c.plan, c.billing FROM requests r"
            " JOIN conversations v ON v.id = r.conversation_id JOIN customers c ON c.id = v.customer_id"
            " WHERE (?1 IS NULL OR r.conversation_id = ?1) AND (?2 IS NULL OR r.status = ?2) ORDER BY r.id",
            conversation_id,
            status,
        )
        return [{**dict(r), "within_policy": None if r["within_policy"] is None else bool(r["within_policy"])} for r in rows]

    def decide(self, request_id: int, approved: bool, note: str) -> dict | None:
        """Apply a supervisor's decision once. Returns None if it is not pending."""
        with self._lock, self._db:
            changed = self._db.execute(
                "UPDATE requests SET status = ?, note = ?, decided_at = ? WHERE id = ? AND status = 'pending'",
                ("approved" if approved else "rejected", note, _now(), request_id),
            ).rowcount
            if not changed:
                return None
            request = next(r for r in self.requests() if r["id"] == request_id)
            new_status = {"cancel": "cancelling", "close_account": "closed"}.get(request["action"])
            if approved and new_status:
                self._db.execute(
                    "UPDATE customers SET status = ? WHERE id = (SELECT customer_id FROM conversations WHERE id = ?)",
                    (new_status, request["conversation_id"]),
                )
            return request
