"""可选的 PostgreSQL 实验库。每次实验只操作自己创建的临时库。"""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator

from ..store import SCHEMA_SQL, TICKETS_VIEW


@contextmanager
def temporary_postgres() -> Iterator[dict[str, Any]]:
    """启动一个使用随机凭证的回环数据库，实验结束后关闭。

    Yields
    ------
    dict
        仅供当前实验进程持有的连接参数。
    """
    extra = Path(__file__).resolve().parents[2] / ".deps" / "toolflow_lab"
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.append(str(extra))
    try:
        import pgserver
        import psycopg  # noqa: F401
    except ImportError as error:
        raise RuntimeError("请先安装 requirements-lab.txt 中的可选依赖") from error

    with TemporaryDirectory(prefix="toolflow-pg-") as folder:
        base = Path(folder)
        data = base / "database"
        log = base / "postgres.log"
        secret = secrets.token_urlsafe(24)
        password = base / "password"
        password.write_text(secret, encoding="ascii")
        password.chmod(0o600)
        installation = Path(pgserver.__file__).parent / "pginstall"
        # Windows 上 initdb 会把本地代码页的安装路径当作 UTF-8 读取。
        if os.name == "nt" and not str(installation).isascii():
            installation = Path(shutil.copytree(installation, base / "pginstall"))

        def run(binary: str, *args: str) -> None:
            program = binary + (".exe" if os.name == "nt" else "")
            with log.open("ab") as out:
                result = subprocess.run(
                    [str(installation / "bin" / program), "-D", str(data), *args],
                    cwd=base,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    timeout=70,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    check=False,
                )
            if result.returncode:
                raise RuntimeError(
                    log.read_text(encoding="utf-8", errors="replace")[-1500:]
                )

        run(
            "initdb",
            "-U",
            "postgres",
            "--auth=scram-sha-256",
            "--no-locale",
            "--encoding=UTF8",
            f"--pwfile={password}",
        )
        password.unlink()
        host = "127.0.0.1"
        with socket.socket() as sock:
            sock.bind((host, 0))
            port = sock.getsockname()[1]
        options = f"-h {host} -p {port} -c shared_buffers=32MB"
        if os.name != "nt":
            options += " -k ''"
        try:
            run("pg_ctl", "start", "-w", "-o", options, "-l", str(base / "server.log"))
            yield dict(
                host=host,
                port=port,
                user="postgres",
                password=secret,
                dbname="postgres",
                connect_timeout=8,
            )
        finally:
            if (data / "postmaster.pid").exists():
                run("pg_ctl", "stop", "-w", "-m", "fast")


class PostgresTransaction:
    """在实验库将有限的占位符语法映射到 psycopg。"""

    _rows = {
        "ticket": ("after_sales_tickets", "ticket_id"),
        "order": ("orders", "order_id"),
        "sku": ("inventory_skus", "sku_id"),
    }

    def __init__(self, conn: Any) -> None:
        self.conn = conn

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        return self.conn.execute(sql.replace("?", "%s"), params)

    def lock(self, resource: str, key: str) -> None:
        """已有实体加行锁，尚无行的幂等键用事务级咨询锁。"""
        if resource in self._rows:
            table, column = self._rows[resource]
            self.execute(
                f"SELECT {column} FROM {table} WHERE {column} = ? FOR UPDATE",
                (key,),
            ).fetchone()
        else:
            self.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
                (f"{resource}:{key}",),
            ).fetchone()


class PostgresStore:
    """一组实验独享新 schema，连接之间不共享未提交状态。"""

    def __init__(self, config: dict[str, Any]) -> None:
        import psycopg

        self.config = config
        self.schema = "tf_" + secrets.token_hex(10)
        with psycopg.connect(**config) as conn:
            conn.execute(f"CREATE SCHEMA {self.schema}")
            conn.execute(f"SET LOCAL search_path TO {self.schema}")
            conn.execute(
                SCHEMA_SQL.replace(
                    "INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY"
                )
            )
            conn.execute(TICKETS_VIEW.replace("IF NOT EXISTS ", ""))
            conn.execute(
                "CREATE INDEX idx_inventory_product ON inventory_skus(product_id, listed)"
            )

    @contextmanager
    def connect(self, *, write: bool = False) -> Iterator[PostgresTransaction]:
        """读取用一致快照。写入先锁实体，再读取最新值。"""
        import psycopg
        from psycopg.rows import dict_row

        with psycopg.connect(**self.config, row_factory=dict_row) as conn:
            if not write:
                conn.execute(
                    "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
                )
            conn.execute(f"SET LOCAL search_path TO {self.schema}")
            conn.execute("SET LOCAL lock_timeout TO '15s'")
            conn.execute("SET LOCAL statement_timeout TO '30s'")
            yield PostgresTransaction(conn)
