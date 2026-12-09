"""Explicit MySQL configuration and connections, without embedded credentials."""
from dataclasses import dataclass
import getpass
import os
from pathlib import Path
import re
import sys

import yaml


def quote_identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Invalid SQL identifier")
    return f"`{value}`"


@dataclass(frozen=True)
class MySQLSettings:
    host: str
    user: str
    database: str
    table: str
    port: int = 3306
    password_env: str = "MOMENTUM_MYSQL_PASSWORD"
    connect_timeout: int = 10
    read_timeout: int = 30
    write_timeout: int = 30
    batch_size: int = 200
    ssl_ca: str | None = None

    def __post_init__(self):
        for value in (self.database, self.table):
            quote_identifier(value)
        if not self.host or not self.user or not self.password_env:
            raise ValueError("Host, user and password environment name are required")
        for value in (self.port, self.connect_timeout, self.read_timeout, self.write_timeout, self.batch_size):
            if type(value) is not int or value < 1:
                raise ValueError("Ports, timeouts and batch size must be positive integers")
        if self.port > 65535 or self.batch_size > 1000:
            raise ValueError("Port or batch size exceeds the supported limit")

    @property
    def qualified_table(self) -> str:
        return f"{quote_identifier(self.database)}.{quote_identifier(self.table)}"


def load_mysql_settings(path: Path) -> MySQLSettings:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("MySQL configuration must be a mapping")
    if any("password" in str(key).lower() and key != "password_env" for key in config):
        raise ValueError("Store the password in the configured environment variable")
    try:
        return MySQLSettings(**config)
    except TypeError as exc:
        raise ValueError("Unsupported or missing MySQL configuration fields") from exc


def connect_mysql(settings: MySQLSettings, *, password: str | None = None):
    try:
        import pymysql
    except ImportError as exc:
        raise ImportError('Install MySQL support with pip install -e ".[mysql]"') from exc
    password = password or os.environ.get(settings.password_env)
    if not password:
        if not sys.stdin.isatty():
            raise ValueError(f"Set {settings.password_env} before a noninteractive run")
        password = getpass.getpass("MySQL password: ")
    if not password:
        raise ValueError("MySQL password is empty")
    options = dict(host=settings.host, port=settings.port, user=settings.user,
                   password=password, database=settings.database, charset="utf8mb4",
                   autocommit=False, connect_timeout=settings.connect_timeout,
                   read_timeout=settings.read_timeout, write_timeout=settings.write_timeout,
                   local_infile=False)
    if settings.ssl_ca:
        options.update(ssl_ca=settings.ssl_ca, ssl_verify_cert=True, ssl_verify_identity=True)
    try:
        return pymysql.connect(**options)
    except pymysql.MySQLError as exc:
        code = exc.args[0] if exc.args else "unknown"
        raise RuntimeError(f"MySQL connection failed with code {code}") from None
