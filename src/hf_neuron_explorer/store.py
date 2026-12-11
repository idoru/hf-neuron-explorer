"""A single self-describing, resumable SQLite file per layer experiment."""

import json
import sqlite3
import zlib
from pathlib import Path


class Store:
    def __init__(self, path, *, create=False):
        path = Path(path)
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.is_file():
            raise FileNotFoundError(path)
        self.db = sqlite3.connect(path, timeout=60)
        self.db.row_factory = sqlite3.Row
        if create:
            self.db.execute("pragma journal_mode=wal")
            self.db.executescript("""
                create table if not exists settings (id integer primary key check(id=1), config text not null);
                create table if not exists rollouts (
                    kind text, neuron integer, prompt text, dose real, text text, trace blob,
                    primary key(kind,neuron,prompt,dose));
                create table if not exists scores (kind text, neuron integer, mass real, data text,
                    primary key(kind,neuron));
                create index if not exists by_mass on scores(kind,mass desc);
            """)

    def initialize(self, config):
        encoded = json.dumps(config, sort_keys=True)
        with self.db:
            self.db.execute("insert or ignore into settings values(1,?)", (encoded,))
            if self.db.execute("select config from settings").fetchone()[0] != encoded:
                raise ValueError(
                    "Run settings differ from the saved experiment. Choose a new --out file."
                )

    @property
    def config(self):
        row = self.db.execute("select config from settings").fetchone()
        return json.loads(row[0]) if row else None

    def write_batch(self, jobs, rows):
        with self.db:
            for job, row in zip(jobs, rows, strict=True):
                trace = {k: v for k, v in row.items() if k != "text"}
                blob = zlib.compress(
                    json.dumps(trace, separators=(",", ":")).encode(), level=1
                )
                self.db.execute(
                    "insert or ignore into rollouts values(?,?,?,?,?,?)",
                    (*job, row["text"], blob),
                )

    def detail(self, neuron):
        rows = self.db.execute(
            """select kind,prompt,dose,text,trace from rollouts
            where (kind='neuron' and neuron=?) or kind='baseline' order by prompt,dose""",
            (neuron,),
        )
        return [
            {**dict(r), "trace": json.loads(zlib.decompress(r["trace"]))} for r in rows
        ]

    def ranked(self):
        return [
            json.loads(r[0])
            for r in self.db.execute(
                "select data from scores where kind='neuron' order by mass desc,neuron"
            )
        ]

    def close(self):
        self.db.close()
