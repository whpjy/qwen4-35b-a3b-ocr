"""Atomic per-task budget shared by controller proxy and MCP processes."""
import json
import sqlite3
import time
from pathlib import Path

class Budget:
    def __init__(self,root):
        self.path=Path(root)/'budget.sqlite3'
        case=json.loads((Path(root)/'case.json').read_text(encoding='utf-8'));self.limits=case['settings']['limits']
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS task (id INTEGER PRIMARY KEY, started REAL)')
            db.execute('INSERT OR IGNORE INTO task VALUES(1,?)',(case.get('started_at',time.time()),))
            db.execute('CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY, kind TEXT, at REAL, usage TEXT)')
    def connect(self):return sqlite3.connect(self.path,timeout=30)
    def snapshot(self):
        with self.connect() as db:
            started=db.execute('SELECT started FROM task WHERE id=1').fetchone()[0]
            counts=dict(db.execute('SELECT kind,count(*) FROM calls GROUP BY kind').fetchall())
        used=sum(counts.values())
        return {'model_calls':used,'model_calls_remaining':max(0,self.limits['max_model_calls']-used),
            'seconds_remaining':max(0,self.limits['max_seconds']-(time.time()-started)),'calls_by_kind':counts}
    def reserve(self,kind):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            started=db.execute('SELECT started FROM task WHERE id=1').fetchone()[0]
            count=db.execute('SELECT count(*) FROM calls').fetchone()[0]
            if time.time()-started>=self.limits['max_seconds']:raise ValueError('Total task time budget exhausted')
            if count>=self.limits['max_model_calls']:raise ValueError('Total controller/tool model budget exhausted')
            cursor=db.execute('INSERT INTO calls(kind,at) VALUES(?,?)',(kind,time.time()))
            return cursor.lastrowid
