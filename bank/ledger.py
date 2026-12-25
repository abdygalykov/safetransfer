"""Demo accounts, audit trail and reservations. Monetary amounts are integer tiyn."""
from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
from random import Random
import sqlite3

LOCAL = timezone(timedelta(hours=5))
ROOT = Path(__file__).resolve().parents[1]
SCHEMA = """
CREATE TABLE IF NOT EXISTS wallet (id INTEGER PRIMARY KEY CHECK(id=1), opening INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS payments (
 id TEXT PRIMARY KEY, source TEXT NOT NULL, created TEXT NOT NULL, recipient TEXT NOT NULL,
 amount INTEGER NOT NULL CHECK(amount>0), status TEXT NOT NULL, kind TEXT NOT NULL,
 sent INTEGER NOT NULL CHECK(sent>=0 AND sent<=amount), metadata TEXT NOT NULL,
 resolved TEXT, comment TEXT, request_key TEXT UNIQUE
);
CREATE INDEX IF NOT EXISTS by_date ON payments(created DESC);
CREATE TABLE IF NOT EXISTS events (
 id INTEGER PRIMARY KEY, payment TEXT NOT NULL REFERENCES payments(id),
 action TEXT NOT NULL, created TEXT NOT NULL, seen INTEGER NOT NULL DEFAULT 0
);
"""

def now():
    return datetime.now(LOCAL).isoformat(timespec="microseconds")

def connect(path):
    db = sqlite3.connect(str(path), timeout=20)
    db.row_factory = sqlite3.Row
    db.execute("pragma foreign_keys=ON")
    return db

@contextmanager
def session(path, write=False):
    db = connect(path)
    try:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

def store(db, identifier, source, created, recipient, amount, state, sent, meta,
          kind="TRANSFER", key=None):
    db.execute("""INSERT INTO payments
      (id,source,created,recipient,amount,status,sent,metadata,kind,request_key)
      VALUES (?,?,?,?,?,?,?,?,?,?)""",
      (identifier,source,created,recipient,amount,state,sent,json.dumps(meta,ensure_ascii=False),kind,key))

def event(db, pid, action, created, seen=False):
    db.execute("INSERT INTO events(payment,action,created,seen) VALUES (?,?,?,?)",
               (pid,action,created,int(seen)))

def balance(db):
    row = db.execute("""SELECT
        (SELECT opening FROM wallet WHERE id=1)-coalesce(sum(sent),0) AS total,
        coalesce(sum(CASE WHEN status IN ('review','partial') THEN amount-sent ELSE 0 END),0) AS reserved
        FROM payments WHERE source!='paysim'""").fetchone()
    return dict(total=row["total"], reserved=row["reserved"], available=row["total"]-row["reserved"])

def read_payment(row):
    data = dict(row)
    data.pop("request_key")
    data.update(json.loads(data.pop("metadata")))
    return data

def initialize(path, examples=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = connect(path)
    try:
        db.executescript(SCHEMA)
    finally:
        db.close()
    with session(path, True) as db:
        if db.execute("SELECT 1 FROM wallet").fetchone():
            return
        # The examples below are labelled separately from live model results.
        db.execute("INSERT INTO wallet VALUES(1,0)")
        seed_wallet(db)
        initial = 125_000_000 - balance(db)["available"]
        db.execute("UPDATE wallet SET opening=? WHERE id=1", (initial,))
        examples = Path(examples) if examples else ROOT/"reports/review_queue.csv"
        if examples.is_file():
            with examples.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    if r['decision'] not in ('review','block'):
                        continue
                    store(db, 'PS-'+r['tx_id'], 'paysim', '', r['name_dest'],
                          int(Decimal(r['amount'])*100), r['decision'], 0,
                          dict(probability=float(r['fraud_probability']),step=int(r['step']),
                               sender=r['name_orig'], before=int(Decimal(r['old_balance_orig'])*100),
                               reasons=[dict(text=s) for s in r['reasons'].split(' | ') if s],
                               initial=r['decision']), r['type'])

def seed_wallet(db):
    """Illustrative 60-day history, independent of the measured PaySim results."""
    rng = Random(104)
    names = ['Айдана К.', 'Тимур А.', 'Данияр С.', 'Алина М.', 'Арман Н.', 'София В.',
             'Руслан Д.', 'Аружан Б.', 'Илья Р.', 'Камила С.', 'Асель Т.', 'Айбек Ж.']
    today = datetime.now(LOCAL)
    recent = [172000, 115000, 238000, 131000, 186000, 167000, 112000,
              82000, 165000, 117000, 264000, 201000, 307000, 223000]
    last_names = ['Айдана К.', 'Данияр С.', 'Алина М.', 'Тимур А.', 'Арман Н.']
    idx = 0
    for day in range(59,-1,-1):
        count = [6, 9, 5, 11, 8, 12, 7][6-day] if day<7 else rng.randint(4,10)
        target = recent[-day-1] if day<len(recent) else rng.randrange(72,312)*1000
        stamps = (today-today.replace(hour=0,minute=0,second=0,microsecond=0)).total_seconds() if not day else 86400
        chunks = [rng.randint(1,8) for _ in range(count)]
        held = {0:[1,4],1:[1],2:[0],3:[1,3],5:[2],6:[0]}.get(day,[])
        amounts = [round(target*v/sum(chunks)/500)*500 for v in chunks]
        amounts[-1] += target-sum(amounts)
        for j in range(count-1,-1,-1):
            idx += 1
            name = last_names[j] if day==0 and j<len(last_names) else rng.choice(names)
            at = (today-timedelta(days=day)).replace(hour=0,minute=0,second=0,microsecond=0)
            at += timedelta(seconds=int(stamps*(count-j)/(count+0.15)))
            state = 'approve'
            if j in held or (day>6 and rng.random()<0.07):
                state = 'review' if (day,j) in [(0,1),(1,1),(3,3)] else 'block'
            amount = amounts[j]*100
            if day==0 and j==1: amount=8500000
            prob = {'approve':0,'review':rng.choice([0.1292,0.2368,0.4286,0.5238]),
                    'block':rng.choice([.9789,.9429,1])}[state]
            notes = [] if state=='approve' else [dict(text='Новый получатель'),dict(text='Нетипичная сумма для демо-счёта')]
            pid = f'D-{idx+1000}'
            store(db,pid,'demo',at.isoformat(),name,amount,state,amount if state=='approve' else 0,
                  dict(initial=state, probability=prob,reasons=notes))
            if state!='approve':
                event(db,pid,state,at.isoformat(),seen=day>1)
