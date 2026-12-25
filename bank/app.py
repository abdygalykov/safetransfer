"""Same-origin local bank simulator. The existing SafeTransfer API owns scoring."""
import json
import os
from pathlib import Path
import math
from typing import Literal
from urllib import request, error
from uuid import uuid4, UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .ledger import ROOT, balance, event, initialize, now, read_payment, session, store

UI = Path(__file__).with_name('static')
DB = Path(os.environ.get('BANK_DB', ROOT/'artifacts/bank.sqlite'))
API = os.environ.get('API_URL','http://127.0.0.1:8000').rstrip('/')
app = FastAPI(title='SafeTransfer · Демо-банк', docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost','127.0.0.1','[::1]','testserver'])
initialize(DB)
app.mount('/static', StaticFiles(directory=UI), name='static')

@app.middleware("http")
async def same_origin(req: Request, call_next):
    if req.method=='POST' and (req.headers.get('x-demo')!='safetransfer' or
            req.headers.get('origin',str(req.base_url).rstrip('/')) != str(req.base_url).rstrip('/')):
        return JSONResponse({'detail':'Откройте страницу демо-банка заново.'},403)
    response = await call_next(req)
    response.headers['Cache-Control'] = 'no-store' if not req.url.path.startswith('/static/') else 'no-cache'
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Content-Security-Policy']="default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    return response

@app.get('/')
def home():
    return FileResponse(UI/'index.html')

def model(path, data=None):
    req = request.Request(API+path, data=json.dumps(data).encode() if data is not None else None,
                          headers={'Content-Type':'application/json'})
    try:
        with request.urlopen(req, timeout=2 if data is None else 12) as resp:
            return json.load(resp)
    except (OSError,error.URLError,ValueError) as exc:
        raise HTTPException(503,'Нет ответа от модели SafeTransfer. Проверьте API на порту 8000.') from exc

@app.get('/api/health')
def health():
    try:
        info=model('/health')
        return dict(online=info.get('status')=='ok' and bool(info.get('model_trained_on')),
                    features=bool(info.get('feature_store')))
    except HTTPException:
        return dict(online=False,features=False)

@app.get('/api/state')
def state():
    with session(DB) as db:
        return dict(balance=balance(db), clock=now(),
          payments=[read_payment(r) for r in db.execute('SELECT * FROM payments ORDER BY created DESC,rowid DESC')],
          events=[dict(r) for r in db.execute('SELECT * FROM events ORDER BY id DESC LIMIT 100')])

class Transfer(BaseModel):
    key: UUID
    amount: StrictInt = Field(gt=0,le=10**12)
    recipient: str = Field(min_length=2,max_length=50)
    kind: Literal['TRANSFER','CASH_OUT']='TRANSFER'
    step: StrictInt = Field(ge=1,le=743,default=420)

@app.post('/api/transfers')
def send(t:Transfer):
    recipient=' '.join(t.recipient.split())
    if len(recipient)<2 or not any(c.isalnum() for c in recipient):
        raise HTTPException(422,'Укажите имя или идентификатор получателя.')
    with session(DB, True) as db:
        prev=db.execute('SELECT * FROM payments WHERE request_key=?',(str(t.key),)).fetchone()
        if prev:
            old=read_payment(prev)
            if (old['recipient'],old['kind'],old['amount'],old['step'])!=(recipient,t.kind,t.amount,t.step):
                raise HTTPException(409,'Номер операции уже использован.')
            return old
        cash=balance(db)['available']
        if t.amount>cash:
            raise HTTPException(409,'На счёте недостаточно доступных средств.')
        tx=dict(type=t.kind,amount=t.amount/100,old_balance_orig=cash/100,step=t.step,
                name_orig='demo-wallet-4821',name_dest='demo-'+recipient.casefold())
        # Run what-if before /score records this request in the online feature store.
        curve=model('/what-if',tx)
        result=model('/score',tx)
        choice=result.get('decision')
        risk=result.get('fraud_probability')
        if choice not in ('approve','review','block','partial_approve') or not isinstance(risk,(float,int)) or not 0<=risk<=1:
            raise HTTPException(502,'Некорректный ответ модели. Сумма не списана.')
        sent=t.amount if choice=='approve' else 0
        if choice=='partial_approve':
            raw=result.get('safe_amount',0)
            if not isinstance(raw,(float,int)) or not math.isfinite(raw) or not 0<round(raw*100)<t.amount:
                raise HTTPException(502,'Некорректный частичный лимит. Сумма не списана.')
            sent=round(raw*100)
            choice='partial'
        pid='ST-'+uuid4().hex[:10].upper()
        created=now()
        meta=dict(probability=risk,step=t.step,before=cash,initial=choice,reasons=result.get('reasons',[]),
                  thresholds=result.get('thresholds'),curve=curve,original_sent=sent)
        store(db,pid,'model',created,recipient,t.amount,choice,sent,meta,t.kind,str(t.key))
        if choice!='approve':
            event(db,pid,choice,created)
        return read_payment(db.execute('SELECT * FROM payments WHERE id=?',(pid,)).fetchone())

class Resolution(BaseModel):
    choice: Literal['approve','reject']
    comment: str=Field(default='', max_length=280)

@app.post('/api/review/{pid}')
def resolve(pid:str, decision:Resolution):
    with session(DB, True) as db:
        row=db.execute('SELECT * FROM payments WHERE id=?',(pid,)).fetchone()
        if not row:
            raise HTTPException(404,'Операция не найдена.')
        if row['status'] not in ('review','partial'):
            raise HTTPException(409,'Решение по этой операции уже принято.')
        sent=row['amount'] if decision.choice=='approve' else row['sent']
        status='rejected' if decision.choice=='reject' else 'approved'
        stamp=now()
        db.execute('UPDATE payments SET sent=?,status=?,resolved=?,comment=? WHERE id=?',
                   (sent,status,stamp,decision.comment.strip(),pid))
        db.execute('UPDATE events SET seen=1 WHERE payment=?',(pid,))
        event(db,pid,status,stamp)
        return dict(id=pid,status=status)

@app.post('/api/seen/{eid}')
def mark_seen(eid:int):
    with session(DB,True) as db:
        db.execute('UPDATE events SET seen=1 WHERE id<=?',(eid,))
    return {'ok':True}

@app.post('/api/read/{eid}')
def read_one(eid:int):
    with session(DB,True) as db:
        db.execute('UPDATE events SET seen=1 WHERE id=?',(eid,))
    return {'ok':True}

@app.get('/api/version')
def version():
    with session(DB) as db:
        n=db.execute('SELECT COUNT(*) FROM payments').fetchone()[0]
        last,left=db.execute('SELECT coalesce(max(id),0),coalesce(sum(1-seen),0) FROM (SELECT * FROM events ORDER BY id DESC LIMIT 100)').fetchone()
        return {'version':f'{n}/{last}/{left}'}
