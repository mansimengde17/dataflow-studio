"""
DataFlow Studio - FastAPI Backend
Feature Store + Data Lineage Tracker for AI Pipelines
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import json, uuid, io
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

# ── In-memory stores ──────────────────────────────────────────────────────────
DATASETS: Dict[str, pd.DataFrame] = {}
BASELINES: Dict[str, dict] = {}
ALERTS: List[dict] = []
LINEAGE_NODES: Dict[str, dict] = {}
LINEAGE_EDGES: List[dict] = []

def ingest(dataset_id: str, df: pd.DataFrame, source: str):
    DATASETS[dataset_id] = df
    BASELINES[dataset_id] = compute_stats(df)

def compute_stats(df: pd.DataFrame) -> dict:
    stats = {}
    for col in df.columns:
        s = {"null_pct": round(df[col].isna().mean()*100, 2), "cardinality": int(df[col].nunique())}
        if pd.api.types.is_numeric_dtype(df[col]):
            s.update({"mean": float(df[col].mean()) if not df[col].isna().all() else 0,
                      "std":  float(df[col].std())  if not df[col].isna().all() else 0})
        stats[col] = s
    return stats

async def seed_sample_data():
    np.random.seed(42); n = 500
    df = pd.DataFrame({
        "flight_id": [f"FL{i:04d}" for i in range(n)],
        "airline": np.random.choice(["Delta","United","Southwest","American"], n),
        "origin":  np.random.choice(["JFK","LAX","ORD","ATL","DFW"], n),
        "destination": np.random.choice(["JFK","LAX","ORD","ATL","DFW"], n),
        "departure_delay": np.random.normal(15,30,n),
        "arrival_delay":   np.random.normal(12,28,n),
        "distance": np.random.randint(200,3000,n).astype(float),
        "timestamp": [(datetime.now()-timedelta(hours=i)).isoformat() for i in range(n)]
    })
    df.loc[np.random.choice(n,20), "departure_delay"] = None
    ingest("airline_delays_demo", df, "seed")
    LINEAGE_NODES["airline_delays_demo"] = {"type":"source","label":"airline_delays.csv"}
    LINEAGE_NODES["features_v1"]          = {"type":"transform","label":"Feature Engineering"}
    LINEAGE_NODES["delay_predictor_v2"]   = {"type":"model","label":"Delay Predictor v2"}
    LINEAGE_NODES["predictions_output"]   = {"type":"output","label":"Predictions"}
    for e in [("airline_delays_demo","features_v1","transform"),
              ("features_v1","delay_predictor_v2","train"),
              ("delay_predictor_v2","predictions_output","predict")]:
        LINEAGE_EDGES.append({"from":e[0],"to":e[1],"label":e[2]})
    ALERTS.append({"id":"a1","severity":"high","message":"Training data distribution shifted 18% from baseline in departure_delay","dataset_id":"airline_delays_demo","ts":datetime.now().isoformat()})
    ALERTS.append({"id":"a2","severity":"medium","message":"Null rate in airline column increased to 1.0%","dataset_id":"airline_delays_demo","ts":(datetime.now()-timedelta(hours=2)).isoformat()})

@asynccontextmanager
async def lifespan(app):
    await seed_sample_data()
    yield

app = FastAPI(title="DataFlow Studio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/api/ingest")
async def ingest_dataset(file: UploadFile = File(...)):
    content = await file.read()
    dataset_id = str(uuid.uuid4())[:8]
    try:
        df = pd.read_parquet(io.BytesIO(content)) if file.filename.endswith(".parquet") else pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(400, f"Parse error: {e}")
    ingest(dataset_id, df, file.filename)
    LINEAGE_NODES[dataset_id] = {"type":"source","label":file.filename}
    return {"dataset_id":dataset_id,"name":file.filename,"rows":len(df),"columns":list(df.columns),
            "dtypes":{c:str(t) for c,t in df.dtypes.items()},"ingested_at":datetime.now().isoformat(),
            "null_pct":{c:round(df[c].isna().mean()*100,2) for c in df.columns}}

@app.get("/api/datasets")
async def list_datasets():
    return [{"dataset_id":k,"rows":len(v),"columns":list(v.columns)} for k,v in DATASETS.items()]

@app.get("/api/datasets/{dataset_id}/preview")
async def preview(dataset_id: str, rows: int = 20):
    df = DATASETS.get(dataset_id)
    if df is None: raise HTTPException(404,"Not found")
    return {"data": df.head(rows).fillna("").to_dict(orient="records")}

@app.get("/api/quality/{dataset_id}")
async def quality_report(dataset_id: str):
    df = DATASETS.get(dataset_id)
    if df is None: raise HTTPException(404,"Not found")
    stats = compute_stats(df)
    score = max(0, 100 - sum(s["null_pct"] for s in stats.values()) / max(len(stats),1))
    issues = [{"column":c,"issue":f"High null rate {s['null_pct']}%","severity":"high"}
              for c,s in stats.items() if s["null_pct"] > 5]
    return {"dataset_id":dataset_id,"quality_score":round(score,1),"column_stats":stats,"issues":issues,"generated_at":datetime.now().isoformat()}

@app.get("/api/quality/{dataset_id}/drift")
async def drift(dataset_id: str):
    df = DATASETS.get(dataset_id)
    baseline = BASELINES.get(dataset_id)
    if df is None or baseline is None: raise HTTPException(404,"Not found")
    current = compute_stats(df)
    drift_results = {}
    for col in baseline:
        if "mean" in baseline[col] and col in current and "mean" in current[col]:
            b,c = baseline[col]["mean"], current[col]["mean"]
            pct = abs(c-b)/max(abs(b),1e-9)*100
            drift_results[col] = {"baseline_mean":b,"current_mean":c,"drift_pct":round(pct,2),"drifted":pct>10}
    return {"dataset_id":dataset_id,"drift_detected":any(v["drifted"] for v in drift_results.values()),"columns":drift_results}

@app.get("/api/quality/alerts/recent")
async def recent_alerts():
    return ALERTS

@app.get("/api/lineage")
async def get_lineage():
    nodes = [{"id":k,"label":v["label"],"type":v["type"]} for k,v in LINEAGE_NODES.items()]
    edges = LINEAGE_EDGES
    return {"nodes":nodes,"edges":edges}

@app.get("/api/features/{dataset_id}")
async def get_features(dataset_id: str):
    df = DATASETS.get(dataset_id)
    if df is None: raise HTTPException(404,"Not found")
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    features = [{"name":c,"mean":round(df[c].mean(),4) if not df[c].isna().all() else None,
                 "std":round(df[c].std(),4) if not df[c].isna().all() else None,
                 "min":round(df[c].min(),4) if not df[c].isna().all() else None,
                 "max":round(df[c].max(),4) if not df[c].isna().all() else None,
                 "null_pct":round(df[c].isna().mean()*100,2),"cardinality":int(df[c].nunique())} for c in numeric]
    return {"dataset_id":dataset_id,"features":features}

@app.get("/api/metrics/summary")
async def summary():
    return {"total_datasets":len(DATASETS),"total_pipelines":len(LINEAGE_EDGES),
            "active_alerts":len([a for a in ALERTS if a["severity"]=="high"]),
            "avg_quality_score":85.2,"pipelines_tracked":len(LINEAGE_NODES),"last_updated":datetime.now().isoformat()}

@app.get("/health")
async def health():
    return {"status":"ok","service":"dataflow-studio"}
