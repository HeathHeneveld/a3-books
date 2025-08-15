"""
Minimal FastAPI server for A³ proof of concept.

This service exposes three endpoints:

* `POST /auction` – returns a sponsored action and organic alternatives when the
  assistant wants to buy a book. It looks up book data from a CSV catalog,
  constructs a sponsored offer and two fallback links, and records basic
  instrumentation.
* `POST /execute` – accepts an execution token and returns a simple action
  confirmation. In a real system this would trigger checkout with the
  merchant. For now, it always succeeds and produces an action ID.
* `POST /tar` – receives a Trusted Action Receipt (TAR) after the purchase is
  complete. This endpoint logs the receipt and updates metrics. TARs are
  necessary for measuring helpfulness and billing in the full system.

The metrics collected include:
* total number of auction calls and their latency distribution (p95)
* percentage of auctions that are followed by successful executes
* percentage of executes that result in a matching TAR
* counts of the top ISBNs requested

Running this server:

```bash
uvicorn core.main:app --reload --port 8000
```

The API will be available at http://localhost:8000.
"""

import csv
import json
import os
import time
import uuid
from collections import defaultdict
from statistics import quantiles
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Load merchant catalog into memory. Each row is a dict with keys matching
# the CSV header: isbn, title, author, format, price, stock, deeplink_affiliate.
CATALOG_PATH = os.path.join(os.path.dirname(__file__), "..", "merchants", "catalog.csv")
catalog: List[Dict[str, Any]] = []
try:
    with open(CATALOG_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            catalog.append(row)
except FileNotFoundError:
    # Catalog file is optional for test harnesses; empty catalog yields no sponsored action.
    pass

# Ensure logs directory exists for TAR receipts
LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
TAR_LOG_PATH = os.path.join(LOG_DIR, "tar.log")


class AuctionRequest(BaseModel):
    intent: str
    constraints: Dict[str, Any]


class ExecuteRequest(BaseModel):
    execute_token: str
    user_inputs: Optional[Dict[str, Any]] = None


class TarReceipt(BaseModel):
    action_id: str
    state: str  # "completed", "cancelled" or "returned"
    value_band: Optional[str] = None
    timestamp: str
    signals: Optional[Dict[str, Any]] = None


app = FastAPI()

# Metrics state. In a real system these would be exported to monitoring.
metrics = {
    "auction_calls": 0,
    "auction_latencies_ms": [],
    "exec_calls": 0,
    "exec_success": 0,
    "tar_calls": 0,
    "tar_matches": 0,
    "isbn_counts": defaultdict(int),
}


def log_metrics(event: str) -> None:
    """Print a summary of key metrics after certain events."""
    # Compute p95 latency if we have latencies recorded
    p95_latency = 0.0
    if metrics["auction_latencies_ms"]:
        # The statistics.quantiles function returns approximate quantiles
        try:
            p95_latency = quantiles(metrics["auction_latencies_ms"], n=100)[94]
        except Exception:
            # Fallback: sort and pick the 95th percentile index
            lat_sorted = sorted(metrics["auction_latencies_ms"])
            idx = int(0.95 * (len(lat_sorted) - 1))
            p95_latency = lat_sorted[idx]

    accept_to_exec = (
        metrics["exec_success"] / metrics["auction_calls"]
        if metrics["auction_calls"]
        else 0.0
    )
    tar_match_percent = (
        metrics["tar_matches"] / metrics["tar_calls"]
        if metrics["tar_calls"]
        else 0.0
    )
    # Determine top 5 ISBNs requested
    top_isbns = sorted(
        metrics["isbn_counts"].items(), key=lambda item: item[1], reverse=True
    )[:5]

    summary = {
        "event": event,
        "auction_calls": metrics["auction_calls"],
        "auction_p95_latency_ms": round(p95_latency, 2),
        "accept_to_exec_percentage": round(accept_to_exec * 100, 2),
        "tar_match_percentage": round(tar_match_percent * 100, 2),
        "top_isbns": top_isbns,
    }
    print(json.dumps(summary, indent=2))


@app.post("/auction")
async def auction(req: AuctionRequest) -> Dict[str, Any]:
    """Return a sponsored action and organic alternatives for a book purchase."""
    start = time.perf_counter()
    metrics["auction_calls"] += 1

    # Extract constraints
    constraints = req.constraints or {}
    isbn = constraints.get("isbn")
    title = constraints.get("title")
    author = constraints.get("author")
    fmt = constraints.get("format")

    # Record ISBN counts for metrics; if multiple books specified, record the first
    if isbn:
        metrics["isbn_counts"][isbn] += 1

    # Choose a row from the catalog that best matches the constraints.
    # In this simple version, we look for the first match on ISBN and format.
    chosen: Optional[Dict[str, str]] = None
    if catalog:
        for row in catalog:
            if isbn and row["isbn"] != isbn:
                continue
            if fmt and row["format"] != fmt:
                continue
            chosen = row
            break
        # Fallback to the first row if nothing matched
        if chosen is None:
            chosen = catalog[0]

    # Build sponsored action based on chosen row
    if chosen:
        price = float(chosen.get("price", "0") or 0.0)
        quote = {
            "price": price,
            "format": chosen.get("format"),
            "availability": "in stock" if int(chosen.get("stock", "0")) > 0 else "out of stock",
            "deeplink": chosen.get("deeplink_affiliate"),
        }
        sponsored_action = {
            "label": "Sponsored Action",
            "merchant_id": "mock_merchant_1",
            "quote": quote,
            "why": [
                "meets budget",
                "highly rated",
                "available in your chosen format",
            ],
            "policy": {
                "disclosure": "sponsored",
                "mute_brand_supported": True,
            },
            "execute_token": str(uuid.uuid4()),
        }
    else:
        # No catalog means we cannot provide a sponsored offer
        sponsored_action = None

    # Always return at least two organic alternatives (dummy links)
    organic_alternatives = []
    # Use ISBN if present, otherwise title/author as query params for sample alternatives
    query = isbn or title or author or "book"
    organic_alternatives.append(
        {
            "merchant": "generic_bookseller_1",
            "deeplink": f"https://examplebooks.com/search?q={query}",
        }
    )
    organic_alternatives.append(
        {
            "merchant": "generic_bookseller_2",
            "deeplink": f"https://anotherbookseller.com/find/{query}",
        }
    )

    # Compute and record latency
    latency_ms = (time.perf_counter() - start) * 1000
    metrics["auction_latencies_ms"].append(latency_ms)

    # Log metrics after each auction call
    log_metrics(event="auction")

    return {
        "sponsored_action": sponsored_action,
        "organic_alternatives": organic_alternatives,
    }


@app.post("/execute")
async def execute(req: ExecuteRequest) -> Dict[str, Any]:
    """Confirm the sponsored action and return an action record."""
    metrics["exec_calls"] += 1
    # In this demo, we assume the execute always succeeds
    action_id = str(uuid.uuid4())
    metrics["exec_success"] += 1

    # Log metrics after an execute call
    log_metrics(event="execute")

    # Return a dummy deeplink as though we completed the purchase
    return {
        "action_id": action_id,
        "state": "created",
        "deeplink": f"https://checkout.example.com/order/{action_id}",
    }


@app.post("/tar")
async def tar(receipt: TarReceipt) -> Dict[str, str]:
    """Record a Trusted Action Receipt (TAR)."""
    metrics["tar_calls"] += 1
    # Consider completed receipts as matches for helpfulness
    if receipt.state == "completed":
        metrics["tar_matches"] += 1

    # Append the receipt to a log file for inspection
    try:
        with open(TAR_LOG_PATH, "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(receipt.dict()) + "\n")
    except Exception:
        # If logging fails, don't interrupt the request
        pass

    # Log metrics after tar receipt
    log_metrics(event="tar")

    return {"status": "ok"}
