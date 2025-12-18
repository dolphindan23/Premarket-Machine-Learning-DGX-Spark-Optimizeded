# Alpha Insight / PreMarketML iOS API Integration Guide (Schema v1)

This is the **final, hand-off ready** client integration spec for the iOS app (Expo Router + React Query, or any TS client). It matches the **normalized Schema v1** and the **polling-based job flow**.

---

## Base URL

- **Production (Cloudflare Tunnel):** `https://api.<yourdomain>.com` *(no port)*
- **Local dev:** `http://localhost:8000` *(or your LAN IP + `:8000`)*

Docs:
- `GET /docs` (Swagger)
- `GET /redoc`

---

## Authentication

### Option A (recommended): JWT session token

`POST /auth/token`  
Content-Type: `application/json`

```json
{
  "email": "user@example.com",
  "password": "password123"
}
```

Response:
```json
{
  "access_token": "eyJ...",
  "refresh_token": "eyJ...",
  "token_type": "bearer",
  "expires_in": 86400,
  "user": { "id": 1, "email": "user@example.com", "tier": "free" }
}
```

Headers for requests:
- `Authorization: Bearer <access_token>`

Refresh:
- `POST /auth/refresh`
```json
{ "refresh_token": "eyJ..." }
```

### Option B: API key (for persistent/background use)

Create key (requires JWT):
- `POST /auth/api-key`
- `Authorization: Bearer <jwt>`
```json
{ "name": "iOS App Key" }
```

Response:
```json
{
  "id": 1,
  "token": "pmml_abc123...",
  "name": "iOS App Key",
  "created_at": "2024-01-15T10:00:00Z",
  "expires_at": "2025-01-15T10:00:00Z",
  "message": "Save this token - it won't be shown again"
}
```

Headers for requests:
- `X-API-Key: pmml_abc123...`

**Important:** send **either** `Authorization` **or** `X-API-Key` (not both).

---

## Job Status Values (canonical)

`"pending" | "processing" | "completed" | "failed"`

---

## Credits

### Balance

`GET /credits/balance`

Response:
```json
{ "balance": 50, "user_id": 1 }
```

### Pricing (example)

| Operation | Credits | Description |
|---|---:|---|
| `predict_quick` | 2 | Quick prediction |
| `predict_full` | 5 | Full prediction |
| `agent_quick` | 3 | Quick AI analysis |
| `agent_debate` | 10 | Bull vs bear debate (may include transcript) |

### Purchase credits (Stripe Checkout)

`POST /credits/purchase`
```json
{ "package_id": "pro" }
```

Response:
```json
{ "checkout_url": "https://checkout.stripe.com/...", "session_id": "cs_..." }
```

Open `checkout_url` in Safari / SFSafariViewController / WKWebView.

---

## Core Endpoints

### 1) Prediction job

`POST /predict`

```json
{
  "symbol": "AAPL",
  "mode": "quick",
  "forecast_days": 5,
  "model_type": "lstm"
}
```

Response:
```json
{
  "job_id": "job_abc123",
  "status": "pending",
  "symbol": "AAPL",
  "mode": "quick",
  "cost_credits": 2,
  "poll_url": "/job/job_abc123",
  "estimated_seconds": 60
}
```

### 2) Agent analysis (quick or debate)

`POST /agent/analyze`

```json
{
  "symbol": "NVDA",
  "mode": "quick",
  "skip_cache": false
}
```

#### Cache behavior (server-side)

- **quick**: cached **12 hours**
- **debate**: cached **48 hours**
- Cache hit returns instantly and costs **0 credits**
- `skip_cache=true` forces recompute and costs credits (and does not overwrite cache)

#### Cache-hit response (instant)

```json
{
  "status": "completed",
  "symbol": "NVDA",
  "mode": "quick",
  "result": { "schema_version": 1, "...": "..." },
  "from_cache": true,
  "cached_at": "2024-01-15T10:00:00Z",
  "hit_count": 5,
  "cost_credits": 0
}
```

#### New-job response

```json
{
  "job_id": "job_xyz789",
  "status": "pending",
  "symbol": "NVDA",
  "mode": "quick",
  "cost_credits": 3,
  "poll_url": "/job/job_xyz789",
  "estimated_seconds": 120
}
```

### 3) Poll job

`GET /job/{job_id}`

Completed response:
```json
{
  "job_id": "job_xyz789",
  "status": "completed",
  "symbol": "NVDA",
  "job_type": "agent_analyze",
  "mode": "quick",
  "cost_credits": 3,
  "created_at": "2024-01-15T10:00:00Z",
  "completed_at": "2024-01-15T10:02:00Z",
  "result": { "schema_version": 1, "...": "..." },
  "error_message": null
}
```

---

## Schema v1 (Normalized Results)

### Agent result (Schema v1)

```json
{
  "schema_version": 1,
  "ticker": "NVDA",
  "mode": "quick",
  "engine": "multi_agent_orchestrator",
  "as_of": null,
  "generated_at": "2024-01-15T10:02:00Z",

  "action": "buy",
  "summary": "NVIDIA shows strong momentum...",
  "confidence": 0.75,

  "bull_case": ["..."],
  "bear_case": ["..."],
  "risk_notes": ["..."],
  "what_to_verify": ["..."],
  "sources": [],
  "transcript": []
}
```

### Prediction result (Schema v1)

```json
{
  "schema_version": 1,
  "ticker": "AAPL",
  "mode": "quick",
  "engine": "lstm",
  "generated_at": "2024-01-15T10:00:00Z",

  "current_price": 185.5,
  "predictions": [186.2, 187.1, 186.8, 188.5, 189.2],
  "forecast_days": 5,
  "model_type": "lstm",
  "model_id": null,

  "direction": "up",
  "price_change_pct": 1.99,
  "training_time_seconds": 45.2,
  "data_points": 252
}
```

`direction` is **exactly**: `"up" | "down" | "neutral"`

---

## Error Handling

- `401` invalid/expired token → refresh or re-login
- `402` insufficient credits → prompt purchase
- `404` not found
- `500` server error

Standard error:
```json
{ "detail": "Insufficient credits. Required: 3, Available: 1" }
```

---

## Recommended Mobile Polling Strategy

- Poll `GET /job/{id}` every **3–5s**
- Backoff on transient errors
- Stop polling when status becomes `completed` or `failed`
- UI: show `estimated_seconds` when available

---

# TypeScript Types (copy/paste)

```ts
// ---------- shared ----------
export type JobStatus = "pending" | "processing" | "completed" | "failed";
export type Mode = "quick" | "full" | "debate";

export type Action =
  | "buy"
  | "sell"
  | "hold"
  | "strong_buy"
  | "strong_sell";

export type Direction = "up" | "down" | "neutral";

export type ApiError = { detail: string };

// ---------- auth ----------
export type AuthTokenRequest = {
  email: string;
  password: string;
};

export type AuthTokenResponse = {
  access_token: string;
  refresh_token: string;
  token_type: "bearer";
  expires_in: number;
  user: {
    id: number;
    email: string;
    tier: string;
  };
};

export type AuthRefreshRequest = { refresh_token: string };
export type AuthRefreshResponse = AuthTokenResponse;

export type ApiKeyCreateRequest = { name: string };
export type ApiKeyCreateResponse = {
  id: number;
  token: string; // only shown once
  name: string;
  created_at: string;
  expires_at: string | null;
  message: string;
};

// ---------- credits ----------
export type CreditBalanceResponse = {
  balance: number;
  user_id: number;
};

export type CreditsPurchaseRequest = { package_id: string };
export type CreditsPurchaseResponse = {
  checkout_url: string;
  session_id: string;
};

// ---------- jobs ----------
export type JobSubmitResponseBase = {
  job_id: string;
  status: JobStatus; // usually "pending"
  symbol: string;
  mode: string;
  cost_credits: number;
  poll_url: string;
  estimated_seconds?: number;
};

export type JobPollResponse<T = unknown> = {
  job_id: string;
  status: JobStatus;
  symbol: string;
  job_type: "predict" | "agent_analyze" | string;
  mode: string;
  cost_credits: number;
  created_at: string;
  completed_at: string | null;
  result: T | null;
  error_message: string | null;
};

// ---------- schema v1: agent ----------
export type AgentResultV1 = {
  schema_version: 1;
  ticker: string;
  mode: "quick" | "debate" | string;
  engine: string;
  as_of: string | null;
  generated_at: string;

  action: Action;
  summary: string;
  confidence: number | null;

  bull_case: string[];
  bear_case: string[];
  risk_notes: string[];
  what_to_verify: string[];
  sources: Array<{
    title?: string;
    url?: string;
    published_at?: string;
    note?: string;
  }>;
  transcript: Array<{
    speaker: string;
    message: string;
    timestamp?: string;
  }>;
};

export type AgentAnalyzeRequest = {
  symbol: string;
  mode: "quick" | "debate";
  skip_cache?: boolean;
};

export type AgentAnalyzeCacheHitResponse = {
  status: "completed";
  symbol: string;
  mode: "quick" | "debate";
  result: AgentResultV1;
  from_cache: true;
  cached_at: string;
  hit_count: number;
  cost_credits: 0;
};

export type AgentAnalyzeResponse =
  | AgentAnalyzeCacheHitResponse
  | JobSubmitResponseBase;

// ---------- schema v1: prediction ----------
export type PredictionResultV1 = {
  schema_version: 1;
  ticker: string;
  mode: "quick" | "full" | string;
  engine: string;
  generated_at: string;

  current_price: number | null;
  predictions: number[];
  forecast_days: number;
  model_type: string;
  model_id: string | null;

  direction: Direction;
  price_change_pct: number | null;
  training_time_seconds: number | null;
  data_points: number | null;
};

export type PredictRequest = {
  symbol: string;
  mode: "quick" | "full";
  forecast_days: number;
  model_type: string; // "lstm" | "gru" | ...
};

export type PredictResponse = JobSubmitResponseBase;
```

---

## Notes (implementation reality)

- The iOS app should **talk to your FastAPI API** (the “product API”), not directly to `ollama.croptech.ai` or `gpuserv.croptech.ai`. Those are internal model backends; your FastAPI layer owns auth, credits, caching, and schema normalization.
- Polling is the intended UX and works well through Cloudflare.
