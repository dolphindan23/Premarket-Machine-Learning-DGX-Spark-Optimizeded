"""
PreMarketML API Service
FastAPI-based credit API for stock predictions and AI analysis.
"""

import os
import sys
import json
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime

from fastapi import FastAPI, HTTPException, Depends, Header, Request, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.db import (
    APITokenRepository, CreditLedger, APIJobRepository, AnalysisCache,
    JobStatus, JobType, LedgerEntryType, CREDIT_COSTS,
    init_api_tables, init_scheduler_tables,
    ReportRunRepository, ReportArtifactRepository, normalize_direction,
    ScheduleTemplateRepository
)
from api.auth import create_jwt_token, verify_jwt_token, create_refresh_token, verify_refresh_token

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PreMarketML API",
    description="Credit-based stock prediction and AI market analysis API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoginRequest(BaseModel):
    email: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = 86400
    user: Dict[str, Any]


class RefreshRequest(BaseModel):
    refresh_token: str


class APIKeyCreateRequest(BaseModel):
    name: str = "API Key"


class APIKeyResponse(BaseModel):
    id: int
    token: str
    name: str
    created_at: datetime
    expires_at: datetime
    message: str = "Save this token - it won't be shown again"


class CreditBalanceResponse(BaseModel):
    balance: int
    user_id: int


class CreditHistoryResponse(BaseModel):
    transactions: List[Dict[str, Any]]


class CreditPackage(BaseModel):
    id: str
    name: str
    credits: int
    price_cents: int
    popular: bool = False


class PurchaseRequest(BaseModel):
    package_id: str


class PurchaseResponse(BaseModel):
    checkout_url: str
    session_id: str


class PredictRequest(BaseModel):
    symbol: str = Field(..., description="Stock ticker symbol (e.g., AAPL, NVDA)")
    mode: str = Field(default="quick", description="Prediction mode: 'quick' (2 credits) or 'full' (5 credits)")
    forecast_days: int = Field(default=5, ge=1, le=30, description="Days to forecast")
    model_type: str = Field(default="lstm", description="Model type: lstm, gru, xgboost, random_forest")


class AnalyzeRequest(BaseModel):
    symbol: str = Field(..., description="Stock ticker symbol")
    mode: str = Field(default="quick", description="Analysis mode: 'quick' (3 credits) or 'debate' (10 credits)")
    skip_cache: bool = Field(default=False, description="Skip cache and force fresh analysis (still costs credits)")


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str
    symbol: str
    mode: str
    cost_credits: int
    poll_url: str
    estimated_seconds: int


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    symbol: str
    job_type: str
    mode: str
    cost_credits: int
    created_at: datetime
    completed_at: Optional[datetime] = None
    result: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None


class CachedAnalysisResponse(BaseModel):
    status: str = "completed"
    symbol: str
    mode: str
    result: Dict[str, Any]
    from_cache: bool = True
    cached_at: Optional[str] = None
    hit_count: int
    cost_credits: int = 0


class ReportRunResponse(BaseModel):
    id: str
    schedule_name: str
    run_key: str
    status: str
    total_items: int
    completed_items: int
    failed_items: int
    tickers: List[str]
    task_types: List[str]
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    progress_pct: float = 0.0


class ReportArtifactResponse(BaseModel):
    id: str
    run_id: str
    ticker: str
    task_type: str
    mode: Optional[str] = None
    status: str
    direction: Optional[str] = None
    confidence: Optional[float] = None
    summary: Optional[str] = None
    engine: Optional[str] = None
    processing_time_seconds: Optional[float] = None
    generated_at: Optional[datetime] = None
    schedule_name: Optional[str] = None
    run_key: Optional[str] = None


class LatestRunResponse(BaseModel):
    id: str
    schedule_name: str
    run_key: str
    status: str
    total_items: int
    completed_items: int
    failed_items: int
    completed_at: Optional[datetime] = None


class ArtifactListResponse(BaseModel):
    run_id: str
    total: int
    artifacts: List[ReportArtifactResponse]


class TickerArtifactsResponse(BaseModel):
    ticker: str
    total: int
    artifacts: List[ReportArtifactResponse]


CREDIT_PACKAGES = [
    CreditPackage(id="starter", name="Starter Pack", credits=50, price_cents=499),
    CreditPackage(id="pro", name="Pro Pack", credits=200, price_cents=1499, popular=True),
    CreditPackage(id="power", name="Power Pack", credits=500, price_cents=2999),
    CreditPackage(id="enterprise", name="Enterprise Pack", credits=2000, price_cents=9999),
]


async def get_current_user(
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key")
) -> Dict[str, Any]:
    """Authenticate user via JWT token or API key."""
    
    if x_api_key and x_api_key.startswith("pmml_"):
        user_info = APITokenRepository.validate_token(x_api_key)
        if user_info:
            return {
                'user_id': user_info['user_id'],
                'email': user_info['email'],
                'tier': user_info['tier'],
                'is_paid': user_info['is_paid'],
                'auth_type': 'api_key'
            }
        raise HTTPException(status_code=401, detail="Invalid or expired API key")
    
    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:]
        payload = verify_jwt_token(token)
        if payload:
            return {
                'user_id': payload['user_id'],
                'email': payload['email'],
                'scopes': payload.get('scopes', []),
                'auth_type': 'jwt'
            }
        raise HTTPException(status_code=401, detail="Invalid or expired JWT token")
    
    raise HTTPException(
        status_code=401, 
        detail="Authentication required. Provide 'Authorization: Bearer <token>' or 'X-API-Key: <key>' header"
    )


@app.get("/")
async def root():
    """API health check and info."""
    return {
        "service": "PreMarketML API",
        "version": "1.0.0",
        "status": "healthy",
        "docs": "/docs",
        "endpoints": {
            "auth": "/auth/token",
            "credits": "/credits/balance",
            "predict": "/predict",
            "analyze": "/agent/analyze",
            "jobs": "/job/{job_id}"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.post("/auth/token", response_model=LoginResponse)
async def login(request: LoginRequest):
    """Authenticate with email/password and get JWT tokens."""
    try:
        from utils.auth import login_user
        
        result = login_user(request.email, request.password)
        
        if not result['success']:
            raise HTTPException(status_code=401, detail=result['message'])
        
        user = result['user']
        access_token = create_jwt_token(user['id'], user['email'])
        refresh_token = create_refresh_token(user['id'])
        
        return LoginResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            user={
                'id': user['id'],
                'email': user['email'],
                'tier': user.get('tier', 'free')
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Login error: {e}")
        raise HTTPException(status_code=500, detail="Authentication service error")


@app.post("/auth/refresh")
async def refresh_token(request: RefreshRequest):
    """Refresh an access token using a refresh token."""
    payload = verify_refresh_token(request.refresh_token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")
    
    try:
        from utils.auth import get_user_by_id
        
        user = get_user_by_id(payload['user_id'])
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        access_token = create_jwt_token(user['id'], user['email'])
        
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": 86400
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Refresh error: {e}")
        raise HTTPException(status_code=500, detail="Token refresh failed")


@app.post("/auth/api-key", response_model=APIKeyResponse)
async def create_api_key(
    request: APIKeyCreateRequest,
    user: Dict = Depends(get_current_user)
):
    """Create a new API key for programmatic access."""
    result = APITokenRepository.create_token(user['user_id'], request.name)
    if not result:
        raise HTTPException(status_code=500, detail="Failed to create API key")
    
    return APIKeyResponse(**result)


@app.get("/auth/api-keys")
async def list_api_keys(user: Dict = Depends(get_current_user)):
    """List all API keys for the authenticated user."""
    tokens = APITokenRepository.list_tokens(user['user_id'])
    return {"api_keys": tokens}


@app.delete("/auth/api-key/{key_id}")
async def revoke_api_key(key_id: int, user: Dict = Depends(get_current_user)):
    """Revoke an API key."""
    success = APITokenRepository.revoke_token(key_id, user['user_id'])
    if not success:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"message": "API key revoked"}


@app.get("/credits/balance", response_model=CreditBalanceResponse)
async def get_credit_balance(user: Dict = Depends(get_current_user)):
    """Get current credit balance."""
    balance = CreditLedger.get_balance(user['user_id'])
    return CreditBalanceResponse(balance=balance, user_id=user['user_id'])


@app.get("/credits/history", response_model=CreditHistoryResponse)
async def get_credit_history(
    limit: int = 50,
    user: Dict = Depends(get_current_user)
):
    """Get credit transaction history."""
    transactions = CreditLedger.get_history(user['user_id'], limit)
    return CreditHistoryResponse(transactions=transactions)


@app.get("/credits/packages")
async def get_credit_packages():
    """Get available credit packages."""
    return {"packages": [p.model_dump() for p in CREDIT_PACKAGES]}


@app.get("/credits/pricing")
async def get_pricing():
    """Get credit costs for different operations."""
    return {
        "operations": {
            "predict_quick": {"credits": CREDIT_COSTS['predict_quick'], "description": "Quick LSTM prediction (5-day forecast)"},
            "predict_full": {"credits": CREDIT_COSTS['predict_full'], "description": "Full prediction with multiple models"},
            "agent_quick": {"credits": CREDIT_COSTS['agent_quick'], "description": "Quick AI market analysis"},
            "agent_debate": {"credits": CREDIT_COSTS['agent_debate'], "description": "Full bull vs bear debate with transcript"}
        },
        "packages": [p.model_dump() for p in CREDIT_PACKAGES]
    }


@app.post("/credits/purchase", response_model=PurchaseResponse)
async def purchase_credits(
    request: PurchaseRequest,
    user: Dict = Depends(get_current_user)
):
    """Start a Stripe checkout session to purchase credits."""
    package = next((p for p in CREDIT_PACKAGES if p.id == request.package_id), None)
    if not package:
        raise HTTPException(status_code=400, detail="Invalid package ID")
    
    try:
        import stripe
        from utils.stripe_client import init_stripe
        
        if not init_stripe():
            raise HTTPException(status_code=503, detail="Payment service unavailable")
        
        base_url = os.environ.get('REPLIT_DEV_DOMAIN', 'localhost:5000')
        if not base_url.startswith('http'):
            base_url = f"https://{base_url}"
        
        session = stripe.checkout.Session.create(
            payment_method_types=['card'],
            line_items=[{
                'price_data': {
                    'currency': 'usd',
                    'unit_amount': package.price_cents,
                    'product_data': {
                        'name': f"PreMarketML {package.name}",
                        'description': f"{package.credits} API credits"
                    }
                },
                'quantity': 1
            }],
            mode='payment',
            success_url=f"{base_url}/api/credits/success?session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{base_url}/api/credits/cancel",
            metadata={
                'user_id': str(user['user_id']),
                'package_id': package.id,
                'credits': str(package.credits),
                'type': 'credit_purchase'
            }
        )
        
        return PurchaseResponse(checkout_url=session.url, session_id=session.id)
    except Exception as e:
        logger.error(f"Stripe checkout error: {e}")
        raise HTTPException(status_code=500, detail="Failed to create checkout session")


@app.get("/credits/success")
async def credits_success(session_id: str):
    """Handle successful credit purchase callback."""
    try:
        import stripe
        from utils.stripe_client import init_stripe
        
        init_stripe()
        session = stripe.checkout.Session.retrieve(session_id)
        
        if session.payment_status != 'paid':
            return JSONResponse({"status": "pending", "message": "Payment not yet confirmed"})
        
        user_id = int(session.metadata.get('user_id'))
        credits = int(session.metadata.get('credits'))
        package_id = session.metadata.get('package_id')
        
        result = CreditLedger.add_credits(
            user_id=user_id,
            amount=credits,
            entry_type=LedgerEntryType.PURCHASE.value,
            description=f"Purchased {package_id} pack",
            stripe_session_id=session_id,
            idempotency_key=f"purchase_{session_id}"
        )
        
        if result:
            new_balance = CreditLedger.get_balance(user_id)
            return JSONResponse({
                "status": "success",
                "message": f"Added {credits} credits to your account",
                "credits_added": credits,
                "new_balance": new_balance
            })
        else:
            return JSONResponse({"status": "already_processed", "message": "Credits already added"})
    except Exception as e:
        logger.error(f"Credits success error: {e}")
        return JSONResponse({"status": "error", "message": "Failed to process payment"}, status_code=500)


@app.post("/stripe/webhook")
async def stripe_webhook(request: Request):
    """Handle Stripe webhook events for credit purchases."""
    try:
        import stripe
        from utils.stripe_client import init_stripe
        
        init_stripe()
        payload = await request.body()
        sig_header = request.headers.get('stripe-signature')
        webhook_secret = os.environ.get('STRIPE_WEBHOOK_SECRET')
        
        if webhook_secret and sig_header:
            try:
                event = stripe.Webhook.construct_event(payload, sig_header, webhook_secret)
            except stripe.error.SignatureVerificationError:
                raise HTTPException(status_code=400, detail="Invalid signature")
        else:
            event = json.loads(payload)
        
        if event['type'] == 'checkout.session.completed':
            session = event['data']['object']
            
            if session.get('metadata', {}).get('type') == 'credit_purchase':
                if session['payment_status'] == 'paid':
                    user_id = int(session['metadata']['user_id'])
                    credits = int(session['metadata']['credits'])
                    
                    CreditLedger.add_credits(
                        user_id=user_id,
                        amount=credits,
                        entry_type=LedgerEntryType.PURCHASE.value,
                        description=f"Webhook: purchased {session['metadata']['package_id']} pack",
                        stripe_session_id=session['id'],
                        idempotency_key=f"webhook_{session['id']}"
                    )
                    logger.info(f"Added {credits} credits to user {user_id} via webhook")
        
        return {"received": True}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Webhook error: {e}")
        return {"received": True, "error": str(e)}


@app.post("/predict", response_model=JobSubmitResponse)
async def submit_prediction(
    request: PredictRequest,
    user: Dict = Depends(get_current_user)
):
    """Submit a stock prediction job. Deducts credits immediately."""
    cost_key = 'predict_full' if request.mode == 'full' else 'predict_quick'
    cost = CREDIT_COSTS.get(cost_key, 2)
    
    balance = CreditLedger.get_balance(user['user_id'])
    if balance < cost:
        raise HTTPException(
            status_code=402, 
            detail=f"Insufficient credits. Required: {cost}, Available: {balance}"
        )
    
    job = APIJobRepository.create_job(
        user_id=user['user_id'],
        job_type=JobType.PREDICT.value,
        symbol=request.symbol.upper(),
        mode=request.mode,
        cost_credits=cost,
        config={
            'forecast_days': request.forecast_days,
            'model_type': request.model_type
        }
    )
    
    if not job:
        raise HTTPException(status_code=500, detail="Failed to create job")
    
    debit = CreditLedger.debit_credits(
        user_id=user['user_id'],
        amount=cost,
        job_id=job['id'],
        description=f"Prediction: {request.symbol} ({request.mode})"
    )
    
    if not debit:
        raise HTTPException(status_code=402, detail="Failed to debit credits")
    
    estimated_time = 60 if request.mode == 'quick' else 180
    
    return JobSubmitResponse(
        job_id=job['id'],
        status=job['status'],
        symbol=job['symbol'],
        mode=job['mode'],
        cost_credits=cost,
        poll_url=f"/job/{job['id']}",
        estimated_seconds=estimated_time
    )


@app.post("/agent/analyze")
async def submit_analysis(
    request: AnalyzeRequest,
    user: Dict = Depends(get_current_user)
):
    """Submit an AI market analysis job. Returns cached result if available (0 credits) or creates a new job.
    
    Cache behavior:
    - Quick mode: cached for 12 hours
    - Debate mode: cached for 48 hours
    - Use skip_cache=true to force fresh analysis (costs credits)
    
    Deduplication:
    - If another job for the same ticker/mode is already running, returns that job (0 credits)
    """
    symbol = request.symbol.upper()
    mode = request.mode
    
    if not request.skip_cache:
        cached = AnalysisCache.get_cached(ticker=symbol, mode=mode)
        if cached:
            logger.info(f"Cache hit for {symbol} ({mode}) - hit #{cached['hit_count']}")
            return CachedAnalysisResponse(
                symbol=symbol,
                mode=mode,
                result=cached['result'],
                from_cache=True,
                cached_at=cached['cached_at'],
                hit_count=cached['hit_count'],
                cost_credits=0
            )
        
        in_flight = APIJobRepository.find_in_flight_job(
            job_type=JobType.AGENT_ANALYZE.value,
            symbol=symbol,
            mode=mode
        )
        if in_flight:
            logger.info(f"In-flight job found for {symbol} ({mode}) - reusing job {in_flight['id']}")
            estimated_time = 120 if mode == 'quick' else 300
            return JobSubmitResponse(
                job_id=in_flight['id'],
                status=in_flight['status'],
                symbol=symbol,
                mode=mode,
                cost_credits=0,
                poll_url=f"/job/{in_flight['id']}",
                estimated_seconds=estimated_time
            )
    
    cost_key = 'agent_debate' if mode == 'debate' else 'agent_quick'
    cost = CREDIT_COSTS.get(cost_key, 3)
    
    balance = CreditLedger.get_balance(user['user_id'])
    if balance < cost:
        raise HTTPException(
            status_code=402,
            detail=f"Insufficient credits. Required: {cost}, Available: {balance}"
        )
    
    job = APIJobRepository.create_job(
        user_id=user['user_id'],
        job_type=JobType.AGENT_ANALYZE.value,
        symbol=symbol,
        mode=mode,
        cost_credits=cost,
        config={
            'analysis_type': mode,
            'skip_cache': request.skip_cache
        }
    )
    
    if not job:
        raise HTTPException(status_code=500, detail="Failed to create job")
    
    debit = CreditLedger.debit_credits(
        user_id=user['user_id'],
        amount=cost,
        job_id=job['id'],
        description=f"AI Analysis: {symbol} ({mode})"
    )
    
    if not debit:
        raise HTTPException(status_code=402, detail="Failed to debit credits")
    
    estimated_time = 120 if mode == 'quick' else 300
    
    return JobSubmitResponse(
        job_id=job['id'],
        status=job['status'],
        symbol=job['symbol'],
        mode=job['mode'],
        cost_credits=cost,
        poll_url=f"/job/{job['id']}",
        estimated_seconds=estimated_time
    )


@app.get("/job/{job_id}", response_model=JobStatusResponse)
async def get_job_status(
    job_id: str,
    user: Dict = Depends(get_current_user)
):
    """Get the status and results of a job."""
    job = APIJobRepository.get_job(job_id, user['user_id'])
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return JobStatusResponse(
        job_id=job['id'],
        status=job['status'],
        symbol=job['symbol'],
        job_type=job['job_type'],
        mode=job['mode'],
        cost_credits=job['cost_credits'],
        created_at=job['created_at'],
        completed_at=job.get('completed_at'),
        result=job.get('result'),
        error_message=job.get('error_message')
    )


@app.get("/jobs")
async def list_jobs(
    limit: int = 20,
    user: Dict = Depends(get_current_user)
):
    """List recent jobs for the authenticated user."""
    jobs = APIJobRepository.list_user_jobs(user['user_id'], limit)
    return {"jobs": jobs}


@app.get("/reports/runs/{run_id}", response_model=ReportRunResponse)
async def get_report_run(run_id: str):
    """Get a report run with progress, counters, status, and ticker/task lists.
    
    Public endpoint - no authentication required for scheduled report data.
    """
    run = ReportRunRepository.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Report run not found")
    
    total = run.get('total_items', 0) or 0
    completed = run.get('completed_items', 0) or 0
    progress_pct = (completed / total * 100) if total > 0 else 0.0
    
    return ReportRunResponse(
        id=str(run['id']),
        schedule_name=run.get('schedule_name', ''),
        run_key=run.get('run_key', ''),
        status=run.get('status', 'unknown'),
        total_items=total,
        completed_items=completed,
        failed_items=run.get('failed_items', 0) or 0,
        tickers=run.get('tickers', []) or [],
        task_types=run.get('task_types', []) or [],
        created_at=run.get('created_at'),
        started_at=run.get('started_at'),
        completed_at=run.get('completed_at'),
        duration_seconds=run.get('duration_seconds'),
        progress_pct=round(progress_pct, 1)
    )


@app.get("/reports/runs/{run_id}/artifacts", response_model=ArtifactListResponse)
async def get_report_run_artifacts(run_id: str, limit: int = 100, offset: int = 0):
    """Get artifacts for a report run with status and summary fields.
    
    Public endpoint - no authentication required for scheduled report data.
    """
    run = ReportRunRepository.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Report run not found")
    
    artifacts = ReportArtifactRepository.get_artifacts_for_run(run_id)
    
    artifact_responses = []
    for a in artifacts[offset:offset + limit]:
        direction = normalize_direction(a.get('direction')) if a.get('direction') else None
        artifact_responses.append(ReportArtifactResponse(
            id=str(a['id']),
            run_id=str(a['run_id']),
            ticker=a.get('ticker', ''),
            task_type=a.get('task_type', ''),
            mode=a.get('mode'),
            status=a.get('status', 'pending'),
            direction=direction,
            confidence=a.get('confidence'),
            summary=a.get('summary'),
            engine=a.get('engine'),
            processing_time_seconds=a.get('processing_time_seconds'),
            generated_at=a.get('generated_at')
        ))
    
    return ArtifactListResponse(
        run_id=run_id,
        total=len(artifacts),
        artifacts=artifact_responses
    )


@app.get("/reports/latest", response_model=LatestRunResponse)
async def get_latest_report_run(schedule_name: str):
    """Get the latest completed run for a schedule.
    
    Public endpoint - no authentication required for scheduled report data.
    """
    run = ReportRunRepository.get_latest_completed_run(schedule_name)
    if not run:
        raise HTTPException(status_code=404, detail=f"No completed runs found for schedule '{schedule_name}'")
    
    return LatestRunResponse(
        id=str(run['id']),
        schedule_name=run.get('schedule_name', ''),
        run_key=run.get('run_key', ''),
        status=run.get('status', 'completed'),
        total_items=run.get('total_items', 0) or 0,
        completed_items=run.get('completed_items', 0) or 0,
        failed_items=run.get('failed_items', 0) or 0,
        completed_at=run.get('completed_at')
    )


@app.get("/reports/ticker/{symbol}", response_model=TickerArtifactsResponse)
async def get_ticker_artifacts(
    symbol: str,
    limit: int = 30,
    task_type: Optional[str] = None
):
    """Get recent artifacts for a specific ticker.
    
    Public endpoint - no authentication required for scheduled report data.
    
    Args:
        symbol: Stock ticker symbol (e.g., AAPL, NVDA)
        limit: Maximum number of artifacts to return (default 30, max 100)
        task_type: Optional filter by task type (e.g., 'lstm_prediction', 'technical_analysis')
    """
    if limit > 100:
        limit = 100
    
    ticker = symbol.upper()
    artifacts = ReportArtifactRepository.get_artifacts_for_ticker(ticker, limit, task_type)
    
    artifact_responses = []
    for a in artifacts:
        direction = normalize_direction(a.get('direction')) if a.get('direction') else None
        artifact_responses.append(ReportArtifactResponse(
            id=str(a['id']),
            run_id=str(a['run_id']),
            ticker=a.get('ticker', ''),
            task_type=a.get('task_type', ''),
            mode=a.get('mode'),
            status=a.get('status', 'pending'),
            direction=direction,
            confidence=a.get('confidence'),
            summary=a.get('summary'),
            engine=a.get('engine'),
            processing_time_seconds=a.get('processing_time_seconds'),
            generated_at=a.get('generated_at'),
            schedule_name=a.get('schedule_name'),
            run_key=a.get('run_key')
        ))
    
    return TickerArtifactsResponse(
        ticker=ticker,
        total=len(artifact_responses),
        artifacts=artifact_responses
    )


class ScheduleTemplateResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    tickers: List[str]
    tickers_source: str
    task_types: List[str]
    lookback_days: int
    forecast_days: int
    epochs: int
    model_type: str
    backend_routing: Dict[str, str]
    schedule_cron: Optional[str]
    is_enabled: bool
    created_at: Optional[datetime]
    updated_at: Optional[datetime]


@app.get("/admin/templates", response_model=List[ScheduleTemplateResponse])
async def get_schedule_templates(user: dict = Depends(get_current_user)):
    """Get all schedule templates. Requires admin authentication."""
    if user.get('tier') != 'admin':
        raise HTTPException(status_code=403, detail="Admin access required")
    
    templates = ScheduleTemplateRepository.get_all()
    return [ScheduleTemplateResponse(
        id=t['id'],
        name=t['name'],
        description=t.get('description'),
        tickers=t.get('tickers', []),
        tickers_source=t.get('tickers_source', 'manual'),
        task_types=t.get('task_types', []),
        lookback_days=t.get('lookback_days', 60),
        forecast_days=t.get('forecast_days', 5),
        epochs=t.get('epochs', 50),
        model_type=t.get('model_type', 'lstm'),
        backend_routing=t.get('backend_routing', {}),
        schedule_cron=t.get('schedule_cron'),
        is_enabled=t.get('is_enabled', False),
        created_at=t.get('created_at'),
        updated_at=t.get('updated_at')
    ) for t in templates]


@app.post("/admin/templates/{template_id}/toggle")
async def toggle_template(template_id: str, enabled: bool, user: dict = Depends(get_current_user)):
    """Enable or disable a schedule template."""
    if user.get('tier') != 'admin':
        raise HTTPException(status_code=403, detail="Admin access required")
    
    success = ScheduleTemplateRepository.toggle_enabled(template_id, enabled)
    if not success:
        raise HTTPException(status_code=404, detail=f"Template '{template_id}' not found")
    
    return {"success": True, "template_id": template_id, "is_enabled": enabled}


@app.get("/admin/runs/{run_id}/download")
async def download_report_artifact(
    run_id: str,
    ticker: str = Query(..., description="Stock ticker symbol"),
    task: str = Query(None, description="Task type (optional, defaults to first available)"),
    type: str = Query("pdf", description="File type: pdf, html, or json"),
    user: dict = Depends(get_current_user)
):
    """
    Download a report artifact file for a specific run/ticker.
    
    Requires admin authentication. Resolves paths server-side from run_id
    and validates paths stay within allowed base directory.
    
    Args:
        run_id: UUID of the report run
        ticker: Stock ticker symbol (e.g., MSFT)
        task: Task type filter (optional)
        type: File type - pdf, html, or json (default: pdf)
    """
    if user.get('tier') != 'admin':
        raise HTTPException(status_code=403, detail="Admin access required")
    
    run = ReportRunRepository.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    
    schedule_name = run.get('schedule_name', '')
    run_key = run.get('run_key', '')
    
    from pathlib import Path
    
    REPORTS_BASE_DIR = Path("reports").resolve()
    
    if type not in ("pdf", "html", "json"):
        raise HTTPException(status_code=400, detail="Invalid file type. Must be pdf, html, or json")
    
    ticker_upper = ticker.upper()
    
    if not ticker_upper or not schedule_name or not run_key:
        raise HTTPException(status_code=400, detail="Invalid path components")
    
    file_name = f"report.{type}"
    file_path = (REPORTS_BASE_DIR / schedule_name / run_key / ticker_upper / file_name).resolve()
    
    try:
        file_path.relative_to(REPORTS_BASE_DIR)
    except ValueError:
        logger.warning(f"Path traversal attempt blocked: {file_path} not under {REPORTS_BASE_DIR}")
        raise HTTPException(status_code=403, detail="Access denied")
    
    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Report file not found. Run may not have been published yet."
        )
    
    media_types = {
        "pdf": "application/pdf",
        "html": "text/html",
        "json": "application/json"
    }
    media_type = media_types.get(type, "application/octet-stream")
    
    safe_filename = f"{ticker_upper}_{schedule_name}_{run_key}_report.{type}".replace("/", "_").replace("\\", "_")
    
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=safe_filename
    )


@app.post("/admin/runs/{run_id}/publish")
async def publish_run(run_id: str, user: dict = Depends(get_current_user)):
    """
    Manually trigger publishing for a completed run.
    
    This generates all PDF/HTML/JSON files and stores paths in the database.
    Validates that the run has at least one completed artifact before publishing.
    """
    if user.get('tier') != 'admin':
        raise HTTPException(status_code=403, detail="Admin access required")
    
    run = ReportRunRepository.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    
    status = run.get('status')
    if status not in ('completed', 'partial'):
        raise HTTPException(
            status_code=400,
            detail=f"Run must be completed or partial to publish. Current status: {status}"
        )
    
    completed_items = run.get('completed_items', 0)
    if completed_items == 0:
        raise HTTPException(
            status_code=400,
            detail="Run has no completed artifacts to publish"
        )
    
    from utils.report_publisher import publish_completed_run
    
    bundle_path = publish_completed_run(run_id)
    
    if not bundle_path:
        raise HTTPException(status_code=500, detail="Failed to publish run. Check server logs for details.")
    
    tickers = run.get('tickers', [])
    download_urls = {}
    for ticker in tickers:
        download_urls[ticker] = f"/admin/runs/{run_id}/download?ticker={ticker}&type=pdf"
    
    return {
        "success": True,
        "run_id": run_id,
        "hasBundle": True,
        "artifacts_published": completed_items,
        "downloadUrls": download_urls,
        "message": "Run published successfully"
    }


@app.on_event("startup")
async def startup_event():
    """Initialize API on startup."""
    logger.info("Initializing PreMarketML API...")
    init_api_tables()
    init_scheduler_tables()
    ScheduleTemplateRepository.seed_defaults()
    logger.info("API ready")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
