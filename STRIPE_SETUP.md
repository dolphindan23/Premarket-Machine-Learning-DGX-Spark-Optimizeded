# Stripe Setup Instructions

## Getting Your Stripe API Keys

### Step 1: Create a Stripe Account
1. Go to https://stripe.com
2. Click "Start now" to create a free account
3. Complete the signup process

### Step 2: Get Your API Keys
1. Log into your Stripe Dashboard: https://dashboard.stripe.com
2. Click "Developers" in the left sidebar
3. Click "API keys"
4. You'll see two keys:
   - **Publishable key** (starts with `pk_test_...` for test mode)
   - **Secret key** (starts with `sk_test_...` for test mode)

### Step 3: Add Keys to Your Replit App
1. In your Replit workspace, click the "Secrets" tab (lock icon) in the left sidebar
2. Add these two secrets:
   - Key: `STRIPE_SECRET_KEY`, Value: Your secret key (sk_test_...)
   - Key: `STRIPE_PUBLISHABLE_KEY`, Value: Your publishable key (pk_test_...)

### Step 4: Create Stripe Products (For Subscriptions)
1. In Stripe Dashboard, go to "Products" in the left sidebar
2. Click "Add product"
3. Create a product for the monthly subscription:
   - Name: "Stock Predictor Premium"
   - Description: "Unlimited CSV uploads and predictions"
   - Pricing: $14.99 USD / month (recurring)
4. After creating, copy the **Price ID** (starts with `price_...`)
5. Add this to Replit Secrets:
   - Key: `STRIPE_PRICE_ID_MONTHLY`, Value: Your price ID

### Step 5: Set Up Webhook (For Production)
Webhooks allow Stripe to notify your app when payments succeed or subscriptions change.

1. In Stripe Dashboard, go to "Developers" → "Webhooks"
2. Click "Add endpoint"
3. Set the endpoint URL to: `https://your-replit-app.replit.app/stripe-webhook`
4. Select these events to listen for:
   - `payment_intent.succeeded`
   - `customer.subscription.created`
   - `customer.subscription.updated`
   - `customer.subscription.deleted`
5. Copy the **Signing secret** (starts with `whsec_...`)
6. Add to Replit Secrets:
   - Key: `STRIPE_WEBHOOK_SECRET`, Value: Your webhook signing secret

## Test Mode vs Live Mode

### Test Mode (Development)
- Use keys that start with `pk_test_` and `sk_test_`
- Use test card numbers: `4242 4242 4242 4242` (any future expiry, any CVC)
- No real money is charged
- Perfect for development and testing

### Live Mode (Production)
- Switch to live keys: `pk_live_` and `sk_live_`
- Real cards and real money
- Must complete Stripe account verification first
- Only use when ready to accept real payments

## Pricing Summary
Your app will have:
- **Free Tier**: 1 CSV upload (no payment required)
- **Pay-per-Use**: $2.99 per CSV upload
- **Monthly Subscription**: $14.99/month for unlimited uploads

## Cost Analysis
**Stripe Fees:**
- One-time payments: 2.9% + $0.30 = ~$0.39 per $2.99 charge
- Subscriptions: 2.9% + $0.30 = ~$0.73 per $14.99 charge
- Your net revenue: $2.60 per CSV or $14.26 per subscription

**Your Costs per User:**
- OpenAI API (CSV cleaning): ~$0.01-0.05
- HuggingFace API (pattern detection): ~$0.000024
- Replit hosting: Covered by monthly credits for moderate traffic

**Profit Margins:**
- Pay-per-use: $2.60 - $0.05 = ~$2.55 profit per CSV (85% margin)
- Subscription: $14.26 - ($0.05 × uploads) = Highly profitable after 5 uploads/month

## Support
- Stripe Documentation: https://stripe.com/docs
- Stripe Support: https://support.stripe.com
- Test Cards: https://stripe.com/docs/testing
