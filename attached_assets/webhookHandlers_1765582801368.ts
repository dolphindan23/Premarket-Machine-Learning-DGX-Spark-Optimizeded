import { getStripeSync, getUncachableStripeClient } from './stripeClient';
import { storage } from './storage';
import Stripe from 'stripe';

export class WebhookHandlers {
  static async processWebhook(payload: Buffer, signature: string, uuid: string): Promise<void> {
    if (!Buffer.isBuffer(payload)) {
      throw new Error(
        'STRIPE WEBHOOK ERROR: Payload must be a Buffer. ' +
        'Received type: ' + typeof payload + '. ' +
        'This usually means express.json() parsed the body before reaching this handler. ' +
        'FIX: Ensure webhook route is registered BEFORE app.use(express.json()).'
      );
    }

    // Process with stripe-replit-sync first
    const sync = await getStripeSync();
    await sync.processWebhook(payload, signature, uuid);
    
    // Parse the event for custom handling (seller subscriptions)
    try {
      const event = JSON.parse(payload.toString()) as Stripe.Event;
      await WebhookHandlers.handleSellerSubscriptionEvents(event);
    } catch (error) {
      console.error("Error processing custom webhook logic:", error);
    }
  }
  
  static async handleSellerSubscriptionEvents(event: Stripe.Event): Promise<void> {
    const eventType = event.type;
    
    // Handle subscription events
    if (eventType.startsWith('customer.subscription.')) {
      const subscription = event.data.object as Stripe.Subscription;
      
      // Check if this is a seller subscription
      if (subscription.metadata?.type !== 'seller_subscription') {
        return;
      }
      
      const userId = subscription.metadata?.userId;
      if (!userId) {
        console.error("Seller subscription webhook: missing userId in metadata");
        return;
      }
      
      console.log(`[webhook] Seller subscription event: ${eventType} for user ${userId}`);
      
      switch (eventType) {
        case 'customer.subscription.created':
        case 'customer.subscription.updated':
          // Subscription created or updated
          const isActive = subscription.status === 'active' || subscription.status === 'trialing';
          await storage.updateUserSellerSubscription(userId, {
            stripeSubscriptionId: subscription.id,
            isSellerSubscribed: isActive,
            sellerSubscribedAt: isActive ? new Date(subscription.created * 1000) : undefined,
            sellerSubscriptionStatus: subscription.status,
          });
          console.log(`[webhook] Updated seller subscription for user ${userId}: ${subscription.status}`);
          break;
          
        case 'customer.subscription.deleted':
          // Subscription cancelled/ended
          await storage.updateUserSellerSubscription(userId, {
            isSellerSubscribed: false,
            sellerSubscriptionStatus: 'cancelled',
          });
          console.log(`[webhook] Cancelled seller subscription for user ${userId}`);
          break;
      }
    }
    
    // Handle checkout session completed (for immediate subscription activation)
    if (eventType === 'checkout.session.completed') {
      const session = event.data.object as Stripe.Checkout.Session;
      
      // Check if this is a seller subscription checkout
      if (session.metadata?.type !== 'seller_subscription') {
        return;
      }
      
      const userId = session.metadata?.userId;
      if (!userId) {
        console.error("Seller subscription checkout: missing userId in metadata");
        return;
      }
      
      // Get the subscription from the session
      if (session.subscription) {
        const stripe = await getUncachableStripeClient();
        const subscription = await stripe.subscriptions.retrieve(session.subscription as string);
        
        const isActive = subscription.status === 'active' || subscription.status === 'trialing';
        await storage.updateUserSellerSubscription(userId, {
          stripeSubscriptionId: subscription.id,
          isSellerSubscribed: isActive,
          sellerSubscribedAt: isActive ? new Date() : undefined,
          sellerSubscriptionStatus: subscription.status,
        });
        console.log(`[webhook] Checkout completed - activated seller subscription for user ${userId}`);
      }
    }
  }
}
