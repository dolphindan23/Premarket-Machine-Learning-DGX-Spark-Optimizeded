import { 
  type User, 
  type InsertUser,
  type UpsertUser,
  type Cluster,
  type InsertCluster,
  type ClusterNode,
  type InsertClusterNode,
  type App,
  type InsertApp,
  type Deployment,
  type InsertDeployment,
  type Resource,
  type InsertResource,
  type Collection,
  type InsertCollection,
  type CollectionItem,
  type SparkStack,
  type InsertSparkStack,
  type UpdateNodeMetrics,
  type ActivityLog,
  type MarketplaceListing,
  type InsertMarketplaceListing,
  type MarketplaceOrder,
  type InsertMarketplaceOrder,
  type PlatformSetting,
  type PlatformAnnouncement,
  type InsertAnnouncement,
  type Job,
  type InsertJob,
  type JobLog,
  type InsertJobLog,
  type NewsletterSubscriber,
  type ForumCategory,
  type ForumThread,
  type InsertForumThread,
  type ForumPost,
  type InsertForumPost,
  type ForumThreadLike,
  type ForumPostLike,
  type PurchaseCode,
  type InsertPurchaseCode,
  type ProductFile,
  type InsertProductFile,
  users,
  clusters,
  clusterNodes,
  apps,
  deployments,
  resources,
  collections,
  collectionItems,
  sparkStacks,
  activityLogs,
  marketplaceListings,
  marketplaceOrders,
  platformSettings,
  platformAnnouncements,
  jobs,
  jobLogs,
  newsletterSubscribers,
  forumCategories,
  forumThreads,
  forumPosts,
  forumThreadLikes,
  forumPostLikes,
  purchaseCodes,
  productFiles
} from "@shared/schema";
import { db } from "./db";
import { eq, desc, or, and, ilike, count, sql } from "drizzle-orm";

export interface IStorage {
  getUser(id: string): Promise<User | undefined>;
  getUserByUsername(username: string): Promise<User | undefined>;
  createUser(user: InsertUser): Promise<User>;
  upsertUser(user: UpsertUser): Promise<User>;
  
  getClusters(userId?: string): Promise<Cluster[]>;
  getCluster(id: string): Promise<Cluster | undefined>;
  getClusterByToken(token: string): Promise<Cluster | undefined>;
  createCluster(cluster: InsertCluster): Promise<Cluster>;
  updateCluster(id: string, data: Partial<InsertCluster>): Promise<Cluster | undefined>;
  deleteCluster(id: string): Promise<void>;

  getClusterNodes(clusterId: string): Promise<ClusterNode[]>;
  getClusterNode(id: string): Promise<ClusterNode | undefined>;
  createClusterNode(node: InsertClusterNode): Promise<ClusterNode>;
  updateClusterNode(id: string, data: Partial<InsertClusterNode>): Promise<ClusterNode | undefined>;
  deleteClusterNode(id: string): Promise<void>;
  
  getApps(): Promise<App[]>;
  getApp(id: string): Promise<App | undefined>;
  createApp(app: InsertApp): Promise<App>;
  
  getDeployments(): Promise<Deployment[]>;
  getDeploymentsByCluster(clusterId: string): Promise<Deployment[]>;
  getDeployment(id: string): Promise<Deployment | undefined>;
  createDeployment(deployment: InsertDeployment): Promise<Deployment>;
  updateDeployment(id: string, data: Partial<InsertDeployment>): Promise<Deployment | undefined>;
  deleteDeployment(id: string): Promise<void>;

  getResources(userId?: string, type?: string): Promise<Resource[]>;
  getResource(id: string): Promise<Resource | undefined>;
  createResource(resource: InsertResource): Promise<Resource>;
  updateResource(id: string, data: Partial<InsertResource>): Promise<Resource | undefined>;
  deleteResource(id: string): Promise<void>;

  getCollections(userId: string): Promise<Collection[]>;
  getCollection(id: string): Promise<Collection | undefined>;
  createCollection(collection: InsertCollection): Promise<Collection>;
  updateCollection(id: string, data: Partial<InsertCollection>): Promise<Collection | undefined>;
  deleteCollection(id: string): Promise<void>;

  addToCollection(collectionId: string, resourceId: string): Promise<CollectionItem>;
  removeFromCollection(collectionId: string, resourceId: string): Promise<void>;
  getCollectionItems(collectionId: string): Promise<Resource[]>;

  // Spark Stacking
  getSparkStacks(userId?: string): Promise<SparkStack[]>;
  getSparkStack(id: string): Promise<SparkStack | undefined>;
  createSparkStack(stack: InsertSparkStack): Promise<SparkStack>;
  updateSparkStack(id: string, data: Partial<InsertSparkStack>): Promise<SparkStack | undefined>;
  deleteSparkStack(id: string): Promise<void>;
  getSparkStackNodes(stackId: string): Promise<ClusterNode[]>;
  addNodeToSparkStack(nodeId: string, stackId: string, role: string): Promise<ClusterNode | undefined>;
  removeNodeFromSparkStack(nodeId: string): Promise<ClusterNode | undefined>;

  // Node metrics
  updateNodeMetrics(nodeId: string, metrics: UpdateNodeMetrics): Promise<ClusterNode | undefined>;

  // Admin methods
  getAllUsers(): Promise<User[]>;
  updateUserRole(userId: string, role: string): Promise<User | undefined>;
  updateUserLastLogin(userId: string): Promise<void>;
  logActivity(log: { userId?: string; action: string; resourceType?: string; resourceId?: string; details?: Record<string, any>; ipAddress?: string }): Promise<ActivityLog>;
  getActivityLogs(limit?: number): Promise<ActivityLog[]>;
  getAdminMetrics(): Promise<{
    totalUsers: number;
    totalClusters: number;
    totalDeployments: number;
    totalApps: number;
    onlineClusters: number;
    activeDeployments: number;
  }>;
  getUtilizationMetrics(): Promise<{
    totalGpuUtilization: number;
    totalMigSlicesUsed: number;
    totalMigSlicesTotal: number;
    totalNodes: number;
    onlineNodes: number;
  }>;

  // Marketplace
  getMarketplaceListings(status?: string): Promise<MarketplaceListing[]>;
  getMarketplaceListing(id: string): Promise<MarketplaceListing | undefined>;
  getSellerListings(sellerId: string): Promise<MarketplaceListing[]>;
  createMarketplaceListing(listing: InsertMarketplaceListing & { sellerId: string }): Promise<MarketplaceListing>;
  updateMarketplaceListing(id: string, data: Partial<InsertMarketplaceListing>): Promise<MarketplaceListing | undefined>;
  deleteMarketplaceListing(id: string): Promise<void>;
  
  getMarketplaceOrders(userId: string, role: 'buyer' | 'seller'): Promise<MarketplaceOrder[]>;
  getMarketplaceOrder(id: string): Promise<MarketplaceOrder | undefined>;
  createMarketplaceOrder(order: InsertMarketplaceOrder): Promise<MarketplaceOrder>;
  updateMarketplaceOrder(id: string, data: Partial<InsertMarketplaceOrder>): Promise<MarketplaceOrder | undefined>;
  
  getPlatformSetting(key: string): Promise<string | undefined>;
  setPlatformSetting(key: string, value: string): Promise<PlatformSetting>;
  
  // Seller subscription
  updateUserSellerSubscription(userId: string, data: {
    stripeCustomerId?: string;
    stripeSubscriptionId?: string | null;
    isSellerSubscribed?: boolean;
    sellerSubscribedAt?: Date | null;
    sellerSubscriptionStatus?: string | null;
  }): Promise<User | undefined>;
  isUserSellerSubscribed(userId: string): Promise<boolean>;

  // Admin extended statistics
  getSubscribedSellers(): Promise<User[]>;
  getAppStatsByCategory(): Promise<{ category: string; count: number }[]>;
  getMarketplaceStats(): Promise<{
    totalListings: number;
    publishedListings: number;
    totalOrders: number;
    completedOrders: number;
    totalRevenue: number;
    platformRevenue: number;
  }>;
  getUserGrowthStats(days?: number): Promise<{ date: string; count: number }[]>;

  // Admin - User management
  suspendUser(userId: string, reason: string): Promise<User | undefined>;
  unsuspendUser(userId: string): Promise<User | undefined>;
  resetUserPassword(userId: string, newPassword: string): Promise<User | undefined>;

  // Admin - Listing moderation
  getAllListingsForModeration(): Promise<MarketplaceListing[]>;
  moderateListing(listingId: string, status: 'approved' | 'rejected', adminId: string, notes?: string): Promise<MarketplaceListing | undefined>;
  setListingFeatured(listingId: string, isFeatured: boolean): Promise<MarketplaceListing | undefined>;

  // Admin - All clusters view
  getAllClusters(): Promise<Cluster[]>;
  getAllNodes(): Promise<ClusterNode[]>;

  // Admin - All transactions
  getAllOrders(): Promise<MarketplaceOrder[]>;

  // Admin - Announcements
  getAnnouncements(activeOnly?: boolean): Promise<PlatformAnnouncement[]>;
  getAnnouncement(id: string): Promise<PlatformAnnouncement | undefined>;
  createAnnouncement(announcement: InsertAnnouncement & { createdBy: string }): Promise<PlatformAnnouncement>;
  updateAnnouncement(id: string, data: Partial<InsertAnnouncement>): Promise<PlatformAnnouncement | undefined>;
  deleteAnnouncement(id: string): Promise<void>;

  // Jobs queue
  getJobs(userId: string): Promise<Job[]>;
  getJobsByCluster(clusterId: string): Promise<Job[]>;
  getJob(id: string): Promise<Job | undefined>;
  createJob(job: InsertJob): Promise<Job>;
  updateJob(id: string, data: Partial<Job>): Promise<Job | undefined>;
  cancelJob(id: string): Promise<Job | undefined>;
  getQueuedJobs(clusterId?: string): Promise<Job[]>;
  
  // Job logs
  getJobLogs(jobId: string): Promise<JobLog[]>;
  addJobLog(log: InsertJobLog): Promise<JobLog>;

  // Newsletter
  subscribeNewsletter(email: string, source?: string): Promise<NewsletterSubscriber>;
  getNewsletterSubscribers(): Promise<NewsletterSubscriber[]>;

  // Forum
  getForumCategories(): Promise<ForumCategory[]>;
  getForumCategory(id: string): Promise<ForumCategory | undefined>;
  getForumCategoryBySlug(slug: string): Promise<ForumCategory | undefined>;
  getForumThreads(categoryId?: string): Promise<ForumThread[]>;
  getForumThread(id: string): Promise<ForumThread | undefined>;
  createForumThread(thread: InsertForumThread): Promise<ForumThread>;
  incrementThreadViewCount(id: string): Promise<void>;
  getForumPosts(threadId: string): Promise<ForumPost[]>;
  createForumPost(post: InsertForumPost): Promise<ForumPost>;
  likeThread(threadId: string, userId: string): Promise<void>;
  unlikeThread(threadId: string, userId: string): Promise<void>;
  hasUserLikedThread(threadId: string, userId: string): Promise<boolean>;
  likePost(postId: string, userId: string): Promise<void>;
  unlikePost(postId: string, userId: string): Promise<void>;
  hasUserLikedPost(postId: string, userId: string): Promise<boolean>;
}

export class DatabaseStorage implements IStorage {
  async getUser(id: string): Promise<User | undefined> {
    const [user] = await db.select().from(users).where(eq(users.id, id));
    return user;
  }

  async getUserByUsername(username: string): Promise<User | undefined> {
    const [user] = await db.select().from(users).where(eq(users.username, username));
    return user;
  }

  async createUser(insertUser: InsertUser): Promise<User> {
    const [user] = await db.insert(users).values(insertUser).returning();
    return user;
  }

  async upsertUser(userData: UpsertUser): Promise<User> {
    const [user] = await db
      .insert(users)
      .values(userData)
      .onConflictDoUpdate({
        target: users.id,
        set: {
          ...userData,
          updatedAt: new Date(),
        },
      })
      .returning();
    return user;
  }

  async getClusters(userId?: string): Promise<Cluster[]> {
    if (userId) {
      return await db.select().from(clusters).where(eq(clusters.userId, userId)).orderBy(desc(clusters.createdAt));
    }
    return await db.select().from(clusters).orderBy(desc(clusters.createdAt));
  }

  async getCluster(id: string): Promise<Cluster | undefined> {
    const [cluster] = await db.select().from(clusters).where(eq(clusters.id, id));
    return cluster || undefined;
  }

  async getClusterByToken(token: string): Promise<Cluster | undefined> {
    const [cluster] = await db.select().from(clusters).where(eq(clusters.clusterToken, token));
    return cluster || undefined;
  }

  async createCluster(insertCluster: InsertCluster): Promise<Cluster> {
    const [cluster] = await db.insert(clusters).values(insertCluster).returning();
    return cluster;
  }

  async updateCluster(id: string, data: Partial<InsertCluster>): Promise<Cluster | undefined> {
    const [cluster] = await db
      .update(clusters)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(clusters.id, id))
      .returning();
    return cluster || undefined;
  }

  async deleteCluster(id: string): Promise<void> {
    await db.delete(clusters).where(eq(clusters.id, id));
  }

  async getClusterNodes(clusterId: string): Promise<ClusterNode[]> {
    return await db.select().from(clusterNodes).where(eq(clusterNodes.clusterId, clusterId)).orderBy(desc(clusterNodes.createdAt));
  }

  async getClusterNode(id: string): Promise<ClusterNode | undefined> {
    const [node] = await db.select().from(clusterNodes).where(eq(clusterNodes.id, id));
    return node || undefined;
  }

  async createClusterNode(insertNode: InsertClusterNode): Promise<ClusterNode> {
    const [node] = await db.insert(clusterNodes).values(insertNode).returning();
    return node;
  }

  async updateClusterNode(id: string, data: Partial<InsertClusterNode>): Promise<ClusterNode | undefined> {
    const [node] = await db
      .update(clusterNodes)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(clusterNodes.id, id))
      .returning();
    return node || undefined;
  }

  async deleteClusterNode(id: string): Promise<void> {
    await db.delete(clusterNodes).where(eq(clusterNodes.id, id));
  }

  async getApps(): Promise<App[]> {
    return await db.select().from(apps).orderBy(desc(apps.createdAt));
  }

  async getApp(id: string): Promise<App | undefined> {
    const [app] = await db.select().from(apps).where(eq(apps.id, id));
    return app || undefined;
  }

  async createApp(insertApp: InsertApp): Promise<App> {
    const [app] = await db.insert(apps).values(insertApp).returning();
    return app;
  }

  async getDeployments(): Promise<Deployment[]> {
    return await db.select().from(deployments).orderBy(desc(deployments.startedAt));
  }

  async getDeploymentsByCluster(clusterId: string): Promise<Deployment[]> {
    return await db
      .select()
      .from(deployments)
      .where(eq(deployments.clusterId, clusterId))
      .orderBy(desc(deployments.startedAt));
  }

  async getDeployment(id: string): Promise<Deployment | undefined> {
    const [deployment] = await db.select().from(deployments).where(eq(deployments.id, id));
    return deployment || undefined;
  }

  async createDeployment(insertDeployment: InsertDeployment): Promise<Deployment> {
    const [deployment] = await db.insert(deployments).values(insertDeployment).returning();
    return deployment;
  }

  async updateDeployment(id: string, data: Partial<InsertDeployment>): Promise<Deployment | undefined> {
    const [deployment] = await db
      .update(deployments)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(deployments.id, id))
      .returning();
    return deployment || undefined;
  }

  async deleteDeployment(id: string): Promise<void> {
    await db.delete(deployments).where(eq(deployments.id, id));
  }

  async getResources(userId?: string, type?: string): Promise<Resource[]> {
    let query = db.select().from(resources);
    
    const conditions = [];
    if (userId) {
      conditions.push(or(eq(resources.userId, userId), eq(resources.isGlobal, 1)));
    }
    if (type) {
      conditions.push(eq(resources.type, type));
    }
    
    if (conditions.length > 0) {
      return await db.select().from(resources).where(and(...conditions)).orderBy(desc(resources.createdAt));
    }
    
    return await db.select().from(resources).orderBy(desc(resources.createdAt));
  }

  async getResource(id: string): Promise<Resource | undefined> {
    const [resource] = await db.select().from(resources).where(eq(resources.id, id));
    return resource || undefined;
  }

  async createResource(insertResource: InsertResource): Promise<Resource> {
    const [resource] = await db.insert(resources).values(insertResource).returning();
    return resource;
  }

  async updateResource(id: string, data: Partial<InsertResource>): Promise<Resource | undefined> {
    const [resource] = await db
      .update(resources)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(resources.id, id))
      .returning();
    return resource || undefined;
  }

  async deleteResource(id: string): Promise<void> {
    await db.delete(resources).where(eq(resources.id, id));
  }

  async getCollections(userId: string): Promise<Collection[]> {
    return await db.select().from(collections).where(eq(collections.userId, userId)).orderBy(desc(collections.createdAt));
  }

  async getCollection(id: string): Promise<Collection | undefined> {
    const [collection] = await db.select().from(collections).where(eq(collections.id, id));
    return collection || undefined;
  }

  async createCollection(insertCollection: InsertCollection): Promise<Collection> {
    const [collection] = await db.insert(collections).values(insertCollection).returning();
    return collection;
  }

  async updateCollection(id: string, data: Partial<InsertCollection>): Promise<Collection | undefined> {
    const [collection] = await db
      .update(collections)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(collections.id, id))
      .returning();
    return collection || undefined;
  }

  async deleteCollection(id: string): Promise<void> {
    await db.delete(collections).where(eq(collections.id, id));
  }

  async addToCollection(collectionId: string, resourceId: string): Promise<CollectionItem> {
    const [item] = await db.insert(collectionItems).values({ collectionId, resourceId }).returning();
    return item;
  }

  async removeFromCollection(collectionId: string, resourceId: string): Promise<void> {
    await db.delete(collectionItems).where(
      and(
        eq(collectionItems.collectionId, collectionId),
        eq(collectionItems.resourceId, resourceId)
      )
    );
  }

  async getCollectionItems(collectionId: string): Promise<Resource[]> {
    const items = await db
      .select({ resource: resources })
      .from(collectionItems)
      .innerJoin(resources, eq(collectionItems.resourceId, resources.id))
      .where(eq(collectionItems.collectionId, collectionId));
    
    return items.map(i => i.resource);
  }

  // Spark Stacking operations
  async getSparkStacks(userId?: string): Promise<SparkStack[]> {
    if (userId) {
      return await db.select().from(sparkStacks).where(eq(sparkStacks.userId, userId)).orderBy(desc(sparkStacks.createdAt));
    }
    return await db.select().from(sparkStacks).orderBy(desc(sparkStacks.createdAt));
  }

  async getSparkStack(id: string): Promise<SparkStack | undefined> {
    const [stack] = await db.select().from(sparkStacks).where(eq(sparkStacks.id, id));
    return stack || undefined;
  }

  async createSparkStack(insertStack: InsertSparkStack): Promise<SparkStack> {
    const [stack] = await db.insert(sparkStacks).values(insertStack).returning();
    return stack;
  }

  async updateSparkStack(id: string, data: Partial<InsertSparkStack>): Promise<SparkStack | undefined> {
    const [stack] = await db
      .update(sparkStacks)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(sparkStacks.id, id))
      .returning();
    return stack || undefined;
  }

  async deleteSparkStack(id: string): Promise<void> {
    // First remove all nodes from this stack
    await db
      .update(clusterNodes)
      .set({ sparkStackId: null, sparkStackRole: null })
      .where(eq(clusterNodes.sparkStackId, id));
    // Then delete the stack
    await db.delete(sparkStacks).where(eq(sparkStacks.id, id));
  }

  async getSparkStackNodes(stackId: string): Promise<ClusterNode[]> {
    return await db.select().from(clusterNodes).where(eq(clusterNodes.sparkStackId, stackId));
  }

  async addNodeToSparkStack(nodeId: string, stackId: string, role: string): Promise<ClusterNode | undefined> {
    const [node] = await db
      .update(clusterNodes)
      .set({ sparkStackId: stackId, sparkStackRole: role, updatedAt: new Date() })
      .where(eq(clusterNodes.id, nodeId))
      .returning();
    
    // Update stack node count
    const nodes = await this.getSparkStackNodes(stackId);
    await db.update(sparkStacks).set({ 
      nodeCount: nodes.length,
      updatedAt: new Date()
    }).where(eq(sparkStacks.id, stackId));
    
    return node || undefined;
  }

  async removeNodeFromSparkStack(nodeId: string): Promise<ClusterNode | undefined> {
    const node = await this.getClusterNode(nodeId);
    if (!node || !node.sparkStackId) return undefined;
    
    const stackId = node.sparkStackId;
    
    const [updatedNode] = await db
      .update(clusterNodes)
      .set({ sparkStackId: null, sparkStackRole: null, updatedAt: new Date() })
      .where(eq(clusterNodes.id, nodeId))
      .returning();
    
    // Update stack node count
    const nodes = await this.getSparkStackNodes(stackId);
    await db.update(sparkStacks).set({ 
      nodeCount: nodes.length,
      updatedAt: new Date()
    }).where(eq(sparkStacks.id, stackId));
    
    return updatedNode || undefined;
  }

  // Node metrics update
  async updateNodeMetrics(nodeId: string, metrics: UpdateNodeMetrics): Promise<ClusterNode | undefined> {
    const [node] = await db
      .update(clusterNodes)
      .set({ 
        ...metrics, 
        lastHealthCheck: new Date(),
        updatedAt: new Date() 
      })
      .where(eq(clusterNodes.id, nodeId))
      .returning();
    return node || undefined;
  }

  // Admin methods
  async getAllUsers(): Promise<User[]> {
    return await db.select().from(users).orderBy(desc(users.createdAt));
  }

  async updateUserRole(userId: string, role: string): Promise<User | undefined> {
    const [user] = await db
      .update(users)
      .set({ role, updatedAt: new Date() })
      .where(eq(users.id, userId))
      .returning();
    return user || undefined;
  }

  async updateUserLastLogin(userId: string): Promise<void> {
    await db
      .update(users)
      .set({ lastLoginAt: new Date(), updatedAt: new Date() })
      .where(eq(users.id, userId));
  }

  async logActivity(log: { userId?: string; action: string; resourceType?: string; resourceId?: string; details?: Record<string, any>; ipAddress?: string }): Promise<ActivityLog> {
    const [activity] = await db
      .insert(activityLogs)
      .values({
        userId: log.userId || null,
        action: log.action,
        resourceType: log.resourceType || null,
        resourceId: log.resourceId || null,
        details: log.details || null,
        ipAddress: log.ipAddress || null,
      })
      .returning();
    return activity;
  }

  async getActivityLogs(limit: number = 50): Promise<ActivityLog[]> {
    return await db.select().from(activityLogs).orderBy(desc(activityLogs.createdAt)).limit(limit);
  }

  async getAdminMetrics(): Promise<{
    totalUsers: number;
    totalClusters: number;
    totalDeployments: number;
    totalApps: number;
    onlineClusters: number;
    activeDeployments: number;
  }> {
    const [userCount] = await db.select({ count: count() }).from(users);
    const [clusterCount] = await db.select({ count: count() }).from(clusters);
    const [deploymentCount] = await db.select({ count: count() }).from(deployments);
    const [appCount] = await db.select({ count: count() }).from(apps);
    const [onlineClusterCount] = await db.select({ count: count() }).from(clusters).where(eq(clusters.status, "online"));
    const [activeDeploymentCount] = await db.select({ count: count() }).from(deployments).where(eq(deployments.status, "running"));

    return {
      totalUsers: userCount?.count || 0,
      totalClusters: clusterCount?.count || 0,
      totalDeployments: deploymentCount?.count || 0,
      totalApps: appCount?.count || 0,
      onlineClusters: onlineClusterCount?.count || 0,
      activeDeployments: activeDeploymentCount?.count || 0,
    };
  }

  async getUtilizationMetrics(): Promise<{
    totalGpuUtilization: number;
    totalMigSlicesUsed: number;
    totalMigSlicesTotal: number;
    totalNodes: number;
    onlineNodes: number;
  }> {
    const allNodes = await db.select().from(clusterNodes);
    const onlineNodes = allNodes.filter(n => n.status === "online");
    
    const totalGpuUtilization = onlineNodes.length > 0 
      ? Math.round(onlineNodes.reduce((sum, n) => sum + (n.gpuUtil || 0), 0) / onlineNodes.length)
      : 0;
    const totalMigSlicesUsed = allNodes.reduce((sum, n) => sum + (n.migSlicesUsed || 0), 0);
    const totalMigSlicesTotal = allNodes.reduce((sum, n) => sum + (n.migSlicesTotal || 0), 0);

    return {
      totalGpuUtilization,
      totalMigSlicesUsed,
      totalMigSlicesTotal,
      totalNodes: allNodes.length,
      onlineNodes: onlineNodes.length,
    };
  }

  // Marketplace methods
  async getMarketplaceListings(status?: string): Promise<MarketplaceListing[]> {
    if (status) {
      return await db.select().from(marketplaceListings)
        .where(eq(marketplaceListings.status, status))
        .orderBy(desc(marketplaceListings.createdAt));
    }
    return await db.select().from(marketplaceListings).orderBy(desc(marketplaceListings.createdAt));
  }

  async getMarketplaceListing(id: string): Promise<MarketplaceListing | undefined> {
    const [listing] = await db.select().from(marketplaceListings).where(eq(marketplaceListings.id, id));
    return listing || undefined;
  }

  async getSellerListings(sellerId: string): Promise<MarketplaceListing[]> {
    return await db.select().from(marketplaceListings)
      .where(eq(marketplaceListings.sellerId, sellerId))
      .orderBy(desc(marketplaceListings.createdAt));
  }

  async createMarketplaceListing(listing: InsertMarketplaceListing & { sellerId: string }): Promise<MarketplaceListing> {
    const [created] = await db.insert(marketplaceListings).values(listing).returning();
    return created;
  }

  async updateMarketplaceListing(id: string, data: Partial<InsertMarketplaceListing>): Promise<MarketplaceListing | undefined> {
    const [listing] = await db
      .update(marketplaceListings)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(marketplaceListings.id, id))
      .returning();
    return listing || undefined;
  }

  async deleteMarketplaceListing(id: string): Promise<void> {
    await db.delete(marketplaceListings).where(eq(marketplaceListings.id, id));
  }

  async getMarketplaceOrders(userId: string, role: 'buyer' | 'seller'): Promise<MarketplaceOrder[]> {
    if (role === 'buyer') {
      return await db.select().from(marketplaceOrders)
        .where(eq(marketplaceOrders.buyerId, userId))
        .orderBy(desc(marketplaceOrders.createdAt));
    }
    return await db.select().from(marketplaceOrders)
      .where(eq(marketplaceOrders.sellerId, userId))
      .orderBy(desc(marketplaceOrders.createdAt));
  }

  async getMarketplaceOrder(id: string): Promise<MarketplaceOrder | undefined> {
    const [order] = await db.select().from(marketplaceOrders).where(eq(marketplaceOrders.id, id));
    return order || undefined;
  }

  async createMarketplaceOrder(order: InsertMarketplaceOrder): Promise<MarketplaceOrder> {
    const [created] = await db.insert(marketplaceOrders).values(order).returning();
    return created;
  }

  async updateMarketplaceOrder(id: string, data: Partial<InsertMarketplaceOrder>): Promise<MarketplaceOrder | undefined> {
    const [order] = await db
      .update(marketplaceOrders)
      .set(data)
      .where(eq(marketplaceOrders.id, id))
      .returning();
    return order || undefined;
  }

  async getPlatformSetting(key: string): Promise<string | undefined> {
    const [setting] = await db.select().from(platformSettings).where(eq(platformSettings.key, key));
    return setting?.value;
  }

  async setPlatformSetting(key: string, value: string): Promise<PlatformSetting> {
    const [setting] = await db
      .insert(platformSettings)
      .values({ key, value })
      .onConflictDoUpdate({
        target: platformSettings.key,
        set: { value, updatedAt: new Date() },
      })
      .returning();
    return setting;
  }

  async updateUserSellerSubscription(userId: string, data: {
    stripeCustomerId?: string;
    stripeSubscriptionId?: string | null;
    isSellerSubscribed?: boolean;
    sellerSubscribedAt?: Date | null;
    sellerSubscriptionStatus?: string | null;
  }): Promise<User | undefined> {
    const [user] = await db
      .update(users)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(users.id, userId))
      .returning();
    return user || undefined;
  }

  async isUserSellerSubscribed(userId: string): Promise<boolean> {
    const [user] = await db.select().from(users).where(eq(users.id, userId));
    const activeStatuses = ['active', 'trialing'];
    return user?.isSellerSubscribed === true && activeStatuses.includes(user?.sellerSubscriptionStatus || '');
  }

  // Admin extended statistics
  async getSubscribedSellers(): Promise<User[]> {
    return await db.select().from(users)
      .where(eq(users.isSellerSubscribed, true))
      .orderBy(desc(users.sellerSubscribedAt));
  }

  async getAppStatsByCategory(): Promise<{ category: string; count: number }[]> {
    const results = await db
      .select({
        category: apps.category,
        count: count(),
      })
      .from(apps)
      .groupBy(apps.category);
    return results;
  }

  async getMarketplaceStats(): Promise<{
    totalListings: number;
    publishedListings: number;
    totalOrders: number;
    completedOrders: number;
    totalRevenue: number;
    platformRevenue: number;
  }> {
    const [listingCount] = await db.select({ count: count() }).from(marketplaceListings);
    const [publishedCount] = await db.select({ count: count() }).from(marketplaceListings)
      .where(eq(marketplaceListings.status, 'published'));
    const [orderCount] = await db.select({ count: count() }).from(marketplaceOrders);
    const [completedOrderCount] = await db.select({ count: count() }).from(marketplaceOrders)
      .where(eq(marketplaceOrders.status, 'completed'));
    
    const revenueResult = await db
      .select({
        totalRevenue: sql<number>`COALESCE(SUM(${marketplaceOrders.amount}), 0)`,
        platformRevenue: sql<number>`COALESCE(SUM(${marketplaceOrders.platformFee}), 0)`,
      })
      .from(marketplaceOrders)
      .where(eq(marketplaceOrders.status, 'completed'));

    return {
      totalListings: listingCount?.count || 0,
      publishedListings: publishedCount?.count || 0,
      totalOrders: orderCount?.count || 0,
      completedOrders: completedOrderCount?.count || 0,
      totalRevenue: Number(revenueResult[0]?.totalRevenue || 0),
      platformRevenue: Number(revenueResult[0]?.platformRevenue || 0),
    };
  }

  async getUserGrowthStats(days: number = 30): Promise<{ date: string; count: number }[]> {
    const startDate = new Date();
    startDate.setDate(startDate.getDate() - days);
    
    const results = await db
      .select({
        date: sql<string>`DATE(${users.createdAt})`,
        count: count(),
      })
      .from(users)
      .where(sql`${users.createdAt} >= ${startDate}`)
      .groupBy(sql`DATE(${users.createdAt})`)
      .orderBy(sql`DATE(${users.createdAt})`);
    
    return results.map(r => ({ date: String(r.date), count: r.count }));
  }

  // Admin - User management
  async suspendUser(userId: string, reason: string): Promise<User | undefined> {
    const [user] = await db
      .update(users)
      .set({ 
        isSuspended: true, 
        suspendedAt: new Date(), 
        suspendedReason: reason,
        updatedAt: new Date() 
      })
      .where(eq(users.id, userId))
      .returning();
    return user || undefined;
  }

  async unsuspendUser(userId: string): Promise<User | undefined> {
    const [user] = await db
      .update(users)
      .set({ 
        isSuspended: false, 
        suspendedAt: null, 
        suspendedReason: null,
        updatedAt: new Date() 
      })
      .where(eq(users.id, userId))
      .returning();
    return user || undefined;
  }

  async resetUserPassword(userId: string, newPassword: string): Promise<User | undefined> {
    const [user] = await db
      .update(users)
      .set({ password: newPassword, updatedAt: new Date() })
      .where(eq(users.id, userId))
      .returning();
    return user || undefined;
  }

  // Admin - Listing moderation
  async getAllListingsForModeration(): Promise<MarketplaceListing[]> {
    return await db.select().from(marketplaceListings).orderBy(desc(marketplaceListings.createdAt));
  }

  async moderateListing(listingId: string, status: 'approved' | 'rejected', adminId: string, notes?: string): Promise<MarketplaceListing | undefined> {
    const listingStatus = status === 'approved' ? 'published' : 'rejected';
    const [listing] = await db
      .update(marketplaceListings)
      .set({ 
        status: listingStatus,
        moderationStatus: status,
        moderatedBy: adminId,
        moderatedAt: new Date(),
        moderationNotes: notes || null,
        updatedAt: new Date() 
      })
      .where(eq(marketplaceListings.id, listingId))
      .returning();
    return listing || undefined;
  }

  async setListingFeatured(listingId: string, isFeatured: boolean): Promise<MarketplaceListing | undefined> {
    const [listing] = await db
      .update(marketplaceListings)
      .set({ isFeatured, updatedAt: new Date() })
      .where(eq(marketplaceListings.id, listingId))
      .returning();
    return listing || undefined;
  }

  // Admin - All clusters view
  async getAllClusters(): Promise<Cluster[]> {
    return await db.select().from(clusters).orderBy(desc(clusters.createdAt));
  }

  async getAllNodes(): Promise<ClusterNode[]> {
    return await db.select().from(clusterNodes).orderBy(desc(clusterNodes.createdAt));
  }

  // Admin - All transactions
  async getAllOrders(): Promise<MarketplaceOrder[]> {
    return await db.select().from(marketplaceOrders).orderBy(desc(marketplaceOrders.createdAt));
  }

  // Admin - Announcements
  async getAnnouncements(activeOnly: boolean = false): Promise<PlatformAnnouncement[]> {
    if (activeOnly) {
      return await db.select().from(platformAnnouncements)
        .where(eq(platformAnnouncements.isActive, true))
        .orderBy(desc(platformAnnouncements.priority), desc(platformAnnouncements.createdAt));
    }
    return await db.select().from(platformAnnouncements)
      .orderBy(desc(platformAnnouncements.priority), desc(platformAnnouncements.createdAt));
  }

  async getAnnouncement(id: string): Promise<PlatformAnnouncement | undefined> {
    const [announcement] = await db.select().from(platformAnnouncements).where(eq(platformAnnouncements.id, id));
    return announcement || undefined;
  }

  async createAnnouncement(announcement: InsertAnnouncement & { createdBy: string }): Promise<PlatformAnnouncement> {
    const [created] = await db.insert(platformAnnouncements).values(announcement).returning();
    return created;
  }

  async updateAnnouncement(id: string, data: Partial<InsertAnnouncement>): Promise<PlatformAnnouncement | undefined> {
    const [announcement] = await db
      .update(platformAnnouncements)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(platformAnnouncements.id, id))
      .returning();
    return announcement || undefined;
  }

  async deleteAnnouncement(id: string): Promise<void> {
    await db.delete(platformAnnouncements).where(eq(platformAnnouncements.id, id));
  }

  // Jobs queue
  async getJobs(userId: string): Promise<Job[]> {
    return await db.select().from(jobs)
      .where(eq(jobs.userId, userId))
      .orderBy(desc(jobs.submittedAt));
  }

  async getJobsByCluster(clusterId: string): Promise<Job[]> {
    return await db.select().from(jobs)
      .where(eq(jobs.clusterId, clusterId))
      .orderBy(desc(jobs.submittedAt));
  }

  async getJob(id: string): Promise<Job | undefined> {
    const [job] = await db.select().from(jobs).where(eq(jobs.id, id));
    return job || undefined;
  }

  async createJob(job: InsertJob): Promise<Job> {
    const [created] = await db.insert(jobs).values(job).returning();
    return created;
  }

  async updateJob(id: string, data: Partial<Job>): Promise<Job | undefined> {
    const [job] = await db
      .update(jobs)
      .set({ ...data, updatedAt: new Date() })
      .where(eq(jobs.id, id))
      .returning();
    return job || undefined;
  }

  async cancelJob(id: string): Promise<Job | undefined> {
    const [job] = await db
      .update(jobs)
      .set({ 
        status: 'cancelled', 
        statusMessage: 'Cancelled by user',
        completedAt: new Date(),
        updatedAt: new Date() 
      })
      .where(eq(jobs.id, id))
      .returning();
    return job || undefined;
  }

  async getQueuedJobs(clusterId?: string): Promise<Job[]> {
    if (clusterId) {
      return await db.select().from(jobs)
        .where(and(
          eq(jobs.clusterId, clusterId),
          or(eq(jobs.status, 'queued'), eq(jobs.status, 'pending'))
        ))
        .orderBy(desc(jobs.priority), jobs.submittedAt);
    }
    return await db.select().from(jobs)
      .where(or(eq(jobs.status, 'queued'), eq(jobs.status, 'pending')))
      .orderBy(desc(jobs.priority), jobs.submittedAt);
  }

  // Job logs
  async getJobLogs(jobId: string): Promise<JobLog[]> {
    return await db.select().from(jobLogs)
      .where(eq(jobLogs.jobId, jobId))
      .orderBy(jobLogs.timestamp);
  }

  async addJobLog(log: InsertJobLog): Promise<JobLog> {
    const [created] = await db.insert(jobLogs).values(log).returning();
    return created;
  }

  // Newsletter
  async subscribeNewsletter(email: string, source?: string): Promise<NewsletterSubscriber> {
    const [subscriber] = await db
      .insert(newsletterSubscribers)
      .values({ email, source: source || 'landing_page' })
      .onConflictDoUpdate({
        target: newsletterSubscribers.email,
        set: { source: source || 'landing_page' },
      })
      .returning();
    return subscriber;
  }

  async getNewsletterSubscribers(): Promise<NewsletterSubscriber[]> {
    return await db.select().from(newsletterSubscribers).orderBy(desc(newsletterSubscribers.subscribedAt));
  }

  // Forum
  async getForumCategories(): Promise<ForumCategory[]> {
    return await db.select().from(forumCategories).orderBy(forumCategories.order);
  }

  async getForumCategory(id: string): Promise<ForumCategory | undefined> {
    const [category] = await db.select().from(forumCategories).where(eq(forumCategories.id, id));
    return category;
  }

  async getForumCategoryBySlug(slug: string): Promise<ForumCategory | undefined> {
    const [category] = await db.select().from(forumCategories).where(eq(forumCategories.slug, slug));
    return category;
  }

  async getForumThreads(categoryId?: string): Promise<ForumThread[]> {
    if (categoryId) {
      return await db.select().from(forumThreads)
        .where(eq(forumThreads.categoryId, categoryId))
        .orderBy(desc(forumThreads.isPinned), desc(forumThreads.createdAt));
    }
    return await db.select().from(forumThreads)
      .orderBy(desc(forumThreads.isPinned), desc(forumThreads.createdAt));
  }

  async getForumThread(id: string): Promise<ForumThread | undefined> {
    const [thread] = await db.select().from(forumThreads).where(eq(forumThreads.id, id));
    return thread;
  }

  async createForumThread(thread: InsertForumThread): Promise<ForumThread> {
    const [created] = await db.insert(forumThreads).values(thread).returning();
    // Update category thread count
    await db.update(forumCategories)
      .set({ threadCount: sql`thread_count + 1` })
      .where(eq(forumCategories.id, thread.categoryId));
    return created;
  }

  async incrementThreadViewCount(id: string): Promise<void> {
    await db.update(forumThreads)
      .set({ viewCount: sql`view_count + 1` })
      .where(eq(forumThreads.id, id));
  }

  async getForumPosts(threadId: string): Promise<ForumPost[]> {
    return await db.select().from(forumPosts)
      .where(eq(forumPosts.threadId, threadId))
      .orderBy(forumPosts.createdAt);
  }

  async createForumPost(post: InsertForumPost): Promise<ForumPost> {
    const [created] = await db.insert(forumPosts).values(post).returning();
    // Update thread reply count and last reply info
    await db.update(forumThreads)
      .set({ 
        replyCount: sql`reply_count + 1`,
        lastReplyAt: new Date(),
        lastReplyBy: post.authorId,
        updatedAt: new Date()
      })
      .where(eq(forumThreads.id, post.threadId));
    // Update category post count
    const thread = await this.getForumThread(post.threadId);
    if (thread) {
      await db.update(forumCategories)
        .set({ postCount: sql`post_count + 1` })
        .where(eq(forumCategories.id, thread.categoryId));
    }
    return created;
  }

  async likeThread(threadId: string, userId: string): Promise<void> {
    await db.insert(forumThreadLikes).values({ threadId, userId });
    await db.update(forumThreads)
      .set({ likeCount: sql`like_count + 1` })
      .where(eq(forumThreads.id, threadId));
  }

  async unlikeThread(threadId: string, userId: string): Promise<void> {
    await db.delete(forumThreadLikes)
      .where(and(eq(forumThreadLikes.threadId, threadId), eq(forumThreadLikes.userId, userId)));
    await db.update(forumThreads)
      .set({ likeCount: sql`GREATEST(like_count - 1, 0)` })
      .where(eq(forumThreads.id, threadId));
  }

  async hasUserLikedThread(threadId: string, userId: string): Promise<boolean> {
    const [like] = await db.select().from(forumThreadLikes)
      .where(and(eq(forumThreadLikes.threadId, threadId), eq(forumThreadLikes.userId, userId)));
    return !!like;
  }

  async likePost(postId: string, userId: string): Promise<void> {
    await db.insert(forumPostLikes).values({ postId, userId });
    await db.update(forumPosts)
      .set({ likeCount: sql`like_count + 1` })
      .where(eq(forumPosts.id, postId));
  }

  async unlikePost(postId: string, userId: string): Promise<void> {
    await db.delete(forumPostLikes)
      .where(and(eq(forumPostLikes.postId, postId), eq(forumPostLikes.userId, userId)));
    await db.update(forumPosts)
      .set({ likeCount: sql`GREATEST(like_count - 1, 0)` })
      .where(eq(forumPosts.id, postId));
  }

  async hasUserLikedPost(postId: string, userId: string): Promise<boolean> {
    const [like] = await db.select().from(forumPostLikes)
      .where(and(eq(forumPostLikes.postId, postId), eq(forumPostLikes.userId, userId)));
    return !!like;
  }

  // Product Files
  async getProductFile(productType: string): Promise<ProductFile | undefined> {
    const [file] = await db.select().from(productFiles)
      .where(eq(productFiles.productType, productType));
    return file;
  }

  async upsertProductFile(data: InsertProductFile): Promise<ProductFile> {
    const existing = await this.getProductFile(data.productType);
    if (existing) {
      const [updated] = await db.update(productFiles)
        .set({ ...data, updatedAt: new Date() })
        .where(eq(productFiles.productType, data.productType))
        .returning();
      return updated;
    }
    const [created] = await db.insert(productFiles).values(data).returning();
    return created;
  }

  // Purchase Codes
  async getAllPurchaseCodes(): Promise<PurchaseCode[]> {
    return await db.select().from(purchaseCodes)
      .orderBy(desc(purchaseCodes.createdAt));
  }

  async getPurchaseCodeByCode(code: string): Promise<PurchaseCode | undefined> {
    const [result] = await db.select().from(purchaseCodes)
      .where(eq(purchaseCodes.code, code));
    return result;
  }

  async createPurchaseCode(data: InsertPurchaseCode): Promise<PurchaseCode> {
    const [created] = await db.insert(purchaseCodes).values(data).returning();
    return created;
  }

  async deletePurchaseCode(id: string): Promise<void> {
    await db.delete(purchaseCodes).where(eq(purchaseCodes.id, id));
  }

  async incrementDownloadCount(id: string): Promise<void> {
    await db.update(purchaseCodes)
      .set({ 
        downloadCount: sql`download_count + 1`,
        isRedeemed: true,
        redeemedAt: new Date()
      })
      .where(eq(purchaseCodes.id, id));
  }
}

export const storage = new DatabaseStorage();
