import type { Express } from "express";
import type { Server } from "http";
import { storage } from "./storage";
import { setupReplitAuth, isAuthenticated } from "./replitAuth";
import { createClusterSchema, createClusterNodeSchema, insertAppSchema, insertDeploymentSchema, createResourceSchema, createCollectionSchema, createSparkStackSchema, updateNodeMetricsSchema, createMarketplaceListingSchema, updateMarketplaceListingSchema, subscribeNewsletterSchema, createThreadSchema, createPostSchema } from "@shared/schema";
import { fromZodError } from "zod-validation-error";
import { randomBytes } from "crypto";
import { getUncachableStripeClient, getStripePublishableKey } from "./stripeClient";

export async function registerRoutes(
  httpServer: Server,
  app: Express
): Promise<Server> {
  
  await setupReplitAuth(app);

  // Get authenticated user info
  app.get('/api/auth/user', isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      if (!userId) {
        return res.status(401).json({ message: "Unauthorized" });
      }
      const user = await storage.getUser(userId);
      res.json(user);
    } catch (error) {
      console.error("Error fetching user:", error);
      res.status(500).json({ message: "Failed to fetch user" });
    }
  });

  app.get("/api/clusters", isAuthenticated, async (req, res) => {
    try {
      const userId = (req.user as any)?.claims?.sub;
      const clusters = await storage.getClusters(userId);
      res.json(clusters);
    } catch (error) {
      console.error("Error fetching clusters:", error);
      res.status(500).json({ error: "Failed to fetch clusters" });
    }
  });

  app.get("/api/clusters/:id", isAuthenticated, async (req, res) => {
    try {
      const cluster = await storage.getCluster(req.params.id);
      if (!cluster) {
        return res.status(404).json({ error: "Cluster not found" });
      }
      res.json(cluster);
    } catch (error) {
      console.error("Error fetching cluster:", error);
      res.status(500).json({ error: "Failed to fetch cluster" });
    }
  });

  app.post("/api/clusters", isAuthenticated, async (req, res) => {
    try {
      const parsed = createClusterSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const userId = (req.user as any)?.claims?.sub;
      const clusterToken = randomBytes(32).toString("hex");
      
      const clusterType = parsed.data.clusterType || "dgx";
      const isEdge = clusterType === "edge";
      
      const cluster = await storage.createCluster({
        name: parsed.data.name,
        clusterType,
        model: isEdge ? "Jetson Thor" : (parsed.data.model || "DGX Spark (GB10)"),
        ramTotal: isEdge ? "128GB" : (parsed.data.ramTotal || "128GB"),
        ramUsed: "0GB",
        migSlicesTotal: isEdge ? 0 : (parsed.data.migSlicesTotal || 7),
        migSlicesUsed: 0,
        gpuUtil: 0,
        clusterToken,
        userId,
        ipAddress: parsed.data.ipAddress || null,
        status: "offline",
      });
      
      res.status(201).json(cluster);
    } catch (error) {
      console.error("Error creating cluster:", error);
      res.status(500).json({ error: "Failed to create cluster" });
    }
  });

  app.patch("/api/clusters/:id", isAuthenticated, async (req, res) => {
    try {
      const cluster = await storage.updateCluster(req.params.id, req.body);
      if (!cluster) {
        return res.status(404).json({ error: "Cluster not found" });
      }
      res.json(cluster);
    } catch (error) {
      console.error("Error updating cluster:", error);
      res.status(500).json({ error: "Failed to update cluster" });
    }
  });

  app.delete("/api/clusters/:id", isAuthenticated, async (req, res) => {
    try {
      const cluster = await storage.getCluster(req.params.id);
      if (!cluster) {
        return res.status(404).json({ error: "Cluster not found" });
      }
      await storage.deleteCluster(req.params.id);
      res.status(204).send();
    } catch (error) {
      console.error("Error deleting cluster:", error);
      res.status(500).json({ error: "Failed to delete cluster" });
    }
  });

  app.post("/api/clusters/:id/health-check", isAuthenticated, async (req, res) => {
    try {
      const cluster = await storage.getCluster(req.params.id);
      if (!cluster) {
        return res.status(404).json({ error: "Cluster not found" });
      }

      const isReachable = Math.random() > 0.3;
      const healthStatus = isReachable ? "healthy" : "unreachable";
      const newStatus = isReachable ? "online" : "offline";
      
      const gpuUtil = isReachable ? Math.floor(Math.random() * 80) + 5 : 0;
      
      const updatedCluster = await storage.updateCluster(req.params.id, {
        healthStatus,
        status: newStatus,
        gpuUtil,
        lastHealthCheck: new Date(),
      } as any);
      
      res.json({
        success: true,
        cluster: updatedCluster,
        diagnostics: {
          timestamp: new Date().toISOString(),
          status: healthStatus,
          gpuDetected: isReachable,
          cudaVersion: isReachable ? "12.4" : null,
          driverVersion: isReachable ? "550.54.15" : null,
          memoryAvailable: isReachable ? cluster.ramTotal : "0GB",
          migEnabled: isReachable,
          migSlicesAvailable: isReachable ? cluster.migSlicesTotal - cluster.migSlicesUsed : 0,
        }
      });
    } catch (error) {
      console.error("Error running health check:", error);
      res.status(500).json({ error: "Failed to run health check" });
    }
  });

  // Cluster nodes routes
  app.get("/api/clusters/:id/nodes", isAuthenticated, async (req, res) => {
    try {
      const nodes = await storage.getClusterNodes(req.params.id);
      res.json(nodes);
    } catch (error) {
      console.error("Error fetching cluster nodes:", error);
      res.status(500).json({ error: "Failed to fetch cluster nodes" });
    }
  });

  // Helper function to recalculate cluster type based on nodes
  async function recalculateClusterType(clusterId: string) {
    const nodes = await storage.getClusterNodes(clusterId);
    const hasDgx = nodes.some(n => n.deviceType === "dgx_spark");
    const hasJetson = nodes.some(n => n.deviceType === "jetson_thor");
    
    let newType = "dgx"; // default
    if (hasDgx && hasJetson) {
      newType = "hybrid";
    } else if (hasJetson && !hasDgx) {
      newType = "edge";
    } else if (hasDgx && !hasJetson) {
      newType = "dgx";
    }
    
    await storage.updateCluster(clusterId, { clusterType: newType } as any);
    return newType;
  }

  app.post("/api/clusters/:id/nodes", isAuthenticated, async (req, res) => {
    try {
      const cluster = await storage.getCluster(req.params.id);
      if (!cluster) {
        return res.status(404).json({ error: "Cluster not found" });
      }

      const nodeData = {
        ...req.body,
        clusterId: req.params.id,
      };

      const parsed = createClusterNodeSchema.safeParse(nodeData);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const node = await storage.createClusterNode({
        clusterId: parsed.data.clusterId,
        name: parsed.data.name,
        deviceType: parsed.data.deviceType,
        gpuModel: parsed.data.gpuModel,
        gpuMemory: parsed.data.gpuMemory,
        cudaCapability: parsed.data.cudaCapability || null,
        ramTotal: parsed.data.ramTotal,
        ramUsed: "0GB",
        storageTotal: parsed.data.storageTotal || null,
        storageUsed: null,
        migSlicesTotal: parsed.data.deviceType === "dgx_spark" ? (parsed.data.migSlicesTotal || 7) : null,
        migSlicesUsed: 0,
        gpuUtil: 0,
        ipAddress: parsed.data.ipAddress || null,
        capabilities: parsed.data.capabilities || null,
        status: "offline",
      });

      // Recalculate cluster type based on all nodes
      await recalculateClusterType(cluster.id);

      res.status(201).json(node);
    } catch (error) {
      console.error("Error creating cluster node:", error);
      res.status(500).json({ error: "Failed to create cluster node" });
    }
  });

  app.patch("/api/clusters/:clusterId/nodes/:nodeId", isAuthenticated, async (req, res) => {
    try {
      const node = await storage.updateClusterNode(req.params.nodeId, req.body);
      if (!node) {
        return res.status(404).json({ error: "Node not found" });
      }
      res.json(node);
    } catch (error) {
      console.error("Error updating cluster node:", error);
      res.status(500).json({ error: "Failed to update cluster node" });
    }
  });

  app.delete("/api/clusters/:clusterId/nodes/:nodeId", isAuthenticated, async (req, res) => {
    try {
      const node = await storage.getClusterNode(req.params.nodeId);
      if (!node) {
        return res.status(404).json({ error: "Node not found" });
      }
      await storage.deleteClusterNode(req.params.nodeId);
      
      // Recalculate cluster type after deletion
      await recalculateClusterType(req.params.clusterId);
      
      res.status(204).send();
    } catch (error) {
      console.error("Error deleting cluster node:", error);
      res.status(500).json({ error: "Failed to delete cluster node" });
    }
  });

  // Node metrics endpoint (for agent reporting - supports cluster token auth)
  // Supports both POST and PATCH for flexibility with different agents
  const handleNodeMetrics = async (req: any, res: any) => {
    try {
      // Authenticate via Bearer token (cluster token)
      const authHeader = req.headers.authorization;
      if (!authHeader || !authHeader.startsWith("Bearer ")) {
        return res.status(401).json({ error: "Missing or invalid Authorization header" });
      }
      const token = authHeader.substring(7);
      
      // Get the node and verify it belongs to a cluster with this token
      const node = await storage.getClusterNode(req.params.nodeId);
      if (!node) {
        return res.status(404).json({ error: "Node not found" });
      }
      
      const cluster = await storage.getCluster(node.clusterId);
      if (!cluster || cluster.clusterToken !== token) {
        return res.status(403).json({ error: "Invalid cluster token" });
      }
      
      const parsed = updateNodeMetricsSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const updatedNode = await storage.updateNodeMetrics(req.params.nodeId, parsed.data);
      console.log(`[metrics] Updated node ${node.name} (${req.params.nodeId}): GPU ${parsed.data.gpuUtil}%, CPU ${parsed.data.cpuUtil}%`);
      res.json({ status: "ok", node: updatedNode });
    } catch (error) {
      console.error("Error updating node metrics:", error);
      res.status(500).json({ error: "Failed to update node metrics" });
    }
  };
  
  app.post("/api/nodes/:nodeId/metrics", handleNodeMetrics);
  app.patch("/api/nodes/:nodeId/metrics", handleNodeMetrics);
  
  // Alternative: Push metrics by hostname/IP (for agent auto-registration)
  app.post("/api/clusters/:clusterId/nodes/metrics", async (req, res) => {
    try {
      // Authenticate via Bearer token (cluster token)
      const authHeader = req.headers.authorization;
      if (!authHeader || !authHeader.startsWith("Bearer ")) {
        return res.status(401).json({ error: "Missing or invalid Authorization header" });
      }
      const token = authHeader.substring(7);
      
      const cluster = await storage.getCluster(req.params.clusterId);
      if (!cluster || cluster.clusterToken !== token) {
        return res.status(403).json({ error: "Invalid cluster token" });
      }
      
      const { hostname, ipAddress, ...metrics } = req.body;
      
      // Find node by hostname or IP within this cluster
      const nodes = await storage.getClusterNodes(req.params.clusterId);
      let node = nodes.find(n => 
        n.name === hostname || 
        n.ipAddress === ipAddress
      );
      
      if (!node) {
        return res.status(404).json({ 
          error: "Node not found. Register the node first via the UI or API.",
          hostname,
          ipAddress
        });
      }
      
      const parsed = updateNodeMetricsSchema.safeParse(metrics);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const updatedNode = await storage.updateNodeMetrics(node.id, parsed.data);
      res.json(updatedNode);
    } catch (error) {
      console.error("Error updating node metrics:", error);
      res.status(500).json({ error: "Failed to update node metrics" });
    }
  });

  // ===== SPARK STACKING (Virtual Cluster) =====
  
  app.get("/api/spark-stacks", isAuthenticated, async (req, res) => {
    try {
      const userId = (req.user as any)?.claims?.sub;
      const stacks = await storage.getSparkStacks(userId);
      res.json(stacks);
    } catch (error) {
      console.error("Error fetching spark stacks:", error);
      res.status(500).json({ error: "Failed to fetch spark stacks" });
    }
  });

  app.get("/api/spark-stacks/:id", isAuthenticated, async (req, res) => {
    try {
      const stack = await storage.getSparkStack(req.params.id);
      if (!stack) {
        return res.status(404).json({ error: "Spark stack not found" });
      }
      res.json(stack);
    } catch (error) {
      console.error("Error fetching spark stack:", error);
      res.status(500).json({ error: "Failed to fetch spark stack" });
    }
  });

  app.get("/api/spark-stacks/:id/nodes", isAuthenticated, async (req, res) => {
    try {
      const nodes = await storage.getSparkStackNodes(req.params.id);
      res.json(nodes);
    } catch (error) {
      console.error("Error fetching spark stack nodes:", error);
      res.status(500).json({ error: "Failed to fetch spark stack nodes" });
    }
  });

  app.post("/api/spark-stacks", isAuthenticated, async (req, res) => {
    try {
      const parsed = createSparkStackSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const userId = (req.user as any)?.claims?.sub;
      const stack = await storage.createSparkStack({
        ...parsed.data,
        userId,
        status: "inactive",
        nodeCount: 0,
      });
      res.status(201).json(stack);
    } catch (error) {
      console.error("Error creating spark stack:", error);
      res.status(500).json({ error: "Failed to create spark stack" });
    }
  });

  app.post("/api/spark-stacks/:id/nodes", isAuthenticated, async (req, res) => {
    try {
      const { nodeId, role } = req.body;
      if (!nodeId) {
        return res.status(400).json({ error: "nodeId is required" });
      }

      const node = await storage.getClusterNode(nodeId);
      if (!node) {
        return res.status(404).json({ error: "Node not found" });
      }
      
      if (node.deviceType !== "dgx_spark") {
        return res.status(400).json({ error: "Only DGX Spark nodes can be added to a Spark Stack" });
      }

      if (node.sparkStackId) {
        return res.status(400).json({ error: "Node is already part of a Spark Stack" });
      }

      const updatedNode = await storage.addNodeToSparkStack(nodeId, req.params.id, role || "secondary");
      
      // Activate the stack if this is the first node
      const stack = await storage.getSparkStack(req.params.id);
      if (stack && stack.nodeCount === 1) {
        await storage.updateSparkStack(req.params.id, { status: "active" });
      }

      res.json(updatedNode);
    } catch (error) {
      console.error("Error adding node to spark stack:", error);
      res.status(500).json({ error: "Failed to add node to spark stack" });
    }
  });

  app.delete("/api/spark-stacks/:id/nodes/:nodeId", isAuthenticated, async (req, res) => {
    try {
      const updatedNode = await storage.removeNodeFromSparkStack(req.params.nodeId);
      if (!updatedNode) {
        return res.status(404).json({ error: "Node not found or not in stack" });
      }

      // Deactivate stack if no nodes remain
      const stack = await storage.getSparkStack(req.params.id);
      if (stack && stack.nodeCount === 0) {
        await storage.updateSparkStack(req.params.id, { status: "inactive" });
      }

      res.json(updatedNode);
    } catch (error) {
      console.error("Error removing node from spark stack:", error);
      res.status(500).json({ error: "Failed to remove node from spark stack" });
    }
  });

  app.delete("/api/spark-stacks/:id", isAuthenticated, async (req, res) => {
    try {
      await storage.deleteSparkStack(req.params.id);
      res.status(204).send();
    } catch (error) {
      console.error("Error deleting spark stack:", error);
      res.status(500).json({ error: "Failed to delete spark stack" });
    }
  });

  app.get("/api/apps", async (req, res) => {
    try {
      const apps = await storage.getApps();
      res.json(apps);
    } catch (error) {
      console.error("Error fetching apps:", error);
      res.status(500).json({ error: "Failed to fetch apps" });
    }
  });

  // Donation redirect (public endpoint)
  app.get("/api/donate", async (req, res) => {
    res.redirect("https://buy.stripe.com/aFa28r5uK8kVbzNfz3fw401");
  });

  // Newsletter subscription (public endpoint)
  app.post("/api/newsletter/subscribe", async (req, res) => {
    try {
      const parsed = subscribeNewsletterSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const subscriber = await storage.subscribeNewsletter(parsed.data.email, parsed.data.source);
      res.status(201).json({ 
        success: true, 
        message: "Successfully subscribed to the newsletter!",
        subscriber 
      });
    } catch (error) {
      console.error("Error subscribing to newsletter:", error);
      res.status(500).json({ error: "Failed to subscribe" });
    }
  });

  app.get("/api/apps/:id", async (req, res) => {
    try {
      const app = await storage.getApp(req.params.id);
      if (!app) {
        return res.status(404).json({ error: "App not found" });
      }
      res.json(app);
    } catch (error) {
      console.error("Error fetching app:", error);
      res.status(500).json({ error: "Failed to fetch app" });
    }
  });

  app.post("/api/apps", isAuthenticated, async (req, res) => {
    try {
      const parsed = insertAppSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const app = await storage.createApp(parsed.data);
      res.status(201).json(app);
    } catch (error) {
      console.error("Error creating app:", error);
      res.status(500).json({ error: "Failed to create app" });
    }
  });

  app.get("/api/deployments", isAuthenticated, async (req, res) => {
    try {
      const clusterId = req.query.clusterId as string | undefined;
      
      const deployments = clusterId 
        ? await storage.getDeploymentsByCluster(clusterId)
        : await storage.getDeployments();
        
      res.json(deployments);
    } catch (error) {
      console.error("Error fetching deployments:", error);
      res.status(500).json({ error: "Failed to fetch deployments" });
    }
  });

  app.get("/api/deployments/:id", isAuthenticated, async (req, res) => {
    try {
      const deployment = await storage.getDeployment(req.params.id);
      if (!deployment) {
        return res.status(404).json({ error: "Deployment not found" });
      }
      res.json(deployment);
    } catch (error) {
      console.error("Error fetching deployment:", error);
      res.status(500).json({ error: "Failed to fetch deployment" });
    }
  });

  app.post("/api/deployments", isAuthenticated, async (req, res) => {
    try {
      const parsed = insertDeploymentSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const cluster = await storage.getCluster(parsed.data.clusterId);
      if (!cluster) {
        return res.status(404).json({ error: "Cluster not found" });
      }

      const app = await storage.getApp(parsed.data.appId);
      if (!app) {
        return res.status(404).json({ error: "App not found" });
      }

      const newMigUsed = cluster.migSlicesUsed + parsed.data.migSlicesAllocated;
      if (newMigUsed > cluster.migSlicesTotal) {
        return res.status(400).json({ 
          error: "Not enough MIG slices available" 
        });
      }

      await storage.updateCluster(cluster.id, {
        migSlicesUsed: newMigUsed,
      });

      const deployment = await storage.createDeployment(parsed.data);
      
      setTimeout(async () => {
        await storage.updateDeployment(deployment.id, {
          status: "running",
        });
      }, 2000);

      res.status(201).json(deployment);
    } catch (error) {
      console.error("Error creating deployment:", error);
      res.status(500).json({ error: "Failed to create deployment" });
    }
  });

  app.patch("/api/deployments/:id", isAuthenticated, async (req, res) => {
    try {
      const deployment = await storage.updateDeployment(req.params.id, req.body);
      if (!deployment) {
        return res.status(404).json({ error: "Deployment not found" });
      }
      res.json(deployment);
    } catch (error) {
      console.error("Error updating deployment:", error);
      res.status(500).json({ error: "Failed to update deployment" });
    }
  });

  app.delete("/api/deployments/:id", isAuthenticated, async (req, res) => {
    try {
      const deployment = await storage.getDeployment(req.params.id);
      if (!deployment) {
        return res.status(404).json({ error: "Deployment not found" });
      }

      const cluster = await storage.getCluster(deployment.clusterId);
      if (cluster) {
        await storage.updateCluster(cluster.id, {
          migSlicesUsed: Math.max(0, cluster.migSlicesUsed - deployment.migSlicesAllocated),
        });
      }

      await storage.deleteDeployment(req.params.id);
      res.status(204).send();
    } catch (error) {
      console.error("Error deleting deployment:", error);
      res.status(500).json({ error: "Failed to delete deployment" });
    }
  });

  app.get("/api/resources", isAuthenticated, async (req, res) => {
    try {
      const userId = (req.user as any)?.claims?.sub;
      const type = req.query.type as string | undefined;
      const resources = await storage.getResources(userId, type);
      res.json(resources);
    } catch (error) {
      console.error("Error fetching resources:", error);
      res.status(500).json({ error: "Failed to fetch resources" });
    }
  });

  app.get("/api/resources/:id", isAuthenticated, async (req, res) => {
    try {
      const resource = await storage.getResource(req.params.id);
      if (!resource) {
        return res.status(404).json({ error: "Resource not found" });
      }
      res.json(resource);
    } catch (error) {
      console.error("Error fetching resource:", error);
      res.status(500).json({ error: "Failed to fetch resource" });
    }
  });

  app.post("/api/resources", isAuthenticated, async (req, res) => {
    try {
      const parsed = createResourceSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const userId = (req.user as any)?.claims?.sub;
      const resource = await storage.createResource({
        ...parsed.data,
        userId,
        isGlobal: 0,
      });
      res.status(201).json(resource);
    } catch (error) {
      console.error("Error creating resource:", error);
      res.status(500).json({ error: "Failed to create resource" });
    }
  });

  app.patch("/api/resources/:id", isAuthenticated, async (req, res) => {
    try {
      const resource = await storage.updateResource(req.params.id, req.body);
      if (!resource) {
        return res.status(404).json({ error: "Resource not found" });
      }
      res.json(resource);
    } catch (error) {
      console.error("Error updating resource:", error);
      res.status(500).json({ error: "Failed to update resource" });
    }
  });

  app.delete("/api/resources/:id", isAuthenticated, async (req, res) => {
    try {
      await storage.deleteResource(req.params.id);
      res.status(204).send();
    } catch (error) {
      console.error("Error deleting resource:", error);
      res.status(500).json({ error: "Failed to delete resource" });
    }
  });

  app.get("/api/collections", isAuthenticated, async (req, res) => {
    try {
      const userId = (req.user as any)?.claims?.sub;
      const collections = await storage.getCollections(userId);
      res.json(collections);
    } catch (error) {
      console.error("Error fetching collections:", error);
      res.status(500).json({ error: "Failed to fetch collections" });
    }
  });

  app.post("/api/collections", isAuthenticated, async (req, res) => {
    try {
      const parsed = createCollectionSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const userId = (req.user as any)?.claims?.sub;
      const collection = await storage.createCollection({
        ...parsed.data,
        userId,
      });
      res.status(201).json(collection);
    } catch (error) {
      console.error("Error creating collection:", error);
      res.status(500).json({ error: "Failed to create collection" });
    }
  });

  app.delete("/api/collections/:id", isAuthenticated, async (req, res) => {
    try {
      await storage.deleteCollection(req.params.id);
      res.status(204).send();
    } catch (error) {
      console.error("Error deleting collection:", error);
      res.status(500).json({ error: "Failed to delete collection" });
    }
  });

  app.get("/api/collections/:id/items", isAuthenticated, async (req, res) => {
    try {
      const items = await storage.getCollectionItems(req.params.id);
      res.json(items);
    } catch (error) {
      console.error("Error fetching collection items:", error);
      res.status(500).json({ error: "Failed to fetch collection items" });
    }
  });

  app.post("/api/collections/:id/items", isAuthenticated, async (req, res) => {
    try {
      const { resourceId } = req.body;
      const item = await storage.addToCollection(req.params.id, resourceId);
      res.status(201).json(item);
    } catch (error) {
      console.error("Error adding to collection:", error);
      res.status(500).json({ error: "Failed to add to collection" });
    }
  });

  app.delete("/api/collections/:collectionId/items/:resourceId", isAuthenticated, async (req, res) => {
    try {
      await storage.removeFromCollection(req.params.collectionId, req.params.resourceId);
      res.status(204).send();
    } catch (error) {
      console.error("Error removing from collection:", error);
      res.status(500).json({ error: "Failed to remove from collection" });
    }
  });

  // ===== MARKETPLACE ROUTES =====
  
  // Get all published marketplace listings (public)
  app.get("/api/marketplace/listings", async (req, res) => {
    try {
      const listings = await storage.getMarketplaceListings("published");
      res.json(listings);
    } catch (error) {
      console.error("Error fetching marketplace listings:", error);
      res.status(500).json({ error: "Failed to fetch listings" });
    }
  });

  // Get a single listing (public if published)
  app.get("/api/marketplace/listings/:id", async (req, res) => {
    try {
      const listing = await storage.getMarketplaceListing(req.params.id);
      if (!listing) {
        return res.status(404).json({ error: "Listing not found" });
      }
      res.json(listing);
    } catch (error) {
      console.error("Error fetching listing:", error);
      res.status(500).json({ error: "Failed to fetch listing" });
    }
  });

  // Get seller's own listings
  app.get("/api/marketplace/my-listings", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const listings = await storage.getSellerListings(userId);
      res.json(listings);
    } catch (error) {
      console.error("Error fetching seller listings:", error);
      res.status(500).json({ error: "Failed to fetch your listings" });
    }
  });

  // Create a new listing (free for all authenticated users)
  app.post("/api/marketplace/listings", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      
      const parsed = createMarketplaceListingSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ error: fromZodError(parsed.error).message });
      }

      const listing = await storage.createMarketplaceListing({
        ...parsed.data,
        sellerId: userId,
        status: "draft",
      });
      res.status(201).json(listing);
    } catch (error) {
      console.error("Error creating listing:", error);
      res.status(500).json({ error: "Failed to create listing" });
    }
  });

  // Update a listing
  app.patch("/api/marketplace/listings/:id", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const listing = await storage.getMarketplaceListing(req.params.id);
      
      if (!listing) {
        return res.status(404).json({ error: "Listing not found" });
      }
      if (listing.sellerId !== userId) {
        return res.status(403).json({ error: "You can only edit your own listings" });
      }

      const parsed = updateMarketplaceListingSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ error: fromZodError(parsed.error).message });
      }

      const updated = await storage.updateMarketplaceListing(req.params.id, parsed.data);
      res.json(updated);
    } catch (error) {
      console.error("Error updating listing:", error);
      res.status(500).json({ error: "Failed to update listing" });
    }
  });

  // Publish a listing (creates Stripe product/price)
  app.post("/api/marketplace/listings/:id/publish", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const listing = await storage.getMarketplaceListing(req.params.id);
      
      if (!listing) {
        return res.status(404).json({ error: "Listing not found" });
      }
      if (listing.sellerId !== userId) {
        return res.status(403).json({ error: "You can only publish your own listings" });
      }

      // Create Stripe product and price if not exists
      let stripeProductId = listing.stripeProductId;
      let stripePriceId = listing.stripePriceId;

      if (!stripeProductId) {
        const stripe = await getUncachableStripeClient();
        
        const product = await stripe.products.create({
          name: listing.title,
          description: listing.description,
          metadata: {
            listingId: listing.id,
            sellerId: listing.sellerId,
            category: listing.category,
          },
        });
        stripeProductId = product.id;

        const price = await stripe.prices.create({
          product: product.id,
          unit_amount: listing.price,
          currency: listing.currency,
        });
        stripePriceId = price.id;
      }

      const updated = await storage.updateMarketplaceListing(req.params.id, {
        status: "published",
        stripeProductId,
        stripePriceId,
      } as any);

      res.json(updated);
    } catch (error) {
      console.error("Error publishing listing:", error);
      res.status(500).json({ error: "Failed to publish listing" });
    }
  });

  // Unpublish a listing
  app.post("/api/marketplace/listings/:id/unpublish", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const listing = await storage.getMarketplaceListing(req.params.id);
      
      if (!listing) {
        return res.status(404).json({ error: "Listing not found" });
      }
      if (listing.sellerId !== userId) {
        return res.status(403).json({ error: "You can only unpublish your own listings" });
      }

      const updated = await storage.updateMarketplaceListing(req.params.id, {
        status: "unpublished",
      } as any);

      res.json(updated);
    } catch (error) {
      console.error("Error unpublishing listing:", error);
      res.status(500).json({ error: "Failed to unpublish listing" });
    }
  });

  // Delete a listing
  app.delete("/api/marketplace/listings/:id", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const listing = await storage.getMarketplaceListing(req.params.id);
      
      if (!listing) {
        return res.status(404).json({ error: "Listing not found" });
      }
      if (listing.sellerId !== userId) {
        return res.status(403).json({ error: "You can only delete your own listings" });
      }

      await storage.deleteMarketplaceListing(req.params.id);
      res.status(204).send();
    } catch (error) {
      console.error("Error deleting listing:", error);
      res.status(500).json({ error: "Failed to delete listing" });
    }
  });

  // Create checkout session for purchasing a listing
  app.post("/api/marketplace/checkout/:listingId", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const listing = await storage.getMarketplaceListing(req.params.listingId);
      
      if (!listing) {
        return res.status(404).json({ error: "Listing not found" });
      }
      if (listing.status !== "published") {
        return res.status(400).json({ error: "This listing is not available for purchase" });
      }
      if (listing.sellerId === userId) {
        return res.status(400).json({ error: "You cannot purchase your own listing" });
      }
      if (!listing.stripePriceId) {
        return res.status(400).json({ error: "Listing is not set up for payment" });
      }

      const stripe = await getUncachableStripeClient();
      
      // Get platform commission rate (default 10%)
      const commissionRateStr = await storage.getPlatformSetting("commission_rate");
      const commissionRate = parseInt(commissionRateStr || "10", 10);
      const platformFee = Math.round(listing.price * (commissionRate / 100));
      const sellerEarnings = listing.price - platformFee;

      const host = req.get("host");
      const protocol = req.protocol;
      
      const session = await stripe.checkout.sessions.create({
        payment_method_types: ["card"],
        line_items: [
          {
            price: listing.stripePriceId,
            quantity: 1,
          },
        ],
        mode: "payment",
        success_url: `${protocol}://${host}/marketplace/success?session_id={CHECKOUT_SESSION_ID}`,
        cancel_url: `${protocol}://${host}/marketplace/${listing.id}`,
        metadata: {
          listingId: listing.id,
          buyerId: userId,
          sellerId: listing.sellerId,
          platformFee: platformFee.toString(),
          sellerEarnings: sellerEarnings.toString(),
        },
      });

      // Create pending order
      await storage.createMarketplaceOrder({
        listingId: listing.id,
        buyerId: userId,
        sellerId: listing.sellerId,
        amount: listing.price,
        platformFee,
        sellerEarnings,
        currency: listing.currency,
        status: "pending",
        stripeSessionId: session.id,
      });

      res.json({ url: session.url });
    } catch (error) {
      console.error("Error creating checkout session:", error);
      res.status(500).json({ error: "Failed to create checkout session" });
    }
  });

  // Get buyer's purchase history
  app.get("/api/marketplace/purchases", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const orders = await storage.getMarketplaceOrders(userId, "buyer");
      res.json(orders);
    } catch (error) {
      console.error("Error fetching purchases:", error);
      res.status(500).json({ error: "Failed to fetch purchases" });
    }
  });

  // Get seller's sales history
  app.get("/api/marketplace/sales", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const orders = await storage.getMarketplaceOrders(userId, "seller");
      res.json(orders);
    } catch (error) {
      console.error("Error fetching sales:", error);
      res.status(500).json({ error: "Failed to fetch sales" });
    }
  });

  // Get platform settings (for admin)
  app.get("/api/marketplace/settings/commission", isAuthenticated, async (req: any, res) => {
    try {
      const rate = await storage.getPlatformSetting("commission_rate");
      res.json({ commissionRate: parseInt(rate || "10", 10) });
    } catch (error) {
      console.error("Error fetching commission rate:", error);
      res.status(500).json({ error: "Failed to fetch commission rate" });
    }
  });

  // Get Stripe publishable key for frontend
  app.get("/api/stripe/publishable-key", async (req, res) => {
    try {
      const key = await getStripePublishableKey();
      res.json({ publishableKey: key });
    } catch (error) {
      console.error("Error fetching Stripe key:", error);
      res.status(500).json({ error: "Failed to fetch payment configuration" });
    }
  });

  // ===== SELLER SUBSCRIPTION ROUTES =====
  
  // Get seller access status (selling is now free)
  app.get("/api/seller/subscription", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const user = await storage.getUser(userId);
      
      if (!user) {
        return res.status(404).json({ error: "User not found" });
      }
      
      // Selling is now free - all authenticated users can list apps
      res.json({
        isSubscribed: true, // Always true - selling is free
        subscriptionId: null,
        subscribedAt: null,
        status: "free_tier",
        message: "Selling on the marketplace is free! Optional paid features: Featured Placement ($49.99) and Priority Review ($19.99)",
      });
    } catch (error) {
      console.error("Error fetching seller status:", error);
      res.status(500).json({ error: "Failed to fetch seller status" });
    }
  });

  // Create checkout session for seller subscription
  app.post("/api/seller/subscribe", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const user = await storage.getUser(userId);
      
      if (!user) {
        return res.status(404).json({ error: "User not found" });
      }
      
      // Check if already subscribed
      if (user.isSellerSubscribed && user.sellerSubscriptionStatus === 'active') {
        return res.status(400).json({ error: "You already have an active seller subscription" });
      }
      
      const stripe = await getUncachableStripeClient();
      
      // Create or get Stripe customer
      let customerId = user.stripeCustomerId;
      if (!customerId) {
        const customer = await stripe.customers.create({
          email: user.email || undefined,
          name: [user.firstName, user.lastName].filter(Boolean).join(" ") || undefined,
          metadata: { userId },
        });
        customerId = customer.id;
        await storage.updateUserSellerSubscription(userId, { stripeCustomerId: customerId });
      }
      
      // Get the billing period from request (default to monthly)
      const { billingPeriod = 'monthly' } = req.body;
      
      // Find the seller subscription price
      const prices = await stripe.prices.search({
        query: `metadata['type']:'seller_subscription' metadata['billing_period']:'${billingPeriod}' active:'true'`,
      });
      
      if (prices.data.length === 0) {
        return res.status(500).json({ error: "Seller subscription pricing not configured" });
      }
      
      const priceId = prices.data[0].id;
      
      // Get host for redirect URLs
      const protocol = req.protocol;
      const host = req.get("host");
      
      // Create checkout session
      const session = await stripe.checkout.sessions.create({
        customer: customerId,
        payment_method_types: ["card"],
        line_items: [{ price: priceId, quantity: 1 }],
        mode: "subscription",
        success_url: `${protocol}://${host}/seller?subscription=success`,
        cancel_url: `${protocol}://${host}/seller?subscription=cancelled`,
        metadata: {
          userId,
          type: "seller_subscription",
        },
        subscription_data: {
          metadata: {
            userId,
            type: "seller_subscription",
          },
        },
      });
      
      res.json({ url: session.url });
    } catch (error) {
      console.error("Error creating seller subscription checkout:", error);
      res.status(500).json({ error: "Failed to create checkout session" });
    }
  });

  // Create customer portal session for managing subscription
  app.post("/api/seller/manage-subscription", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const user = await storage.getUser(userId);
      
      if (!user || !user.stripeCustomerId) {
        return res.status(400).json({ error: "No subscription found" });
      }
      
      const stripe = await getUncachableStripeClient();
      const protocol = req.protocol;
      const host = req.get("host");
      
      const session = await stripe.billingPortal.sessions.create({
        customer: user.stripeCustomerId,
        return_url: `${protocol}://${host}/seller`,
      });
      
      res.json({ url: session.url });
    } catch (error) {
      console.error("Error creating portal session:", error);
      res.status(500).json({ error: "Failed to create portal session" });
    }
  });

  // Admin middleware
  const requireAdmin = async (req: any, res: any, next: any) => {
    try {
      const userId = req.user?.claims?.sub;
      if (!userId) {
        return res.status(401).json({ message: "Unauthorized" });
      }
      const user = await storage.getUser(userId);
      if (!user || user.role !== "admin") {
        return res.status(403).json({ message: "Forbidden: Admin access required" });
      }
      next();
    } catch (error) {
      res.status(500).json({ message: "Failed to verify admin access" });
    }
  };

  // Admin routes
  app.get("/api/admin/users", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const users = await storage.getAllUsers();
      res.json(users);
    } catch (error) {
      console.error("Error fetching users:", error);
      res.status(500).json({ error: "Failed to fetch users" });
    }
  });

  app.patch("/api/admin/users/:id/role", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const { role } = req.body;
      if (!role || !["user", "admin"].includes(role)) {
        return res.status(400).json({ error: "Invalid role" });
      }
      const user = await storage.updateUserRole(req.params.id, role);
      if (!user) {
        return res.status(404).json({ error: "User not found" });
      }
      res.json(user);
    } catch (error) {
      console.error("Error updating user role:", error);
      res.status(500).json({ error: "Failed to update user role" });
    }
  });

  app.get("/api/admin/metrics", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const metrics = await storage.getAdminMetrics();
      res.json(metrics);
    } catch (error) {
      console.error("Error fetching admin metrics:", error);
      res.status(500).json({ error: "Failed to fetch metrics" });
    }
  });

  app.get("/api/admin/utilization", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const utilization = await storage.getUtilizationMetrics();
      res.json(utilization);
    } catch (error) {
      console.error("Error fetching utilization:", error);
      res.status(500).json({ error: "Failed to fetch utilization" });
    }
  });

  app.get("/api/admin/activity", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const limit = parseInt(req.query.limit as string) || 50;
      const logs = await storage.getActivityLogs(limit);
      res.json(logs);
    } catch (error) {
      console.error("Error fetching activity logs:", error);
      res.status(500).json({ error: "Failed to fetch activity logs" });
    }
  });

  // Check if current user is admin
  app.get("/api/admin/check", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      if (!userId) {
        return res.json({ isAdmin: false });
      }
      const user = await storage.getUser(userId);
      res.json({ isAdmin: user?.role === "admin" });
    } catch (error) {
      res.json({ isAdmin: false });
    }
  });

  // Extended admin statistics
  app.get("/api/admin/subscribed-sellers", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const sellers = await storage.getSubscribedSellers();
      res.json(sellers);
    } catch (error) {
      console.error("Error fetching subscribed sellers:", error);
      res.status(500).json({ error: "Failed to fetch subscribed sellers" });
    }
  });

  app.get("/api/admin/app-stats", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const stats = await storage.getAppStatsByCategory();
      res.json(stats);
    } catch (error) {
      console.error("Error fetching app stats:", error);
      res.status(500).json({ error: "Failed to fetch app stats" });
    }
  });

  app.get("/api/admin/marketplace-stats", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const stats = await storage.getMarketplaceStats();
      res.json(stats);
    } catch (error) {
      console.error("Error fetching marketplace stats:", error);
      res.status(500).json({ error: "Failed to fetch marketplace stats" });
    }
  });

  app.get("/api/admin/user-growth", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const days = parseInt(req.query.days as string) || 30;
      const stats = await storage.getUserGrowthStats(days);
      res.json(stats);
    } catch (error) {
      console.error("Error fetching user growth stats:", error);
      res.status(500).json({ error: "Failed to fetch user growth stats" });
    }
  });

  // ===== ADMIN - USER MANAGEMENT =====
  
  app.post("/api/admin/users/:id/suspend", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const { reason } = req.body;
      if (!reason) {
        return res.status(400).json({ error: "Reason is required" });
      }
      const user = await storage.suspendUser(req.params.id, reason);
      if (!user) {
        return res.status(404).json({ error: "User not found" });
      }
      res.json(user);
    } catch (error) {
      console.error("Error suspending user:", error);
      res.status(500).json({ error: "Failed to suspend user" });
    }
  });

  app.post("/api/admin/users/:id/unsuspend", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const user = await storage.unsuspendUser(req.params.id);
      if (!user) {
        return res.status(404).json({ error: "User not found" });
      }
      res.json(user);
    } catch (error) {
      console.error("Error unsuspending user:", error);
      res.status(500).json({ error: "Failed to unsuspend user" });
    }
  });

  app.post("/api/admin/users/:id/reset-password", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const { newPassword } = req.body;
      if (!newPassword || newPassword.length < 6) {
        return res.status(400).json({ error: "Password must be at least 6 characters" });
      }
      const { hashPassword } = await import("./auth");
      const hashedPassword = await hashPassword(newPassword);
      const user = await storage.resetUserPassword(req.params.id, hashedPassword);
      if (!user) {
        return res.status(404).json({ error: "User not found" });
      }
      res.json({ success: true, message: "Password reset successfully" });
    } catch (error) {
      console.error("Error resetting password:", error);
      res.status(500).json({ error: "Failed to reset password" });
    }
  });

  // ===== ADMIN - LISTING MODERATION =====
  
  app.get("/api/admin/listings", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const listings = await storage.getAllListingsForModeration();
      res.json(listings);
    } catch (error) {
      console.error("Error fetching listings for moderation:", error);
      res.status(500).json({ error: "Failed to fetch listings" });
    }
  });

  app.post("/api/admin/listings/:id/moderate", isAuthenticated, requireAdmin, async (req: any, res) => {
    try {
      const { status, notes } = req.body;
      if (!status || !['approved', 'rejected'].includes(status)) {
        return res.status(400).json({ error: "Invalid status. Must be 'approved' or 'rejected'" });
      }
      const adminId = req.user?.claims?.sub;
      const listing = await storage.moderateListing(req.params.id, status, adminId, notes);
      if (!listing) {
        return res.status(404).json({ error: "Listing not found" });
      }
      res.json(listing);
    } catch (error) {
      console.error("Error moderating listing:", error);
      res.status(500).json({ error: "Failed to moderate listing" });
    }
  });

  app.post("/api/admin/listings/:id/feature", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const { isFeatured } = req.body;
      const listing = await storage.setListingFeatured(req.params.id, isFeatured === true);
      if (!listing) {
        return res.status(404).json({ error: "Listing not found" });
      }
      res.json(listing);
    } catch (error) {
      console.error("Error updating featured status:", error);
      res.status(500).json({ error: "Failed to update featured status" });
    }
  });

  // ===== ADMIN - SYSTEM MONITORING =====
  
  app.get("/api/admin/all-clusters", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const allClusters = await storage.getAllClusters();
      res.json(allClusters);
    } catch (error) {
      console.error("Error fetching all clusters:", error);
      res.status(500).json({ error: "Failed to fetch clusters" });
    }
  });

  app.get("/api/admin/all-nodes", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const allNodes = await storage.getAllNodes();
      res.json(allNodes);
    } catch (error) {
      console.error("Error fetching all nodes:", error);
      res.status(500).json({ error: "Failed to fetch nodes" });
    }
  });

  // ===== ADMIN - FINANCIAL =====
  
  app.get("/api/admin/all-orders", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const orders = await storage.getAllOrders();
      res.json(orders);
    } catch (error) {
      console.error("Error fetching all orders:", error);
      res.status(500).json({ error: "Failed to fetch orders" });
    }
  });

  app.post("/api/admin/settings/commission", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const { rate } = req.body;
      if (typeof rate !== 'number' || rate < 0 || rate > 100) {
        return res.status(400).json({ error: "Commission rate must be between 0 and 100" });
      }
      await storage.setPlatformSetting("commission_rate", String(rate));
      res.json({ success: true, commissionRate: rate });
    } catch (error) {
      console.error("Error updating commission rate:", error);
      res.status(500).json({ error: "Failed to update commission rate" });
    }
  });

  // ===== ADMIN - ANNOUNCEMENTS =====
  
  // Admin - Newsletter Subscribers
  app.get("/api/admin/newsletter", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const subscribers = await storage.getNewsletterSubscribers();
      res.json(subscribers);
    } catch (error) {
      console.error("Error fetching newsletter subscribers:", error);
      res.status(500).json({ error: "Failed to fetch subscribers" });
    }
  });

  // Support Request (public endpoint)
  app.post("/api/support", async (req, res) => {
    try {
      const { name, email, type, subject, message } = req.body;
      if (!email || !type || !subject || !message) {
        return res.status(400).json({ error: "Missing required fields" });
      }
      // For now, log the support request. In production, this would send an email or create a ticket
      console.log("Support request received:", { name, email, type, subject, message, timestamp: new Date() });
      res.status(201).json({ success: true, message: "Support request submitted" });
    } catch (error) {
      console.error("Error processing support request:", error);
      res.status(500).json({ error: "Failed to submit support request" });
    }
  });

  app.get("/api/admin/announcements", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const announcements = await storage.getAnnouncements(false);
      res.json(announcements);
    } catch (error) {
      console.error("Error fetching announcements:", error);
      res.status(500).json({ error: "Failed to fetch announcements" });
    }
  });

  app.post("/api/admin/announcements", isAuthenticated, requireAdmin, async (req: any, res) => {
    try {
      const { title, content, type, priority, isActive, expiresAt } = req.body;
      if (!title || !content) {
        return res.status(400).json({ error: "Title and content are required" });
      }
      const adminId = req.user?.claims?.sub;
      const announcement = await storage.createAnnouncement({
        title,
        content,
        type: type || 'info',
        priority: priority || 0,
        isActive: isActive !== false,
        expiresAt: expiresAt ? new Date(expiresAt) : null,
        createdBy: adminId,
      });
      res.json(announcement);
    } catch (error) {
      console.error("Error creating announcement:", error);
      res.status(500).json({ error: "Failed to create announcement" });
    }
  });

  app.patch("/api/admin/announcements/:id", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      const announcement = await storage.updateAnnouncement(req.params.id, req.body);
      if (!announcement) {
        return res.status(404).json({ error: "Announcement not found" });
      }
      res.json(announcement);
    } catch (error) {
      console.error("Error updating announcement:", error);
      res.status(500).json({ error: "Failed to update announcement" });
    }
  });

  app.delete("/api/admin/announcements/:id", isAuthenticated, requireAdmin, async (req, res) => {
    try {
      await storage.deleteAnnouncement(req.params.id);
      res.json({ success: true });
    } catch (error) {
      console.error("Error deleting announcement:", error);
      res.status(500).json({ error: "Failed to delete announcement" });
    }
  });

  // Public endpoint for active announcements
  app.get("/api/announcements", async (req, res) => {
    try {
      const announcements = await storage.getAnnouncements(true);
      res.json(announcements);
    } catch (error) {
      console.error("Error fetching public announcements:", error);
      res.status(500).json({ error: "Failed to fetch announcements" });
    }
  });

  // ===== JOBS QUEUE API =====
  
  // Get all jobs for the current user
  app.get("/api/jobs", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const jobs = await storage.getJobs(userId);
      res.json(jobs);
    } catch (error) {
      console.error("Error fetching jobs:", error);
      res.status(500).json({ error: "Failed to fetch jobs" });
    }
  });

  // Get jobs for a specific cluster
  app.get("/api/clusters/:clusterId/jobs", isAuthenticated, async (req, res) => {
    try {
      const jobs = await storage.getJobsByCluster(req.params.clusterId);
      res.json(jobs);
    } catch (error) {
      console.error("Error fetching cluster jobs:", error);
      res.status(500).json({ error: "Failed to fetch jobs" });
    }
  });

  // Get a specific job
  app.get("/api/jobs/:id", isAuthenticated, async (req, res) => {
    try {
      const job = await storage.getJob(req.params.id);
      if (!job) {
        return res.status(404).json({ error: "Job not found" });
      }
      res.json(job);
    } catch (error) {
      console.error("Error fetching job:", error);
      res.status(500).json({ error: "Failed to fetch job" });
    }
  });

  // Create a new job
  app.post("/api/jobs", isAuthenticated, async (req: any, res) => {
    try {
      const { createJobSchema } = await import("@shared/schema");
      const parsed = createJobSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const userId = req.user?.claims?.sub;
      
      // Verify user owns the cluster
      const cluster = await storage.getCluster(parsed.data.clusterId);
      if (!cluster || cluster.userId !== userId) {
        return res.status(403).json({ error: "Access denied to this cluster" });
      }

      const job = await storage.createJob({
        ...parsed.data,
        userId,
        status: 'queued',
      });

      // Log job creation
      await storage.addJobLog({
        jobId: job.id,
        level: 'info',
        message: `Job "${job.name}" submitted to queue`,
        metadata: { action: 'created', userId },
      });

      res.status(201).json(job);
    } catch (error) {
      console.error("Error creating job:", error);
      res.status(500).json({ error: "Failed to create job" });
    }
  });

  // Update job status (for cluster agents)
  app.patch("/api/jobs/:id", isAuthenticated, async (req: any, res) => {
    try {
      const { updateJobSchema } = await import("@shared/schema");
      const parsed = updateJobSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ 
          error: fromZodError(parsed.error).message 
        });
      }

      const job = await storage.updateJob(req.params.id, parsed.data);
      if (!job) {
        return res.status(404).json({ error: "Job not found" });
      }

      // Log status change
      if (parsed.data.status) {
        await storage.addJobLog({
          jobId: job.id,
          level: 'info',
          message: `Job status changed to ${parsed.data.status}`,
          metadata: { newStatus: parsed.data.status },
        });
      }

      res.json(job);
    } catch (error) {
      console.error("Error updating job:", error);
      res.status(500).json({ error: "Failed to update job" });
    }
  });

  // Cancel a job
  app.post("/api/jobs/:id/cancel", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      
      // Verify ownership
      const existingJob = await storage.getJob(req.params.id);
      if (!existingJob) {
        return res.status(404).json({ error: "Job not found" });
      }
      if (existingJob.userId !== userId) {
        return res.status(403).json({ error: "Access denied" });
      }
      if (['completed', 'failed', 'cancelled'].includes(existingJob.status)) {
        return res.status(400).json({ error: "Job already finished" });
      }

      const job = await storage.cancelJob(req.params.id);
      
      await storage.addJobLog({
        jobId: job!.id,
        level: 'warning',
        message: 'Job cancelled by user',
        metadata: { userId },
      });

      res.json(job);
    } catch (error) {
      console.error("Error cancelling job:", error);
      res.status(500).json({ error: "Failed to cancel job" });
    }
  });

  // Get job logs
  app.get("/api/jobs/:id/logs", isAuthenticated, async (req, res) => {
    try {
      const logs = await storage.getJobLogs(req.params.id);
      res.json(logs);
    } catch (error) {
      console.error("Error fetching job logs:", error);
      res.status(500).json({ error: "Failed to fetch logs" });
    }
  });

  // Get queued jobs for a cluster (for cluster agents to poll)
  app.get("/api/clusters/:clusterId/queue", isAuthenticated, async (req, res) => {
    try {
      const jobs = await storage.getQueuedJobs(req.params.clusterId);
      res.json(jobs);
    } catch (error) {
      console.error("Error fetching job queue:", error);
      res.status(500).json({ error: "Failed to fetch queue" });
    }
  });

  // ===== REMOTE POWER CONTROLS =====
  
  // Power control for cluster nodes
  app.post("/api/nodes/:id/power", isAuthenticated, async (req: any, res) => {
    try {
      const { action } = req.body; // start, stop, reboot
      if (!['start', 'stop', 'reboot'].includes(action)) {
        return res.status(400).json({ error: "Invalid action. Must be start, stop, or reboot" });
      }

      const node = await storage.getClusterNode(req.params.id);
      if (!node) {
        return res.status(404).json({ error: "Node not found" });
      }

      // Update power state based on action
      let newPowerState = 'ON';
      let newStatus = 'online';
      if (action === 'stop') {
        newPowerState = 'OFF';
        newStatus = 'offline';
      } else if (action === 'reboot') {
        newPowerState = 'ON';
        newStatus = 'online';
      }

      const updated = await storage.updateClusterNode(req.params.id, {
        powerState: newPowerState,
        status: newStatus,
      });

      // Log the action
      const userId = req.user?.claims?.sub;
      await storage.logActivity({
        userId,
        action: `node_power_${action}`,
        resourceType: 'node',
        resourceId: req.params.id,
        details: { action, nodeId: req.params.id, nodeName: node.name },
      });

      res.json({ success: true, node: updated, action });
    } catch (error) {
      console.error("Error with power control:", error);
      res.status(500).json({ error: "Failed to execute power action" });
    }
  });

  // Power control for entire cluster
  app.post("/api/clusters/:id/power", isAuthenticated, async (req: any, res) => {
    try {
      const { action } = req.body;
      if (!['start', 'stop', 'reboot'].includes(action)) {
        return res.status(400).json({ error: "Invalid action" });
      }

      const cluster = await storage.getCluster(req.params.id);
      if (!cluster) {
        return res.status(404).json({ error: "Cluster not found" });
      }

      const userId = req.user?.claims?.sub;
      if (cluster.userId !== userId) {
        return res.status(403).json({ error: "Access denied" });
      }

      // Get all nodes in cluster and update them
      const nodes = await storage.getClusterNodes(req.params.id);
      const newPowerState = action === 'stop' ? 'OFF' : 'ON';
      const newStatus = action === 'stop' ? 'offline' : 'online';

      for (const node of nodes) {
        await storage.updateClusterNode(node.id, {
          powerState: newPowerState,
          status: newStatus,
        });
      }

      // Update cluster status
      const updatedCluster = await storage.updateCluster(req.params.id, {
        status: newStatus,
      });

      await storage.logActivity({
        userId,
        action: `cluster_power_${action}`,
        resourceType: 'cluster',
        resourceId: req.params.id,
        details: { action, clusterId: req.params.id, clusterName: cluster.name, nodesAffected: nodes.length },
      });

      res.json({ success: true, cluster: updatedCluster, nodesAffected: nodes.length, action });
    } catch (error) {
      console.error("Error with cluster power control:", error);
      res.status(500).json({ error: "Failed to execute power action" });
    }
  });

  // ============= FORUM ROUTES =============

  // Get all forum categories (public)
  app.get("/api/forum/categories", async (req, res) => {
    try {
      const categories = await storage.getForumCategories();
      res.json(categories);
    } catch (error) {
      console.error("Error fetching forum categories:", error);
      res.status(500).json({ error: "Failed to fetch categories" });
    }
  });

  // Get forum category by ID (public)
  app.get("/api/forum/categories/id/:id", async (req, res) => {
    try {
      const category = await storage.getForumCategory(req.params.id);
      if (!category) {
        return res.status(404).json({ error: "Category not found" });
      }
      res.json(category);
    } catch (error) {
      console.error("Error fetching category:", error);
      res.status(500).json({ error: "Failed to fetch category" });
    }
  });

  // Get forum category by slug (public)
  app.get("/api/forum/categories/:slug", async (req, res) => {
    try {
      const category = await storage.getForumCategoryBySlug(req.params.slug);
      if (!category) {
        return res.status(404).json({ error: "Category not found" });
      }
      res.json(category);
    } catch (error) {
      console.error("Error fetching category:", error);
      res.status(500).json({ error: "Failed to fetch category" });
    }
  });

  // Get forum threads (public, optionally by category)
  app.get("/api/forum/threads", async (req, res) => {
    try {
      const categoryId = req.query.categoryId as string | undefined;
      const threads = await storage.getForumThreads(categoryId);
      res.json(threads);
    } catch (error) {
      console.error("Error fetching threads:", error);
      res.status(500).json({ error: "Failed to fetch threads" });
    }
  });

  // Get single thread (public, increments view count)
  app.get("/api/forum/threads/:id", async (req, res) => {
    try {
      const thread = await storage.getForumThread(req.params.id);
      if (!thread) {
        return res.status(404).json({ error: "Thread not found" });
      }
      // Increment view count
      await storage.incrementThreadViewCount(req.params.id);
      res.json(thread);
    } catch (error) {
      console.error("Error fetching thread:", error);
      res.status(500).json({ error: "Failed to fetch thread" });
    }
  });

  // Create new thread (authenticated)
  app.post("/api/forum/threads", isAuthenticated, async (req: any, res) => {
    try {
      const parsed = createThreadSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({ error: fromZodError(parsed.error).message });
      }

      const userId = req.user?.claims?.sub;
      if (!userId) {
        return res.status(401).json({ error: "Unauthorized" });
      }

      // Generate slug from title
      const slug = parsed.data.title
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/(^-|-$)/g, '')
        .substring(0, 100) + '-' + Date.now().toString(36);

      const thread = await storage.createForumThread({
        categoryId: parsed.data.categoryId,
        authorId: userId,
        title: parsed.data.title,
        slug,
        content: parsed.data.content,
      });

      res.status(201).json(thread);
    } catch (error) {
      console.error("Error creating thread:", error);
      res.status(500).json({ error: "Failed to create thread" });
    }
  });

  // Get posts for a thread (public)
  app.get("/api/forum/threads/:id/posts", async (req, res) => {
    try {
      const posts = await storage.getForumPosts(req.params.id);
      res.json(posts);
    } catch (error) {
      console.error("Error fetching posts:", error);
      res.status(500).json({ error: "Failed to fetch posts" });
    }
  });

  // Create reply to thread (authenticated)
  app.post("/api/forum/threads/:id/posts", isAuthenticated, async (req: any, res) => {
    try {
      const parsed = createPostSchema.safeParse({ ...req.body, threadId: req.params.id });
      if (!parsed.success) {
        return res.status(400).json({ error: fromZodError(parsed.error).message });
      }

      const userId = req.user?.claims?.sub;
      if (!userId) {
        return res.status(401).json({ error: "Unauthorized" });
      }

      // Verify thread exists and is not locked
      const thread = await storage.getForumThread(req.params.id);
      if (!thread) {
        return res.status(404).json({ error: "Thread not found" });
      }
      if (thread.isLocked) {
        return res.status(403).json({ error: "Thread is locked" });
      }

      const post = await storage.createForumPost({
        threadId: req.params.id,
        authorId: userId,
        content: parsed.data.content,
      });

      res.status(201).json(post);
    } catch (error) {
      console.error("Error creating post:", error);
      res.status(500).json({ error: "Failed to create post" });
    }
  });

  // Like/unlike thread (authenticated)
  app.post("/api/forum/threads/:id/like", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      if (!userId) {
        return res.status(401).json({ error: "Unauthorized" });
      }

      const hasLiked = await storage.hasUserLikedThread(req.params.id, userId);
      if (hasLiked) {
        await storage.unlikeThread(req.params.id, userId);
        res.json({ liked: false });
      } else {
        await storage.likeThread(req.params.id, userId);
        res.json({ liked: true });
      }
    } catch (error) {
      console.error("Error toggling thread like:", error);
      res.status(500).json({ error: "Failed to toggle like" });
    }
  });

  // Check if user has liked thread (authenticated)
  app.get("/api/forum/threads/:id/like", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      if (!userId) {
        return res.status(401).json({ error: "Unauthorized" });
      }

      const hasLiked = await storage.hasUserLikedThread(req.params.id, userId);
      res.json({ liked: hasLiked });
    } catch (error) {
      console.error("Error checking thread like:", error);
      res.status(500).json({ error: "Failed to check like status" });
    }
  });

  // Like/unlike post (authenticated)
  app.post("/api/forum/posts/:id/like", isAuthenticated, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      if (!userId) {
        return res.status(401).json({ error: "Unauthorized" });
      }

      const hasLiked = await storage.hasUserLikedPost(req.params.id, userId);
      if (hasLiked) {
        await storage.unlikePost(req.params.id, userId);
        res.json({ liked: false });
      } else {
        await storage.likePost(req.params.id, userId);
        res.json({ liked: true });
      }
    } catch (error) {
      console.error("Error toggling post like:", error);
      res.status(500).json({ error: "Failed to toggle like" });
    }
  });

  // ============ PRODUCT FILES & PURCHASE CODES (Admin) ============

  // Admin middleware
  const isAdmin = async (req: any, res: any, next: any) => {
    const userId = req.user?.claims?.sub;
    if (!userId) return res.status(401).json({ error: "Unauthorized" });
    const user = await storage.getUser(userId);
    if (!user || user.role !== "admin") {
      return res.status(403).json({ error: "Admin access required" });
    }
    next();
  };

  // Get upload URL for product files (admin only)
  app.post("/api/admin/objects/upload", isAuthenticated, isAdmin, async (req: any, res) => {
    try {
      const { ObjectStorageService } = await import("./objectStorage");
      const objectStorageService = new ObjectStorageService();
      const uploadURL = await objectStorageService.getObjectEntityUploadURL();
      res.json({ uploadURL });
    } catch (error) {
      console.error("Error getting upload URL:", error);
      res.status(500).json({ error: "Failed to get upload URL" });
    }
  });

  // Get product file by type (admin only)
  app.get("/api/admin/product-files/:productType", isAuthenticated, isAdmin, async (req: any, res) => {
    try {
      const productFile = await storage.getProductFile(req.params.productType);
      res.json(productFile || null);
    } catch (error) {
      console.error("Error fetching product file:", error);
      res.status(500).json({ error: "Failed to fetch product file" });
    }
  });

  // Create/update product file (admin only)
  app.post("/api/admin/product-files", isAuthenticated, isAdmin, async (req: any, res) => {
    try {
      const userId = req.user?.claims?.sub;
      const { productType, fileName, fileSize, objectPath, version } = req.body;
      
      if (!productType || !fileName || !objectPath) {
        return res.status(400).json({ error: "Missing required fields" });
      }

      const productFile = await storage.upsertProductFile({
        productType,
        fileName,
        fileSize: fileSize || null,
        objectPath,
        version: version || null,
        uploadedById: userId,
      });
      
      res.json(productFile);
    } catch (error) {
      console.error("Error saving product file:", error);
      res.status(500).json({ error: "Failed to save product file" });
    }
  });

  // Get all purchase codes (admin only)
  app.get("/api/admin/purchase-codes", isAuthenticated, isAdmin, async (req: any, res) => {
    try {
      const codes = await storage.getAllPurchaseCodes();
      res.json(codes);
    } catch (error) {
      console.error("Error fetching purchase codes:", error);
      res.status(500).json({ error: "Failed to fetch purchase codes" });
    }
  });

  // Create purchase code (admin only)
  app.post("/api/admin/purchase-codes", isAuthenticated, isAdmin, async (req: any, res) => {
    try {
      const { productType, buyerEmail, buyerName, maxDownloads, expiresAt, notes } = req.body;
      
      // Generate unique code
      const code = randomBytes(16).toString("hex").toUpperCase().slice(0, 16);
      
      const purchaseCode = await storage.createPurchaseCode({
        code,
        productType: productType || "premarketml_native",
        buyerEmail: buyerEmail || null,
        buyerName: buyerName || null,
        maxDownloads: maxDownloads || 5,
        expiresAt: expiresAt ? new Date(expiresAt) : null,
        notes: notes || null,
      });
      
      res.json(purchaseCode);
    } catch (error) {
      console.error("Error creating purchase code:", error);
      res.status(500).json({ error: "Failed to create purchase code" });
    }
  });

  // Delete purchase code (admin only)
  app.delete("/api/admin/purchase-codes/:id", isAuthenticated, isAdmin, async (req: any, res) => {
    try {
      await storage.deletePurchaseCode(req.params.id);
      res.json({ success: true });
    } catch (error) {
      console.error("Error deleting purchase code:", error);
      res.status(500).json({ error: "Failed to delete purchase code" });
    }
  });

  // ============ DOWNLOAD ROUTES (Public) ============

  // Verify purchase code
  app.get("/api/download/verify/:code", async (req, res) => {
    try {
      const purchaseCode = await storage.getPurchaseCodeByCode(req.params.code);
      if (!purchaseCode) {
        return res.status(404).json({ error: "Invalid purchase code" });
      }

      // Check expiration
      if (purchaseCode.expiresAt && new Date(purchaseCode.expiresAt) < new Date()) {
        return res.status(400).json({ error: "This code has expired" });
      }

      // Get product file
      const productFile = await storage.getProductFile(purchaseCode.productType);
      if (!productFile) {
        return res.status(404).json({ error: "Product not available" });
      }

      res.json({
        valid: true,
        productType: purchaseCode.productType,
        fileName: productFile.fileName,
        downloadsRemaining: purchaseCode.maxDownloads - purchaseCode.downloadCount,
        expired: false,
      });
    } catch (error) {
      console.error("Error verifying code:", error);
      res.status(500).json({ error: "Failed to verify code" });
    }
  });

  // Download product file
  app.get("/api/download/:code", async (req, res) => {
    try {
      const purchaseCode = await storage.getPurchaseCodeByCode(req.params.code);
      if (!purchaseCode) {
        return res.status(404).json({ error: "Invalid purchase code" });
      }

      // Check expiration
      if (purchaseCode.expiresAt && new Date(purchaseCode.expiresAt) < new Date()) {
        return res.status(400).json({ error: "This code has expired" });
      }

      // Check download limit
      if (purchaseCode.downloadCount >= purchaseCode.maxDownloads) {
        return res.status(400).json({ error: "Download limit reached" });
      }

      // Get product file
      const productFile = await storage.getProductFile(purchaseCode.productType);
      if (!productFile) {
        return res.status(404).json({ error: "Product not available" });
      }

      // Increment download count and mark as redeemed
      await storage.incrementDownloadCount(purchaseCode.id);

      // Download from object storage
      try {
        const { ObjectStorageService } = await import("./objectStorage");
        const objectStorageService = new ObjectStorageService();
        const file = await objectStorageService.getObjectEntityFile(productFile.objectPath);
        
        res.set({
          "Content-Disposition": `attachment; filename="${productFile.fileName}"`,
        });
        
        await objectStorageService.downloadObject(file, res, 0);
      } catch (storageError) {
        console.error("Object storage error:", storageError);
        return res.status(500).json({ error: "Failed to retrieve file" });
      }
    } catch (error) {
      console.error("Error downloading:", error);
      res.status(500).json({ error: "Failed to download" });
    }
  });

  return httpServer;
}
