import { db } from "./db";
import { apps, clusters } from "@shared/schema";
import { randomBytes } from "crypto";

async function seed() {
  console.log("🌱 Seeding database...");

  // Seed app catalog
  const catalogApps = [
    {
      id: "premarket-ml",
      name: "PreMarketML GB10",
      category: "Finance / Quant",
      description: "Trading and pattern detection stack optimized for DGX Spark GB10. Includes YOLOv8 pattern detection, LSTM forecaster, and Streamlit dashboard.",
      image: "/assets/generated_images/finance_app_icon.png",
      migProfile: "1g.10gb (1 Slice)",
      ram: "32GB",
      features: [
        "YOLOv8 Pattern Detection",
        "LSTM Forecaster",
        "Streamlit Dashboard",
        "Low Latency Execution"
      ],
      price: "$199/mo",
      version: "1.0.0",
      comingSoon: true,
    },
  ];

  for (const app of catalogApps) {
    await db.insert(apps).values(app).onConflictDoNothing();
  }

  console.log("✅ Seeded apps catalog");

  // Seed a demo cluster
  const demoCluster = {
    name: "thorium-spark-01",
    status: "online",
    model: "DGX Spark (GB10)",
    ramTotal: "128GB",
    ramUsed: "0GB",
    migSlicesTotal: 7,
    migSlicesUsed: 0,
    gpuUtil: 0,
    clusterToken: randomBytes(32).toString("hex"),
  };

  await db.insert(clusters).values(demoCluster).onConflictDoNothing();

  console.log("✅ Seeded demo cluster");
  console.log("🎉 Seeding complete!");
}

seed()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error("Error seeding database:", error);
    process.exit(1);
  });
