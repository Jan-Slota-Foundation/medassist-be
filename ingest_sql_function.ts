import { serve } from "https://deno.land/std@0.168.0/http/server.ts";
import { Client } from "https://deno.land/x/postgres@v0.17.0/mod.ts";

// Supabase Edge Functions automatically inject these environment variables
// when you deploy with `supabase functions deploy`
const dbConfig = {
  user: Deno.env.get("SUPABASE_DB_URL") ? undefined : (Deno.env.get("DB_USER") || "postgres"),
  database: Deno.env.get("SUPABASE_DB_URL") ? undefined : (Deno.env.get("DB_NAME") || "postgres"),
  password: Deno.env.get("SUPABASE_DB_URL") ? undefined : (Deno.env.get("DB_PASSWORD") || "password"),
  hostname: Deno.env.get("SUPABASE_DB_URL") ? undefined : (Deno.env.get("DB_HOST") || "db.project.supabase.co"),
  port: 5432,
};

// If using the connection string directly (recommended for Supabase)
const connectionString = Deno.env.get("SUPABASE_DB_URL") || Deno.env.get("DATABASE_URL");

serve(async (req) => {
  // Handle CORS for frontend access
  if (req.method === "OPTIONS") {
    return new Response("ok", {
      headers: {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
      },
    });
  }

  try {
    // 1. Parse Request Body
    // Expecting JSON: { "records": [...], "sourceFile": "filename.csv" }
    const { records, sourceFile } = await req.json();

    if (!records || !Array.isArray(records)) {
      return new Response(JSON.stringify({ error: "Missing 'records' array in body" }), { 
        status: 400,
        headers: { "Content-Type": "application/json" }
      });
    }

    // 2. Connect to Postgres
    const client = connectionString ? new Client(connectionString) : new Client(dbConfig);
    await client.connect();

    // 3. Ensure Table Exists (Idempotent)
    // We enable pgvector extension if not exists, just in case you want to store embeddings here too
    await client.queryArray(`CREATE EXTENSION IF NOT EXISTS vector;`);
    
    await client.queryArray(`
      CREATE TABLE IF NOT EXISTS hospital_processes (
        id SERIAL PRIMARY KEY,
        department TEXT,
        section TEXT,
        area TEXT,
        process_name TEXT,
        process_description TEXT,
        source_file TEXT,
        created_at TIMESTAMPTZ DEFAULT NOW()
      );
    `);

    // 4. Insert Data
    // Using a transaction for safety
    const transaction = client.createTransaction("ingest_tx");
    await transaction.begin();

    let insertedCount = 0;

    for (const record of records) {
      // Map CSV columns to DB columns dynamically
      // Handles the Czech column names from your specific CSVs
      const department = record["Oddělení"] || record["Útvar/oddělení"] || record["department"] || "";
      const section = record["Úsek"] || record["section"] || "";
      const area = record["Oblast"] || record["area"] || "";
      const processName = record["Název procesu"] || record["Proces"] || record["Procesy"] || record["process_name"] || "";
      const description = record["Popis procesu"] || record["Popis procesu v organizačním řádu OPZ"] || record["process_description"] || "";

      // Skip empty rows
      if (!processName && !description) continue;

      await transaction.queryArray(
        `INSERT INTO hospital_processes (department, section, area, process_name, process_description, source_file)
         VALUES ($1, $2, $3, $4, $5, $6)`,
        [department, section, area, processName, description, sourceFile || "unknown"]
      );
      insertedCount++;
    }

    await transaction.commit();
    await client.end();

    return new Response(JSON.stringify({ success: true, count: insertedCount, file: sourceFile }), {
      headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*" },
    });

  } catch (err) {
    return new Response(JSON.stringify({ error: err.message }), { 
      status: 500, 
      headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*" }
    });
  }
});
