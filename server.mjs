// server.mjs
import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import { createClient } from '@supabase/supabase-js';
import { pipeline } from '@xenova/transformers';

const app = express();
app.use(express.json());

// ---------- Config ----------
const PORT = Number(process.env.PORT || 8787);
const SUPABASE_URL = process.env.SUPABASE_URL;
const SUPABASE_SERVICE_ROLE = process.env.SUPABASE_SERVICE_ROLE;
const MODEL_ID = process.env.MODEL_ID || 'Xenova/e5-small-v2';
const DEFAULT_TOP_K = 20;
const EMBED_TIMEOUT_MS = Number(process.env.EMBED_TIMEOUT_MS || 12000);
const EMBED_CACHE_LIMIT = Number(process.env.EMBED_CACHE_LIMIT || 200);

// Minimal validation
if (!SUPABASE_URL || !SUPABASE_SERVICE_ROLE) {
  console.error('Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE in env — aborting.');
  process.exit(1);
}

// CORS allowlist (comma separated)
const allowList = (process.env.ALLOWED_ORIGINS || '')
  .split(',').map(s => s.trim()).filter(Boolean);

app.use(cors({
  origin: (origin, cb) => {
    if (!origin || allowList.length === 0 || allowList.includes(origin)) return cb(null, true);
    return cb(new Error('Not allowed by CORS'));
  },
  optionsSuccessStatus: 200
}));

// ---------- Supabase client ----------
const supabase = createClient(SUPABASE_URL, SUPABASE_SERVICE_ROLE);

// ---------- Model + embed cache ----------
let extractor = null;
const embedCache = new Map();
function lruGet(k){ if(!embedCache.has(k)) return null; const v = embedCache.get(k); embedCache.delete(k); embedCache.set(k,v); return v; }
function lruSet(k,v){ embedCache.set(k,v); if(embedCache.size>EMBED_CACHE_LIMIT) embedCache.delete(embedCache.keys().next().value); }

// lazy load & cache extractor
async function ensureExtractor() {
  if (extractor) return extractor;
  try {
    // pipeline returns a callable extractor
    extractor = await pipeline('feature-extraction', MODEL_ID, { quantized: true });
    console.log('✅ Embedding model loaded:', MODEL_ID);
    return extractor;
  } catch (err) {
    console.error('❌ Failed to load embedding model:', err?.message || err);
    extractor = null;
    return null;
  }
}

async function embedWithTimeout(qText, ms = EMBED_TIMEOUT_MS) {
  const key = String(qText || '').trim().toLowerCase();
  const cached = lruGet(key);
  if (cached) return cached;

  const ex = await ensureExtractor();
  if (!ex) return null;

  let timer;
  const timeout = new Promise((_, rej) => { timer = setTimeout(() => rej(new Error('embed timeout')), ms); });

  const task = (async () => {
    const out = await ex('query: ' + String(qText || ''), { pooling: 'mean', normalize: true });
    // @xenova returns an object with .data buffer-like array
    const arr = Array.from(out.data || []);
    if (arr.length === 0) throw new Error('empty embedding');
    if (arr.length !== 384 && arr.length !== 1536) {
      // allow common dims (384 or 1536) — we won't reject other dims but log
      console.warn('embedding dims:', arr.length);
    }
    lruSet(key, arr);
    return arr;
  })();

  try {
    const vec = await Promise.race([task, timeout]);
    clearTimeout(timer);
    return vec;
  } catch (e) {
    clearTimeout(timer);
    console.warn('Embed error/timeout:', e?.message || e);
    return null;
  }
}

// ---------- Utilities (copied/adapted from your script) ----------
const clamp01 = x => Math.max(0, Math.min(1, Number.isFinite(x) ? x : 0));
const isNum = x => typeof x === 'number' && Number.isFinite(x);

function toINR(n) { try { return new Intl.NumberFormat('en-IN').format(Math.round(n || 0)); } catch { return n; } }

function parseQuery(q) {
  const text = (q || '').toLowerCase();
  const typeMap = { flat:'Apartment', apartment:'Apartment', villa:'Villa', plot:'Plot', land:'Plot', commercial:'Commercial', office:'Commercial' };
  const cityRegex = /\b(chennai|coimbatore|madurai|trichy|salem|vellore|tirunelveli|thanjavur|kanchipuram|bengaluru|bangalore|hyderabad|mumbai|pune|delhi|kolkata|trivandrum)\b/;
  const bhkRegex = /(\d+)\s*bhk/;
  const underRegex = /\b(under|below|<=)\s*([\d.,]+)\s*(crore|cr|lakh|lac|lakhs|k)?/;
  const betweenRegex = /\bbetween\s*([\d.,]+)\s*(cr|crore|lakh|lac|lakhs|k)?\s*and\s*([\d.,]+)\s*(cr|crore|lakh|lac|lakhs|k)?/;
  const wantsMetro = /\bmetro|near metro|walk\s*to\s*metro|station\b/.test(text);

  const cap = s => s ? s[0].toUpperCase() + s.slice(1) : null;
  const cityMatch = text.match(cityRegex);
  let _ptype = null; for (const [k,v] of Object.entries(typeMap)) if (text.includes(k)) { _ptype=v; break; }

  const toINRunit = (s,u) => { const n=parseFloat((s||'').replace(/,/g,'')); if(!isFinite(n)) return null;
    const x=(u||'').toLowerCase(); if(x.startsWith('cr')||x.startsWith('crore')) return Math.round(n*1e7);
    if(x.startsWith('lakh')||x.startsWith('lac')) return Math.round(n*1e5);
    if(x==='k') return Math.round(n*1e3);
    return Math.round(n); };

  let _budget_min=null,_budget_max=null;
  const mb = text.match(betweenRegex);
  if (mb) { _budget_min=toINRunit(mb[1],mb[2]); _budget_max=toINRunit(mb[3],mb[4]); }
  else { const mu = text.match(underRegex); if (mu) _budget_max = toINRunit(mu[2],mu[3]); }

  const bhkMatch = text.match(bhkRegex);
  return {
    _city: cityMatch ? cap(cityMatch[0]) : null,
    _ptype,
    _budget_min,
    _budget_max,
    _bedrooms_min: bhkMatch ? parseInt(bhkMatch[1],10) : null,
    _bathrooms_min: null,
    _verified_only: false,
    _wants_metro: wantsMetro
  };
}

function dedupe(rows) {
  const seen = new Set(); const out = [];
  for (const r of rows) {
    const key = [
      (r.title || '').trim().toLowerCase().replace(/\s+/g,' '),
      r.city || '',
      r.locality || '',
      r.price_inr || 0
    ].join('|');
    if (seen.has(key)) continue;
    seen.add(key); out.push(r);
  }
  return out;
}

function priceScore(price, budgetMax) {
  if (!isNum(budgetMax) || budgetMax <= 0) return 1;
  if (!isNum(price)) return 0.5;
  if (price <= budgetMax) return 1;
  const over = (price - budgetMax) / budgetMax;
  return Math.max(0, 1 - over);
}
function metroScore(km) { if (!isNum(km)) return 0; const s = 1 - (km / 2); return clamp01(s); }

function combinedScore({ sem_sim, text_sim, recency, price_inr, budget_max, km_to_metro, wants_metro }) {
  const sim = clamp01(sem_sim);
  const txt = clamp01(text_sim || 0);
  const rec = clamp01(recency || 0);
  const p = priceScore(price_inr, budget_max);
  const m = metroScore(km_to_metro);
  const w = { semantic: 0.45, text: 0.2, recency: 0.1, price: 0.15, metro: wants_metro ? 0.1 : 0 };
  const parts = {
    semantic: w.semantic * sim,
    text: w.text * txt,
    recency: w.recency * rec,
    price: w.price * p,
    metro: w.metro * m
  };
  const score = Object.values(parts).reduce((a,b)=>a+b,0);
  return { score, parts, weights: w };
}

// ---------- RPC wrapper (hybrid -> fallback) ----------
async function fetchHybridCandidates(supabaseClient, { qVecText, filters, k, qText }) {
  const payload = {
    q_vec_text: qVecText,
    _city: filters._city,
    _ptype: filters._ptype,
    _budget_min: filters._budget_min,
    _budget_max: filters._budget_max,
    _bedrooms_min: filters._bedrooms_min,
    _bathrooms_min: filters._bathrooms_min,
    _verified_only: filters._verified_only,
    _want_metro: !!filters._wants_metro,
    _k: Math.max(k, DEFAULT_TOP_K),
    _qtext: qText
  };

  // primary RPC
  let { data, error } = await supabaseClient.rpc('match_candidates_hybrid', payload);
  if (error) {
    // fallback RPC name if hybrid not available
    if (error.code === 'PGRST202' || /does not exist|schema cache|no function/.test(error.message || '')) {
      console.warn('match_candidates_hybrid missing or error — falling back to match_candidates', error.message);
      ({ data, error } = await supabaseClient.rpc('match_candidates', payload));
    }
  }
  if (error) throw error;
  return data || [];
}

// ---------- shape row (add explainability) ----------
function shapeRow(r, parsed) {
  const { score, parts, weights } = combinedScore({
    sem_sim: r.sem_sim || 0,
    text_sim: r.text_sim || 0,
    recency: r.recency || 0,
    price_inr: r.price_inr,
    budget_max: parsed._budget_max,
    km_to_metro: r.km_to_metro,
    wants_metro: parsed._wants_metro
  });
  return {
    ...r,
    _score: Number(score.toFixed(6)),
    _explain: {
      parts: Object.fromEntries(Object.entries(parts).map(([k,v])=>[k, Number(v.toFixed(4))])),
      weights
    }
  };
}

// ---------- Endpoints ----------

// Health
app.get('/health', (req, res) => {
  res.json({ ok: true, modelLoaded: !!extractor, model: MODEL_ID });
});

// Search: GET /api/search?q=...&k=20 plus optional filter query params
app.get('/api/search', async (req, res) => {
  try {
    const qText = String(req.query.q || '').slice(0, 300);
    const k = Math.min(parseInt(req.query.k||DEFAULT_TOP_K,10)||DEFAULT_TOP_K, 50);
    const parsed = parseQuery(qText);

    // explicit overrides from UI
    if (req.query.city) parsed._city = req.query.city;
    if (req.query.ptype) parsed._ptype = req.query.ptype;
    if (req.query.budget_min) parsed._budget_min = parseInt(req.query.budget_min,10);
    if (req.query.budget_max) parsed._budget_max = parseInt(req.query.budget_max,10);
    if (req.query.bedrooms_min) parsed._bedrooms_min = parseInt(req.query.bedrooms_min,10);
    if (req.query.bathrooms_min) parsed._bathrooms_min = parseInt(req.query.bathrooms_min,10);
    if (req.query.verified) parsed._verified_only = req.query.verified === 'true';
    if (req.query.metro) parsed._wants_metro = req.query.metro === 'true';

    // try vector embedding, but gracefully continue if it fails
    let qVecText = null;
    try {
      const vec = await embedWithTimeout(qText);
      if (Array.isArray(vec) && vec.length > 0) qVecText = `[${vec.join(',')}]`;
    } catch (_) { /* fallback to text-only */ }

    // fetch from Supabase RPC (hybrid SQL)
    let rows = [];
    try {
      const data = await fetchHybridCandidates(supabase, { qVecText, filters: parsed, k, qText: qText });
      rows = (data || []).map(r => shapeRow(r, parsed)).sort((a,b)=>b._score - a._score).slice(0, k);
    } catch (rpcErr) {
      // If RPC fails entirely, attempt a safe text-only query (simple supabase query)
      console.warn('RPC failed, falling back to text-only query:', rpcErr.message || rpcErr);
      const qb = supabase
        .from('properties')
        .select('id,title,description,city,locality,property_type,price_inr,bedrooms,bathrooms,is_verified,lat,lng,listed_at')
        .limit(200);

      if (parsed._city) qb.eq('city', parsed._city);
      if (parsed._ptype) qb.eq('property_type', parsed._ptype);
      if (isNum(parsed._budget_min)) qb.gte('price_inr', parsed._budget_min);
      if (isNum(parsed._budget_max)) qb.lte('price_inr', parsed._budget_max);
      if (isNum(parsed._bedrooms_min)) qb.gte('bedrooms', parsed._bedrooms_min);
      if (parsed._verified_only) qb.eq('is_verified', true);

      const { data, error } = await qb;
      if (error) throw error;
      rows = dedupe(data || []).map(r => {
        const sc = combinedScore({
          sem_sim: 0,
          text_sim: 0,
          recency: 0,
          price_inr: r.price_inr,
          budget_max: parsed._budget_max,
          km_to_metro: null,
          wants_metro: parsed._wants_metro
        });
        return { ...r, _score: sc.score, _explain: { parts: sc.parts, weights: sc.weights } };
      }).sort((a,b)=>b._score - a._score).slice(0, k);
    }

    res.json({ query: qText, filters: parsed, count: rows.length, results: rows });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: e.message || String(e) });
  }
});

// Property detail enriched with nearest metro (via RPC)
app.get('/api/property/:id', async (req, res) => {
  try {
    const id = req.params.id;
    const want_metro = (req.query.metro === 'true');
    const { data, error } = await supabase.rpc('property_with_metro', { _id: id, _want_metro: want_metro });
    if (error) throw error;
    res.json(data?.[0] || null);
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: e.message || String(e) });
  }
});

// Suggest (autocomplete)
app.get('/api/suggest', async (req, res) => {
  try {
    const q = String(req.query.q || '').toLowerCase().trim();
    if (q.length < 2) return res.json([]);
    const { data, error } = await supabase.rpc('suggest_titles_localities', { _q: q, _k: 8 });
    if (error) throw error;
    res.json(data || []);
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: e.message || String(e) });
  }
});

// Warmup model in background (non-blocking)
(async () => {
  try {
    await ensureExtractor();
    if (extractor) {
      try {
        await embedWithTimeout('warmup', 6000);
        console.log('Warmup done.');
      } catch {}
    }
  } catch (e) { /* ignore */ }
})();

// Start server
app.listen(PORT, () => console.log(`Hybrid Search API listening on :${PORT}`));
