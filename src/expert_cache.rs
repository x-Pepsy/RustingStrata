//! Per-expert VRAM cache for routed experts. Experts of equal byte size share a pool of slots; each slot holds one
//! expert's gate, up and down matrices back to back. A per-layer table maps expert id to slot (-1 = on the CPU).
//! Routing counts decay over time; `adapt` swaps the coldest resident experts for the hottest missed ones.

use crate::backend::{Backend, Buf};
use crate::model::Model;
use crate::quant::GgmlType;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Share of each count kept per `adapt` (every 8 tokens by default): `counts` and `long`.
const KEEP: f32 = 0.95;
const LONG_KEEP: f32 = 0.999;

/// A swap must gain this ratio in per-layer probability, plus a floor: a miss and a hit are only worth exchanging
/// when the incoming expert is clearly hotter, or the cache thrashes on near ties.
const SWAP_RATIO: f32 = 1.5;
const SWAP_MIN: f32 = 0.0016;

/// Saved profile format: magic, version, a fingerprint of the model's routing shape, and per-layer probabilities
/// for decode and for prefill. A bare f32 array (the format before v2) still loads as decode counts.
const PROFILE_MAGIC: [u8; 6] = *b"STRAPF";
const PROFILE_VERSION: u16 = 2;
const PROFILE_HEADER: usize = 48;
/// Tokens of decode routing the saved profile averages over. Longer than a session, so one long run moves it and
/// a short chat barely does; capped, so the profile follows a model used for months.
const DECODE_HORIZON: f64 = 200_000.0;
/// The same for prefill routing: prompts vary more, so it remembers less.
const PROMPT_HORIZON: f64 = 50_000.0;
/// A legacy profile (bare counts, no header) starts with this much prior weight, so a first run blends with it
/// instead of replacing it.
const LEGACY_PRIOR: f64 = 20_000.0;
/// Tokens between two writes of the profile during a run, so a crash or a kill keeps what was learned.
const SAVE_EVERY: f64 = 20_000.0;

pub const MATS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

#[derive(Clone, Copy)]
pub struct Mat { pub ty: GgmlType, pub rows: usize, pub cols: usize, pub off: usize, pub bytes: usize }

pub struct LayerExperts {
    pub pool: usize,
    pub mats: [Mat; 3],
    table: Vec<i32>,
    pub table_dev: Buf,
}

struct Pool { buf: Buf, slot_bytes: usize, owner: Vec<(usize, usize)> }

/// Slots for `frac` of a pool's `k` experts, at least `min` and at most `k`.
fn pool_slots(frac: f64, k: usize, min: usize) -> usize { ((frac * k as f64) as usize).max(min).min(k) }

/// Pools for `frac` of each spec's experts, at least `min` slots each. The budget comes from the driver's free-memory
/// estimate, which can be more than it will allocate (AMD's Windows driver): on a failed allocation, free the pools
/// and try a tenth less.
fn alloc_pools(gpu: &dyn Backend, specs: &[(usize, usize)], mut frac: f64, min: usize) -> anyhow::Result<Vec<Pool>> {
    let total: usize = specs.iter().map(|(b, k)| b * k).sum();
    loop {
        let r = specs.iter().map(|&(slot_bytes, k)| {
            let slots = pool_slots(frac, k, min);
            Ok(Pool { buf: gpu.zeros::<u8>(slots * slot_bytes)?, slot_bytes, owner: Vec::with_capacity(slots) })
        }).collect::<anyhow::Result<Vec<_>>>();
        match r {
            Ok(p) => return Ok(p),
            Err(e) if frac > 0.01 => {
                crate::say!("expert slots: {e:#}; trying {:.0} MB", 0.9 * frac * total as f64 / 1048576.0);
                frac *= 0.9;
            }
            Err(e) => return Err(e),
        }
    }
}

pub struct ExpertCache {
    pools: Vec<Pool>,
    /// (slot bytes, experts) of each pool, to allocate it again in `resize`.
    specs: Vec<(usize, usize)>,
    /// Bytes and slots of the pools at the load: `resize` never grows past them.
    full: (usize, usize),
    layers: Vec<Option<LayerExperts>>,
    n_expert: usize,
    /// Decayed routing counts, [layer * n_expert + expert]: they forget in a few hundred tokens, for `adapt`.
    counts: Vec<f32>,
    /// The same counts with a memory of some ten thousand tokens: the saved profile and the initial placement. A
    /// profile of the last reply alone made the next run's placement fit that reply only, and where the placement
    /// changes the greedy text (CPU and GPU experts round differently), runs alternated between two placements.
    long: Vec<f32>,
    /// Routing of the prompt being prefilled, until `settle` folds it into `counts`. Not part of `long`: a prompt has
    /// thousands of tokens for a reply's hundreds, and a profile made of prompts placed the prompt's experts while
    /// decode, the only phase that pays for a miss, routed elsewhere (issue #44).
    prompt: Vec<f32>,
    /// Sum of one layer's `counts` in steady state (k experts per token, an adapt every 8 tokens).
    steady: f32,
    /// None under `STRATA_FIXED_EXPERTS`: placement ignores and keeps the saved profile and never adapts.
    profile: Option<PathBuf>,
    /// Identity of the model the profile path belongs to (arch, routing shape, name).
    fingerprint: u64,
    /// Layers of the whole model, which the profile file covers: a cache for one part of a `--device` split holds
    /// fewer and updates only its own.
    total_layers: usize,
    /// The profile as loaded. `save_profile` blends into a copy of it, so a periodic save and the final one are
    /// idempotent and never double-count.
    saved: Option<Profile>,
    /// This run's routing counts, undecayed, for the profile written at the end (decode and prefill separately).
    run_dec: Vec<f32>,
    run_prompt: Vec<f32>,
    /// Routed tokens this run: the weight of the run in the blend, and the periodic-save trigger.
    run_dec_tokens: f64,
    run_pre_tokens: f64,
    /// `run_dec_tokens + run_pre_tokens` at the last write: the next one happens only after more routing.
    saved_at: std::cell::Cell<f64>,
    next_save: f64,
    /// Whether `record` ran since the load: a fully resident run records nothing and must not rewrite the profile.
    recorded: bool,
    pub swaps: usize,
}

/// Where routing profiles and calibration files live: `$XDG_CACHE_HOME`, `%LOCALAPPDATA%` on Windows, else
/// `~/.cache`.
pub fn cache_dir() -> PathBuf {
    // An empty variable is unset, not the working folder.
    let env = |k| std::env::var_os(k).filter(|v| !v.is_empty());
    env("XDG_CACHE_HOME").or_else(|| env("LOCALAPPDATA")).map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env("HOME").unwrap_or_default()).join(".cache"))
        .join("rusting_strata")
}

fn profile_path(m: &Model) -> PathBuf {
    let (c, n) = (&m.cfg, m.w.g.tensors.len());
    cache_dir().join(format!("profile-{}-{}x{}-{n}.f32", c.arch, c.n_layer, c.n_expert))
}

/// A saved routing profile: per layer, the probability that a token routes to each expert, for decode and for
/// prefill separately. Placement reads decode (the phase that pays a serial miss); prefill feeds the staging order.
#[derive(Clone)]
struct Profile {
    decode: Vec<f32>,
    prompt: Vec<f32>,
    /// Tokens of routing each average covers (`min(real, horizon)`), the weight of the old values in a blend.
    decode_seen: f64,
    prompt_seen: f64,
}

impl Profile {
    fn empty(n_layer: usize, n_expert: usize) -> Profile {
        Profile { decode: vec![0.0; n_layer * n_expert], prompt: vec![0.0; n_layer * n_expert],
                  decode_seen: 0.0, prompt_seen: 0.0 }
    }

    /// Fold this run's routing into the saved average. `moe[il]` is false for a layer another cache holds (a model
    /// split over devices), whose values stay as the file has them.
    fn blend(&mut self, run_dec: &[f32], run_pre: &[f32], dec_tokens: f64, pre_tokens: f64, n_expert: usize, moe: &[bool]) {
        blend_one(&mut self.decode, &mut self.decode_seen, run_dec, dec_tokens, n_expert, moe, DECODE_HORIZON);
        blend_one(&mut self.prompt, &mut self.prompt_seen, run_pre, pre_tokens, n_expert, moe, PROMPT_HORIZON);
    }
}

/// Per layer: `saved <- (1 - a) * saved + a * run`, with `a` the share of the horizon this run supplies. A layer the
/// file has no data for has `seen == 0`, so `a == 1` and it starts from this run.
fn blend_one(saved: &mut [f32], seen: &mut f64, run: &[f32], tokens: f64, n_expert: usize, moe: &[bool], horizon: f64) {
    if tokens <= 0.0 { return; }
    let mut cur = run.to_vec();
    cur.resize(saved.len(), 0.0);
    normalize_layers(&mut cur, n_expert);
    let old = seen.min(horizon);
    let a = (tokens / (tokens + old)).clamp(0.0, 1.0) as f32;
    for (il, &held) in moe.iter().enumerate() {
        if !held { continue; }
        let r = il * n_expert..(il + 1) * n_expert;
        for i in r.clone() { saved[i] = (1.0 - a) * saved[i] + a * cur[i]; }
        // f32 rounding drifts a distribution off 1; renormalise so layers stay comparable.
        let s: f32 = saved[r.clone()].iter().sum();
        if s > 0.0 { for i in r { saved[i] /= s; } }
    }
    *seen = (old + tokens).min(horizon);
}

/// Makes every layer's slice sum to 1 (a layer with no counts stays at zero).
fn normalize_layers(v: &mut [f32], n_expert: usize) {
    for l in v.chunks_mut(n_expert.max(1)) {
        let s: f32 = l.iter().sum();
        if s > 0.0 { for x in l { *x /= s; } }
    }
}

fn fnv1a(mut h: u64, b: &[u8]) -> u64 {
    for &x in b { h ^= x as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
    h
}

/// Identity of the routing this profile describes: the same model in another quant shares it (routing follows the
/// weights, not their rounding), another model with the same shape does not.
///
/// The name is what separates two models of the same shape, and it has to be the base model's: a quantizer renames the
/// file (`general.name` is "Qwen4 35B A3B GSQ-RCO" where the original says "Qwen4-35B-A3B"), so `general.basename`
/// comes first and the name is only the fallback for a file that has none. Without this, switching from unsloth's
/// IQ4_XS to ISTA's GSQ-RCO of the same model started from an empty profile: 17 tok/s against 45 on the same machine.
fn fingerprint(m: &Model) -> u64 {
    let c = &m.cfg;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a(h, c.arch.as_bytes());
    for v in [c.n_layer as u64, c.n_expert as u64, c.n_expert_used as u64, c.n_embd as u64, c.n_ff_exp as u64] {
        h = fnv1a(h, &v.to_le_bytes());
    }
    let name = ["general.basename", "general.name"].iter()
        .find_map(|k| m.w.g.get(k).ok().and_then(|v| v.as_str()));
    if let Some(s) = name { h = fnv1a(h, s.as_bytes()); }
    h
}

fn read_floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()
}

fn sane(v: &[f32]) -> bool { v.iter().all(|x| x.is_finite() && *x >= 0.0) }

/// Reads the profile for a cache of `n_layers` layers, or None when it is missing, corrupt, from another model, or
/// of another shape. A file without the header is the pre-v2 bare count array.
fn load_profile(path: &Path, n_layers: usize, n_expert: usize, fp: u64) -> Option<Profile> {
    let b = std::fs::read(path).ok()?;
    let n = n_layers.checked_mul(n_expert)?;
    if b.len() >= PROFILE_HEADER && b.starts_with(&PROFILE_MAGIC) {
        let version = u16::from_le_bytes(b[6..8].try_into().ok()?);
        if version != PROFILE_VERSION { return None; }
        let file_fp = u64::from_le_bytes(b[12..20].try_into().ok()?);
        let nl = u32::from_le_bytes(b[20..24].try_into().ok()?) as usize;
        let ne = u32::from_le_bytes(b[24..28].try_into().ok()?) as usize;
        let flags = u32::from_le_bytes(b[28..32].try_into().ok()?);
        // The cache may hold the MTP layer the file was written without (or the other way round): pad or ignore.
        if file_fp != fp || ne != n_expert || (nl != n_layers && nl + 1 != n_layers) { return None; }
        let has_prompt = flags & 1 != 0;
        let file_n = nl * ne;
        let need = PROFILE_HEADER + 4 * file_n * if has_prompt { 2 } else { 1 };
        if b.len() < need { return None; }
        let mut decode = read_floats(&b[PROFILE_HEADER..PROFILE_HEADER + 4 * file_n]);
        let mut prompt = if has_prompt { read_floats(&b[PROFILE_HEADER + 4 * file_n..need]) } else { vec![0.0; file_n] };
        if !sane(&decode) || !sane(&prompt) { return None; }
        decode.resize(n, 0.0);
        prompt.resize(n, 0.0);
        normalize_layers(&mut decode, n_expert);
        normalize_layers(&mut prompt, n_expert);
        let seen = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) as f64;
        return Some(Profile { decode, prompt, decode_seen: seen(32), prompt_seen: seen(40) });
    }
    // Pre-v2: a bare array of counts, one layer after the other.
    if b.len() < 4 * n { return None; }
    let mut decode = read_floats(&b[..4 * n]);
    if !sane(&decode) { return None; }
    normalize_layers(&mut decode, n_expert);
    Some(Profile { decode, prompt: vec![0.0; n], decode_seen: LEGACY_PRIOR, prompt_seen: 0.0 })
}

/// Writes through a temporary file and a rename, so a crash leaves either the old profile or the new one. Windows
/// refuses to rename onto an existing file, so the destination is removed first (the window loses the profile,
/// never corrupts it).
fn write_profile(path: &Path, p: &Profile, n_layers: usize, n_expert: usize, fp: u64) -> anyhow::Result<()> {
    let mut out = Vec::with_capacity(PROFILE_HEADER + 8 * n_layers * n_expert);
    out.extend_from_slice(&PROFILE_MAGIC);
    out.extend_from_slice(&PROFILE_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved
    out.extend_from_slice(&fp.to_le_bytes());
    out.extend_from_slice(&(n_layers as u32).to_le_bytes());
    out.extend_from_slice(&(n_expert as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // flags: the prompt array follows the decode one
    let tokens = |v: f64| (v.max(0.0).min(u64::MAX as f64)) as u64;
    out.extend_from_slice(&tokens(p.decode_seen).to_le_bytes());
    out.extend_from_slice(&tokens(p.prompt_seen).to_le_bytes());
    for x in p.decode.iter().chain(p.prompt.iter()) { out.extend_from_slice(&x.to_le_bytes()); }
    if let Some(d) = path.parent() { std::fs::create_dir_all(d)?; }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&out)?;
        f.sync_all()?;
    }
    #[cfg(windows)]
    if path.exists() { std::fs::remove_file(path)?; }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

impl ExpertCache {
    /// Allocate slots worth at most `budget` bytes for the layers in `range` (up to n_layer, or n_layer + 1 with the
    /// MTP layer) and fill them from the saved routing profile, or in layer order.
    pub fn new(m: &Model, gpu: &dyn Backend, budget: usize, range: std::ops::Range<usize>) -> anyhow::Result<ExpertCache> {
        let n_layers = range.end;
        let c = &m.cfg;
        let n = c.n_expert;
        const MAX_POOL_FULL_BYTES: usize = 2048 << 20;
        let mut layers: Vec<Option<(usize, [Mat; 3])>> = Vec::new();
        let mut pool_specs: Vec<(usize, usize)> = Vec::new(); // (slot_bytes, experts in pool)
        for il in 0..n_layers {
            if !c.is_moe_layer(il) || !range.contains(&il) { layers.push(None); continue; }
            let mut off = 0;
            let mut mats = [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 0 }; 3];
            for (i, name) in MATS.iter().enumerate() {
                let t = m.w.layer(il, name)?.expert(0, n);
                mats[i] = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off, bytes: t.data.len() };
                off = (off + t.data.len()).next_multiple_of(16);  // GEMV kernels read 8-byte words
            }
            let pid = pool_specs
                .iter()
                .position(|&(sb, cnt)| sb == off && (cnt + n) * off <= MAX_POOL_FULL_BYTES)
                .unwrap_or_else(|| {
                    pool_specs.push((off, 0));
                    pool_specs.len() - 1
                });
            pool_specs[pid].1 += n;
            layers.push(Some((pid, mats)));
        }
        let total: usize = pool_specs.iter().map(|(b, k)| b * k).sum();
        let frac = (budget as f64 / total.max(1) as f64).min(1.0);
        let fp = fingerprint(m);
        // The file covers the whole model, so a part of a split writes every layer and blends only its own.
        let total_layers = c.n_layer + (n_layers > c.n_layer) as usize;
        let (profile, saved) = match std::env::var_os("STRATA_FIXED_EXPERTS") {
            Some(_) => (None, None),
            None => { let p = profile_path(m); let s = load_profile(&p, total_layers, n, fp); (Some(p), s) }
        };
        if let Some(p) = profile.as_ref().filter(|_| frac < 1.0) {
            let what = match &saved {
                None => " (none yet: written when the run ends)".to_string(),
                Some(s) if s.decode_seen <= 0.0 => " (no decode routing yet: written when the run ends)".to_string(),
                Some(s) => format!(" (decode {:.0} tokens, prefill {:.0})", s.decode_seen, s.prompt_seen),
            };
            crate::say!("expert profile: {}{}", p.display(), what);
        }
        // Placement reads per-layer probabilities; `counts` and `long` hold the same shape at the size routing gives
        // them in steady state (k experts per token, an adapt every 8 tokens), so the first tokens of a run do not
        // move the placement more than later ones. `STRATA_PLACEMENT_MIX` adds the prefill probability: 0 places for
        // decode (the phase that pays a serial miss), above 0 favours experts a prompt also routes to.
        let steady = (c.n_expert_used * 8) as f32 / (1.0 - KEEP);
        let mix = std::env::var("STRATA_PLACEMENT_MIX").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        let mut scale = vec![0.0f32; n_layers * n];
        if let Some(s) = &saved {
            for il in 0..n_layers {
                let r = il * n..(il + 1) * n;
                let mut sum = 0.0f32;
                for i in r.clone() {
                    scale[i] = s.decode.get(i).copied().unwrap_or(0.0) + mix * s.prompt.get(i).copied().unwrap_or(0.0);
                    sum += scale[i];
                }
                if sum > 0.0 { for i in r { scale[i] *= steady / sum; } }
            }
        }
        let long = scale.clone();
        let counts = scale;

        let pools = alloc_pools(gpu, &pool_specs, frac, 0)?;
        let mut out: Vec<Option<LayerExperts>> = Vec::new();
        for l in &layers {
            out.push(match l {
                None => None,
                Some((pid, mats)) => Some(LayerExperts {
                    pool: *pid, mats: *mats, table: vec![-1; n],
                    table_dev: { let b = gpu.zeros::<i32>(n)?; gpu.put(&vec![-1i32; n], &b, 0)?; b },
                }),
            });
        }
        let prompt = vec![0.0; counts.len()];
        let mut cache = ExpertCache {
            pools, specs: pool_specs, full: (0, 0), layers: out, n_expert: n, counts, long, prompt, steady,
            profile, fingerprint: fp, total_layers, saved,
            run_dec: vec![0.0; n_layers * n], run_prompt: vec![0.0; n_layers * n],
            run_dec_tokens: 0.0, run_pre_tokens: 0.0, saved_at: std::cell::Cell::new(0.0), next_save: SAVE_EVERY,
            recorded: false, swaps: 0,
        };
        cache.fill(m, gpu)?;
        cache.full = (cache.slot_bytes_total(), cache.slots());
        Ok(cache)
    }

    /// Fill the empty pools, hottest expert first by `counts` (the profile at the load). Ties (a cold start, or
    /// experts the profile never saw) go breadth-first across layers (expert 0 of every layer, then expert 1, ...):
    /// every token routes through every layer, so spreading the slots beats filling the first layers and leaving the
    /// rest on the CPU.
    fn fill(&mut self, m: &Model, gpu: &dyn Backend) -> anyhow::Result<()> {
        let n = self.n_expert;
        let mut order: Vec<usize> = (0..self.layers.len() * n).filter(|&i| self.layers[i / n].is_some()).collect();
        order.sort_by(|&a, &b| self.counts[b].total_cmp(&self.counts[a])
            .then((a % n).cmp(&(b % n)))
            .then((a / n).cmp(&(b / n)))
            .then(a.cmp(&b)));
        // The experts that fit, read ahead in upload order.
        let mut room: Vec<usize> = self.pools.iter().map(|p| p.buf.len() / p.slot_bytes).collect();
        let order: Vec<usize> = order.into_iter().filter(|&i| { let r = &mut room[self.layers[i / n].as_ref().unwrap().pool]; *r > 0 && { *r -= 1; true } }).collect();
        let pre = crate::weights::Prefetch::start();
        let mut rs = Vec::new();
        for &i in &order {
            for name in MATS { let t = m.w.layer(i / n, name)?.expert(i % n, n); rs.push((t.data.as_ptr() as usize, t.data.len())); }
        }
        pre.send(rs);
        // The hottest two thirds leave the page cache once on the card (`drop_cached`): loading a model larger than
        // RAM otherwise pushes out the experts the last prompt read, and the next prompt reads them from disk again.
        // The coldest third stays cached, since `swap` moves those off the card and decode then misses on them.
        // Gyro-S 54.5 GB, 30 GB RAM, second process after a cold one: first pp512 5.5 s -> 1.6 s, decode unchanged.
        let hot = order.len() * 2 / 3;
        for (k, i) in order.into_iter().enumerate() {
            let p = self.layers[i / n].as_ref().unwrap().pool;
            let slot = self.pools[p].owner.len();
            self.pools[p].owner.push((i / n, i % n));
            self.place(m, gpu, i / n, i % n, slot, false, k < hot)?;
        }
        for il in 0..self.layers.len() { self.sync_table(gpu, il)?; }
        Ok(())
    }

    /// Give the pools `budget` bytes, between one slot a pool and their size at the load, and fill them again with
    /// the hottest experts by the routing counts; the others run on the CPU. The old pools are freed before the new
    /// ones are allocated, so another program can have their VRAM. Graphs captured before hold the old addresses: the
    /// caller clears them. Returns whether the slots changed.
    pub fn resize(&mut self, m: &Model, gpu: &dyn Backend, budget: usize) -> anyhow::Result<bool> {
        let total: usize = self.specs.iter().map(|(b, k)| b * k).sum();
        let frac = (budget.min(self.full.0) as f64 / total.max(1) as f64).min(1.0);
        let want: Vec<usize> = self.specs.iter().map(|&(_, k)| pool_slots(frac, k, 1)).collect();
        if want.iter().zip(&self.pools).all(|(&w, p)| w == p.buf.len() / p.slot_bytes) { return Ok(false); }
        for l in self.layers.iter_mut().flatten() { l.table.fill(-1); }
        self.pools.clear();
        self.pools = alloc_pools(gpu, &self.specs, frac, 1)?;
        self.fill(m, gpu)?;
        Ok(true)
    }

    /// Slots in the pools now, and their bytes and slots at the load.
    pub fn slots(&self) -> usize { self.pools.iter().map(|p| p.buf.len() / p.slot_bytes).sum() }
    pub fn full(&self) -> (usize, usize) { self.full }

    /// Copy expert `e` of layer `il` into `slot` of its pool and point the table at it.
    fn place(&mut self, m: &Model, gpu: &dyn Backend, il: usize, e: usize, slot: usize, sync: bool, drop: bool) -> anyhow::Result<()> {
        let lx = self.layers[il].as_mut().unwrap();
        let pool = &mut self.pools[lx.pool];
        for (name, mat) in MATS.iter().zip(&lx.mats) {
            let t = m.w.layer(il, name)?.expert(e, self.n_expert);
            let o = slot * pool.slot_bytes + mat.off;
            debug_assert_eq!(t.data.len(), mat.bytes);
            gpu.htod(t.data, &pool.buf, o)?;
            if drop { crate::weights::drop_cached(t.data) } else { crate::weights::cold(t.data) }
        }
        lx.table[e] = slot as i32;
        if sync { self.sync_table(gpu, il)?; }
        Ok(())
    }

    fn sync_table(&mut self, gpu: &dyn Backend, il: usize) -> anyhow::Result<()> {
        if let Some(lx) = self.layers[il].as_ref() { gpu.put(&lx.table, &lx.table_dev, 0)?; }
        Ok(())
    }

    // A part of a --device split holds layers up to the end of its range only; later layers have no experts here.
    pub fn layer(&self, il: usize) -> Option<&LayerExperts> { self.layers.get(il)?.as_ref() }
    pub fn base(&self, lx: &LayerExperts) -> (u64, usize) {
        let p = &self.pools[lx.pool];
        (p.buf.addr(), p.slot_bytes)
    }
    /// Cache slot of expert `e` in layer `il`, or -1.
    pub fn slot(&self, il: usize, e: usize) -> i32 { self.layers[il].as_ref().map_or(-1, |l| l.table[e]) }
    pub fn resident(&self, il: usize, e: usize) -> bool { self.layers[il].as_ref().is_some_and(|l| l.table[e] >= 0) }
    pub fn resident_count(&self) -> usize { self.pools.iter().map(|p| p.owner.len()).sum() }
    pub fn slot_bytes_total(&self) -> usize { self.pools.iter().map(|p| p.buf.len()).sum() }
    pub fn total_experts(&self) -> usize { self.layers.iter().flatten().count() * self.n_expert }

    /// Every expert of every layer of this cache is in VRAM: no routing can miss, so the CPU worker, the mailbox and
    /// `adapt` can all be skipped (the fast path of issue #34 R2).
    pub fn fully_resident(&self) -> bool { self.total_experts() > 0 && self.resident_count() == self.total_experts() }

    /// Layers this cache holds (the model's, up to the MTP layer with a draft head).
    pub fn layers_len(&self) -> usize { self.layers.len() }

    /// Bytes the active experts of layer `il` read per token (`k` slots of the layer's pool): the layer's working
    /// set, logged at load and against `L2` in the prefetch decision.
    pub fn active_set_bytes(&self, il: usize, k: usize) -> usize {
        self.layers.get(il).and_then(|l| l.as_ref()).map_or(0, |l| k * self.pools[l.pool].slot_bytes)
    }

    /// Bytes one token reads from its routed experts: `active_set_bytes` over the layers of this cache.
    pub fn token_bytes(&self, k: usize) -> usize { (0..self.layers.len()).map(|il| self.active_set_bytes(il, k)).sum() }

    /// (expert table, slot base, slot stride, slot bytes) of layer `il`, for the prefetch kernel.
    pub fn prefetch_geom(&self, il: usize) -> Option<(u64, u64, usize, usize)> {
        let lx = self.layer(il)?;
        let (base, stride) = self.base(lx);
        Some((lx.table_dev.addr(), base, stride, self.pools[lx.pool].slot_bytes))
    }

    pub fn record(&mut self, il: usize, ids: &[i32]) {
        self.recorded = true;
        for &e in ids {
            let i = il * self.n_expert + e as usize;
            self.counts[i] += 1.0;
            self.long[i] += 1.0;
            self.run_dec[i] += 1.0;
        }
    }

    /// Routing of a prefill chunk, for `settle` and for the prefill half of the saved profile.
    pub fn record_prompt(&mut self, il: usize, ids: &[i32]) {
        for &e in ids {
            let i = il * self.n_expert + e as usize;
            self.prompt[i] += 1.0;
            self.run_prompt[i] += 1.0;
        }
    }

    /// Tokens this forward ran, counted once: `record` sees one layer's routing at a time, so counting there would
    /// multiply the tokens by the layer count and the experts per token.
    pub fn note_decode(&mut self, tokens: usize) { self.run_dec_tokens += tokens as f64; }

    /// `note_decode` for a prefill chunk.
    pub fn note_prefill(&mut self, tokens: usize) { self.run_pre_tokens += tokens as f64; }

    /// After a prefill: the prompt's routing joins `counts`, scaled back to steady-state size, and the placement
    /// follows. A long prompt still decides the placement the reply starts with.
    ///
    /// `keep_decode` (serve): the prompt blends in gently (25% of steady state) and swaps at most 10% of each pool's
    /// slots, then `counts` go back to what decode had learned, so a turn's tool output neither flushes the last
    /// reply's hot set nor erases its counts (#139). `STRATA_PREFILL_PROTECT=1` turns the gentle blend on elsewhere,
    /// `=0` off, `strict` swaps nothing. Not the default outside serve: on Qwen3.6-35B-A3B (8k prompt, 128-token
    /// reply, cold start) it lowered the reply's expert hit rate from 83% to 76%.
    pub fn settle(&mut self, m: &Model, gpu: &dyn Backend, keep_decode: bool) -> anyhow::Result<()> {
        let mode = std::env::var("STRATA_PREFILL_PROTECT").unwrap_or_default();
        if self.profile.is_some() && !mode.eq_ignore_ascii_case("strict") {
            let protect = if mode.is_empty() { keep_decode } else { mode != "0" };
            let kept = keep_decode.then(|| self.counts.clone());
            self.blend_prompt(protect);
            let max_swaps = if protect {
                let min_pool = self.pools.iter().map(|p| p.owner.len()).filter(|&l| l > 0).min().unwrap_or(0);
                (min_pool / 10).max(1)
            } else {
                usize::MAX
            };
            self.swap(m, gpu, max_swaps)?;
            if let Some(k) = kept { self.counts = k; }
        }
        self.prompt.fill(0.0);
        Ok(())
    }

    /// `settle`'s blend: per layer, add the prompt's routing (capped at 25% of steady state when `protect`) to
    /// `counts` and scale the layer back to steady-state size.
    fn blend_prompt(&mut self, protect: bool) {
        let n = self.n_expert;
        let prompt_cap = if protect { 0.25 * self.steady } else { f32::INFINITY };
        for il in 0..self.layers.len() {
            let r = il * n..(il + 1) * n;
            let psum: f32 = self.prompt[r.clone()].iter().sum();
            let pscale = if psum > prompt_cap { prompt_cap / psum } else { 1.0 };
            for i in r.clone() { self.counts[i] += self.prompt[i] * pscale; }
            let sum = self.counts[r.clone()].iter().sum::<f32>();
            if sum > self.steady { for i in r { self.counts[i] *= self.steady / sum; } }
        }
    }

    pub fn cold_experts(&self, il: usize) -> Vec<usize> {
        let Some(lx) = self.layer(il) else { return Vec::new(); };
        let base = il * self.n_expert;
        let score = |e: usize| self.counts[base + e] + 0.01 * self.long[base + e];
        let mut ids: Vec<_> = (0..self.n_expert).filter(|&e| lx.table[e] < 0).collect();
        ids.sort_unstable_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
        ids
    }

    /// Top `top_k` hottest non-resident experts of `next_il` (by short-term `counts`, falling back to `long`),
    /// returned as `(ptr, len)` mmap byte ranges for asynchronous NVMe read-ahead (`Prefetch::send`) while layer
    /// `il` computes on the GPU.
    pub fn cold_ranges_for_next(&self, m: &Model, next_il: usize, top_k: usize) -> Vec<(usize, usize)> {
        let Some(lx) = self.layers.get(next_il).and_then(|l| l.as_ref()) else { return Vec::new() };
        let n = self.n_expert;
        let base = next_il * n;
        let mut cands: Vec<usize> = (0..n).filter(|&e| lx.table[e] < 0).collect();
        if cands.is_empty() { return Vec::new(); }
        let score = |e: usize| self.counts[base + e] + 0.01 * self.long[base + e];
        smallest(&mut cands, top_k, |&a, &b| score(b).total_cmp(&score(a)));
        let mut rs = Vec::with_capacity(cands.len() * 3);
        for (name, mat) in MATS.iter().zip(&lx.mats) {
            let Ok(w) = m.w.layer(next_il, name) else { continue };
            for &e in &cands {
                rs.push((w.data.as_ptr() as usize + e * mat.bytes, mat.bytes));
            }
        }
        rs
    }

    /// Decay counts, then per pool swap up to `max_swaps` cold residents for clearly hotter missed experts. Writes
    /// the profile every `SAVE_EVERY` routed tokens, so a long serve keeps what it learned even if it is killed.
    pub fn adapt(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<()> {
        if self.profile.is_none() { return Ok(()); }
        for c in &mut self.counts { *c *= KEEP; }
        for c in &mut self.long { *c *= LONG_KEEP; }
        self.swap(m, gpu, max_swaps)?;
        if self.run_dec_tokens + self.run_pre_tokens >= self.next_save {
            if let Err(e) = self.save_profile() { crate::say!("expert profile: not saved: {e:#}"); }
            self.next_save = self.run_dec_tokens + self.run_pre_tokens + SAVE_EVERY;
        }
        Ok(())
    }

    fn swap(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<()> {
        let n = self.n_expert;
        // The test compares per-layer probabilities, so a layer whose counts are still low (a fresh profile, a
        // short run) swaps on the same terms as a settled one.
        let psum: Vec<f32> = (0..self.layers.len())
            .map(|il| self.counts[il * n..(il + 1) * n].iter().sum::<f32>().max(1e-6)).collect();
        for p in 0..self.pools.len() {
            let mut hot: Vec<usize> = (0..self.counts.len())
                .filter(|&i| self.layers[i / n].as_ref().is_some_and(|l| l.pool == p && l.table[i % n] < 0)).collect();
            smallest(&mut hot, max_swaps, |&a, &b| self.counts[b].total_cmp(&self.counts[a]));
            let mut cold: Vec<usize> = (0..self.pools[p].owner.len()).collect();
            let cnt = |s: usize, me: &Self| { let (il, e) = me.pools[p].owner[s]; me.counts[il * n + e] / psum[il] };
            smallest(&mut cold, max_swaps, |&a, &b| cnt(a, self).total_cmp(&cnt(b, self)));
            let mut touched = Vec::new();
            for (&h, &slot) in hot.iter().zip(&cold).take(max_swaps) {
                if self.counts[h] / psum[h / n] < SWAP_RATIO * cnt(slot, self) + SWAP_MIN { break; }
                let (oil, oe) = self.pools[p].owner[slot];
                self.layers[oil].as_mut().unwrap().table[oe] = -1;
                self.pools[p].owner[slot] = (h / n, h % n);
                self.place(m, gpu, h / n, h % n, slot, false, false)?;
                touched.extend([oil, h / n]);
                self.swaps += 1;
            }
            touched.sort();
            touched.dedup();
            for il in touched { self.sync_table(gpu, il)?; }
        }
        Ok(())
    }

    /// Folds this run's routing into the saved profile and writes it. Idempotent: it blends the run's cumulative
    /// counts into the profile as loaded, so a periodic write and the final one agree. A run that recorded nothing
    /// (a fully resident cache skips `record`) leaves the file alone (R2b).
    pub fn save_profile(&self) -> anyhow::Result<()> {
        let Some(profile) = &self.profile else { return Ok(()) };
        let total = self.run_dec_tokens + self.run_pre_tokens;
        if !self.recorded || total <= self.saved_at.get() { return Ok(()); }
        // Layers another cache holds (a split) keep the values the file has.
        let mut moe = vec![false; self.total_layers];
        for (il, l) in self.layers.iter().enumerate() { if l.is_some() && il < moe.len() { moe[il] = true; } }
        let mut p = self.saved.clone().unwrap_or_else(|| Profile::empty(self.total_layers, self.n_expert));
        p.decode.resize(self.total_layers * self.n_expert, 0.0);
        p.prompt.resize(self.total_layers * self.n_expert, 0.0);
        p.blend(&self.run_dec, &self.run_prompt, self.run_dec_tokens, self.run_pre_tokens, self.n_expert, &moe);
        write_profile(profile, &p, self.total_layers, self.n_expert, self.fingerprint)?;
        self.saved_at.set(total);
        Ok(())
    }
}

/// Keeps the `k` first elements of `v` in the order a stable sort by `cmp` gives, without sorting all of `v`.
fn smallest(v: &mut Vec<usize>, k: usize, cmp: impl Fn(&usize, &usize) -> std::cmp::Ordering) {
    let cmp = |a: &usize, b: &usize| cmp(a, b).then(a.cmp(b));
    if k < v.len() {
        v.select_nth_unstable_by(k, cmp);
        v.truncate(k);
    }
    v.sort_by(cmp);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `resize` keeps one slot a pool however small the budget (`min` 1), and the load never goes past a pool's
    /// experts; `new` (`min` 0) rounds down as before.
    #[test]
    fn pool_slots_keep_the_floor_and_the_ceiling() {
        assert_eq!(pool_slots(0.0, 256, 1), 1);
        assert_eq!(pool_slots(0.0, 256, 0), 0);
        assert_eq!(pool_slots(0.5, 255, 1), 127);
        assert_eq!(pool_slots(1.0, 256, 1), 256);
        assert_eq!(pool_slots(2.0, 256, 1), 256);
    }

    /// A cache over `layers` MoE layers of `n` experts with one pool of `layers * n` slots of 128 bytes; the first
    /// `resident` experts of every layer are placed. No model and no device: the placement flags are the whole state
    /// the fast path and `save_profile` read.
    fn fake(layers: usize, n: usize, resident: usize, profile: Option<PathBuf>) -> ExpertCache {
        let pool = Pool { buf: Buf::new(0, layers * n * 128, ()), slot_bytes: 128, owner: Vec::new() };
        let ls = (0..layers).map(|_| Some(LayerExperts {
            pool: 0,
            mats: [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 128 }; 3],
            table: vec![-1; n],
            table_dev: Buf::new(0, 4 * n, ()),
        })).collect();
        let mut c = ExpertCache { pools: vec![pool], specs: vec![(128, layers * n)], full: (layers * n * 128, layers * n),
            layers: ls, n_expert: n, counts: vec![0.0; layers * n],
            long: vec![0.0; layers * n], prompt: vec![0.0; layers * n], steady: 1.0, profile, fingerprint: 0,
            total_layers: layers, saved: None, run_dec: vec![0.0; layers * n], run_prompt: vec![0.0; layers * n],
            run_dec_tokens: 0.0, run_pre_tokens: 0.0, saved_at: std::cell::Cell::new(0.0), next_save: SAVE_EVERY,
            recorded: false, swaps: 0 };
        for il in 0..layers {
            for e in 0..resident {
                c.pools[0].owner.push((il, e));
                c.layers[il].as_mut().unwrap().table[e] = e as i32;
            }
        }
        c
    }

    /// R2: the fast path needs *every* slot used; one expert left on the CPU keeps the mailbox path on.
    #[test]
    fn fully_resident_only_when_every_expert_is_placed() {
        assert!(fake(2, 4, 4, None).fully_resident());
        assert!(!fake(2, 4, 3, None).fully_resident());
        let empty = fake(0, 4, 0, None);
        assert_eq!(empty.total_experts(), 0);
        assert!(!empty.fully_resident(), "a cache without layers has nothing to be resident");
    }

    /// R1/R3: the working set logged at load is `k` slots per layer, summed per token.
    #[test]
    fn active_set_is_k_slots_per_layer() {
        let c = fake(3, 4, 2, None);
        assert_eq!(c.active_set_bytes(0, 8), 8 * 128);
        assert_eq!(c.active_set_bytes(9, 8), 0, "a layer outside the cache reads nothing");
        assert_eq!(c.token_bytes(8), 3 * 8 * 128);
    }

    /// R2b: a fully resident run records nothing, so `save_profile` must leave the file as it was (no zeroing of a
    /// saved profile, no creation of one).
    #[test]
    fn full_residency_does_not_clobber_the_saved_profile() {
        let d = std::env::temp_dir().join(format!("strata_profile_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("profile.f32");
        let before: Vec<u8> = [1.0f32; 8].iter().flat_map(|c| c.to_le_bytes()).collect();
        std::fs::write(&f, &before).unwrap();

        let mut c = fake(1, 4, 4, Some(f.clone()));
        assert!(c.fully_resident());
        c.save_profile().unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), before, "a run without a record must not rewrite the profile");

        // A run that did record does write, with the routing as a per-layer distribution.
        c.record(0, &[1, 3]);
        c.note_decode(2);
        c.save_profile().unwrap();
        let p = load_profile(&f, 1, 4, 0).expect("the cache just wrote a profile it can read back");
        assert_eq!(p.decode, [0.0, 0.5, 0.0, 0.5]);
        assert_eq!(p.decode_seen, 2.0);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The profile round-trips with its header, and a second write after more routing is a fresh blend, not a double
    /// count of the first.
    #[test]
    fn profile_round_trips_and_periodic_saves_do_not_double_count() {
        let d = std::env::temp_dir().join(format!("strata_rt_{}", std::process::id()));
        let f = d.join("profile.f32");
        let mut c = fake(2, 4, 0, Some(f.clone()));
        c.fingerprint = 0x1234;
        c.record(0, &[0, 0, 1]);
        c.record(1, &[3]);
        c.note_decode(4);
        c.save_profile().unwrap();
        let first = load_profile(&f, 2, 4, 0x1234).unwrap();
        assert_eq!(first.decode, [2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(first.decode_seen, 4.0);
        // A second write with no new routing changes nothing.
        c.save_profile().unwrap();
        let again = load_profile(&f, 2, 4, 0x1234).unwrap();
        assert_eq!(again.decode, first.decode);
        assert_eq!(again.decode_seen, first.decode_seen);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A profile from another model (fingerprint), of another shape, or with a bad value is ignored rather than
    /// loaded into the placement.
    #[test]
    fn profile_is_rejected_when_it_is_not_this_model() {
        let d = std::env::temp_dir().join(format!("strata_rej_{}", std::process::id()));
        let f = d.join("profile.f32");
        let mut c = fake(1, 4, 0, Some(f.clone()));
        c.fingerprint = 7;
        c.record(0, &[0, 1, 2, 3]);
        c.note_decode(4);
        c.save_profile().unwrap();
        assert!(load_profile(&f, 1, 4, 7).is_some());
        assert!(load_profile(&f, 1, 4, 8).is_none(), "another model's fingerprint");
        assert!(load_profile(&f, 3, 4, 7).is_none(), "another layer count");

        // A NaN anywhere makes the whole file unusable: a placement sorted on it is garbage.
        let mut b = std::fs::read(&f).unwrap();
        let at = PROFILE_HEADER + 4;
        b[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&f, &b).unwrap();
        assert!(load_profile(&f, 1, 4, 7).is_none());

        // A truncated file too.
        let b = std::fs::read(&f).unwrap();
        std::fs::write(&f, &b[..PROFILE_HEADER + 4]).unwrap();
        assert!(load_profile(&f, 1, 4, 7).is_none());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A bare f32 array (the pre-v2 file) still loads, as decode counts, with a prior so the next run blends.
    #[test]
    fn legacy_profile_migrates() {
        let d = std::env::temp_dir().join(format!("strata_legacy_{}", std::process::id()));
        let f = d.join("profile.f32");
        std::fs::create_dir_all(&d).unwrap();
        let before: Vec<u8> = [1.0f32, 3.0, 0.0, 0.0].iter().flat_map(|c| c.to_le_bytes()).collect();
        std::fs::write(&f, &before).unwrap();
        let p = load_profile(&f, 1, 4, 0).expect("a bare array is the old format");
        assert_eq!(p.decode, [0.25, 0.75, 0.0, 0.0]);
        assert_eq!(p.decode_seen, LEGACY_PRIOR);
        assert_eq!(p.prompt_seen, 0.0);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A blend weights the run by the tokens it saw: a short run barely moves a long profile, a long one does.
    #[test]
    fn blend_weights_runs_by_tokens_and_keeps_other_layers() {
        let mut p = Profile { decode: vec![1.0, 0.0, 1.0, 0.0], prompt: vec![0.0; 4], decode_seen: 100_000.0, prompt_seen: 0.0 };
        // 1k tokens of the other expert: a 1% share.
        p.blend(&[0.0, 1.0, 0.0, 1.0], &[0.0; 4], 1_000.0, 0.0, 2, &[true, false]);
        assert!((p.decode[0] - 0.99).abs() < 1e-3 && (p.decode[1] - 0.01).abs() < 1e-3, "{:?}", p.decode);
        assert_eq!(&p.decode[2..], &[1.0, 0.0], "a layer this cache does not hold keeps its values");
        // 100k tokens of the other expert: half.
        p.blend(&[0.0, 1.0, 0.0, 1.0], &[0.0; 4], 100_000.0, 0.0, 2, &[true, true]);
        assert!((p.decode[0] - 0.495).abs() < 1e-2, "{:?}", p.decode);
        assert!((p.decode[2] - 0.5).abs() < 1e-2, "the second layer is held now and blends too");
    }

    /// The saved prefill routing is kept apart from decode: a prompt's experts do not take over the placement.
    #[test]
    fn prefill_routing_is_saved_separately() {
        let d = std::env::temp_dir().join(format!("strata_pre_{}", std::process::id()));
        let f = d.join("profile.f32");
        let mut c = fake(1, 4, 0, Some(f.clone()));
        c.record(0, &[0, 1]);
        c.note_decode(2);
        c.record_prompt(0, &[2, 2, 3, 3]);
        c.note_prefill(4);
        c.save_profile().unwrap();
        let p = load_profile(&f, 1, 4, 0).unwrap();
        assert_eq!(p.decode, [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(p.prompt, [0.0, 0.0, 0.5, 0.5]);
        assert_eq!((p.decode_seen, p.prompt_seen), (2.0, 4.0));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn prefill_protect_blends_gently_and_preserves_hot_decode_counts() {
        let mut c = fake(1, 4, 2, None);
        // Hot decode experts 0 and 1, then a huge prompt hitting cold experts 2 and 3.
        c.counts = vec![40.0, 40.0, 0.0, 0.0];
        c.steady = 80.0;
        c.record_prompt(0, &[2, 2, 2, 2, 3, 3, 3, 3]);
        // Protected, the prompt adds at most 0.25 * steady; the layer is scaled back to steady, the decode set stays hotter.
        c.blend_prompt(true);
        let s: f32 = c.counts.iter().sum();
        assert!((s - 80.0).abs() < 1e-3 && c.counts[0] > 8.0 * c.counts[2] && c.counts[2] > 0.0, "{:?}", c.counts);
    }
}
