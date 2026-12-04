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
    /// Mapped mode: the device address of each matrix's tensor in the registered model file.
    host: Option<[u64; 3]>,
}

struct Pool { buf: Buf, slot_bytes: usize, owner: Vec<(usize, usize)> }

#[derive(Clone, Copy, PartialEq)]
enum Pages { Drop, Cold }

fn place_in(layers: &mut [Option<LayerExperts>], pools: &mut [Pool], n_expert: usize, m: &Model, gpu: &dyn Backend,
            il: usize, e: usize, slot: usize, pages: Pages) -> anyhow::Result<()> {
    let lx = layers[il].as_mut().unwrap();
    let mats = lx.mats;
    let pool = &mut pools[lx.pool];
    for (name, mat) in MATS.iter().zip(&mats) {
        let t = m.w.layer(il, name)?.expert(e, n_expert);
        let o = slot * pool.slot_bytes + mat.off;
        debug_assert_eq!(t.data.len(), mat.bytes);
        gpu.htod(t.data, &pool.buf, o)?;
        match pages {
            Pages::Drop => crate::weights::drop_cached(t.data),
            Pages::Cold => crate::weights::cold(t.data),
        }
    }
    lx.table[e] = slot as i32;
    Ok(())
}

fn sync_table_at(layers: &[Option<LayerExperts>], gpu: &dyn Backend, il: usize) -> anyhow::Result<()> {
    if let Some(lx) = layers[il].as_ref() { gpu.put(&lx.table, &lx.table_dev, 0)?; }
    Ok(())
}

fn rate(bytes: u64, secs: f64) -> f64 { bytes as f64 / secs.max(1e-6) / 1e9 }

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

struct Evicted { buf: Vec<u8>, cap: usize, used: usize, blocks: Vec<(usize, usize)>, at: std::collections::HashMap<(usize, usize), (usize, usize)> }

impl Evicted {
    fn room(&mut self, len: usize) -> Option<usize> {
        if let Some(off) = self.take(len) { return Some(off) }
        self.coalesce();
        self.take(len)
    }

    fn take(&mut self, len: usize) -> Option<usize> {
        if let Some(i) = self.blocks.iter().position(|&(_, b)| b >= len) {
            let (off, block) = self.blocks.swap_remove(i);
            if block > len { self.blocks.push((off + len, block - len)); }
            return Some(off);
        }
        if self.used + len > self.buf.len() { return None }
        let off = self.used;
        self.used += len;
        Some(off)
    }

    fn live(&self) -> usize { self.used.saturating_sub(self.blocks.iter().map(|b| b.1).sum::<usize>()) }

    fn give(&mut self, off: usize, len: usize) {
        self.blocks.push((off, len));
        if self.blocks.len() < 32 { return }
        self.coalesce();
    }

    fn coalesce(&mut self) {
        self.blocks.sort_unstable();
        let mut w = 0;
        for r in 1..self.blocks.len() {
            if self.blocks[w].0 + self.blocks[w].1 == self.blocks[r].0 {
                self.blocks[w].1 += self.blocks[r].1;
            } else {
                w += 1;
                self.blocks[w] = self.blocks[r];
            }
        }
        self.blocks.truncate(w + 1);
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
    evict: Option<Evicted>,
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
    /// The experts are read in place from the mapped model file (`map_experts`): no pools, every expert resident.
    mapped: bool,
    arena: bool,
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

/// `STRATA_MAP_EXPERTS=1`, for an integrated GPU (unified memory): register the expert tensors' pages of the mapped
/// model file with the device and return, per layer, the device address of each of its three tensors. The kernels
/// then read every expert in place: no copy into device memory, and the CPU and the GPU share the page cache.
/// None (the pools are used) when the model does not fit RAM (registered pages cannot be reclaimed, so nothing else
/// can use the room), the backend registers no host memory, or a tensor is not readable in place. A registration
/// that fails partway, or a tensor lookup after all of them, releases what it took.
fn map_experts(m: &Model, gpu: &dyn Backend, layers: &[Option<(usize, [Mat; 3])>], fits_ram: bool) -> anyhow::Result<Option<Vec<[u64; 3]>>> {
    if !fits_ram {
        crate::say!("expert pages: the model does not fit in RAM, and its expert pages could not be reclaimed once the GPU holds them; the experts go to device memory (STRATA_MAP_EXPERTS)");
        return Ok(None);
    }
    // CUDA registers a read-only mapping by copying its pages into RAM, and reads nothing in place.
    if gpu.pin_cold_only() {
        crate::say!("expert pages: this backend cannot read the mapped file in place, the experts go to device memory (STRATA_MAP_EXPERTS)");
        return Ok(None);
    }
    let t0 = std::time::Instant::now();
    // Whole merged ranges: the page-rounded ranges of two neighbouring tensors share a page, and the runtime refuses
    // a range that overlaps a registered one. A `--device` split registers the whole expert region on each part.
    let ranges = m.w.g.expert_ranges();
    let unregistered = std::cell::Cell::new(0usize);
    let give_back = || for &(_, start, len) in &ranges[..unregistered.get()] { gpu.unpin_host(unsafe { std::slice::from_raw_parts(start as *const u8, len) }) };
    let mut bytes = 0;
    for (i, &(_, start, len)) in ranges.iter().enumerate() {
        let slice = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        match gpu.pin_host(slice) {
            Ok(true) => { bytes += len; unregistered.set(i + 1); }
            Ok(false) => {
                give_back();
                crate::say!("expert pages: this backend maps no host memory, the experts go to device memory (STRATA_MAP_EXPERTS)");
                return Ok(None);
            }
            Err(e) => {
                give_back();
                crate::say!("expert pages: registering the mapped file failed ({e:#}); the experts go to device memory (STRATA_MAP_EXPERTS)");
                return Ok(None);
            }
        }
    }
    let mut out = vec![[0u64; 3]; layers.len()];
    for (il, l) in layers.iter().enumerate() {
        let Some((_, mats)) = l else { continue };
        for (i, name) in MATS.iter().enumerate() {
            let Ok(w) = m.w.layer(il, name) else {
                give_back();
                crate::say!("expert pages: layer {il} has no {name} tensor to read in place, the experts go to device memory (STRATA_MAP_EXPERTS)");
                return Ok(None);
            };
            // A slot starts on an 8-byte word and is a whole number of them; F32 and BF16 rows are read as 16-byte
            // vectors, so the GEMV of such a tensor needs 16. Q4_K checks its own 16-byte load.
            let align = if matches!(w.ty, GgmlType::F32 | GgmlType::BF16) { 16 } else { 8 };
            let ok = w.data.len() == mats[i].bytes * m.cfg.n_expert && mats[i].bytes % align == 0;
            match gpu.host_ptr(w.data).filter(|a| ok && a % align as u64 == 0) {
                Some(a) => out[il][i] = a,
                None => {
                    give_back();
                    crate::say!("expert pages: layer {il} {name} cannot be read in place, the experts go to device memory (STRATA_MAP_EXPERTS)");
                    return Ok(None);
                }
            }
        }
    }
    crate::say!("expert pages: {} MB of the model file mapped for the GPU in {:.1} s, every expert is read in place (STRATA_MAP_EXPERTS)", bytes >> 20, t0.elapsed().as_secs_f64());
    Ok(Some(out))
}

/// Whether the experts are read in place: `STRATA_MAP_EXPERTS=1`, unless a LoRA rewrites the weights after the load
/// or `STRATA_EXPERT_MB` asks for the pools with an explicit slot budget.
pub(crate) fn map_wanted(m: &Model) -> bool {
    if !std::env::var_os("STRATA_MAP_EXPERTS").is_some_and(|v| v != "0") || !m.loras.is_empty() { return false; }
    if std::env::var_os("STRATA_EXPERT_MB").is_some() {
        crate::say!("expert pages: STRATA_EXPERT_MB sets an explicit slot budget, so the experts go to the pools (STRATA_MAP_EXPERTS ignored)");
        return false;
    }
    true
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
fn fingerprint(m: &Model) -> u64 {
    let c = &m.cfg;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a(h, c.arch.as_bytes());
    for v in [c.n_layer as u64, c.n_expert as u64, c.n_expert_used as u64, c.n_embd as u64, c.n_ff_exp as u64] {
        h = fnv1a(h, &v.to_le_bytes());
    }
    if let Some(s) = m.w.g.get("general.name").ok().and_then(|v| v.as_str()) { h = fnv1a(h, s.as_bytes()); }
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
    /// MTP layer) and fill them from the saved routing profile, or in layer order. `arena`: `(allocation, bytes)` the
    /// one pool lives in instead, at its start (`--chunk dynamic` shares that allocation with the prefill buffer).
    pub fn new(m: &Model, gpu: &dyn Backend, budget: usize, range: std::ops::Range<usize>) -> anyhow::Result<ExpertCache> {
        Self::new_in(m, gpu, budget, range, None)
    }

    pub fn new_in(m: &Model, gpu: &dyn Backend, budget: usize, range: std::ops::Range<usize>, arena: Option<(&Buf, usize)>)
        -> anyhow::Result<ExpertCache> {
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

        let host = if map_wanted(m) { map_experts(m, gpu, &layers, crate::weights::fits_ram())? } else { None };
        let mapped = host.is_some();
        if mapped { pool_specs.clear(); }
        let pools = match arena.filter(|_| !mapped) {
            Some((a, bytes)) => {
                let bytes = bytes.min(a.len());
                let total: usize = pool_specs.iter().map(|&(b, k)| b * k).sum();
                let frac = (bytes as f64 / total.max(1) as f64).min(1.0);
                let mut at = a.addr();
                let mut left = bytes;
                let mut out = Vec::with_capacity(pool_specs.len());
                for &(stride, k) in &pool_specs {
                    let cap = left / stride.max(1);
                    let slots = pool_slots(frac, k, 1).min(cap).max((cap > 0) as usize);
                    left -= slots * stride;
                    out.push(Pool { buf: Buf::new(at, slots * stride, a.clone()), slot_bytes: stride, owner: Vec::with_capacity(slots) });
                    at += (slots * stride) as u64;
                }
                out
            }
            None => alloc_pools(gpu, &pool_specs, frac, 0)?,
        };
        let mut out: Vec<Option<LayerExperts>> = Vec::new();
        for (il, l) in layers.iter().enumerate() {
            out.push(match l {
                None => None,
                Some((pid, mats)) => {
                    // Mapped: slot = expert id, in the file's own layout.
                    let table: Vec<i32> = if mapped { (0..n as i32).collect() } else { vec![-1; n] };
                    let table_dev = { let b = gpu.zeros::<i32>(n)?; gpu.put(&table, &b, 0)?; b };
                    Some(LayerExperts { pool: *pid, mats: *mats, table, table_dev, host: host.as_ref().map(|h| h[il]) })
                }
            });
        }
        let prompt = vec![0.0; counts.len()];
        let mut cache = ExpertCache { pools, specs: pool_specs, full: (0, 0), layers: out, n_expert: n, evict: None, counts, long, prompt, steady, profile,
            fingerprint: fp, total_layers, saved,
            run_dec: vec![0.0; n_layers * n], run_prompt: vec![0.0; n_layers * n],
            run_dec_tokens: 0.0, run_pre_tokens: 0.0, saved_at: std::cell::Cell::new(0.0), next_save: SAVE_EVERY, recorded: false, swaps: 0,
            mapped, arena: arena.is_some() && !mapped };
        if mapped { return Ok(cache); }
        cache.fill(m, gpu, true)?;
        cache.full = (cache.slot_bytes_total(), cache.slots());
        Ok(cache)
    }

    /// Fill the empty pools, hottest expert first by `counts` (the profile at the load); ties (a cold start, or
    /// experts the profile never saw) go breadth-first across layers (expert 0 of every layer, then expert 1, ...):
    /// every token routes through every layer, so spreading the slots beats filling the first layers and leaving the
    /// rest on the CPU.
    fn fill(&mut self, m: &Model, gpu: &dyn Backend, load: bool) -> anyhow::Result<()> {
        debug_assert!(!self.mapped, "a mapped cache has no pools to fill");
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
            self.place(m, gpu, i / n, i % n, slot, false, if load && k < hot { Pages::Drop } else { Pages::Cold })?;
        }
        for il in 0..self.layers.len() { self.sync_table(gpu, il)?; }
        Ok(())
    }

    /// Give the pools `budget` bytes, between one slot a pool and their size at the load, and fill them again with
    /// the hottest experts by the routing counts; the others run on the CPU. The old pools are freed before the new
    /// ones are allocated, so another program can have their VRAM. Graphs captured before hold the old addresses: the
    /// caller clears them. Returns whether the slots changed.
    pub fn resize(&mut self, m: &Model, gpu: &dyn Backend, budget: usize) -> anyhow::Result<bool> {
        if self.mapped || self.arena { return Ok(false); }
        let total: usize = self.specs.iter().map(|(b, k)| b * k).sum();
        let frac = (budget.min(self.full.0) as f64 / total.max(1) as f64).min(1.0);
        let want: Vec<usize> = self.specs.iter().map(|&(_, k)| pool_slots(frac, k, 1)).collect();
        if want.iter().zip(&self.pools).all(|(&w, p)| w == p.buf.len() / p.slot_bytes) { return Ok(false); }
        for l in self.layers.iter_mut().flatten() { l.table.fill(-1); }
        self.pools.clear();
        self.pools = alloc_pools(gpu, &self.specs, frac, 1)?;
        self.fill(m, gpu, false)?;
        Ok(true)
    }

    /// Slots in the pools now, and their bytes and slots at the load.
    pub fn slots(&self) -> usize { self.pools.iter().map(|p| p.buf.len() / p.slot_bytes).sum() }
    pub fn full(&self) -> (usize, usize) { self.full }

    pub fn keep_evicted(&mut self, gpu: &dyn Backend, bytes: usize) -> bool {
        debug_assert!(self.arena && !self.mapped, "a host cache belongs to the pools of one arena");
        if self.evict.is_some() {
            crate::say!("prefill host cache: already reserved; the second request for {bytes} MB is ignored");
            return false;
        }
        if bytes == 0 { return false }
        let t = std::time::Instant::now();
        let mut buf = Vec::new();
        if buf.try_reserve_exact(bytes).is_err() { return false }
        buf.resize(bytes, 0);
        let pinned = match gpu.pin_host_rw(&buf) {
            Ok(p) => p,
            Err(e) => { crate::say!("prefill host cache: {e:#}; the copies stay through pageable memory"); false }
        };
        crate::say!("prefill host cache: {} MB of RAM reserved{p} ({:.1} s)", bytes >> 20, t.elapsed().as_secs_f64(),
            p = if pinned { ", page-locked" } else { "" });
        self.evict = Some(Evicted { buf, cap: bytes, used: 0, blocks: Vec::new(), at: std::collections::HashMap::new() });
        true
    }

    fn pools_end(&self) -> u64 {
        self.pools.first().map_or(0, |p| p.buf.addr() + self.pools.iter().map(|q| q.buf.len()).sum::<usize>() as u64)
    }

    pub(crate) fn fit_below(&mut self, gpu: &dyn Backend, limit: u64) -> anyhow::Result<(u64, bool)> {
        anyhow::ensure!(!gpu.beside_active(), "fit_below runs outside a block that splits the queues (beside, batch, a copy block), so its copies share one");
        anyhow::ensure!(self.arena, "fit_below moves the pools of one arena, not separately allocated ones");
        let Some(base) = self.pools.first().map(|p| p.buf.addr()) else { return Ok((limit, false)) };
        let mut changed = false;
        let (mut out, mut back) = (0, 0);
        let (mut out_bytes, mut back_bytes) = (0u64, 0u64);
        let mut dirty = vec![false; self.layers.len()];
        gpu.sync()?;
        let t = std::time::Instant::now();
        let mut guard: usize = self.pools.iter().map(|p| p.owner.len()).sum::<usize>() + 1;
        let mut out_why = "the slab is covered";
        while self.pools_end() > limit && guard > 0 {
            guard -= 1;
            let Some(p) = self.pools.iter().rposition(|q| !q.owner.is_empty()) else { out_why = "no pool with slots"; break };
            let stride = self.pools[p].slot_bytes;
            let last = self.pools[p].owner.len() - 1;
            let victim = self.coldest_slot(p).unwrap_or(last);
            let (il, e) = self.pools[p].owner[victim];
            let put = match self.evict_put(gpu, p, il, e, victim) {
                Ok(v) => v,
                Err(err) => { let _ = gpu.sync(); self.sync_dirty(gpu, &dirty)?; return Err(err) }
            };
            if !put {
                out_why = "host memory full";
                break;
            }
            let mut moved = None;
            if victim != last {
                let (tl, te) = self.pools[p].owner[last];
                if let Err(err) = gpu.dtod(&self.pools[p].buf, last * stride, &self.pools[p].buf, victim * stride, stride) {
                    if let Some(ev) = self.evict.as_mut() {
                        if let Some((o, b)) = ev.at.remove(&(il, e)) { ev.give(o, b); }
                    }
                    let _ = gpu.sync();
                    self.sync_dirty(gpu, &dirty)?;
                    return Err(err);
                }
                self.pools[p].owner[victim] = (tl, te);
                self.layers[tl].as_mut().unwrap().table[te] = victim as i32;
                moved = Some(tl);
            }
            self.layers[il].as_mut().unwrap().table[e] = -1;
            self.pools[p].owner.pop();
            let base = self.pools[p].buf.addr();
            let view = Buf::new(base, last * stride, self.pools[p].buf.clone());
            self.pools[p].buf = view;
            dirty[il] = true;
            if let Some(tl) = moved { dirty[tl] = true; }
            changed = true;
            out += 1;
            out_bytes += stride as u64;
            out_why = "the slab is covered";
        }
        gpu.sync()?;
        let out_time = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let min_stride = self.pools.iter().map(|p| p.slot_bytes).min().unwrap_or(1);
        let mut guard: usize = ((limit.saturating_sub(self.pools_end().max(base))) as usize / min_stride.max(1)) + 1;
        let back_why;
        loop {
            if guard == 0 { back_why = "guard"; break }
            guard -= 1;
            let end = self.pools_end();
            let Some(p) = self.pools.iter().rposition(|q| q.buf.addr() + q.buf.len() as u64 == end) else { back_why = "no pool at the end"; break };
            let stride = self.pools[p].slot_bytes;
            let bound = self.pools.get(p + 1).map_or(limit, |q| q.buf.addr().min(limit));
            if end + stride as u64 > bound { back_why = "the pool strip is full"; break }
            let restored = match self.restore_slot(gpu, p, end, stride) {
                Ok(v) => v,
                Err(e) => { let _ = gpu.sync(); self.sync_dirty(gpu, &dirty)?; return Err(e) }
            };
            let Some(il) = restored else { back_why = "no host copy for that pool"; break };
            dirty[il] = true;
            back += 1;
            back_bytes += stride as u64;
            changed = true;
        }
        gpu.sync()?;
        let back_time = t.elapsed().as_secs_f64();
        for il in 0..dirty.len() {
            if dirty[il] { self.sync_table(gpu, il)?; }
        }
        let left = self.evict.as_ref().map_or((0, 0), |e| (e.live() >> 20, e.cap >> 20));
        if out + back > 0 {
            crate::say!("expert slots for the prefill buffer: {out} out ({out_why}) at {:.1} GB/s, {back} back ({back_why}) at {:.1} GB/s; {} of {} MB of host copies in use; pools end {} MB {} the slab",
                rate(out_bytes, out_time), rate(back_bytes, back_time),
                left.0, left.1, self.pools_end().abs_diff(limit) >> 20, if self.pools_end() > limit { "above" } else { "below" });
        }
        Ok((self.pools_end(), changed))
    }

    fn coldest_slot(&self, p: usize) -> Option<usize> {
        let n = self.n_expert;
        let score = |s: usize| { let (il, e) = self.pools[p].owner[s]; self.counts[il * n + e] + 0.01 * self.long[il * n + e] };
        (0..self.pools[p].owner.len()).min_by(|&a, &b| score(a).total_cmp(&score(b)))
    }

    fn evict_put(&mut self, gpu: &dyn Backend, p: usize, il: usize, e: usize, slot: usize) -> anyhow::Result<bool> {
        let Some(ev) = self.evict.as_mut() else { return Ok(false) };
        let stride = self.pools[p].slot_bytes;
        let Some(off) = ev.room(stride) else { return Ok(false) };
        if let Err(e) = gpu.dtoh_async(&self.pools[p].buf, slot * stride, &mut ev.buf[off..off + stride]) {
            ev.give(off, stride);
            return Err(e);
        }
        if let Some((o, b)) = ev.at.insert((il, e), (off, stride)) { ev.give(o, b); }
        Ok(true)
    }

    fn restore_slot(&mut self, gpu: &dyn Backend, p: usize, end: u64, stride: usize) -> anyhow::Result<Option<usize>> {
        let Some(ev) = self.evict.as_mut() else { return Ok(None) };
        let n = self.n_expert;
        let hot = |il: usize, e: usize| self.counts[il * n + e] + 0.01 * self.long[il * n + e];
        let Some((il, e)) = ev.at.keys().copied()
            .filter(|&(il, e)| self.layers[il].as_ref().is_some_and(|l| l.pool == p && l.table[e] < 0))
            .max_by(|&a, &b| hot(a.0, a.1).total_cmp(&hot(b.0, b.1))) else { return Ok(None) };
        let Some(&(off, len)) = ev.at.get(&(il, e)) else { return Ok(None) };
        let at = (end - self.pools[p].buf.addr()) as usize;
        let view = Buf::new(self.pools[p].buf.addr(), at + stride, self.pools[p].buf.clone());
        gpu.htod(&ev.buf[off..off + len], &view, at)?;
        ev.at.remove(&(il, e));
        ev.give(off, len);
        self.layers[il].as_mut().unwrap().table[e] = (at / stride) as i32;
        self.pools[p].owner.push((il, e));
        self.pools[p].buf = view;
        Ok(Some(il))
    }

    pub fn uncap(&mut self) {
        self.full = (self.specs.iter().map(|&(b, k)| b * k).sum(), self.specs.iter().map(|&(_, k)| k).sum());
    }

    /// Copy expert `e` of layer `il` into `slot` of its pool and point the table at it.
    fn place(&mut self, m: &Model, gpu: &dyn Backend, il: usize, e: usize, slot: usize, sync: bool, pages: Pages) -> anyhow::Result<()> {
        debug_assert!(!self.mapped, "a mapped cache reads every expert in place");
        if let Some(ev) = self.evict.as_mut() {
            if let Some(&(off, len)) = ev.at.get(&(il, e)) {
                let p = self.layers[il].as_ref().unwrap().pool;
                let stride = self.pools[p].slot_bytes;
                gpu.htod(&ev.buf[off..off + len], &self.pools[p].buf, slot * stride)?;
                self.layers[il].as_mut().unwrap().table[e] = slot as i32;
                ev.at.remove(&(il, e));
                ev.give(off, len);
                if sync { self.sync_table(gpu, il)?; }
                return Ok(());
            }
        }
        let n = self.n_expert;
        place_in(&mut self.layers, &mut self.pools, n, m, gpu, il, e, slot, pages)?;
        if sync { self.sync_table(gpu, il)?; }
        Ok(())
    }

    fn sync_table(&mut self, gpu: &dyn Backend, il: usize) -> anyhow::Result<()> { sync_table_at(&self.layers, gpu, il) }

    fn sync_dirty(&mut self, gpu: &dyn Backend, dirty: &[bool]) -> anyhow::Result<()> {
        for il in 0..dirty.len() {
            if dirty[il] { self.sync_table(gpu, il)?; }
        }
        Ok(())
    }

    // A part of a --device split holds layers up to the end of its range only; later layers have no experts here.
    pub fn layer(&self, il: usize) -> Option<&LayerExperts> { self.layers.get(il)?.as_ref() }
    /// (address of slot 0, bytes from one slot to the next) of the gate, up and down matrices of a layer. In a pool
    /// the three share the slot stride. Mapped, each is its tensor in the model file with that tensor's own stride.
    pub fn mat_addrs(&self, lx: &LayerExperts) -> [(u64, usize); 3] {
        match lx.host {
            Some(h) => [0, 1, 2].map(|i| (h[i], lx.mats[i].bytes)),
            None => { let p = &self.pools[lx.pool]; lx.mats.map(|m| (p.buf.addr() + m.off as u64, p.slot_bytes)) }
        }
    }
    pub fn mapped(&self) -> bool { self.mapped }
    /// Bytes the mapped experts hold in the model file: every expert's three tensors, in place. 0 with pools.
    pub fn mapped_bytes(&self) -> usize {
        if self.mapped { self.layers.iter().flatten().map(|l| l.mats.iter().map(|m| m.bytes).sum::<usize>()).sum::<usize>() * self.n_expert } else { 0 }
    }
    /// Cache slot of expert `e` in layer `il`, or -1.
    pub fn slot(&self, il: usize, e: usize) -> i32 { self.layers[il].as_ref().map_or(-1, |l| l.table[e]) }
    pub fn resident(&self, il: usize, e: usize) -> bool { self.layers[il].as_ref().is_some_and(|l| l.table[e] >= 0) }
    pub fn resident_count(&self) -> usize {
        if self.mapped { self.total_experts() } else { self.pools.iter().map(|p| p.owner.len()).sum() }
    }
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
        self.layers.get(il).and_then(|l| l.as_ref()).map_or(0, |l| k * if self.mapped { l.mats.iter().map(|m| m.bytes).sum() } else { self.pools[l.pool].slot_bytes })
    }

    /// Bytes one token reads from its routed experts: `active_set_bytes` over the layers of this cache.
    pub fn token_bytes(&self, k: usize) -> usize { (0..self.layers.len()).map(|il| self.active_set_bytes(il, k)).sum() }

    /// (expert table, slot base, slot stride, slot bytes) of layer `il`, for the prefetch kernel.
    pub fn prefetch_geom(&self, il: usize) -> Option<(u64, u64, usize, usize)> {
        let lx = self.layer(il).filter(|_| !self.mapped)?;
        let p = &self.pools[lx.pool];
        Some((lx.table_dev.addr(), p.buf.addr(), p.slot_bytes, p.slot_bytes))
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
        if self.mapped { self.prompt.fill(0.0); return Ok(()); }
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
        if self.mapped { return Ok(()); }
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
                self.place(m, gpu, h / n, h % n, slot, false, Pages::Cold)?;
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

    #[test]
    fn the_host_cache_hands_out_its_blocks_and_takes_them_back() {
        let mut ev = Evicted { buf: vec![0; 1024], cap: 1024, used: 0, blocks: Vec::new(), at: Default::default() };
        let (a, b) = (ev.room(400).unwrap(), ev.room(400).unwrap());
        assert_eq!((a, b), (0, 400), "two live blocks, back to back");
        assert_eq!(ev.room(400), None, "the buffer is full");
        ev.give(a, 400);
        assert_eq!(ev.live(), 400, "the given block is free again");
        assert_eq!(ev.room(200), Some(0), "a smaller block takes the free room");
        assert_eq!(ev.room(200), Some(200), "and gives back what it does not need");
        assert_eq!(ev.live(), 800, "both halves are handed out, nothing is free");
        let mut ev = Evicted { buf: vec![0; 4096], cap: 4096, used: 0, blocks: Vec::new(), at: Default::default() };
        ev.give(0, 200);
        ev.give(200, 200);
        assert_eq!(ev.room(400), Some(0), "the free list is merged before it refuses");
    }

    /// A backend that only records what `map_experts` asks of it: `pin` says how each `pin_host` call answers, and
    /// `under` maps a host pointer to the device address `host_ptr` hands out (a `None` hides the range).
    struct StubPin {
        pin: Box<dyn Fn(usize) -> anyhow::Result<bool> + Send + Sync>,
        under: Vec<(usize, usize, u64)>,
        pinned: std::sync::Mutex<Vec<(usize, usize)>>,
        unpinned: std::sync::Mutex<usize>,
    }
    impl StubPin {
        fn new(pin: impl Fn(usize) -> anyhow::Result<bool> + Send + Sync + 'static, under: Vec<(usize, usize, u64)>) -> StubPin {
            StubPin { pin: Box::new(pin), under, pinned: Default::default(), unpinned: Default::default() }
        }
        fn left_pinned(&self) -> usize { self.pinned.lock().unwrap().len() - *self.unpinned.lock().unwrap() }
    }
    impl Backend for StubPin {
        fn name(&self) -> &'static str { "stub-pin" }
        fn device(&self) -> String { "stub pin".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(Buf::new(0x1000, bytes.max(1), ())) }
        fn htod(&self, _src: &[u8], _dst: &Buf, _off: usize) -> anyhow::Result<()> { Ok(()) }
        fn dtoh(&self, _src: &Buf, _off: usize, _dst: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
        fn dtod(&self, _a: &Buf, _b: usize, _c: &Buf, _d: usize, _e: usize) -> anyhow::Result<()> { Ok(()) }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let v = vec![0u32; words.max(1)].into_boxed_slice();
            Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
        }
        fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
        fn kv_rows(&self) -> bool { true }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
            let ok = (self.pin)(data.as_ptr() as usize)?;
            if ok { self.pinned.lock().unwrap().push((data.as_ptr() as usize, data.len())); }
            Ok(ok)
        }
        fn unpin_host(&self, data: &[u8]) {
            let mut u = self.unpinned.lock().unwrap();
            *u += self.pinned.lock().unwrap().iter().filter(|&&(s, n)| s == data.as_ptr() as usize && n == data.len()).count();
        }
        fn host_ptr(&self, data: &[u8]) -> Option<u64> {
            let (a, b) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
            self.under.iter().find(|&&(s, e, _)| s <= a && b <= e).map(|&(s, _, d)| d + (a - s) as u64)
        }
        // The kernels this stub never runs.
        fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &crate::backend::GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemv(&self, _w: &crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &crate::backend::GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, y: u64, s: u64, b: u64, g: u64, d: u64, a: u64, o: u64, nk: usize, nv: usize, i: bool, dk: usize, dv: usize, sc: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
            let _ = (y, s, b, g, d, a, o, nk, nv, i, dk, dv, sc, t, ych, snap, nsnap);
            Ok(())
        }
        fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    /// Every way `map_experts` gives up ends in the pools and not in a half-registered file: no host mapping, a
    /// register error, a register that fails partway, and a model that does not fit in RAM. A success returns the
    /// tensors' device addresses. The switch and the fit answer are parameters, so no process-wide state moves here.
    #[test]
    fn map_experts_falls_back_cleanly() {
        let p = std::env::temp_dir().join(format!("strata-{}-map-experts.gguf", std::process::id()));
        crate::testutil::make_qwen3moe(&p);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let mut layers = vec![None; m.cfg.n_layer];
        for (il, slot) in layers.iter_mut().enumerate() {
            if !m.cfg.is_moe_layer(il) { continue }
            let mut off = 0;
            let mut mats = [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 0 }; 3];
            for (i, name) in MATS.iter().enumerate() {
                let t = m.w.layer(il, name).unwrap().expert(0, m.cfg.n_expert);
                mats[i] = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off, bytes: t.data.len() };
                off = (off + t.data.len()).next_multiple_of(16);
            }
            *slot = Some((0, mats));
        }
        let under: Vec<(usize, usize, u64)> = g.expert_ranges().iter().map(|&(_, s, l)| (s, s + l, 0x1_0000_0000 + s as u64)).collect();

        let no_map = StubPin::new(|_| Ok(false), under.clone());
        assert!(map_experts(&m, &no_map, &layers, true).unwrap().is_none(), "a backend without mapped host memory falls back");
        assert_eq!(no_map.left_pinned(), 0);

        let err = StubPin::new(|_| Err(anyhow::anyhow!("hipHostRegister: out of resources")), under.clone());
        assert!(map_experts(&m, &err, &layers, true).unwrap().is_none(), "a register error falls back instead of ending the load");

        let big = StubPin::new(|_| Ok(true), under.clone());
        assert!(map_experts(&m, &big, &layers, false).unwrap().is_none(), "a model that does not fit RAM is not pinned");
        assert_eq!(big.left_pinned(), 0, "nothing is registered when the fit check fails");

        let ok = StubPin::new(|_| Ok(true), under.clone());
        let addr = map_experts(&m, &ok, &layers, true).unwrap().expect("every tensor is readable in place");
        let lx = layers.iter().position(Option::is_some).unwrap();
        let w = m.w.layer(lx, MATS[0]).unwrap();
        assert_eq!(addr[lx][0], ok.host_ptr(w.data).unwrap());
        assert_eq!(ok.left_pinned(), ok.pinned.lock().unwrap().len(), "a mapped file stays registered");

        // A register that fails partway releases what it took: the second range fails here.
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let half = StubPin::new(move |_| Ok(calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0), under.clone());
        assert!(map_experts(&m, &half, &layers, true).unwrap().is_none());
        assert_eq!(half.left_pinned(), 0, "the range the failed attempt registered is released again");

        // A layer past the model's tensors: the lookup fails, and the fallback releases what it registered.
        let mut gone = layers.clone();
        gone.push(gone.iter().find(|l| l.is_some()).unwrap().clone());
        let no_tensor = StubPin::new(|_| Ok(true), under.clone());
        assert!(map_experts(&m, &no_tensor, &gone, true).unwrap().is_none(), "a missing tensor cannot be read in place");
        assert_eq!(no_tensor.left_pinned(), 0, "the layers registered before the lookup are released");

        std::fs::remove_file(&p).ok();
    }

    /// `STRATA_EXPERT_MB` is an explicit choice of the pools, so it wins over the switch; a LoRA rewrites the
    /// weights after the load, so mapping them would read the file instead of the adapter.
    #[test]
    fn the_switch_yields_to_an_explicit_budget_and_to_lora() {
        let p = std::env::temp_dir().join(format!("strata-{}-map-wanted.gguf", std::process::id()));
        crate::testutil::make_qwen3moe(&p);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        let mut m = Model::load(&g).unwrap();
        let had = (std::env::var_os("STRATA_MAP_EXPERTS"), std::env::var_os("STRATA_EXPERT_MB"));
        unsafe {
            std::env::set_var("STRATA_MAP_EXPERTS", "1");
            std::env::remove_var("STRATA_EXPERT_MB");
        }
        assert!(map_wanted(&m));
        unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") };
        assert!(!map_wanted(&m), "STRATA_EXPERT_MB=0 asks for every expert on the CPU");
        unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
        m.loras.push(crate::model::Lora { scale: 1.0, alpha: 1.0, entries: Default::default() });
        assert!(!map_wanted(&m), "a LoRA's weights are not in the file");
        unsafe {
            match had.0 { Some(v) => std::env::set_var("STRATA_MAP_EXPERTS", v), None => std::env::remove_var("STRATA_MAP_EXPERTS") }
            if let Some(v) = had.1 { std::env::set_var("STRATA_EXPERT_MB", v) }
        }
        std::fs::remove_file(&p).ok();
    }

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
            host: None,
        })).collect();
let mut c = ExpertCache { pools: vec![pool], specs: vec![(128, layers * n)], full: (layers * n * 128, layers * n), layers: ls, n_expert: n, evict: None, counts: vec![0.0; layers * n],
            long: vec![0.0; layers * n], prompt: vec![0.0; layers * n], steady: 1.0, profile, fingerprint: 0,
            total_layers: layers, saved: None, run_dec: vec![0.0; layers * n], run_prompt: vec![0.0; layers * n],
            run_dec_tokens: 0.0, run_pre_tokens: 0.0, saved_at: std::cell::Cell::new(0.0), next_save: SAVE_EVERY,
            recorded: false, swaps: 0, mapped: false, arena: false };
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

    /// `STRATA_MAP_EXPERTS`: every expert resident, the table is the expert id, the matrices' addresses are the
    /// file's own tensors with their own strides, there is no prefetch geometry, and nothing can be resized.
    #[test]
    fn mapped_cache_has_no_pools_and_reads_each_tensor_where_it_lies() {
        let hosts = [[0x10000u64, 0x20000, 0x30000], [0x40000, 0x50000, 0x60000]];
        let layers = hosts.iter().map(|h| Some(LayerExperts {
            pool: 0,
            mats: [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 128 }; 3],
            table: (0..4).collect(),
            table_dev: Buf::new(0, 16, ()),
            host: Some(*h),
        })).collect();
        let mut c = ExpertCache {
            pools: vec![], specs: vec![], full: (0, 0), layers, n_expert: 4, counts: vec![0.0; 8], long: vec![0.0; 8],
            prompt: vec![0.0; 8], steady: 1.0, profile: None, fingerprint: 0, total_layers: 2, saved: None,
            run_dec: vec![0.0; 8], run_prompt: vec![0.0; 8], run_dec_tokens: 0.0, run_pre_tokens: 0.0,
            saved_at: std::cell::Cell::new(0.0), next_save: SAVE_EVERY, recorded: false, swaps: 0, mapped: true, evict: None, arena: false,
        };
        assert!(c.mapped());
        assert!(c.fully_resident());
        assert_eq!(c.resident_count(), 8);
        assert_eq!(c.slot_bytes_total(), 0);
        assert_eq!(c.mapped_bytes(), 2 * 3 * 4 * 128);
        // Each matrix keeps its tensor's stride: 4 experts of 128 bytes.
        let lx = c.layer(1).unwrap();
        assert_eq!(c.mat_addrs(lx), [(0x40000, 128), (0x50000, 128), (0x60000, 128)]);
        assert_eq!(c.slot(1, 3), 3);
        assert_eq!(c.prefetch_geom(0), None, "nothing to prefetch into L2");
        assert_eq!(c.active_set_bytes(0, 2), 2 * 3 * 128);
        assert_eq!(c.token_bytes(2), 2 * 2 * 3 * 128);
        // No expert is ever cold, so nothing is prefetched or swapped.
        c.record_prompt(0, &[1, 1]);
        assert_eq!(c.cold_experts(0), Vec::<usize>::new(), "every expert is already read in place");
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
