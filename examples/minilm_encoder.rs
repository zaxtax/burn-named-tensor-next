//! A real MiniLM encoder, forward pass only, written with type-level named dims.
//!
//! The weights are `sentence-transformers/all-MiniLM-L6-v2`: six BERT layers,
//! 384 wide, 12 heads, a 30522-piece WordPiece vocabulary. `fetch_minilm.sh`
//! next to this file downloads them (91 MB); without the download the example
//! says so and stops.
//!
//! The parameters load into stock `burn::nn` modules, so `Record` and
//! HuggingFace weight loading stay burn-native and positional; the forward pass
//! wraps each parameter in a `NamedTensor` at the boundary, and names enter only
//! in the computation.
//!
//! The point is the attention block: `[batch, head, seq, head_dim]` is where
//! positional code silently swaps axes, and here it is four dims with four names:
//!
//! ```text
//!     dims![Batch, SeqLen, Hidden]          the residual stream
//!   → dims![Batch, Head, Tok, HeadDim]      split Hidden into Head × HeadDim
//!   → dims![Batch, Head, Queries, HeadDim]  Tok = Queries, and Keys for k, v
//!   → dims![Batch, Head, Queries, Keys]     matmul: HeadDim is summed out
//!   → dims![Batch, Head, Queries, Keys]     add mask by name, softmax over Keys
//!   → dims![Batch, Head, Queries, HeadDim]  matmul: Keys is summed out
//!   → dims![Batch, SeqLen, Hidden]          merge the heads, Tok back to SeqLen
//! ```
//!
//! What comes out is a sentence embedding, and the demo does what the model is
//! for: mean-pool over `SeqLen`, normalise, and `dot` four queries against a
//! dozen sentences to rank them. The numbers are the real model's, so the
//! rankings are the ones `sentence-transformers` produces.
//!
//! The contractions need no signature: a dim that both operands have and the
//! output drops is the one that is summed out, so `matmul` derives it from the
//! three dim lists, and the result type is what checks them against each other.
//!
//! The projections are the one place with no names to offer: a `384 → 384` weight
//! has the same extent on both axes, so naming its dims would name one dim twice.
//! They run the stock module on the numbers and keep the stream's names
//! (`map_inner`); the two that change the width then rename the last dim
//! (`rename_last`).
//!
//! Run with `cargo run --release --example minilm_encoder`.

use burn::module::{Param, ParamId};
use burn::nn::{Embedding, LayerNorm, LayerNormConfig, Linear};
use burn::prelude::*;
use named_tensor::typed::{DimName, NameList, NamedTensor, Rank, dot, matmul, permute};
use named_tensor::{dim, dims, s};
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

dim!(
    Batch, BatchB, SeqLen, Hidden, Head, HeadDim, FF, Keys, Queries
);

/// `[Batch, SeqLen]`: word ids, the one kind other than float this file names.
type Ids = NamedTensor<dims![Batch, SeqLen], 2, Int>;
/// The residual stream: one vector per token.
type Stream = NamedTensor<dims![Batch, SeqLen, Hidden], 3>;
/// `[Batch, Head, Tok, HeadDim]`: one head's worth of one token axis.
type Headed<Tok> = NamedTensor<dims![Batch, Head, Tok, HeadDim], 4>;
type TokHead<Tok> = NamedTensor<dims![Batch, Tok, Head, HeadDim], 4>;
type Wide = NamedTensor<dims![Batch, SeqLen, FF], 3>;
/// Queries. `Queries` and `Keys` are different dims even though self-attention
/// gives them the same extent.
type Q = Headed<Queries>;
/// Keys and values. `Keys` is a *different* dim from `SeqLen`, which is what keeps
/// `Q · Kᵀ` from collapsing into a batch matmul (see `attention`).
type KV = Headed<Keys>;
/// Attention logits, then probabilities.
type Scores = NamedTensor<dims![Batch, Head, Queries, Keys], 4>;
/// A pooled sentence embedding.
type Sentence = NamedTensor<dims![Batch, Hidden], 2>;
/// `[Batch, Keys]`: `0.0` keeps a key, `MASKED` drops it. The mask carries the
/// keys' dim name, so the only place it can be added is the logits.
type KeyMask = NamedTensor<dims![Batch, Keys], 2>;
/// `[Batch, SeqLen]`: `1.0` on a real token, `0.0` on `[PAD]`.
type KeepMask = NamedTensor<dims![Batch, SeqLen], 2>;
type Row = NamedTensor<dims![Batch], 1>;
type Asked = NamedTensor<dims![BatchB, Hidden], 2>;
type Similarity = NamedTensor<dims![Batch, BatchB], 2>;

#[derive(Clone, Copy, Debug)]
struct Config {
    d_model: usize,
    n_heads: usize,
    n_layers: usize,
    d_ff: usize,
    vocab: usize,
    max_seq: usize,
}

impl Config {
    /// Widths from `sentence-transformers/all-MiniLM-L6-v2`.
    const MINILM: Self = Self {
        d_model: 384,
        n_heads: 12,
        n_layers: 6,
        d_ff: 1536,
        vocab: 30_522,
        max_seq: 256,
    };

    /// What is left of `d_model` once the heads are split off, computed not stored.
    fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

/// Post-LN BERT block, as in MiniLM: `x = LN(x + Attn(x))`, then
/// `x = LN(x + FFN(x))`.
#[derive(Module, Debug)]
struct EncoderLayer {
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    up: Linear,
    down: Linear,
}

#[derive(Module, Debug)]
struct MiniLm {
    word: Embedding,
    pos: Embedding,
    kind: Embedding,
    norm: LayerNorm,
    layers: Vec<EncoderLayer>,
}

impl MiniLm {
    /// Load the safetensors checkpoint into burn modules, by HuggingFace's names.
    fn load(dir: &Path, cfg: &Config, device: &Device) -> Self {
        let path = dir.join("model.safetensors");
        let shown = path.display();
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("cannot read {shown}: {e} (run examples/fetch_minilm.sh)"));
        let file = SafeTensors::deserialize(&bytes)
            .unwrap_or_else(|e| panic!("{shown} is not safetensors: {e}"));

        let layers = (0..cfg.n_layers)
            .map(|i| {
                let p = |suffix: &str| format!("encoder.layer.{i}.{suffix}");
                EncoderLayer {
                    query: linear_from(&file, &p("attention.self.query"), device),
                    key: linear_from(&file, &p("attention.self.key"), device),
                    value: linear_from(&file, &p("attention.self.value"), device),
                    out: linear_from(&file, &p("attention.output.dense"), device),
                    norm1: layer_norm_from(&file, &p("attention.output.LayerNorm"), cfg, device),
                    norm2: layer_norm_from(&file, &p("output.LayerNorm"), cfg, device),
                    up: linear_from(&file, &p("intermediate.dense"), device),
                    down: linear_from(&file, &p("output.dense"), device),
                }
            })
            .collect();

        let model = Self {
            word: embedding_from(&file, "embeddings.word_embeddings", device),
            pos: embedding_from(&file, "embeddings.position_embeddings", device),
            kind: embedding_from(&file, "embeddings.token_type_embeddings", device),
            norm: layer_norm_from(&file, "embeddings.LayerNorm", cfg, device),
            layers,
        };
        // `Config` is this file's copy of the checkpoint's `config.json`: hold the two
        // against each other here, rather than let a width panic mid-forward.
        let [vocab, d_model] = model.word.weight.dims();
        assert_eq!(
            [vocab, d_model],
            [cfg.vocab, cfg.d_model],
            "word table shape"
        );
        let [up_in, up_out] = model.layers[0].up.weight.dims();
        assert_eq!(
            [up_in, up_out],
            [cfg.d_model, cfg.d_ff],
            "feed-forward shape"
        );
        model
    }

    fn forward(&self, tokens: Ids, mask: &KeyMask, cfg: &Config) -> Stream {
        let mut x = self.embed(tokens);
        for layer in &self.layers {
            let attended = attention(layer, x.clone(), mask, cfg);
            let after_attn = layer_norm(x.add(attended), &layer.norm1);
            let ffn = feed_forward(layer, after_attn.clone());
            x = layer_norm(after_attn.add(ffn), &layer.norm2);
        }
        x
    }

    /// Word ids plus learned position and sentence-A type embeddings, the three
    /// tables MiniLM adds before its first LayerNorm. The word table's leading axis
    /// is the vocabulary, which never becomes a `DimName`: a lookup gathers over it.
    fn embed(&self, tokens: Ids) -> Stream {
        let seq = tokens.sizes()[1];
        // The lookup changes both kinds and rank, so the names stop here.
        let word: Stream = NamedTensor::new(self.word.forward(tokens.into_inner()));
        let table: NamedTensor<dims![SeqLen, Hidden], 2> = NamedTensor::new(self.pos.weight.val());
        let pos: NamedTensor<dims![SeqLen, Hidden], 2> = table.slice_by(SeqLen, 0..seq);

        // This model feeds sentence A every time, so the type table contributes
        // its row 0 and the vocabulary axis of that table goes away at the seam.
        let kind: NamedTensor<dims![Hidden], 1> =
            NamedTensor::new(self.kind.weight.val().slice(0..1).squeeze());

        layer_norm(word.add(pos).add(kind), &self.norm)
    }
}

/// `y = x W + b` for one `burn::nn::Linear`: the numbers are the module's, the names
/// stay the stream's. A `384 → 384` weight is `[in, out]` with both extents equal, and
/// as a dim list that is `dims![Hidden, Hidden]`, one dim twice, which a contraction
/// would read as "sum the axis you have to keep", so the weight stays positional.
fn linear<L: NameList + Rank, const D: usize>(
    x: NamedTensor<L, D>,
    lin: &Linear,
) -> NamedTensor<L, D> {
    x.map_inner(|t| lin.forward(t))
}

/// `[Batch, SeqLen, Hidden]` → `[Batch, Head, Tok, HeadDim]`, where `Tok` is the
/// caller's name for the token axis: `Queries` for the query projection, `Keys` for
/// key and value. The call site's annotation picks it, as a rename would.
fn split_heads<Tok>(x: Stream, cfg: &Config) -> Headed<Tok>
where
    Tok: DimName,
{
    // A split is a reshape, so it happens at the seam, and `Hidden` does not say
    // `12 × 32`, so the extents come from the config in row-major order.
    let [batch, seq, _] = x.sizes();
    let sizes = [batch, seq, cfg.n_heads, cfg.head_dim()];
    let split: TokHead<Tok> = NamedTensor::new(x.into_inner().reshape(sizes));
    permute(split)
}

/// `[Batch, Head, Tok, HeadDim]` → `[Batch, SeqLen, Hidden]`, for any `Tok`: the
/// seam in the other direction, naming the token axis back to the stream's.
fn merge_heads<Tok>(x: Headed<Tok>) -> Stream
where
    Tok: DimName,
{
    // Fusing needs the dims adjacent, so the head axis is gathered back behind
    // the token axis first; the merged run is then row-major and in order.
    let together: TokHead<Tok> = permute(x);
    let [batch, seq, heads, head_dim] = together.sizes();
    let sizes = [batch, seq, heads * head_dim];
    NamedTensor::new(together.into_inner().reshape(sizes))
}

/// Multi-head self-attention.
fn attention(layer: &EncoderLayer, x: Stream, mask: &KeyMask, cfg: &Config) -> Stream {
    // `SeqLen` leaves and comes back as `Queries` or `Keys`: same extent here,
    // different axes, which is what keeps the mask off the wrong one.
    let q: Q = split_heads(linear(x.clone(), &layer.query), cfg);
    let k: KV = split_heads(linear(x.clone(), &layer.key), cfg);
    let v: KV = split_heads(linear(x, &layer.value), cfg);

    // `HeadDim` is in both operands and not in `Scores`, so it is the dim summed
    // out; `Queries` and `Keys` both survive, distinct.
    let logits: Scores = matmul(q, k);

    let scale = (cfg.head_dim() as f32).sqrt().recip();
    let logits = logits * scale;

    // `[Batch, Keys]` broadcasts into the logits; a mask still carrying the
    // stream's `SeqLen` could not be added here at all.
    let logits = logits.add(mask.clone());

    // Softmax over the named dim: no `-1`, and no way to normalise over `SeqLen`.
    let weights: Scores = logits.softmax(Keys);

    let context: Q = matmul(weights, v);
    linear(merge_heads(context), &layer.out)
}

/// `Hidden → FF → Hidden`: one projection out of the stream's dim and one back
/// into it, which is all the feed-forward net's shape algebra amounts to.
fn feed_forward(layer: &EncoderLayer, x: Stream) -> Stream {
    let up: Wide = linear(x, &layer.up).rename_last::<FF>();
    linear(up.gelu(), &layer.down).rename_last::<Hidden>()
}

/// LayerNorm over the last axis, which is `Hidden`, so every name survives: the
/// numbers are burn's, the dims unchanged.
fn layer_norm(x: Stream, ln: &LayerNorm) -> Stream {
    x.map_inner(|t| ln.forward(t))
}

/// MiniLM's sentence embedding: mean over the token dim, then L2-normalise.
///
/// The mean has to skip `[PAD]`, so it is a masked sum over a masked count rather
/// than `mean_dims`: the mask is `[Batch, SeqLen]`, which broadcasts into both.
fn pool(x: Stream, keep: &KeepMask) -> Sentence {
    let count: Row = keep.clone().sum_dims::<dims![SeqLen], _, _>();
    let sum: Sentence = x.mul(keep.clone()).sum_dims::<dims![SeqLen], _, _>();
    let mean: Sentence = sum.div(count);
    let sq: Row = mean.clone().square().sum_dims::<dims![Hidden], _, _>();
    // A zero vector would divide by zero, and `0 * inf` is a NaN.
    let inv_norm: Row = (sq + 1e-12).sqrt().recip();
    mean.mul(inv_norm)
}

fn from_checkpoint<const D: usize>(file: &SafeTensors, name: &str, device: &Device) -> Tensor<D> {
    let view = file
        .tensor(name)
        .unwrap_or_else(|e| panic!("no tensor {name} in the checkpoint: {e}"));
    assert_eq!(
        view.dtype(),
        Dtype::F32,
        "{name} is {:?}, not F32",
        view.dtype()
    );
    let values: Vec<f32> = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Tensor::from_data(TensorData::new(values, view.shape().to_vec()), device)
}

fn param<const D: usize>(t: Tensor<D>) -> Param<Tensor<D>> {
    Param::initialized(ParamId::new(), t)
}

/// HuggingFace stores a linear map as `[out, in]`; burn's `Linear` wants
/// `[in, out]`, so the weight is transposed once, here.
fn linear_from(file: &SafeTensors, name: &str, device: &Device) -> Linear {
    let weight: Tensor<2> = from_checkpoint(file, &format!("{name}.weight"), device);
    let bias: Tensor<1> = from_checkpoint(file, &format!("{name}.bias"), device);
    assert_eq!(
        weight.dims()[0],
        bias.dims()[0],
        "{name} has {}-row weight but {}-long bias",
        weight.dims()[0],
        bias.dims()[0]
    );
    Linear {
        weight: param(weight.transpose()),
        bias: Some(param(bias)),
    }
}

fn embedding_from(file: &SafeTensors, name: &str, device: &Device) -> Embedding {
    Embedding {
        weight: param(from_checkpoint(file, &format!("{name}.weight"), device)),
    }
}

/// MiniLM's LayerNorm epsilon is `1e-12`, not burn's `1e-5`: twelve orders of
/// magnitude is visible in the fourth decimal of a similarity, so it is passed
/// in rather than left at the default.
fn layer_norm_from(file: &SafeTensors, name: &str, cfg: &Config, device: &Device) -> LayerNorm {
    let mut ln = LayerNormConfig::new(cfg.d_model)
        .with_epsilon(1e-12)
        .init(device);
    let weight = from_checkpoint(file, &format!("{name}.weight"), device);
    let bias = from_checkpoint(file, &format!("{name}.bias"), device);
    ln.gamma = param(weight);
    ln.beta = Some(param(bias));
    ln
}

/// `[CLS]`, `[SEP]` and `[PAD]`, straight out of MiniLM's vocabulary.
const CLS: i32 = 101;
const SEP: i32 = 102;
const PAD: i32 = 0;

/// Vocabulary plus a greedy longest-match encoder: lowercase, split punctuation,
/// then match each word against the vocabulary, `##` marking a continuation.
struct Vocab {
    ids: HashMap<String, i32>,
    pieces: Vec<String>,
    unk: i32,
}

impl Vocab {
    fn load(path: &Path) -> Self {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
            panic!(
                "cannot read {}: {e} (run examples/fetch_minilm.sh)",
                path.display()
            )
        });
        let pieces: Vec<String> = text.lines().map(str::to_string).collect();
        let ids: HashMap<String, i32> = pieces
            .iter()
            .enumerate()
            .map(|(i, piece)| (piece.clone(), i as i32))
            .collect();
        let unk = *ids.get("[UNK]").expect("vocab.txt has no [UNK]");
        Self { ids, pieces, unk }
    }

    fn token(&self, id: i32) -> &str {
        &self.pieces[id as usize]
    }

    /// `[CLS] … [SEP]`, truncated to `max_len` with the `[SEP]` kept last.
    fn encode(&self, text: &str, max_len: usize) -> Vec<i32> {
        let mut ids = vec![CLS];
        for word in basic_words(text) {
            ids.extend(self.wordpiece(&word));
        }
        ids.push(SEP);
        ids.truncate(max_len);
        if let Some(last) = ids.last_mut() {
            *last = SEP;
        }
        ids
    }

    fn wordpiece(&self, word: &str) -> Vec<i32> {
        let chars: Vec<char> = word.chars().collect();
        let mut out = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut hit = None;
            while end > start {
                let piece: String = chars[start..end].iter().collect();
                let key = if start == 0 {
                    piece
                } else {
                    format!("##{piece}")
                };
                if let Some(&id) = self.ids.get(&key) {
                    hit = Some((id, end));
                    break;
                }
                end -= 1;
            }
            match hit {
                Some((id, end)) => {
                    out.push(id);
                    start = end;
                }
                None => return vec![self.unk],
            }
        }
        out
    }
}

/// BERT's basic tokenizer, near enough: lowercase, strip the accents that NFD would
/// separate, then one token per punctuation mark. No CJK splitting, and
/// `is_punctuation` covers the marks prose uses rather than every Unicode category.
fn basic_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    for ch in text.to_lowercase().chars() {
        let ch = strip_accent(ch);
        if ch.is_whitespace() {
            if !word.is_empty() {
                words.push(std::mem::take(&mut word));
            }
        } else if is_punctuation(ch) {
            if !word.is_empty() {
                words.push(std::mem::take(&mut word));
            }
            words.push(ch.to_string());
        } else {
            word.push(ch);
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

/// BERT's ASCII table is the four runs of punctuation between `!` and `~`, which
/// is what the first `matches!` arm spells out; the second arm adds the quotes
/// and dashes a word processor inserts.
fn is_punctuation(ch: char) -> bool {
    matches!(ch, '!'..='/' | ':'..='@' | '['..='`' | '{'..='~')
        || matches!(
            ch,
            '\u{2018}'..='\u{201d}' | '\u{2013}' | '\u{2014}' | '\u{2026}'
        )
}

/// The precomposed Latin letters whose decomposition is a base plus a combining
/// mark. Letters like `ø` and `ß` have no decomposition, so they stay as they are.
fn strip_accent(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'č' => 'c',
        'ď' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ę' | 'ě' => 'e',
        'ì' | 'í' | 'î' | 'ï' | 'ī' => 'i',
        'ñ' | 'ń' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ő' => 'o',
        'ř' => 'r',
        'ś' | 'š' | 'ş' => 's',
        'ť' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' => 'u',
        'ý' | 'ÿ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        other => other,
    }
}

/// Twelve descriptions of five things, and four questions about them.
const CORPUS: [&str; 12] = [
    "A man is playing a guitar on a stage.",
    "The guitarist performs in front of a crowd.",
    "A dog is running through a field of grass.",
    "A puppy chases a ball across the lawn.",
    "A chef prepares a meal in a restaurant kitchen.",
    "Someone is cooking dinner in a busy bistro.",
    "The stock market fell sharply on Tuesday.",
    "Share prices dropped after the earnings report.",
    "A woman is reading a book by the window.",
    "A person reads quietly in a library.",
    "Heavy rain caused flooding in the city centre.",
    "Storms and high water closed the main road.",
];
/// What `CORPUS` is ranked against: one query per theme.
const QUERIES: [&str; 4] = [
    "a musician on stage",
    "a pet playing outdoors",
    "cooking food",
    "the stock market",
];

fn main() {
    let cfg = Config::MINILM;
    let device = Device::default();
    // The checkpoint lives here unless `MINILM_DIR` says otherwise.
    let dir = std::env::var_os("MINILM_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/all-MiniLM-L6-v2"));
    let model = MiniLm::load(&dir, &cfg, &device);
    let vocab = Vocab::load(&dir.join("vocab.txt"));

    println!(
        "all-MiniLM-L6-v2: d_model={} heads={}x{} d_ff={} layers={} vocab={} ({:?})",
        cfg.d_model,
        cfg.n_heads,
        cfg.head_dim(),
        cfg.d_ff,
        cfg.n_layers,
        cfg.vocab,
        device
    );

    tokenization(&vocab, &cfg);
    semantic_search(&model, &vocab, &cfg, &device);
    padding_invariance(&model, &vocab, &cfg, &device);
}

/// The tokenizer on one sentence: pieces, then ids.
fn tokenization(vocab: &Vocab, cfg: &Config) {
    println!("\n1. WordPiece");
    let ids = vocab.encode(QUERIES[0], cfg.max_seq);
    println!("  \"{}\"", QUERIES[0]);
    println!(
        "  {}",
        ids.iter()
            .map(|&id| vocab.token(id))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "  {}",
        ids.iter().map(i32::to_string).collect::<Vec<_>>().join(" ")
    );
}

/// Embed the corpus and the queries, then rank with a dot product.
fn semantic_search(model: &MiniLm, vocab: &Vocab, cfg: &Config, device: &Device) {
    println!("\n2. semantic search");
    let (tokens, penalty, keep) = inputs(vocab, &CORPUS, cfg.max_seq, device);
    // A GPU backend compiles its kernels on first use, so warm up before timing.
    for _ in 0..3 {
        pool(model.forward(tokens.clone(), &penalty, cfg), &keep);
    }
    let start = Instant::now();
    let sentences = pool(model.forward(tokens, &penalty, cfg), &keep);
    let elapsed = start.elapsed();

    let (query_tokens, query_penalty, query_keep) = inputs(vocab, &QUERIES, cfg.max_seq, device);
    // The queries are a batch of their own, so their batch axis gets its own name:
    // `dot` keeps `Batch` and `BatchB` apart and contracts only the `Hidden` they
    // share.
    let asked: Asked = pool(
        model.forward(query_tokens, &query_penalty, cfg),
        &query_keep,
    )
    .rename::<Batch, BatchB, _>();
    println!(
        "  {} sentences, {} queries, {} layers: {:.0} ms",
        CORPUS.len(),
        QUERIES.len(),
        cfg.n_layers,
        elapsed.as_secs_f64() * 1e3
    );

    // Both `Hidden` axes are shared and absent from the output, so they are
    // contracted; `Batch` and `BatchB` are exclusive and survive.
    let sim: Similarity = dot(sentences, asked);
    // One row per sentence, one column per query.
    let n_queries = sim.sizes()[1];
    let scores: Vec<Vec<f32>> = sim
        .to_vec::<f32>()
        .chunks(n_queries)
        .map(<[f32]>::to_vec)
        .collect();
    for (q, query) in QUERIES.iter().enumerate() {
        let mut ranked: Vec<usize> = (0..CORPUS.len()).collect();
        ranked.sort_by(|&a, &b| scores[b][q].total_cmp(&scores[a][q]));
        println!("  \"{query}\"");
        for &i in ranked.iter().take(3) {
            println!("    {:+.3}  {}", scores[i][q], CORPUS[i]);
        }
    }
}

/// The same sentence twice, alone and first in a batch where it gets padded to the
/// length of a longer one. Masked attention and masked pooling mean the padding is
/// invisible.
fn padding_invariance(model: &MiniLm, vocab: &Vocab, cfg: &Config, device: &Device) {
    println!("\n3. padding invariance");
    let (tokens, penalty, keep) = inputs(vocab, &CORPUS[2..3], cfg.max_seq, device);
    let alone = pool(model.forward(tokens, &penalty, cfg), &keep);

    let pair = [CORPUS[2], CORPUS[11]];
    let (tokens, penalty, keep) = inputs(vocab, &pair, cfg.max_seq, device);
    let batched: Asked =
        pool(model.forward(tokens, &penalty, cfg), &keep).rename::<Batch, BatchB, _>();

    // `[Batch, BatchB]` here is 1 × 2, so `isel` drops `Batch` and leaves one row:
    // the padded sentence's cosine against both members of the batch.
    let cross: Similarity = dot(alone, batched);
    let cosines: NamedTensor<dims![BatchB], 1> = cross.isel(s![Batch => 0]);
    let cosines = cosines.to_vec::<f32>();
    println!(
        "  alone vs batched: {:.6}, padded peer {:.3}",
        cosines[0], cosines[1]
    );
    // A GPU reorders float sums, so the CPU lands on 1.000000 and CUDA on
    // 0.999992 for the same input. 1e-4 is still three orders tighter than the
    // gap between two unrelated sentences.
    assert!(
        cosines[0] > 0.9999,
        "padding changed the embedding, cosine {}",
        cosines[0]
    );
}

/// What a masked position costs, in one place: `softmax` turns `-inf` into weight
/// zero, and the alternative (`-1e4`) is only for backends that cannot hold it.
const MASKED: f32 = f32::NEG_INFINITY;

/// One batch: the ids and the two masks that describe them, returned together so
/// that ids and masks cannot describe different batches.
///
/// Each text becomes `[CLS] … [SEP]`, then `[PAD]` out to the longest row: the shape
/// of a sentence is the token count, and the batch pads to the widest one. The logits
/// take the `[Batch, Keys]` penalty, the pooling mean takes the `[Batch, SeqLen]` keep
/// flag, and a padded position is masked in both.
fn inputs(
    vocab: &Vocab,
    texts: &[&str],
    max_len: usize,
    device: &Device,
) -> (Ids, KeyMask, KeepMask) {
    let mut rows: Vec<Vec<i32>> = texts
        .iter()
        .map(|text| vocab.encode(text, max_len))
        .collect();
    let longest = rows.iter().map(Vec::len).max().unwrap_or(0);
    for row in &mut rows {
        row.resize(longest, PAD);
    }

    let shape = [rows.len(), longest];
    let mut penalty = Vec::with_capacity(rows.len() * longest);
    let mut keep = Vec::with_capacity(rows.len() * longest);
    for &id in rows.iter().flatten() {
        let real = id != PAD;
        penalty.push(if real { 0.0 } else { MASKED });
        keep.push(if real { 1.0 } else { 0.0 });
    }

    (
        NamedTensor::from_data(TensorData::new(rows.concat(), shape), device),
        NamedTensor::from_data(TensorData::new(penalty, shape), device),
        NamedTensor::from_data(TensorData::new(keep, shape), device),
    )
}
