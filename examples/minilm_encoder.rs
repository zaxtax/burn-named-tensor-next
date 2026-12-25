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
//! The point is the attention block, the "hardest named-tensor design lift":
//! attention's `[batch, head, seq, head_dim]` is exactly where axes get silently
//! swapped in positional code, so it is spelled out as four dims:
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

// Spelling the dims out is the point of the example, so the long `NamedTensor`
// annotations are deliberate.
#![allow(clippy::type_complexity)]

use burn::module::{Param, ParamId};
use burn::nn::{Embedding, LayerNorm, LayerNormConfig, Linear};
use burn::prelude::*;
use named_tensor::typed::{DimName, NameList, NamedTensor, Rank, dot, matmul, permute};
use named_tensor::{dim, dims, s};
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

dim!(
    Batch, BatchB, SeqLen, Hidden, Head, HeadDim, FF, Keys, Queries
);

/// The residual stream: one vector per token.
type Stream = NamedTensor<dims![Batch, SeqLen, Hidden], 3>;
/// `[Batch, Head, Queries, HeadDim]`: queries. `Queries` and `Keys` are
/// different dims even though self-attention gives them the same extent.
type Q = NamedTensor<dims![Batch, Head, Queries, HeadDim], 4>;
/// `[Batch, Head, Keys, HeadDim]`: keys and values. `Keys` is a *different* dim
/// from `SeqLen`, which is what keeps `Q · Kᵀ` from collapsing into a batch
/// matmul (see `attention`).
type KV = NamedTensor<dims![Batch, Head, Keys, HeadDim], 4>;
/// Attention logits, then probabilities.
type Scores = NamedTensor<dims![Batch, Head, Queries, Keys], 4>;
/// A pooled sentence embedding.
type Sentence = NamedTensor<dims![Batch, Hidden], 2>;
/// `[Batch, Keys]`: `0.0` keeps a key, `MASKED` drops it. The mask carries the
/// keys' dim name, so the only place it can be added is the logits.
type KeyMask = NamedTensor<dims![Batch, Keys], 2>;
/// `[Batch, SeqLen]`: `1.0` on a real token, `0.0` on `[PAD]`.
type KeepMask = NamedTensor<dims![Batch, SeqLen], 2>;

// Parameters: plain burn modules, no names in sight.

#[derive(Clone, Copy, Debug)]
struct Config {
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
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
        head_dim: 32,
        n_layers: 6,
        d_ff: 1536,
        vocab: 30_522,
        max_seq: 256,
    };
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
    /// Load the safetensors checkpoint into burn modules.
    ///
    /// Every name below is HuggingFace's, so the mapping is a table of strings and
    /// nothing else; the file's `embeddings.position_ids` is `I64` and is skipped
    /// because nothing here asks for it.
    fn load(dir: &Path, cfg: &Config, device: &Device) -> Self {
        let path = dir.join("model.safetensors");
        let shown = path.display();
        let hint = "run examples/fetch_minilm.sh";
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("named-tensor: cannot read {shown}: {e} ({hint})"));
        let file = SafeTensors::deserialize(&bytes)
            .unwrap_or_else(|e| panic!("named-tensor: {shown} is not safetensors: {e}"));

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

        Self {
            word: embedding_from(&file, "embeddings.word_embeddings", device),
            pos: embedding_from(&file, "embeddings.position_embeddings", device),
            kind: embedding_from(&file, "embeddings.token_type_embeddings", device),
            norm: layer_norm_from(&file, "embeddings.LayerNorm", cfg, device),
            layers,
        }
    }

    fn encode(&self, tokens: Tensor<2, Int>, mask: &KeyMask, cfg: &Config) -> Stream {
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
    /// tables MiniLM adds before its first LayerNorm.
    ///
    /// The word table's leading axis is the vocabulary, the one axis in this
    /// picture that never becomes a `DimName`: a lookup is a gather over it,
    /// burn does gathers positionally, and a named gather is still crate work.
    /// `Hidden` re-enters on the way out, the same escape hatch a named
    /// `conv1d` would need.
    fn embed(&self, tokens: Tensor<2, Int>) -> Stream {
        let word: Stream = NamedTensor::new(self.word.forward(tokens.clone()));

        let seq = tokens.shape()[1];
        let table: NamedTensor<dims![SeqLen, Hidden], 2> = NamedTensor::new(self.pos.weight.val());
        let pos: NamedTensor<dims![SeqLen, Hidden], 2> = table.slice_by(SeqLen, 0..seq);

        // This model feeds sentence A every time, so the type table contributes
        // its row 0 and the vocabulary axis of that table goes away at the seam.
        let kind: NamedTensor<dims![Hidden], 1> =
            NamedTensor::new(self.kind.weight.val().slice(0..1).squeeze());

        // The checked `add` aligns the position table by name, so there is no
        // `unsqueeze(0)` anywhere.
        layer_norm(word.add(pos).add(kind), &self.norm)
    }
}

/// `y = x W + b` for one `burn::nn::Linear`: the numbers are the module's, the
/// names stay the stream's.
///
/// The weight is applied to the last axis, so the parameter's two axes never
/// enter the name algebra. That is what lets a `384 → 384` projection exist at
/// all: its weight is `[in, out]` with both extents equal, and as a dim list that
/// is `dims![Hidden, Hidden]`, one dim twice, which a contraction over `Hidden`
/// would read as "sum the axis you have to keep".
///
/// Keeping the names is a claim, not a check: `out_features` is a number, and
/// nothing here can compare it with a dim. A projection that changes the width
/// says so at its call site, with `rename_last`.
fn linear<L: NameList + Rank, const D: usize>(
    x: NamedTensor<L, D>,
    lin: &Linear,
) -> NamedTensor<L, D> {
    x.map_inner(|t| lin.forward(t))
}

/// `[Batch, SeqLen, Hidden]` → `[Batch, Head, Tok, HeadDim]`.
///
/// `Tok` is the caller's name for the token axis: `Queries` for the query
/// projection, `Keys` for key and value. No argument carries it: the annotation
/// at the call site picks it, which is where positional code would have to spell
/// out a rename.
fn split_heads<Tok>(x: Stream, cfg: &Config) -> NamedTensor<dims![Batch, Head, Tok, HeadDim], 4>
where
    Tok: DimName,
{
    // Splitting one axis into two is a reshape, which is a rank change and so
    // has no name to carry: it happens at the seam. The extents cannot live in
    // the type either (`Hidden` does not say `12 × 32`), so they come from the
    // config, in the row-major order the split takes: `Head` first, its fastest
    // axis becoming `HeadDim`.
    let [batch, seq, _] = x.sizes();
    let sizes = [batch, seq, cfg.n_heads, cfg.head_dim];
    let split: NamedTensor<dims![Batch, Tok, Head, HeadDim], 4> =
        NamedTensor::new(x.into_inner().reshape(sizes));
    permute(split)
}

/// `[Batch, Head, Tok, HeadDim]` → `[Batch, SeqLen, Hidden]`, for any `Tok`.
///
/// Merging is the rank change in the other direction, so it also happens at the
/// seam, and the seam names the token axis back to the stream's `SeqLen`.
fn merge_heads<Tok>(x: NamedTensor<dims![Batch, Head, Tok, HeadDim], 4>) -> Stream
where
    Tok: DimName,
{
    // Fusing needs the dims adjacent, so the head axis is gathered back behind
    // the token axis first; the merged run is then row-major and in order.
    let together: NamedTensor<dims![Batch, Tok, Head, HeadDim], 4> = permute(x);
    let [batch, seq, heads, head_dim] = together.sizes();
    let sizes = [batch, seq, heads * head_dim];
    NamedTensor::new(together.into_inner().reshape(sizes))
}

/// Multi-head self-attention.
fn attention(layer: &EncoderLayer, x: Stream, mask: &KeyMask, cfg: &Config) -> Stream {
    // The token axis leaves as `SeqLen` and comes back as `Queries` or `Keys`:
    // same extent in self-attention, different meanings. Keeping the two axes
    // separately named is what lets the mask and the softmax name the axis they
    // mean, and what keeps the head merge from happening in the wrong place.
    // Only the annotations differ: `split_heads` is generic in that name.
    let q: Q = split_heads(linear(x.clone(), &layer.query), cfg);
    let k: KV = split_heads(linear(x.clone(), &layer.key), cfg);
    let v: KV = split_heads(linear(x, &layer.value), cfg);

    // `HeadDim` is in both operands and not in `Scores`, so it is the dim summed
    // out; `Queries` and `Keys` both survive, distinct.
    let logits: Scores = matmul(q, k);

    let scale = 1.0 / (cfg.head_dim as f64).sqrt();
    let logits = logits * scale;

    // Broadcast by name: `[Batch, Keys]` into `[Batch, Head, Queries, Keys]`, no
    // manual reshaping. A mask that still carried the stream's `SeqLen` could not
    // be added here: the mask dims have to be a subset of the logits dims.
    let logits = logits.add(mask.clone());

    // Softmax over the named dim: no `-1`, and no way to normalise over `SeqLen`.
    let weights: Scores = logits.softmax(Keys);

    let context: NamedTensor<dims![Batch, Head, Queries, HeadDim], 4> = matmul(weights, v);
    linear(merge_heads(context), &layer.out)
}

/// `Hidden → FF → Hidden`: one projection out of the stream's dim and one back
/// into it, which is all the feed-forward net's shape algebra amounts to.
fn feed_forward(layer: &EncoderLayer, x: Stream) -> Stream {
    let up: NamedTensor<dims![Batch, SeqLen, FF], 3> = linear(x, &layer.up).rename_last::<FF>();
    linear(up.gelu(), &layer.down).rename_last::<Hidden>()
}

/// LayerNorm over the last axis, which is `Hidden`, so every name survives.
///
/// The module normalises and rescales the trailing axis with its own epsilon and
/// its own `gamma`/`beta`, none of which the name algebra can see. `map_inner`
/// says that out loud: the numbers are burn's, the dims are unchanged.
fn layer_norm(x: Stream, ln: &LayerNorm) -> Stream {
    x.map_inner(|t| ln.forward(t))
}

/// MiniLM's sentence embedding: mean over the token dim, then L2-normalise.
///
/// The mean has to skip `[PAD]`, so it is a masked sum over a masked count rather
/// than `mean_dims`: the mask is `[Batch, SeqLen]`, which broadcasts into both.
fn pool(x: Stream, keep: &KeepMask) -> Sentence {
    let count: NamedTensor<dims![Batch], 1> = keep.clone().sum_dims::<dims![SeqLen], _, _>();
    let sum: Sentence = x.mul(keep.clone()).sum_dims::<dims![SeqLen], _, _>();
    let mean: Sentence = sum.div(count);
    let sq: NamedTensor<dims![Batch], 1> = mean.clone().square().sum_dims::<dims![Hidden], _, _>();
    let inv_norm: NamedTensor<dims![Batch], 1> = (sq + 1e-12).sqrt().recip();
    mean.mul(inv_norm)
}

// Checkpoint plumbing: names from the file, modules from burn.

/// One `F32` tensor, in the shape the file records.
fn tensor<const D: usize>(file: &SafeTensors, name: &str, device: &Device) -> Tensor<D> {
    let view = file
        .tensor(name)
        .unwrap_or_else(|e| panic!("named-tensor: no tensor {name} in the checkpoint: {e}"));
    assert_eq!(
        view.dtype(),
        safetensors::Dtype::F32,
        "named-tensor: {name} is {:?}, not F32",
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
    let weight: Tensor<2> = tensor(file, &format!("{name}.weight"), device);
    let bias: Tensor<1> = tensor(file, &format!("{name}.bias"), device);
    assert_eq!(
        weight.dims()[0],
        bias.dims()[0],
        "named-tensor: {name} has {}-row weight but {}-long bias",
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
        weight: param(tensor(file, &format!("{name}.weight"), device)),
    }
}

/// MiniLM's LayerNorm epsilon is `1e-12`, not burn's `1e-5`: twelve orders of
/// magnitude is visible in the fourth decimal of a similarity, so it is passed
/// in rather than left at the default.
fn layer_norm_from(file: &SafeTensors, name: &str, cfg: &Config, device: &Device) -> LayerNorm {
    let mut ln = LayerNormConfig::new(cfg.d_model)
        .with_epsilon(1e-12)
        .init(device);
    ln.gamma = param(tensor(file, &format!("{name}.weight"), device));
    ln.beta = Some(param(tensor(file, &format!("{name}.bias"), device)));
    ln
}

// Tokenizer: WordPiece, the one piece of MiniLM that is not a matmul.

/// Vocabulary plus a greedy longest-match encoder: lowercase, split punctuation,
/// then match each word against the vocabulary, `##` marking a continuation.
struct Vocab {
    ids: HashMap<String, i32>,
    pieces: Vec<String>,
}

impl Vocab {
    fn load(path: &Path) -> Self {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
            panic!(
                "named-tensor: cannot read {}: {e} (run examples/fetch_minilm.sh)",
                path.display()
            )
        });
        let pieces: Vec<String> = text.lines().map(str::to_string).collect();
        let ids = pieces
            .iter()
            .enumerate()
            .map(|(i, piece)| (piece.clone(), i as i32))
            .collect();
        Self { ids, pieces }
    }

    fn piece(&self, id: i32) -> &str {
        &self.pieces[id as usize]
    }

    /// `[CLS] … [SEP]`, truncated to `max` with the `[SEP]` kept last.
    fn encode(&self, text: &str, max: usize) -> Vec<i32> {
        let mut ids = vec![CLS];
        for word in basic_words(text) {
            ids.extend(self.wordpiece(&word));
        }
        ids.push(SEP);
        ids.truncate(max);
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
                None => return vec![self.unk()],
            }
        }
        out
    }

    fn unk(&self) -> i32 {
        *self
            .ids
            .get("[UNK]")
            .expect("named-tensor: vocab.txt has no [UNK]")
    }
}

/// BERT's basic tokenizer, near enough: lowercase, strip the accents that NFD
/// would separate, then one token per punctuation mark.
///
/// Two things are missing, and a demo can live without them: CJK characters are
/// not split one per token, and punctuation is the ASCII ranges plus the marks
/// that show up in prose, not every Unicode punctuation category.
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

/// `!`–`/`, `:`–`@`, `[`–`` ` ``, `{`–`~` is what BERT's own table covers for
/// ASCII; the rest are the quotes and dashes a sentence picks up from a word
/// processor.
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

// Demo: twelve sentences, four queries, cosine similarity.

fn main() {
    let cfg = Config::MINILM;
    let device = Device::default();
    let dir = model_dir();
    let model = MiniLm::load(&dir, &cfg, &device);
    let vocab = Vocab::load(&dir.join("vocab.txt"));

    let corpus = [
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
    let queries = [
        "a musician on stage",
        "a pet playing outdoors",
        "cooking food",
        "the stock market",
    ];

    println!(
        "all-MiniLM-L6-v2: d_model={} heads={}x{} d_ff={} layers={} vocab={} ({:?})",
        cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.d_ff, cfg.n_layers, cfg.vocab, device
    );

    println!("\n1. WordPiece");
    let ids = vocab.encode(queries[0], cfg.max_seq);
    println!("  \"{}\"", queries[0]);
    let pieces: Vec<&str> = ids.iter().map(|&id| vocab.piece(id)).collect();
    println!("  {}", pieces.join(" "));
    println!(
        "  {}",
        ids.iter().map(i32::to_string).collect::<Vec<_>>().join(" ")
    );

    println!("\n2. semantic search");
    let rows = token_rows(&vocab, &corpus, cfg.max_seq);
    let (pad, keep) = masks(&rows, &device);
    let tokens = tensor_of(&rows, &device);
    // A GPU backend compiles its kernels on first use, so warm up before timing.
    for _ in 0..3 {
        pool(model.encode(tokens.clone(), &pad, &cfg), &keep.clone());
    }
    let start = Instant::now();
    let sentences = pool(model.encode(tokens, &pad, &cfg), &keep);
    let elapsed = start.elapsed();

    let query_rows = token_rows(&vocab, &queries, cfg.max_seq);
    let (query_pad, query_keep) = masks(&query_rows, &device);
    let query_tokens = tensor_of(&query_rows, &device);
    // The queries are a batch of their own, so their batch axis gets its own name:
    // `dot` keeps `Batch` and `BatchB` apart and contracts only the `Hidden` they
    // share.
    let asked: NamedTensor<dims![BatchB, Hidden], 2> =
        pool(model.encode(query_tokens, &query_pad, &cfg), &query_keep)
            .rename::<Batch, BatchB, _>();
    println!(
        "  {} sentences, {} queries, {} layers: {:.0} ms",
        corpus.len(),
        queries.len(),
        cfg.n_layers,
        elapsed.as_secs_f64() * 1e3
    );

    // Both `Hidden` axes are shared and absent from the output, so they are
    // contracted; `Batch` and `BatchB` are exclusive and survive. The dims decide
    // the whole similarity matrix, no transpose in sight.
    let sim: NamedTensor<dims![Batch, BatchB], 2> = dot(sentences, asked);
    let sim = read_matrix(sim);
    for (q, query) in queries.iter().enumerate() {
        let mut ranked: Vec<usize> = (0..corpus.len()).collect();
        ranked.sort_by(|&a, &b| sim[b][q].total_cmp(&sim[a][q]));
        println!("  \"{query}\"");
        for &i in ranked.iter().take(3) {
            println!("    {:+.3}  {}", sim[i][q], corpus[i]);
        }
    }

    println!("\n3. padding invariance");
    // The same sentence twice: alone, and first in a batch where it gets padded to
    // the length of a longer one. Masked attention and masked pooling mean the
    // padding is invisible, which is the one property of this forward pass that a
    // shape mistake would break silently.
    let one = [corpus[2]];
    let two = [corpus[2], corpus[11]];
    let alone_rows = token_rows(&vocab, &one, cfg.max_seq);
    let (alone_pad, alone_keep) = masks(&alone_rows, &device);
    let alone_tokens = tensor_of(&alone_rows, &device);
    let alone = pool(model.encode(alone_tokens, &alone_pad, &cfg), &alone_keep);

    let batched_rows = token_rows(&vocab, &two, cfg.max_seq);
    let (batched_pad, batched_keep) = masks(&batched_rows, &device);
    let batched_tokens = tensor_of(&batched_rows, &device);
    let batched: NamedTensor<dims![BatchB, Hidden], 2> = pool(
        model.encode(batched_tokens, &batched_pad, &cfg),
        &batched_keep,
    )
    .rename::<Batch, BatchB, _>();

    // `[Batch, BatchB]` here is 1 × 2, so `isel` drops `Batch` and leaves one row:
    // the padded sentence's cosine against both members of the batch.
    let cross: NamedTensor<dims![Batch, BatchB], 2> = dot(alone, batched);
    let cosines: NamedTensor<dims![BatchB], 1> = cross.isel(s![Batch => 0]);
    let cosines = read_vec(&cosines);
    println!(
        "  alone vs batched: {:.6}, padded peer {:.3}",
        cosines[0], cosines[1]
    );
    // A GPU reorders float sums, so the CPU lands on 1.000000 and CUDA on
    // 0.999997 for the same input. 1e-4 is still three orders tighter than the
    // gap between two unrelated sentences.
    assert!(
        cosines[0] > 0.9999,
        "named-tensor: padding changed the embedding, cosine {}",
        cosines[0]
    );
}

/// `[CLS]`, `[SEP]` and `[PAD]`, straight out of MiniLM's vocabulary.
const CLS: i32 = 101;
const SEP: i32 = 102;
const PAD: i32 = 0;

/// What a masked position costs: one place for the convention, since the value
/// is an additive penalty rather than a flag. `-1e4` is the usual fp16-safe
/// variant of this idiom; the mask means the same thing either way.
const MASKED: f32 = f32::NEG_INFINITY;

/// Where the checkpoint lives. `MINILM_DIR` overrides the default.
fn model_dir() -> PathBuf {
    std::env::var_os("MINILM_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/all-MiniLM-L6-v2"))
}

/// `[CLS] … [SEP]` per text, then `[PAD]` out to the longest row: the shape of a
/// sentence is the token count, and the batch pads to the widest one.
fn token_rows(vocab: &Vocab, texts: &[&str], max: usize) -> Vec<Vec<i32>> {
    let mut rows: Vec<Vec<i32>> = texts.iter().map(|text| vocab.encode(text, max)).collect();
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    for row in &mut rows {
        row.resize(width, PAD);
    }
    rows
}

/// The two masks the forward pass needs, built from the same rows: the logits
/// take `[Batch, Keys]`, the pooling mean takes `[Batch, SeqLen]`.
fn masks(rows: &[Vec<i32>], device: &Device) -> (KeyMask, KeepMask) {
    let width = rows[0].len();
    let mut penalty = Vec::with_capacity(rows.len() * width);
    let mut keep = Vec::with_capacity(rows.len() * width);
    for row in rows {
        for &id in row {
            let real = id != PAD;
            penalty.push(if real { 0.0 } else { MASKED });
            keep.push(if real { 1.0 } else { 0.0 });
        }
    }
    let shape = [rows.len(), width];
    (
        NamedTensor::new(Tensor::<2>::from_data(
            TensorData::new(penalty, shape),
            device,
        )),
        NamedTensor::new(Tensor::<2>::from_data(TensorData::new(keep, shape), device)),
    )
}

fn tensor_of(rows: &[Vec<i32>], device: &Device) -> Tensor<2, Int> {
    let width = rows[0].len();
    let flat: Vec<i32> = rows.iter().flatten().copied().collect();
    Tensor::<2, Int>::from_data(TensorData::new(flat, [rows.len(), width]), device)
}

fn read_vec<const D: usize, S: NameList + Rank>(t: &NamedTensor<S, D>) -> Vec<f32> {
    t.to_vec::<f32>()
}

fn read_matrix(t: NamedTensor<dims![Batch, BatchB], 2>) -> Vec<Vec<f32>> {
    let cols = t.sizes()[1];
    let flat = read_vec(&t);
    flat.chunks(cols).map(|row| row.to_vec()).collect()
}
