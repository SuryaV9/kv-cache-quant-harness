"""Perplexity under BF16 vs a quantized KV cache — the most sensitive single
number for KV-cache quality loss, and the only quality metric here that
needs no generation at all.

Why this is a different (and more sensitive) signal than NIAH: NIAH checks
whether the model can still *retrieve* a fact; quantization can degrade the
model's general next-token distribution well before retrieval visibly
breaks. Perplexity is computed directly from teacher-forced log-likelihood,
so it catches that earlier, subtler degradation.

Method — "running KV cache" perplexity, not the classic overlapping-window
method:
  A fixed passage is fed through the model in sequential, non-overlapping
  chunks, carrying the *same* Cache object (DynamicCache for BF16, a
  quantized Cache for INT8/INT4) from one chunk to the next — exactly the
  object HF's own generate() would build for cache_implementation="quantized".
  This is what actually exercises the thing we're measuring: a BF16 forward
  pass over a short passage proves little, since nothing has accumulated in
  the cache yet. Only by running the cache across many tokens does
  quantization's accumulated error show up in later chunks' predictions.

Boundary note: within a chunk of length L, cross-entropy is computed from
the chunk's own shifted logits/labels (logits[:-1] vs tokens[1:]); the one
token at each chunk boundary (last token of chunk n predicting the first
token of chunk n+1) is not scored. With the default 512-token window this
drops <0.2% of all predictions — negligible, and it's the same small bias
for every dtype, so BF16-vs-quantized comparisons remain valid.

No internet/dataset dependency: rather than pull WikiText-2 (needs the
`datasets` library and a network call this cluster can't reliably make),
a fixed public-domain passage is embedded below. Pass custom text via the
`text` argument to evaluate something else.
"""
import math
import torch

from config import QUANT_LEVELS

# A long enough public-domain passage (~2,500 words) that natural English
# perplexity can be measured without any download. Repeated/tiled for
# contexts longer than the passage itself (noted in the return value via
# "tiled": True so results at very long contexts are read with that caveat).
_PASSAGE = """
It was the best of times, it was the worst of times, it was the age of
wisdom, it was the age of foolishness, it was the epoch of belief, it was
the epoch of incredulity, it was the season of Light, it was the season of
Darkness, it was the spring of hope, it was the winter of despair. We had
everything before us, we had nothing before us, we were all going direct to
Heaven, we were all going direct the other way. In short, the period was so
far like the present period that some of its noisiest authorities insisted
on its being received, for good or for evil, in the superlative degree of
comparison only.

There were a king with a large jaw and a queen with a plain face, on the
throne of England; there were a king with a large jaw and a queen with a
fair face, on the throne of France. In both countries it was clearer than
crystal to the lords of the State preserves of loaves and fishes, that
things in general were settled for ever. It was the year of Our Lord one
thousand seven hundred and seventy-five. Spiritual revelations were conceded
to England at that favoured period, as at this. Mrs. Southcott had recently
attained her five-and-twentieth blessed birthday, of whom a prophetic
private in the Life Guards had heralded the sublime appearance by
announcing that arrangements were made for the swallowing up of London and
Westminster. Even the Cock-lane ghost had been laid only a round dozen of
years, after rapping out its messages, as the spirits of this very year last
past (supernaturally deficient in originality) rapped out theirs. Mere
messages in the earthly order of events had lately come to the English
Crown and People, from a congress of British subjects in America: which
have proved more important to the human race than any communications yet
received through any of the chickens of the Cock-lane brood.

France, less favoured on the whole as to matters spiritual than her sister
of the shield and trident, rolled with exceeding smoothness down hill,
making paper money and spending it. Under the guidance of her Christian
pastors, she entertained herself, besides, with such humane achievements as
sentencing a youth to have his hands cut off, his tongue torn out with
pincers, and his body burned alive, because he had not kneeled down in the
rain to do honour to a dirty procession of monks which passed within his
view, at a distance of some fifty or sixty yards. It is likely enough that,
rooted in the woods of France and Norway, there were growing trees, when
that sufferer was put to death, already marked by the Woodman, Fate, to
come down and be sawn into boards, to make a certain movable framework with
a sack and a knife in it, terrible in history. It is likely enough that in
the rough outhouses of some tillers of the heavy lands adjacent to Paris,
there were sheltered from the weather that very day, rude carts, bespattered
with rustic mire, snuffed about by pigs, and roosted in by poultry, which
the Farmer, Death, had already set apart to be his tumbrils of the
Revolution. But that Woodman and that Farmer, though they work unceasingly,
work silently, and no one heard them as they went about with muffled
tread: the rather, forasmuch as to entertain any suspicion that they were
awake, was to be atheistical and traitorous.

In England, there was scarcely an amount of order and protection to justify
much national boasting. Daring burglaries by armed men, and highway
robberies, took place in the capital itself every night; families were
publicly cautioned not to go out of town without removing their furniture
to upholsterers' warehouses for security; the highwayman in the dark was a
City tradesman in the light, and, being recognised and challenged by his
fellow-tradesman whom he stopped in his character of "the Captain," gallantly
shot him through the head and rode away; the mail was waylaid by seven
robbers, and the guard shot three dead, and then got shot dead himself by
the other four, "in consequence of the failure of his ammunition:" after
which the mail was robbed in peace; that magnificent potentate, the Lord
Mayor of London, was made to stand and deliver on Turnham Green, by one
highwayman, who despoiled the illustrious creature in sight of all his
retinue; prisoners in London gaols fought battles with their turnkeys, and
the majesty of the law fired blunderbusses in among them, loaded with rounds
of shot and ball; thieves snipped off diamond crosses from the necks of
noble lords at Court drawing-rooms; musketeers went into St. Giles's, to
search for contraband goods, and the mob fired on the musketeers, and the
musketeers fired on the mob, and nobody thought any of these occurrences
much out of the common way. In the midst of them, the hangman, ever busy
and ever worse than useless, was in constant requisition; now, stringing up
long rows of miscellaneous criminals; now, hanging a housebreaker on
Saturday who had been taken on Tuesday; now, burning people in the hand at
Newgate by the dozen, and now burning pamphlets at the door of Westminster
Hall; to-day, taking the life of an atrocious murderer, and to-morrow of a
wretched pilferer who had robbed a farmer's boy of sixpence.
""".strip()


def _get_dynamic_cache_class():
    """DynamicCache alone — needed for every dtype, so it's imported on its
    own and never fails just because the quantized-cache classes moved."""
    try:
        from transformers import DynamicCache
    except ImportError:
        from transformers.cache_utils import DynamicCache
    return DynamicCache


def _get_quantized_cache_classes():
    """Import the quantized-cache classes, trying both known locations so
    this keeps working across the transformers versions this project has
    run on. Only called for int8/int4 — never for bf16."""
    try:
        from transformers import QuantizedCacheConfig, HQQQuantizedCache, QuantoQuantizedCache
    except ImportError:
        from transformers.cache_utils import QuantizedCacheConfig, HQQQuantizedCache, QuantoQuantizedCache
    return QuantizedCacheConfig, HQQQuantizedCache, QuantoQuantizedCache


def _make_cache(dtype: str, cache_backend: str = "hqq"):
    """Build the same kind of Cache object generate() would build for this
    dtype, so a direct model(...) forward pass exercises real quantization
    rather than a plain, unquantized DynamicCache."""
    DynamicCache = _get_dynamic_cache_class()
    if dtype.lower() not in QUANT_LEVELS:
        return DynamicCache()
    QuantizedCacheConfig, HQQQuantizedCache, QuantoQuantizedCache = _get_quantized_cache_classes()
    cfg = QuantizedCacheConfig(backend=cache_backend, nbits=QUANT_LEVELS[dtype.lower()])
    cls = HQQQuantizedCache if cache_backend == "hqq" else QuantoQuantizedCache
    return cls(cfg)


def compute_perplexity(model, tokenizer, dtype: str, context_len: int = 2048,
                        cache_backend: str = "hqq", window: int = 512, text: str = None):
    """Teacher-forced perplexity over `text` (default: the embedded passage,
    tiled to at least context_len tokens), run through a cache that
    persists across chunks so cache quantization error actually accumulates.

    Returns a dict: {"perplexity": float, "n_tokens": int, "tiled": bool}.
    """
    device = next(model.parameters()).device
    passage = text if text is not None else _PASSAGE

    ids = tokenizer(passage, return_tensors="pt").input_ids
    tiled = False
    if ids.shape[1] < context_len:
        reps = (context_len // ids.shape[1]) + 1
        ids = ids.repeat(1, reps)
        tiled = True
    ids = ids[:, :max(context_len, window + 1)].to(device)
    total_len = ids.shape[1]

    cache = _make_cache(dtype, cache_backend)

    nll_sum = 0.0
    n_tokens = 0
    pos = 0
    with torch.no_grad():
        while pos < total_len - 1:
            end = min(pos + window, total_len)
            chunk = ids[:, pos:end]
            out = model(input_ids=chunk, past_key_values=cache, use_cache=True)
            cache = out.past_key_values

            logits = out.logits[:, :-1, :]       # predicts chunk[1:]
            targets = chunk[:, 1:]
            if logits.shape[1] > 0:
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    targets.reshape(-1),
                    reduction="sum",
                )
                nll_sum += loss.item()
                n_tokens += targets.numel()
            pos = end

    perplexity = math.exp(nll_sum / n_tokens) if n_tokens > 0 else None
    return {"perplexity": round(perplexity, 4) if perplexity is not None else None,
            "n_tokens": n_tokens, "tiled": tiled}
