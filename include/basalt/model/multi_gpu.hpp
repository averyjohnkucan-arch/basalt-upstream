// include/basalt/model/multi_gpu.hpp - the cards a run uses and what shared code decides for them: the shares, a split's
// cut, a peer's expert deal and prompt stages, the refusals and the two start lines.
//
// The user picks the cards (gpu), what they do together (gpu-mode) and their proportions (gpu-share); nothing here prices
// or picks a mode. A model states what it can divide (bytes per layer, experts by heat) and gets its part back, or the
// refusal with the numbers. Pure functions over byte counts and the card table: no GPU calls (architecture/multi-gpu.md).
#pragma once

#include "basalt/core/card_link.hpp"
#include "basalt/program/gpu_select.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::model {

/// The cards a load receives, main first.
struct GpuCards {
    struct Card {
        int device = 0;                 ///< the CUDA ordinal; the view is narrowed to the chosen cards, so the main card is 0
        program::GpuCard info;          ///< name, compute capability, memory bandwidth
        int index = 0;                  ///< the number the user types for it in gpu
        std::string label;              ///< "GPU 1 (RTX 5060 Ti)", that number and the name
        uint64_t free = 0;              ///< bytes free at start, before any load
        uint64_t tensor_keep = 0;       ///< planned bytes still needed after the last tensor slot
    };
    program::GpuMode mode = program::GpuMode::One;
    std::vector<Card> cards;
    std::vector<double> given;          ///< gpu-share normalized to sum 1, one per card; empty when not given
    int diag_cut = 0;                   ///< --diag-gpu-cut: a two-card split's cut taken as given (0: from the shares)
    bool diag_same = false;             ///< --diag-gpu-same: a split's every part on the main card (the split's bitwise reference)
    /// The model's split fills the main card first (GpuModes::split_main_first): without gpu-share the main card takes every
    /// layer its room holds, each later card in turn what the cards before it cannot (one layer at least), in place of the
    /// free-VRAM shares. A model whose later cards are slower keeps its layers on the main card as far as they fit.
    bool main_first = false;
    /// The devices after the main card.
    std::vector<int> peers() const;
};

/// What a share divides; each has its own default when gpu-share is not given.
enum class ShareUse {
    Split,      ///< a split's layer bytes: free VRAM at start
    Experts,    ///< a peer's experts outside the main card: free VRAM at start
    Stages,     ///< a peer's prompt stages, the layers of a chunk: memory bandwidth
};

struct Shares {
    std::vector<double> of;             ///< one per card, summing to 1
    std::string from;                   ///< "gpu-share", "free VRAM", "bandwidth" or "equal" (nothing known)
};

/// The shares of `use` for the cards.
Shares shares_for(const GpuCards& c, ShareUse use);

/// The shares of the cards after the main one, summing to 1 among them.
std::vector<double> peer_shares(const GpuCards& c, ShareUse use);

// ---- split: the layers divided between the cards in order, each layer's KV and state on its card

struct SplitSpec {
    std::vector<uint64_t> layer;        ///< per layer: its weights plus its KV and state at the context and slots
    std::vector<uint64_t> fixed;        ///< per card: what it holds whatever its layers (the main card's head, drafter, scratch)
    std::vector<uint64_t> room;         ///< per card: the bytes it has for the model, past its reserves
};

struct SplitCut {
    std::vector<int> first;             ///< per card: its first layer; card i runs [first[i], first[i + 1]), the last up to n
    std::vector<uint64_t> need;         ///< per card: fixed plus its layers
    std::string error;                  ///< non-empty: no run (a card would hold nothing, or its part does not fit)
};

/// The cut nearest the Split shares (or --diag-gpu-cut; or, GpuCards::main_first without gpu-share, each card filled in
/// turn from the main card): card i ends where the bytes of cards 0..i come nearest their
/// shares of every card's bytes, fixed included (the head, the drafter, the scratch). Without `gpu-share`, when that
/// cut does not fit, layers move onto a card that has room, the nearest such cut, and a cut that still does not fit is
/// refused. `gpu-share` and --diag-gpu-cut stay as given. A card whose share is less than a layer would hold nothing
/// and is refused; so is a card whose part does not fit its room, with its numbers.
SplitCut split_cut(const GpuCards& c, const SplitSpec& s);

/// "layers 0-29" of card `i` of a cut over `n_layers`.
std::string cut_layers(const SplitCut& cut, size_t i, int n_layers);

// ---- hybrid split x TP-2: NVLink/P2P pair ordering and pipeline cut across TP-2 pairs (Project Maya 1.2.16, MIT)

/// Relative VRAM tolerance (0.5%) for considering two GPUs same-kind within a TP-2 pair.
inline constexpr double kSameKindVramTol = 0.005;

/// True iff `a` and `b` are within `kSameKindVramTol` (0.5%) of the larger value, or either is 0 (unknown).
bool same_kind_vram(uint64_t a, uint64_t b);

/// Result of grouping an even set of GPUs into logical TP-2 pairs ordered by P2P/NVLink topology.
struct NvlinkPairOrder {
    struct Pair {
        int a = 0;                ///< input card index of the first card in this TP-2 pair
        int b = 0;                ///< input card index of the second card in this TP-2 pair
        bool has_p2p = false;     ///< symmetric P2P link between `a` and `b`
        int perf_rank = -1;       ///< symmetric CUDA P2P performance rank (lower is faster; -1 unknown)
        uint64_t min_free = 0;    ///< min(free[a], free[b])
        uint64_t min_vram = 0;    ///< min(vram[a], vram[b])
        bool vram_matched = true; ///< true iff both cards match within `kSameKindVramTol` (0.5%)
    };
    /// Permutation of input card indices `[0, n)` grouped as adjacent TP-2 pairs `[p0_a, p0_b, p1_a, p1_b, ...]`.
    /// Card 0 (the main card) always remains at logical position 0.
    std::vector<int> order;
    std::vector<Pair> pairs;
    bool reordered = false; ///< true iff `order` differs from identity `[0, 1, ..., n - 1]`
    std::string error;      ///< non-empty on invalid card count or VRAM mismatch within a pair
};

/// Deterministically pairs `c.cards` into `n / 2` logical TP-2 pairs, prioritizing:
/// 1) same-kind VRAM match within `kSameKindVramTol` (0.5%),
/// 2) symmetric P2P connectivity (`topo.symmetric_peer`),
/// 3) lowest P2P performance rank (`topo.symmetric_rank`, e.g. NVLink over PCIe),
/// 4) original card order as deterministic tie-breaker (no-P2P fallback preserves `[0, 1, ..., n - 1]`).
NvlinkPairOrder order_nvlink_pairs(const GpuCards& c, const core::PeerTopology& topo);

/// Specification for planning a hybrid pipeline-split x TP-2 layout over `2 * P` GPUs.
/// Per-layer and per-pair byte counts are the per-card (post-TP-2-sharding) bytes each card in a pair holds.
struct HybridSplitSpec {
    std::vector<uint64_t> layer;       ///< per layer: per-card bytes (sharded weights + KV/state)
    std::vector<uint64_t> pair_fixed;  ///< per logical pair: fixed per-card bytes (head, drafter, scratch)
    std::vector<uint64_t> card_room;   ///< optional per-card room indexed by `c.cards` (empty -> use `card.free`)
    std::vector<int> allowed_cuts;     ///< optional allowed interior cut layers in `(0, L)` (empty -> any layer)
    int preferred_cut = 0;             ///< optional preferred cut layer (e.g. a KV-source boundary) when feasible
};

struct HybridSplitPlan {
    NvlinkPairOrder topology;           ///< logical TP-2 pairing and card permutation
    std::vector<int> pair_first;        ///< per logical pair `p`: first layer `[pair_first[p], pair_first[p + 1])`
    std::vector<uint64_t> pair_need;    ///< per logical pair `p`: per-card bytes needed (fixed + layers)
    std::vector<uint64_t> pair_room;    ///< per logical pair `p`: effective per-card room `min(room[a], room[b])`
    std::vector<double> pair_shares;    ///< per logical pair `p`: normalized shares summing to 1
    bool used_preferred_cut = false;    ///< true iff `spec.preferred_cut` was selected
    std::string error;                  ///< non-empty when pairing fails or no cut fits
};

/// Orders GPUs into NVLink/P2P TP-2 pairs via `order_nvlink_pairs` and plans the pipeline layer cut across pairs.
/// Handles 2-GPU passthrough (`P = 1`, single TP-2 pair over all layers) and heterogeneous multi-pair rigs
/// (e.g. 2x32 GB + 2x24 GB), preferring `spec.preferred_cut` when feasible and no explicit `gpu-share` was given.
HybridSplitPlan plan_hybrid_split_tp2(const GpuCards& c, const core::PeerTopology& topo, const HybridSplitSpec& spec);

// ---- peer: the main card runs every layer, the others hold experts and read prompt stages

/// Deals experts (their bytes, hottest first) to the peers: each to the open peer with the fewest taken for its share, a
/// peer closing at the first expert that no longer fits its room. Returns each expert's peer, -1 when none takes it.
std::vector<int> deal_experts(const std::vector<uint64_t>& bytes, const std::vector<uint64_t>& room,
                              const std::vector<double>& shares);

/// The refusal of a peer that would hold nothing: `card` indexes the cards (1 = the first peer), `why` says why ("the main
/// card holds every expert").
std::string peer_holds_nothing(const GpuCards& c, size_t card, const std::string& why);

/// A long prompt's chunk over the cards by the Stages shares: the main card reads layers [0, first[1]), card i layers
/// [first[i], first[i + 1]), the last up to `n_layers`. A stage reads within [lo, n_layers), the layers its weights may
/// hold, and every card reads one layer at least.
std::vector<int> stage_cuts(const GpuCards& c, int n_layers, int lo);

// ---- drafter placement: choosing or validating the card that hosts a speculative drafter

struct DrafterPlacement {
    int card = 0;                       ///< index into GpuCards::cards (0 = main card)
    int device = 0;                     ///< CUDA ordinal of the chosen card
    std::string error;                  ///< non-empty when refused (out-of-range or duplicate GPU ID)
};

/// Validates an explicit drafter GPU list of CUDA ordinals against the selected cards in `c`.
/// Rejects empty lists, negative or out-of-range IDs, and duplicates before load.
/// Returns resolved card indices into `c.cards`, or empty with `err` set.
std::vector<int> validate_drafter_gpus(const GpuCards& c, const std::vector<int>& explicit_devices, std::string& err);

/// Selects the best card in `c` to host a speculative drafter (adapted from Project Maya 1.2.16, MIT):
/// - If `explicit_device >= 0`, validates it against `c.cards` and returns that card (or an error).
/// - On 1-GPU runs or `--diag-gpu-same`, keeps `prefer_card` (card 0 on 1-GPU) unchanged.
/// - Otherwise picks the selected card with the most free VRAM remaining after `drafter_bytes[i]` while respecting
///   `min_headroom[i]`; ties prefer `prefer_card`.
DrafterPlacement choose_drafter_gpu(const GpuCards& c, const std::vector<uint64_t>& free_after_split,
                                    const std::vector<uint64_t>& drafter_bytes,
                                    const std::vector<uint64_t>& min_headroom = {}, int explicit_device = -1,
                                    int prefer_card = 0);

// ---- the start lines

/// Before the load: "gpus: peer; RTX 5090 (nvidia-smi 0) main, share 0.80; RTX 5060 Ti (nvidia-smi 1) peer, share 0.20
/// (bandwidth)"; one card: "gpus: RTX 5090 (nvidia-smi 0)". Peer shows the Stages shares, split the Split shares.
std::string gpu_start_line(const GpuCards& c);

/// After the load, from each card's part as its model reports it: "gpus: RTX 5090 dense, KV, ...; RTX 5060 Ti ...".
/// Empty when no card reports a part.
std::string gpu_parts_line(const GpuCards& c, const std::vector<std::string>& parts);

/// "15.2 GiB".
std::string gib(uint64_t bytes);

/// Relative total-VRAM tolerance for grouping homogeneous cards (~120 MiB on 24 GiB, ~40 MiB on 8 GiB):
/// identical cards can report slightly different total VRAM due to ECC, firmware, or display reservations.
/// Shared budgets must still be sized strictly from min(free_a, free_b).
constexpr double kSameKindShare = 0.005;

/// True when two total-VRAM byte counts belong to the same card class (within `kSameKindShare` of the larger).
/// Zero never matches.
inline bool gpu_same_kind(uint64_t a, uint64_t b) {
    const uint64_t hi = std::max(a, b), lo = std::min(a, b);
    return hi > 0 && (double)(hi - lo) <= kSameKindShare * (double)hi;
}

}  // namespace basalt::model
