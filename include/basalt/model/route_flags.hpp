// include/basalt/model/route_flags.hpp - the opt-in routing flags of the mixture-of-experts models, which trade accuracy for
// fewer experts that no GPU holds (basalt/kernels/route_lossy.hpp):
//
//   --route-tail-skip [R]        in a decode window an expert no GPU holds is neither copied nor computed when every entry of
//                                the window that names it ranks R or lower by router weight (0-based of the model's k); its
//                                entries get weight 0 and the others keep theirs.  R in 1..k-1; the flag alone = k-1.
//   --route-tail-share [S[,F]]   in a decode window an expert no GPU holds is neither copied nor computed when every entry of
//                                the window that names it carries less than S (in RAM) or F (on disk) of its token's router
//                                weight sum and less than half its top weight, always preserving rank 0; its entries get weight 0 and the others keep theirs.
//                                S in (0, 1) or S,F in [0, 1) with one > 0; the flag alone = the model's measured default
//                                (its router distribution differs). Mutually exclusive with --route-tail-skip.
//   --route-prior [LAMBDA]       a decode window picks its k experts as if every expert a GPU holds had LAMBDA added to the
//                           score its router takes the top k of (the log probability for a softmax router); the weights stay
//                           the router's own, normalised over the picks as the model normalises them.  LAMBDA in (0, 16];
//                           the flag alone = the model's measured default (its scores' scale differs).
//
// Both are off by default and change the output: each one given is named in the start's lossy warning.  The flag table
// (data/flags.toml) names the models that take them; each resolves them in its finish_flags.
#pragma once

#include <optional>
#include <string>

namespace basalt::program {
struct CommonOptions;
}

namespace basalt::model {

class FlagArgs;
enum class Flag : int;   // flag_table.hpp

struct RouteFlags {
    int tail_skip = 0;         ///< R; 0 = off, kTailSkipBare = given without a value (finish_route_flags makes it k-1)
    float tail_share = 0.0f;   ///< S (RAM / default); 0 = off, kTailShareBare = given without a value (0.1,0.2)
    float file_share = 0.0f;   ///< F (disk/file tier); 0 = off, kTailShareBare = given without a value (0.1,0.2)
    float prior = 0.0f;        ///< LAMBDA; 0 = off, kPriorBare = given without a value (finish_route_flags gives the model's)
    static constexpr int kTailSkipBare = -1;
    static constexpr float kTailShareBare = -1.0f;
    static constexpr float kTailShareDefaultRam = 0.1f;
    static constexpr float kTailShareDefaultFile = 0.2f;
    static constexpr float kPriorBare = -1.0f;
    bool any() const { return tail_skip != 0 || tail_share != 0.0f || file_share != 0.0f || prior != 0.0f; }
};

/// Reads --route-tail-skip, --route-tail-share, or --route-prior (`flag`) with its optional value.  A value out of range
/// is an error line and `code` 2.
void read_route_flag(Flag flag, FlagArgs& args, RouteFlags& r, int& code);
/// Once the model's routed experts per token (`top_k`) are known: the bare R becomes top_k - 1, an R of top_k or more is
/// refused (exit code 2 after the error line, area `area`), bare --route-tail-share becomes (`share_ram_bare`, `share_file_bare`),
/// combining --route-tail-skip and --route-tail-share is refused, the bare LAMBDA becomes `prior_bare`, and each flag on is
/// added to o.lossy.
std::optional<int> finish_route_flags(program::CommonOptions& o, int top_k, float prior_bare, const char* area,
                                      float share_ram_bare = RouteFlags::kTailShareDefaultRam,
                                      float share_file_bare = RouteFlags::kTailShareDefaultFile);

}  // namespace basalt::model
