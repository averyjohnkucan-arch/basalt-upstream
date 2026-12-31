// src/model/route_flags.cpp - see basalt/model/route_flags.hpp.
#include "basalt/model/route_flags.hpp"

#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::model {
namespace {
constexpr int kRouteTailSkipMaxK = 16;   // the most routed experts per token of any model's router
}  // namespace

void read_route_flag(Flag flag, FlagArgs& args, RouteFlags& r, int& code) {
    if (flag == Flag::route_tail_skip) {   // the value is optional: an integer when one follows
        r.tail_skip = RouteFlags::kTailSkipBare;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const long v = std::strtol(args.peek(), &e, 10);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (v < 1 || v >= kRouteTailSkipMaxK) {
                    basalt::log::error("basalt", "--route-tail-skip: R must be 1..k-1 (k: the model's routed experts per token)");
                    code = 2;
                    return;
                }
                r.tail_skip = (int) v;
            }
        }
    } else if (flag == Flag::route_tail_share) {   // optional S in (0, 1) or S,F in [0, 1) with S > 0 or F > 0
        r.tail_share = RouteFlags::kTailShareBare;
        r.file_share = RouteFlags::kTailShareBare;
        if (const char* tok = args.peek(); tok != nullptr) {
            char* e1 = nullptr;
            const float s = std::strtof(tok, &e1);
            if (e1 != tok && *e1 == '\0') {
                args.take();
                if (!(std::isfinite(s) && s > 0.0f && s < 1.0f)) {
                    basalt::log::error("basalt", "--route-tail-share: S must be in (0, 1), or S,F in [0, 1) with one > 0");
                    code = 2;
                    return;
                }
                r.tail_share = s;
                r.file_share = s;
            } else if (e1 != tok && *e1 == ',') {
                args.take();
                char* e2 = nullptr;
                const float f = std::strtof(e1 + 1, &e2);
                if (e2 == e1 + 1 || *e2 != '\0' || !std::isfinite(s) || !std::isfinite(f) ||
                    s < 0.0f || s >= 1.0f || f < 0.0f || f >= 1.0f || (s <= 0.0f && f <= 0.0f)) {
                    basalt::log::error("basalt", "--route-tail-share: S must be in (0, 1), or S,F in [0, 1) with one > 0");
                    code = 2;
                    return;
                }
                r.tail_share = s == 0.0f ? 0.0f : s;
                r.file_share = f == 0.0f ? 0.0f : f;
            } else if (tok[0] == ',' || (tok[0] != '-' && std::strchr(tok, ',') != nullptr)) {
                args.take();
                basalt::log::error("basalt", "--route-tail-share: S must be in (0, 1), or S,F in [0, 1) with one > 0");
                code = 2;
                return;
            }
        }
    } else if (flag == Flag::route_prior) {   // the value is optional: a number in (0, 16] when one follows
        r.prior = RouteFlags::kPriorBare;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const float v = std::strtof(args.peek(), &e);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (!(v > 0.0f && v <= 16.0f)) {
                    basalt::log::error("basalt", "--route-prior: LAMBDA must be in (0, 16]");
                    code = 2;
                    return;
                }
                r.prior = v;
            }
        }
    }
}

std::optional<int> finish_route_flags(program::CommonOptions& o, int top_k, float prior_bare, const char* area,
                                      float share_ram_bare, float share_file_bare) {
    RouteFlags& r = o.route;
    if (r.prior == RouteFlags::kPriorBare) r.prior = prior_bare;
    const bool share_on = r.tail_share != 0.0f || r.file_share != 0.0f;
    if (r.tail_skip != 0 && share_on) {
        basalt::log::error(area, "--route-tail-skip and --route-tail-share cannot be used together");
        return 2;
    }
    if (r.tail_skip != 0) {
        if (top_k < 2) {
            basalt::log::error(area, "--route-tail-skip needs the model's routed experts per token");
            return 2;
        }
        if (r.tail_skip == RouteFlags::kTailSkipBare) r.tail_skip = top_k - 1;
        if (r.tail_skip >= top_k) {
            basalt::log::error(area, "--route-tail-skip: R must be 1..%d (the model routes %d experts per token)", top_k - 1, top_k);
            return 2;
        }
    }
    if (share_on) {
        if (top_k < 2) {
            basalt::log::error(area, "--route-tail-share needs the model's routed experts per token");
            return 2;
        }
        if (r.tail_share == RouteFlags::kTailShareBare) {
            r.tail_share = share_ram_bare;
            r.file_share = share_file_bare;
        }
    }
    char effect[128];
    if (r.prior > 0.0f) {
        std::snprintf(effect, sizeof effect, "--route-prior %g changes expert routing", (double) r.prior);
        o.lossy.push_back({"--route-prior", effect});
    }
    if (r.tail_skip > 0) {
        std::snprintf(effect, sizeof effect, "--route-tail-skip %d drops low-ranked missed experts", r.tail_skip);
        o.lossy.push_back({"--route-tail-skip", effect});
    }
    if (r.tail_share > 0.0f || r.file_share > 0.0f) {
        if (r.tail_share == r.file_share)
            std::snprintf(effect, sizeof effect, "--route-tail-share %g drops low-weight missed experts", (double) r.tail_share);
        else
            std::snprintf(effect, sizeof effect, "--route-tail-share %g,%g drops low-weight missed experts",
                          (double) r.tail_share, (double) r.file_share);
        o.lossy.push_back({"--route-tail-share", effect});
    }
    return std::nullopt;
}

}  // namespace basalt::model
