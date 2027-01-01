// For the tools of this module only: settings of the approximate mode that the C interface does not carry.
#pragma once
#include "eng/approx/chooser.h"
#include "eng/core/backend.h"
#include "eng/tok/tokenizer.h"

namespace eng::backend {

// `b` must come from make_backend of this module. Between passes only; the statistics restart from 0.
void tune(core::Backend& b, float max_score_gap, bool renormalise, float max_ram_skipped);
approx::Stats approx_stats(core::Backend& b);
const tok::Tokenizer& tokenizer(core::Backend& b);

}  // namespace eng::backend
