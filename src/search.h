#include "node.h"
#include "position.h"

#pragma once

// particle_eta > 0 enables sampled particle MCTS (arXiv:2605.08982) with
// proposal temperature eta (ignored while contempt_nscl > 0 because fractional
// importance weights conflict with integral contempt freezing).
// particle_eta < 0 enables deterministic Gumbel visit-matching selection,
// which keeps unit weights and composes with search contempt.

// Joins the persistent inference thread (batched builds). Call before the
// NNEvaluator is destroyed so ORT's per-thread CUDA context is released while
// the session and driver are still alive.
void shutdown_inference_worker();
void search_position(NNEvaluator &nn, TreeArena &arena,
                     const Position &current_pos,
                     const std::vector<uint64_t> &game_hashes, int timelimit,
                     U64 nodelimit, int threadcount, bool print_info,
                     int contempt_nscl = 0, float particle_eta = 0.0f);
