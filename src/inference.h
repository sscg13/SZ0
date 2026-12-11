#include "position.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <mutex>
#include <onnxruntime_cxx_api.h>
#include <vector>

#pragma once

// ONNX raw outputs
struct NNOutput {
  float value[3];
  float policy[4096];
};

// Processed outputs
struct MCTSEval {
  float qscore;
  std::vector<float> priors;
};

MCTSEval parse_nn_output(const NNOutput &raw_nn, const Move *moves,
                         int movecount, bool stm);

// Same, reading a row straight out of a batch buffer instead of a copied-out
// NNOutput. `policy` points at 4096 floats, `value` at 3.
MCTSEval parse_nn_output(const float *policy, const float *value,
                         const Move *moves, int movecount, bool stm);

// The halfmove embedding has max_halfmoves = 140 rows (valid 0..139), but the
// seventy-move rule lets halfmovecount reach 140. The model used to clamp this
// internally with a Clip node; int32 Clip has no CUDA kernel, so ORT placed it
// on the CPU provider, which inserted MemcpyFromHost and made CUDA graph
// capture impossible. Clamping here instead keeps the whole graph on CUDA.
// Board tokens need no guard — perspectivepiece(..) + 13*square is bounded to
// 0..13*64-1 by construction.
inline int32_t clamp_halfmove(int halfmovecount) {
  constexpr int max_halfmoves = 140;
  return static_cast<int32_t>(
      std::clamp(halfmovecount, 0, max_halfmoves - 1));
}

// Independent result slots an evaluator can hold at once. Two is what datagen's
// pipelined loop needs: the GPU fills slot p while workers still read slot 1-p.
inline constexpr int kBatchSlots = 2;

class NNEvaluator {
  Ort::Env env;
  Ort::Session session{nullptr};
  Ort::MemoryInfo memory_info;

#ifdef USE_CUDA
  // CUDA-graph capture path. ORT records the kernel sequence on the first Run
  // and replays it as a single launch afterwards, which removes the ~1.8 us
  // per-node dispatch cost that dominates small batches (~0.59 ms of a 1.07 ms
  // batch-32 inference). Capture requires a fixed shape and device-resident
  // IO at stable addresses, so every Run must use exactly graph_batch_ —
  // smaller requests are zero-padded up to it.
  bool cuda_graph_ = false;
  int graph_batch_ = 0;
  std::unique_ptr<Ort::MemoryInfo> cuda_info_;
  std::unique_ptr<Ort::Allocator> cuda_alloc_;
  std::unique_ptr<Ort::IoBinding> binding_;
  std::vector<Ort::Value> bound_; // owns the device tensors
  // Concurrent Run is safe on a plain session but not when every call shares
  // one set of device buffers. Uncontended in practice (datagen infers on
  // thread 0 only, search on one inference thread) — this just stops the UCI
  // `eval` command from corrupting an in-flight search batch.
  std::mutex graph_mutex_;
  void *d_board_ = nullptr;
  void *d_half_ = nullptr;
  void *d_policy_ = nullptr;
  void *d_value_ = nullptr;

  // Page-locked landing buffers for the D2H copy, allocated once at setup.
  // Two reasons, in order of how much they were worth measuring:
  //  1. They are persistent, so the per-call malloc + zero-fill of a ~4.65 MB
  //     staging vector disappears (measured ~245 us/batch at 284), as does the
  //     copy out of it into a temporary (~350 us) — callers read these buffers
  //     directly.
  //  2. Pinned memory lets the driver DMA without staging through its own
  //     bounce buffer: pageable measured ~12.6 GB/s, pinned should roughly
  //     double it (~370 -> ~190 us).
  //
  // One set per slot. Only the *host* side needs doubling: a single Run is in
  // flight at a time, so the device buffers are reused, but datagen's pipelined
  // loop has workers still reading slot 1-p while slot p is being filled.
  float *h_policy_[kBatchSlots] = {nullptr, nullptr};
  float *h_value_[kBatchSlots] = {nullptr, nullptr};

  // Returns false if anything about capture setup fails; caller then keeps
  // using the ordinary Run path.
  bool setup_cuda_graph(int batch);

  // Uploads, runs the captured graph, and lands the outputs in
  // h_policy_[slot] / h_value_[slot] (row b at h_policy_[slot] + b*4096).
  // Inputs must already be padded to graph_batch_; only the first real_count
  // rows are copied back. The caller must hold graph_mutex_ for the call; it
  // may read the slot afterwards without the lock, provided no other inference
  // targets that same slot in the meantime.
  void run_bound_locked(const std::vector<int32_t> &flat_pieces,
                        const std::vector<int32_t> &flat_halfmoves,
                        int real_count, int slot);
#endif

  // According to ONNX
  std::vector<const char *> input_names = {"in_0", "in_1"};
  std::vector<const char *> output_names = {"policy", "value"};

  // Where the last infer_packed left each slot's results. With CUDA graph
  // capture on these point at the pinned landing buffers; otherwise they point
  // into last_outputs_, which is held precisely so ORT's device-to-host
  // staging survives the call and needs no copy of our own.
  const float *last_policy_[kBatchSlots] = {nullptr, nullptr};
  const float *last_value_[kBatchSlots] = {nullptr, nullptr};
  std::vector<Ort::Value> last_outputs_[kBatchSlots];

public:
  // fixed_batch > 0 pins a symbolic batch dimension named "batch" (if the
  // model has one) to that size before the session is created, so ORT
  // optimizes the graph as fully static — fusions, memory planning, and CUDA
  // graph capture behave as with a fixed-batch export. Models with
  // hard-coded batch dims are unaffected (the override matches nothing).
  // SZ0_ORT_VERBOSE=1 makes ORT log its node placements, i.e. which nodes it
  // assigned to which execution provider. That is the only way to find out
  // why CUDA graph capture is refused: capture requires every node on the
  // CUDA EP, and a single unsupported op (or one that requires a CPU input)
  // silently drags a subgraph back to the CPU provider.
  static OrtLoggingLevel log_level() {
    const char *v = std::getenv("SZ0_ORT_VERBOSE");
    return (v && v[0] == '1') ? ORT_LOGGING_LEVEL_VERBOSE
                              : ORT_LOGGING_LEVEL_WARNING;
  }

  NNEvaluator(const char *model_path, int fixed_batch = 0)
      : env(log_level(), "ShatranjZer0"),
        memory_info(
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetInterOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (fixed_batch > 0) {
      // Older ORT C++ headers lack the SessionOptions wrapper for this, so
      // call the C API directly (same pattern as the CUDA options below).
      Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(
          session_options, "batch", fixed_batch));
    }
    // session_options.EnableProfiling("shatranj_profile.json");

    // Set SZ0_DUMP_OPTIMIZED=<path> to write the graph ORT actually executes,
    // after provider partitioning and fusion. This is the only faithful way to
    // see it: the pip onnxruntime is a different build (and usually CPU-only)
    // than the CUDA-enabled library linked here, and fusion differs by both
    // provider and version. Inspect the result with src/nn/inspect_graph.py
    // --raw, which only reads the file.
    if (const char *dump_path = std::getenv("SZ0_DUMP_OPTIMIZED")) {
#ifdef _WIN32
      std::string dump_str(dump_path);
      std::wstring dump_wide(dump_str.begin(), dump_str.end());
      session_options.SetOptimizedModelFilePath(dump_wide.c_str());
#else
      session_options.SetOptimizedModelFilePath(dump_path);
#endif
      printf("Dumping ORT-optimized graph to %s\n", dump_path);
    }

#ifdef USE_CUDA
    try {
      OrtCUDAProviderOptionsV2 *cuda_options = nullptr;
      Ort::GetApi().CreateCUDAProviderOptions(&cuda_options);

      std::vector<const char *> keys = {"device_id", "arena_extend_strategy"};
      std::vector<const char *> values = {"0", "kSameAsRequested"};
      // CUDA graph capture is enabled by default on CUDA builds when
      // fixed_batch > 0. Set SZ0_CUDA_GRAPH=0 to disable (e.g. for legacy
      // pre-bc568c3 ONNX models containing CPU Clip ops, or uncaptured A/B).
      const char *want_graph = std::getenv("SZ0_CUDA_GRAPH");
      bool enable_graph = (!want_graph || want_graph[0] != '0');
      if (enable_graph && fixed_batch > 0) {
        keys.push_back("enable_cuda_graph");
        values.push_back("1");
        cuda_graph_ = true;
        graph_batch_ = fixed_batch;
      }
      Ort::GetApi().UpdateCUDAProviderOptions(cuda_options, keys.data(),
                                              values.data(), keys.size());

      // Use the C-API directly to bypass the C++ reference bug.
      // The C++ session_options object implicitly converts to
      // OrtSessionOptions*
      OrtStatus *status =
          Ort::GetApi().SessionOptionsAppendExecutionProvider_CUDA_V2(
              session_options, cuda_options);

      if (status != nullptr) {
        fprintf(stderr, "Failed to append CUDA provider: %s\n",
                Ort::GetApi().GetErrorMessage(status));
        Ort::GetApi().ReleaseStatus(status);
      } else {
        printf("CUDA Execution Provider attached successfully.\n");
      }

      Ort::GetApi().ReleaseCUDAProviderOptions(cuda_options);
    } catch (const Ort::Exception &e) {
      fprintf(stderr, "Warning: CUDA exception caught. Error: %s\n", e.what());
    }
#endif

#ifdef _WIN32
    // Windows requires wide strings (wchar_t) for paths
    std::string str_path(model_path);
    std::wstring wide_path(str_path.begin(), str_path.end());
    session = Ort::Session(env, wide_path.c_str(), session_options);
#else
    // Linux uses standard char arrays
    session = Ort::Session(env, model_path, session_options);
#endif

#ifdef USE_CUDA
    // Must happen before the warmup Run: that Run is what ORT captures.
    if (cuda_graph_ && !setup_cuda_graph(graph_batch_)) {
      fprintf(stderr, "CUDA graph setup failed; using the standard Run path\n");
      cuda_graph_ = false;
    }
#endif

    // Warm the session with one dummy batch so provider autotuning (cuDNN /
    // cuBLAS algorithm selection) and arena allocation happen at load time,
    // not on the clock during the first timed search.
    int warm_batch = (fixed_batch > 0) ? fixed_batch : 1;
    std::vector<int32_t> warm_pieces(static_cast<size_t>(warm_batch) * 64, 0);
    std::vector<int32_t> warm_halfmoves(warm_batch, 0);
    infer_dynamic_batch(warm_pieces, warm_halfmoves, warm_batch);
  }

#ifdef USE_CUDA
  // Frees the pinned host buffers. Safe only because uci() calls nn.reset()
  // before static teardown — see the comment there; anything CUDA touched
  // during exit-time destruction fails with "driver shutting down".
  ~NNEvaluator();
#endif

  NNOutput infer(const Position &pos);
  // Runs a full datagenbatchsize batch into `slot` and leaves the results
  // addressable via batch_policy(slot) / batch_value(slot). Deliberately does
  // NOT scatter them into per-game structs: that is ~280 independent row
  // copies, and doing it here would run them on the single thread that owns
  // inference while every worker waits at a barrier. Callers consume the rows
  // from their own parallel phase instead.
  void infer_packed(const std::vector<int32_t> &flat_pieces,
                    const std::vector<int32_t> &flat_halfmoves, int slot = 0);

  // Row b of the batch last run into `slot`: 4096 policy floats at
  // batch_policy(slot) + b*4096, 3 value floats at batch_value(slot) + b*3.
  //
  // Valid until the next inference targeting that same slot. Safe to read
  // concurrently from many threads meanwhile, including while a Run targeting
  // the *other* slot is in flight — that is the whole point of having two.
  const float *batch_policy(int slot = 0) const { return last_policy_[slot]; }
  const float *batch_value(int slot = 0) const { return last_value_[slot]; }
  std::vector<NNOutput>
  infer_dynamic_batch(const std::vector<int32_t> &flat_pieces,
                      const std::vector<int32_t> &flat_halfmoves,
                      int batch_size);
};

// Collects leaf positions from MCTS workers, batches them for GPU inference,
// and delivers results back via promise/future. A single dedicated thread
// runs run_inference_loop(); workers call submit() to enqueue a position and
// receive a future they can poll without blocking.
class BatchEvaluator {
public:
  // max_batch_size must match the ONNX model's exported batch dimension.
  explicit BatchEvaluator(NNEvaluator &nn, int max_batch_size)
      : nn_(nn), max_batch_(max_batch_size), stopped_(false) {}

  // Non-blocking: encode the position, enqueue a request, and return a future.
  // The future is fulfilled by the inference thread once its batch is
  // processed.
  std::future<NNOutput> submit(const Position &pos);

  // Blocking convenience wrapper (used by datagen / single-threaded callers).
  NNOutput evaluate(const Position &pos) { return submit(pos).get(); }

  // Called on a dedicated thread. Fires batches when max_batch_ requests are
  // queued, or after a short timeout for partial batches near end-of-search.
  void run_inference_loop();

  // Signal the inference thread to drain remaining requests and exit.
  // Must be called after all worker threads have finished submitting.
  void stop();

private:
  struct Request {
    int32_t board_data[64];
    int32_t halfmove;
    std::promise<NNOutput> promise;

    Request() = default;
    Request(Request &&) = default;
    Request &operator=(Request &&) = default;
  };

  void process_batch(std::vector<Request> batch);

  NNEvaluator &nn_;
  int max_batch_;
  bool stopped_;
  std::mutex mtx_;
  std::condition_variable cv_;
  std::vector<Request> pending_;
};
