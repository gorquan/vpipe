#ifndef VPIPE_GENERATIVE_MODELS_QWEN3_METAL_QWEN_SUBMIT_H
#define VPIPE_GENERATIVE_MODELS_QWEN3_METAL_QWEN_SUBMIT_H

#include "apple-silicon/metal-compute/command-stream.h"

namespace vpipe::genai {

// One Qwen submission. An automatic split can have put work
// on the queue even when the rest of the forward cannot be encoded. The
// last buffer is its fence. Drain it before scratch or KV can be reused,
// including when leaving through an exception or an early return.
class QwenSubmission {
public:
  explicit QwenSubmission(metal_compute::CommandStream& stream)
      : enc(stream.begin_compute()), _stream(stream) {}

  ~QwenSubmission() {
    if (!_finished) { abort_(); }
  }

  // HC and pipelined decode take responsibility for waiting and retiring
  // a failed stream. Signal the next step only after closing this encoder.
  [[nodiscard]] metal_compute::CommandStream::Fence submit(
      const metal_compute::Event* signal = nullptr, std::uint64_t value = 0) {
    if (_finished) { return {}; }
    if (!enc.valid()) { abort_(); return {}; }
    enc.end();
    if (signal) { _stream.encode_signal(*signal, value); }
    auto fence = _stream.commit();
    _finished = true;
    return fence;
  }

  [[nodiscard]] bool finish(double* gpu_ms = nullptr) {
    auto fence = submit();
    if (fence.valid() && fence.wait_ok()) {
      if (gpu_ms) { *gpu_ms += fence.gpu_times().gpu_s * 1e3; }
      return true;
    }
    // The speculative stream is cached across calls. Its failure latch
    // belongs to this queue; spec_stream_ will lazily open a new one.
    _stream = {};
    return false;
  }

  [[nodiscard]] bool reopen(double* gpu_ms = nullptr) {
    if (!finish(gpu_ms)) { return false; }
    _finished = false;
    enc = _stream.begin_compute();
    return enc.valid();
  }

  metal_compute::ComputeEncoder enc;

private:
  void abort_() {
    enc.end();
    _stream.commit().wait();
    _stream = {};
    _finished = true;
  }

  metal_compute::CommandStream& _stream;
  bool _finished = false;
};

}  // namespace vpipe::genai

#endif  // VPIPE_GENERATIVE_MODELS_QWEN3_METAL_QWEN_SUBMIT_H
