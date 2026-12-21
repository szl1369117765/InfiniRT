#ifndef INFINI_RT_PROFILING_H_
#define INFINI_RT_PROFILING_H_

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace infini::rt::profiling {

enum class Result {
  kSuccess,
  kInvalidArgument,
  kSessionBusy,
  kNoSession,
  kNoMemory,
  kOutputError,
  kDeviceMarkersUnavailable,
};

enum class Operation {
  kGraphLaunch,
  kRelu,
  kAllReduce,
  kAllReduceBatch,
  kEventRecord,
  kEventSynchronize,
  kFlashMla,
  kMoeRoute,
  kMtpDraft,
  kMtpVerify,
  kMtpApply,
  kNsa,
  kNsaIndex,
  kMambaUpdate,
  kStreamWaitEvent,
  kEventQuery,
  kLowPrecision,
  kQuantize,
  kDequantize,
  kCacheWrite,
  kDynamicShape,
  kGraphInstantiate,
  // Append to preserve every existing INFPROF1 operation code.
  kKernelLaunch,
  kAsyncComplete,
  kChunkComplete,
  kCount,
};

// Collection is off until Start succeeds. A period of 1 records every call.
// Larger periods sample each operation independently on each thread.
Result Start(std::uint32_t sample_period, std::size_t capacity) noexcept;

// Diagnostic mode emits matching ROC-TX ranges for hipprof --hiptx-trace.
// Use Start without markers to measure the native collector's overhead.
Result StartWithDeviceMarkers(std::uint32_t sample_period, std::size_t capacity) noexcept;

// Finish producers before Stop. Stop writes the bounded session as NDJSON.
// After an output error, Stop can retry with another path.
Result Stop(const char* output_path) noexcept;

// Emit a compact binary trace. The diagnostic NDJSON format is still
// available through Stop. Both calls finish and close their output.
Result StopBinary(const char* output_path) noexcept;

// Enable or pause the current session at quiescent workload boundaries.
Result SetEnabled(bool enabled) noexcept;

namespace detail {
extern std::atomic<std::uint64_t> active_session;
}  // namespace detail

class Span {
 public:
  explicit Span(Operation operation, const void* object = nullptr,
                const void* stream = nullptr, std::uint64_t count = 0,
                int rank = -1) noexcept {
    const auto session = detail::active_session.load(std::memory_order_relaxed);
    if (session != 0) {
      Begin(session, operation, object, stream, count, rank);
    }
  }

  ~Span() {
    if (session_ != 0) {
      Finish();
    }
  }

  Span(const Span&) = delete;
  Span& operator=(const Span&) = delete;

  bool active() const noexcept { return session_ != 0; }

  // Operation-specific selection, such as Graph replay or a quantized backend.
  void SetVariant(std::uint32_t variant) noexcept {
    if (session_ != 0) {
      variant_ = variant;
    }
  }

  void SetStatus(int status) noexcept {
    if (session_ != 0) {
      status_ = status;
    }
  }

 private:
  void Begin(std::uint64_t session, Operation operation, const void* object,
             const void* stream, std::uint64_t count, int rank) noexcept;
  void Finish() noexcept;

  std::uint64_t session_ = 0;
  std::uint64_t marker_id_;
  std::uint64_t begin_ns_;
  Operation operation_;
  const void* object_;
  const void* stream_;
  std::uint64_t count_;
  int rank_;
  int status_;
  std::uint32_t variant_;
};

}  // namespace infini::rt::profiling

#endif
