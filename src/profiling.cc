#include <infini/rt/profiling.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <new>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace infini::rt::profiling {

namespace detail {
std::atomic<std::uint64_t> active_session{0};
}  // namespace detail

namespace {

constexpr std::uint32_t kMarkers = 1u << 31;
constexpr std::uint32_t kPeriodMask = kMarkers - 1;

struct Record {
  std::uint64_t begin_ns;
  std::uint64_t end_ns;
  std::uint64_t marker_id;
  std::uint64_t tid;
  std::uint64_t object;
  std::uint64_t stream;
  std::uint64_t count;
  std::uint32_t operation;
  std::int32_t rank;
  std::int32_t status;
  std::uint32_t variant;
};

// Fixed-width, padding-free layout consumed by the offline decoder.
struct BinaryHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t record_bytes;
  std::uint32_t period;
  std::uint32_t flags;
  std::uint64_t pid;
  std::uint64_t selected;
  std::uint64_t written;
  std::uint64_t dropped;
};
static_assert(sizeof(Record) == 72);
static_assert(sizeof(BinaryHeader) == 56);

std::uint64_t ProcessId() noexcept {
#ifdef __linux__
  return getpid();
#else
  return 0;
#endif
}

struct MarkerApi {
  int (*push)(const char*) = nullptr;
  int (*pop)() = nullptr;
};

const MarkerApi& Markers() noexcept {
  static const MarkerApi api = []() -> MarkerApi {
#ifdef __linux__
    // Keep the optional library loaded for the lifetime of its function pointers.
    if (auto* handle = dlopen("libroctx64.so.1", RTLD_NOW | RTLD_LOCAL)) {
      return {reinterpret_cast<decltype(MarkerApi::push)>(dlsym(handle, "roctxRangePushA")),
              reinterpret_cast<decltype(MarkerApi::pop)>(dlsym(handle, "roctxRangePop"))};
    }
#endif
    return {};
  }();
  return api;
}

std::uint64_t HostTimeNs() noexcept {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

std::uint64_t ThreadId() noexcept {
#ifdef __linux__
  thread_local const auto id = static_cast<std::uint64_t>(syscall(SYS_gettid));
  return id;
#else
  return 0;
#endif
}

constexpr std::size_t kRecordsPerBlock = 64;

struct Writer {
  std::atomic<bool> publishing{false};
  std::atomic<bool> alive{true};
  std::uint64_t session = 0;
  std::size_t selected = 0;
  std::size_t block = 0;
  std::size_t position = kRecordsPerBlock;
  std::size_t end = kRecordsPerBlock;
};

struct ThreadWriter {
  Writer* writer = nullptr;
  ~ThreadWriter() {
    if (writer) {
      writer->alive.store(false, std::memory_order_release);
    }
  }
};

struct Collector {
  std::mutex mutex;
  std::uint32_t generation = 0;
  std::uint32_t period = 0;
  bool markers = false;
  bool stopped = false;
  std::size_t stopped_records = 0;
  std::size_t stopped_selected = 0;
  std::uint64_t session = 0;
  std::size_t capacity = 0;
  std::vector<Record> records;
  std::vector<std::size_t> used;
  std::mutex overflow_mutex;
  std::vector<Record> overflow;
  std::vector<std::unique_ptr<Writer>> writers;
  std::atomic<std::size_t> next_block{0};
  std::atomic<std::size_t> registration_failures{0};
  std::atomic<std::uint64_t> next_marker{1};
};

Collector& GetCollector() {
  static Collector collector;
  return collector;
}

Writer* LocalWriter(Collector& collector) noexcept {
  thread_local ThreadWriter local;
  if (!local.writer) {
    try {
      const std::lock_guard<std::mutex> lock(collector.mutex);
      auto slot = std::make_unique<Writer>();
      auto* ptr = slot.get();
      collector.writers.push_back(std::move(slot));
      local.writer = ptr;
    } catch (...) {
      collector.registration_failures.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return local.writer;
}

bool ShouldRecord(std::uint64_t session, Operation operation) noexcept {
  const auto period = static_cast<std::uint32_t>(session) & kPeriodMask;
  if (period == 1) {
    return true;
  }
  thread_local std::uint64_t previous_session = 0;
  thread_local std::array<std::uint32_t, static_cast<std::size_t>(Operation::kCount)> pending{};
  if (session != previous_session) {
    previous_session = session;
    pending.fill(0);
  }
  auto& until_next = pending[static_cast<std::size_t>(operation)];
  if (until_next != 0) {
    --until_next;
    return false;
  }
  until_next = period - 1;
  return true;
}

const char* Name(Operation operation) noexcept {
  switch (operation) {
    case Operation::kGraphLaunch: return "hygon_graph_launch";
    case Operation::kRelu: return "hygon_relu";
    case Operation::kAllReduce: return "hygon_all_reduce";
    case Operation::kAllReduceBatch: return "hygon_all_reduce_batch";
    case Operation::kEventRecord: return "hygon_event_record";
    case Operation::kEventSynchronize: return "hygon_event_synchronize";
    case Operation::kFlashMla: return "hygon_flash_mla";
    case Operation::kMoeRoute: return "hygon_moe_route";
    case Operation::kMtpDraft: return "hygon_mtp_draft";
    case Operation::kMtpVerify: return "hygon_mtp_verify";
    case Operation::kMtpApply: return "hygon_mtp_apply";
    case Operation::kNsa: return "hygon_nsa";
    case Operation::kNsaIndex: return "hygon_nsa_index";
    case Operation::kMambaUpdate: return "hygon_mamba_update";
    case Operation::kStreamWaitEvent: return "hygon_stream_wait_event";
    case Operation::kEventQuery: return "hygon_event_query";
    case Operation::kLowPrecision: return "hygon_low_precision_dispatch";
    case Operation::kQuantize: return "hygon_quantize";
    case Operation::kDequantize: return "hygon_dequantize";
    case Operation::kCacheWrite: return "hygon_cache_write";
    case Operation::kDynamicShape: return "hygon_dynamic_shape";
    case Operation::kGraphInstantiate: return "hygon_graph_instantiate";
    case Operation::kKernelLaunch: return "hygon_kernel_launch";
    case Operation::kAsyncComplete: return "hygon_async_complete";
    case Operation::kChunkComplete: return "hygon_chunk_complete";
    default: return "unknown";
  }
}

Result StartImpl(std::uint32_t sample_period, std::size_t capacity, bool markers) noexcept {
  if (sample_period == 0 || sample_period > kPeriodMask || capacity == 0) {
    return Result::kInvalidArgument;
  }

  auto& collector = GetCollector();
  const std::lock_guard<std::mutex> lock(collector.mutex);
  if (collector.period != 0) {
    return Result::kSessionBusy;
  }
  if (collector.generation == std::numeric_limits<std::uint32_t>::max()) {
    return Result::kInvalidArgument;
  }
  if (markers && (!Markers().push || !Markers().pop)) {
    return Result::kDeviceMarkersUnavailable;
  }
  try {
    if (capacity > collector.records.size()) {
      collector.records.resize(capacity);
    }
    collector.used.assign((capacity - 1) / kRecordsPerBlock + 1, 0);
  } catch (...) {
    return Result::kNoMemory;
  }
  collector.capacity = capacity;
  collector.overflow.clear();
  collector.next_block.store(0, std::memory_order_relaxed);
  collector.registration_failures.store(0, std::memory_order_relaxed);
  collector.period = sample_period;
  collector.markers = markers;
  ++collector.generation;
  const auto session = (static_cast<std::uint64_t>(collector.generation) << 32)
                       | (markers ? kMarkers : 0) | sample_period;
  collector.session = session;
  collector.stopped = false;
  collector.stopped_records = 0;
  collector.stopped_selected = 0;
  detail::active_session.store(session);
  return Result::kSuccess;
}

}  // namespace

void Span::Begin(std::uint64_t session, Operation operation, const void* object,
                 const void* stream, std::uint64_t count, int rank) noexcept {
  if (static_cast<std::size_t>(operation) >= static_cast<std::size_t>(Operation::kCount) ||
      !ShouldRecord(session, operation)) {
    return;
  }
  session_ = session;
  marker_id_ = 0;
  operation_ = operation;
  object_ = object;
  stream_ = stream;
  count_ = count;
  rank_ = rank;
  status_ = -1;
  variant_ = 0;
  if ((session & kMarkers) != 0) {
    const auto id = GetCollector().next_marker.fetch_add(1, std::memory_order_relaxed);
    char label[42];
    std::snprintf(label, sizeof(label), "infini.prof.%llu", static_cast<unsigned long long>(id));
    if (Markers().push(label) >= 0) {
      marker_id_ = id;
    }
  }
  begin_ns_ = HostTimeNs();
}

void Span::Finish() noexcept {
  const auto end = HostTimeNs();
  if (marker_id_ != 0) {
    Markers().pop();
  }
  auto& collector = GetCollector();
  auto* writer = LocalWriter(collector);
  if (!writer) {
    return;
  }
  // A private writer flag orders publication against Stop without a shared
  // read-modify-write for every span. Storage is reserved in blocks.
  writer->publishing.store(true, std::memory_order_seq_cst);
  if (detail::active_session.load(std::memory_order_seq_cst) == session_) {
    if (writer->session != session_) {
      writer->session = session_;
      writer->selected = 0;
      writer->position = kRecordsPerBlock;
      writer->end = kRecordsPerBlock;
    }
    ++writer->selected;
    if (writer->position == writer->end) {
      writer->block = collector.next_block.fetch_add(1, std::memory_order_relaxed);
      if (writer->block < collector.used.size()) {
        writer->position = writer->block * kRecordsPerBlock;
        writer->end = writer->position + std::min(kRecordsPerBlock, collector.capacity - writer->position);
      }
    }
    const Record record{
        begin_ns_, end, marker_id_, ThreadId(), reinterpret_cast<std::uintptr_t>(object_),
        reinterpret_cast<std::uintptr_t>(stream_), count_, static_cast<std::uint32_t>(operation_),
        rank_, status_, variant_};
    if (writer->position < writer->end) {
      collector.records[writer->position++] = record;
      if (writer->position == writer->end) {
        collector.used[writer->block] = writer->end - writer->block * kRecordsPerBlock;
      }
    } else {
      // A small capture can reserve a tail per thread. Spill only when they
      // consume all blocks, allowing the full logical capacity to be used.
      try {
        const std::lock_guard<std::mutex> lock(collector.overflow_mutex);
        if (collector.overflow.size() < collector.capacity) {
          collector.overflow.push_back(record);
        }
      } catch (...) {
        // The selected count still includes this lost record.
      }
    }
  }
  writer->publishing.store(false, std::memory_order_release);
}

Result Start(std::uint32_t sample_period, std::size_t capacity) noexcept {
  return StartImpl(sample_period, capacity, false);
}

Result StartWithDeviceMarkers(std::uint32_t sample_period, std::size_t capacity) noexcept {
  return StartImpl(sample_period, capacity, true);
}

Result SetEnabled(bool enabled) noexcept {
  auto& collector = GetCollector();
  const std::lock_guard<std::mutex> lock(collector.mutex);
  if (collector.period == 0 || collector.stopped) {
    return Result::kNoSession;
  }
  detail::active_session.store(enabled ? collector.session : 0);
  return Result::kSuccess;
}

namespace {

Result StopImpl(const char* output_path, bool binary) noexcept {
  if (output_path == nullptr || *output_path == '\0') {
    return Result::kInvalidArgument;
  }

  auto& collector = GetCollector();
  const std::lock_guard<std::mutex> lock(collector.mutex);
  if (collector.period == 0) {
    return Result::kNoSession;
  }
  if (!collector.stopped) {
    detail::active_session.store(0);
    collector.stopped = true;
    collector.stopped_selected = collector.registration_failures.load(std::memory_order_relaxed);
    for (const auto& writer : collector.writers) {
      while (writer->publishing.load(std::memory_order_seq_cst)) {
        std::this_thread::yield();
      }
      if (writer->session != collector.session) continue;
      collector.stopped_selected += writer->selected;
      if (writer->position < writer->end) {
        collector.used[writer->block] = writer->position - writer->block * kRecordsPerBlock;
      }
    }

    // Compact unused tails only. Full blocks are already in export order.
    // Do it once so a retry after an output failure sees the same snapshot.
    const std::size_t blocks = std::min(collector.next_block.load(std::memory_order_relaxed),
                                        collector.used.size());
    for (std::size_t block = 0; block < blocks; ++block) {
      const auto count = collector.used[block];
      const auto begin = block * kRecordsPerBlock;
      if (count && collector.stopped_records != begin) {
        std::memmove(collector.records.data() + collector.stopped_records,
                     collector.records.data() + begin, count * sizeof(Record));
      }
      collector.stopped_records += count;
    }
    const auto extra = std::min(collector.capacity - collector.stopped_records,
                                collector.overflow.size());
    std::copy_n(collector.overflow.begin(), extra,
                collector.records.begin() + collector.stopped_records);
    collector.stopped_records += extra;
  }
  const std::size_t selected = collector.stopped_selected;
  const std::size_t captured = collector.stopped_records;
  try {
    std::ofstream output(output_path, std::ios::out | std::ios::trunc |
                                      (binary ? std::ios::binary : std::ios::openmode{}));
    if (!output) {
      return Result::kOutputError;
    }
    if (binary) {
      const BinaryHeader header{{'I', 'N', 'F', 'P', 'R', 'O', 'F', '1'}, 1, sizeof(Record),
                                collector.period, collector.markers ? 1u : 0u, ProcessId(),
                                selected, captured, selected - captured};
      output.write(reinterpret_cast<const char*>(&header), sizeof(header));
      output.write(reinterpret_cast<const char*>(collector.records.data()),
                   captured * sizeof(Record));
    } else {
      output << "{\"type\":\"summary\",\"schema\":2,\"sample_period\":" << collector.period
             << ",\"timestamp_source\":\"steady_clock\",\"device_markers\":"
             << (collector.markers ? "true" : "false")
#ifdef __linux__
             << ",\"pid\":" << getpid()
#endif
             << ",\"selected\":" << selected << ",\"written\":" << captured
             << ",\"dropped\":" << (selected - captured) << "}\n";
      for (std::size_t i = 0; i < captured; ++i) {
        const auto& rec = collector.records[i];
        output << "{\"type\":\"" << Name(static_cast<Operation>(rec.operation)) << "\",\"begin_ns\":" << rec.begin_ns
               << ",\"end_ns\":" << rec.end_ns << ",\"marker_id\":" << rec.marker_id
               << ",\"tid\":" << rec.tid << ",\"object\":" << rec.object
               << ",\"stream\":" << rec.stream << ",\"count\":" << rec.count
               << ",\"rank\":" << rec.rank << ",\"variant\":" << rec.variant
               << ",\"status\":" << rec.status << "}\n";
      }
    }
    output.close();
    if (!output) {
      return Result::kOutputError;
    }
  } catch (...) {
    return Result::kOutputError;
  }
  collector.period = 0;
  collector.writers.erase(std::remove_if(collector.writers.begin(), collector.writers.end(),
      [](const auto& writer) { return !writer->alive.load(std::memory_order_acquire); }),
      collector.writers.end());
  return Result::kSuccess;
}

}  // namespace

Result Stop(const char* output_path) noexcept {
  return StopImpl(output_path, false);
}

Result StopBinary(const char* output_path) noexcept {
  return StopImpl(output_path, true);
}

}  // namespace infini::rt::profiling


// C entry points used by opt-in InfiniLM Python instrumentation. Opaque spans
// are begun and ended on the same thread so ROC-TX nesting is preserved.
extern "C" int infini_rt_profile_start(unsigned period, size_t capacity, int markers) {
  namespace prof = infini::rt::profiling;
  return static_cast<int>(markers ? prof::StartWithDeviceMarkers(period, capacity)
                                  : prof::Start(period, capacity));
}

extern "C" int infini_rt_profile_stop_binary(const char* path) {
  return static_cast<int>(infini::rt::profiling::StopBinary(path));
}

extern "C" int infini_rt_profile_set_enabled(int enabled) {
  return static_cast<int>(infini::rt::profiling::SetEnabled(enabled != 0));
}

extern "C" int infini_rt_profile_stop(const char* path) {
  return static_cast<int>(infini::rt::profiling::Stop(path));
}

extern "C" void* infini_rt_profile_begin(const char* phase, std::uint64_t count) {
  namespace prof = infini::rt::profiling;
  if (!phase || prof::detail::active_session.load(std::memory_order_relaxed) == 0) {
    return nullptr;
  }
  using Op = prof::Operation;
  Op op;
  if (std::strcmp(phase, "mtp_draft") == 0) op = Op::kMtpDraft;
  else if (std::strcmp(phase, "mtp_verify") == 0) op = Op::kMtpVerify;
  else if (std::strcmp(phase, "mtp_apply") == 0) op = Op::kMtpApply;
  else if (std::strcmp(phase, "dynamic_shape") == 0) op = Op::kDynamicShape;
  else return nullptr;
  return new (std::nothrow) prof::Span(op, nullptr, nullptr, count);
}

extern "C" void infini_rt_profile_variant(void* handle, std::uint32_t variant) {
  if (auto* span = static_cast<infini::rt::profiling::Span*>(handle)) {
    span->SetVariant(variant);
  }
}

extern "C" void infini_rt_profile_end(void* handle, int status) {
  if (auto* span = static_cast<infini::rt::profiling::Span*>(handle)) {
    span->SetStatus(status);
    delete span;
  }
}
