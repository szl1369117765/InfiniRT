#ifndef INFINI_RT_HYGON_RUNTIME__H_
#define INFINI_RT_HYGON_RUNTIME__H_

#include <utility>

// clang-format off
#include <cuda_runtime.h>
// clang-format on

#include "native/cuda/hygon/device_.h"
#include "native/cuda/runtime_.h"
#include <infini/rt/profiling.h>

namespace infini::rt::runtime {

template <>
struct Runtime<Device::Type::kHygon>
    : GraphRuntime<Runtime<Device::Type::kHygon>,
                   CudaRuntime<Runtime<Device::Type::kHygon>>> {
  using Error = cudaError_t;

  using Stream = cudaStream_t;
  // Callback must not invoke runtime APIs or wait on later stream work.
  static constexpr auto LaunchHostFunc = [](Stream stream, void (*fn)(void*),
                                            void* data) {
    return cudaLaunchHostFunc(stream, fn, data);
  };

  using Graph = cudaGraph_t;

  using GraphExec = cudaGraphExec_t;

  using Event = cudaEvent_t;

  using StreamCaptureMode = cudaStreamCaptureMode;

  static constexpr Device::Type kDeviceType = Device::Type::kHygon;

  static constexpr Error kSuccess = cudaSuccess;

  static constexpr Error kEventNotReady = cudaErrorNotReady;

  static constexpr auto SetDevice = cudaSetDevice;

  static constexpr auto GetDevice = cudaGetDevice;

  static constexpr auto GetDeviceCount = cudaGetDeviceCount;

  static constexpr auto DeviceSynchronize = cudaDeviceSynchronize;

  static constexpr auto Malloc = [](auto&&... args) {
    return cudaMalloc(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MallocHost = [](auto&&... args) {
    return cudaMallocHost(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MallocAsync = [](auto&&... args) {
    return cudaMallocAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto Free = [](auto&&... args) {
    return cudaFree(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto FreeHost = [](auto&&... args) {
    return cudaFreeHost(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto FreeAsync = [](auto&&... args) {
    return cudaFreeAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MemGetInfo = [](auto&&... args) {
    return cudaMemGetInfo(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto Memcpy = cudaMemcpy;

  static constexpr auto MemcpyAsync = cudaMemcpyAsync;

  static constexpr auto kMemcpyHostToHost = cudaMemcpyHostToHost;

  static constexpr auto kMemcpyHostToDevice = cudaMemcpyHostToDevice;

  static constexpr auto kMemcpyDeviceToHost = cudaMemcpyDeviceToHost;

  static constexpr auto kMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;

  static constexpr auto Memset = cudaMemset;

  static constexpr auto MemsetAsync = [](auto&&... args) {
    return cudaMemsetAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamCreate = [](auto&&... args) {
    return cudaStreamCreate(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto DeviceGetStreamPriorityRange = [](auto&&... args) {
    return cudaDeviceGetStreamPriorityRange(
        std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamCreateWithPriority = [](auto&&... args) {
    return cudaStreamCreateWithPriority(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamGetPriority = [](auto&&... args) {
    return cudaStreamGetPriority(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamDestroy = [](auto&&... args) {
    return cudaStreamDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamSynchronize = [](auto&&... args) {
    return cudaStreamSynchronize(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamWaitEvent = [](Stream stream, Event event, unsigned int flags) {
    namespace prof = ::infini::rt::profiling;
    prof::Span span(prof::Operation::kStreamWaitEvent, event, stream);
    const auto status = cudaStreamWaitEvent(stream, event, flags);
    span.SetStatus(static_cast<int>(status));
    return status;
  };

  static constexpr auto EventCreate = [](auto&&... args) {
    return cudaEventCreate(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventCreateWithFlags = [](auto&&... args) {
    return cudaEventCreateWithFlags(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventRecord = [](Event event, Stream stream) {
    namespace prof = ::infini::rt::profiling;
    prof::Span span(prof::Operation::kEventRecord, event, stream);
    const auto status = cudaEventRecord(event, stream);
    span.SetStatus(static_cast<int>(status));
    return status;
  };

  static constexpr auto EventQuery = [](Event event) {
    namespace prof = ::infini::rt::profiling;
    prof::Span span(prof::Operation::kEventQuery, event, nullptr);
    const auto status = cudaEventQuery(event);
    span.SetVariant(status == cudaErrorNotReady ? 1 : 0);
    span.SetStatus(static_cast<int>(status));
    return status;
  };

  static constexpr auto EventSynchronize = [](Event event) {
    namespace prof = ::infini::rt::profiling;
    prof::Span span(prof::Operation::kEventSynchronize, event, nullptr);
    const auto status = cudaEventSynchronize(event);
    span.SetStatus(static_cast<int>(status));
    return status;
  };

  static constexpr auto EventDestroy = [](auto&&... args) {
    return cudaEventDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventElapsedTime = [](auto&&... args) {
    return cudaEventElapsedTime(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto kStreamCaptureModeGlobal = cudaStreamCaptureModeGlobal;

  static constexpr auto kStreamCaptureModeThreadLocal =
      cudaStreamCaptureModeThreadLocal;

  static constexpr auto kStreamCaptureModeRelaxed =
      cudaStreamCaptureModeRelaxed;

  static constexpr auto StreamBeginCapture = [](auto&&... args) {
    return cudaStreamBeginCapture(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamEndCapture = [](auto&&... args) {
    return cudaStreamEndCapture(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto GraphDestroy = [](auto&&... args) {
    return cudaGraphDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto GraphInstantiate = [](GraphExec* graph_exec,
                                              Graph graph) {
    namespace prof = ::infini::rt::profiling;
    prof::Span span(prof::Operation::kGraphInstantiate, graph);
    const auto status = cudaGraphInstantiate(graph_exec, graph);
    span.SetStatus(static_cast<int>(status));
    return status;
  };

  static constexpr auto GraphExecDestroy = [](auto&&... args) {
    return cudaGraphExecDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto GraphLaunch = [](GraphExec graph, Stream stream) {
    namespace prof = ::infini::rt::profiling;
    prof::Span span(prof::Operation::kGraphLaunch, graph, stream);
    const auto status = cudaGraphLaunch(graph, stream);
    span.SetStatus(static_cast<int>(status));
    return status;
  };
};

static_assert(Runtime<Device::Type::kHygon>::Validate());

}  // namespace infini::rt::runtime

#endif
