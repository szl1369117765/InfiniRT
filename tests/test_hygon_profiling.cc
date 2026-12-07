#include <infini/rt.h>
#include <infini/rt/profiling.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace runtime = infini::rt::runtime;
namespace profiling = infini::rt::profiling;

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void Check(runtime::Error result, const char* message) {
  Require(result == runtime::kSuccess, message);
}

void CheckTrace(const std::filesystem::path& path, std::size_t selected,
                std::size_t written, std::size_t dropped) {
  std::ifstream trace(path);
  std::string line;
  Require(static_cast<bool>(std::getline(trace, line)), "Trace header is missing.");
  Require(line.find("\"selected\":" + std::to_string(selected) + ",") != std::string::npos,
          "Incorrect number of selected calls.");
  Require(line.find("\"written\":" + std::to_string(written) + ",") != std::string::npos,
          "Incorrect number of written calls.");
  Require(line.find("\"dropped\":" + std::to_string(dropped) + "}") != std::string::npos,
          "Incorrect number of dropped calls.");
  std::size_t count = 0;
  while (std::getline(trace, line)) {
    Require(line.find("\"type\":\"hygon_graph_launch\"") != std::string::npos &&
                line.find("\"status\":0}") != std::string::npos,
            "Invalid Hygon launch record.");
    ++count;
  }
  Require(count == written, "Unexpected number of launch records.");
}

}  // namespace

int main() {
  try {
    infini::rt::set_runtime_device_type(infini::rt::Device::Type::kHygon);
    int devices = 0;
    Check(runtime::GetDeviceCount(&devices), "Query Hygon devices.");
    if (devices == 0) {
      std::cout << "Skipping Hygon profiling test, no device is available.\n";
      return 0;
    }
    Check(runtime::SetDevice(0), "Select Hygon device.");

    runtime::Stream stream = nullptr;
    runtime::Graph graph = nullptr;
    runtime::GraphExec executable = nullptr;
    void* dst = nullptr;
    Check(runtime::Malloc(&dst, sizeof(std::uint32_t)), "Allocate graph buffer.");
    Check(runtime::StreamCreate(&stream), "Create graph stream.");
    Check(runtime::StreamBeginCapture(stream, runtime::StreamCaptureMode::kStreamCaptureModeRelaxed),
          "Begin graph capture.");
    Check(runtime::MemsetAsync(dst, 0x2a, sizeof(std::uint32_t), stream), "Capture graph operation.");
    Check(runtime::StreamEndCapture(stream, &graph), "End graph capture.");
    Check(runtime::GraphInstantiate(&executable, graph), "Instantiate graph.");

    const auto replay = [&]() {
      for (int i = 0; i < 9; ++i) {
        Check(runtime::GraphLaunch(executable, stream), "Launch graph.");
      }
      Check(runtime::StreamSynchronize(stream), "Synchronize replay stream.");
      std::uint32_t value = 0;
      Check(runtime::Memcpy(&value, dst, sizeof(value), runtime::kMemcpyDeviceToHost),
            "Read graph output.");
      Require(value == 0x2a2a2a2a, "Invalid device output after replay.");
    };

    const char* path = "hygon_profiling_test.ndjson";
    Require(profiling::Stop(path) == profiling::Result::kNoSession, "Capture should start disabled.");
    replay();
    Require(profiling::Start(0, 16) == profiling::Result::kInvalidArgument, "Reject a zero period.");
    Require(profiling::Start(1, 16) == profiling::Result::kSuccess, "Start full collection.");
    replay();
    Require(profiling::Start(2, 16) == profiling::Result::kSessionBusy, "Reject a second session.");
    Require(profiling::Stop(path) == profiling::Result::kSuccess, "Export full collection.");
    CheckTrace(path, 9, 9, 0);

    Require(profiling::Start(2, 16) == profiling::Result::kSuccess, "Start sampled collection.");
    replay();
    Require(profiling::Stop(".") == profiling::Result::kOutputError, "Detect output error.");
    Require(profiling::Stop(path) == profiling::Result::kSuccess, "Retry sampled export.");
    CheckTrace(path, 5, 5, 0);

    Require(profiling::Start(1, 4) == profiling::Result::kSuccess, "Start bounded collection.");
    replay();
    Require(profiling::Stop(path) == profiling::Result::kSuccess, "Export bounded collection.");
    CheckTrace(path, 9, 4, 5);
    std::filesystem::remove(path);

    Check(runtime::GraphExecDestroy(executable), "Destroy graph executable.");
    Check(runtime::GraphDestroy(graph), "Destroy graph.");
    Check(runtime::Free(dst), "Free graph buffer.");
    Check(runtime::StreamDestroy(stream), "Destroy graph stream.");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
