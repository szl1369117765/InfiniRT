#include <infini/rt/profiling.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
namespace prof = infini::rt::profiling;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check(prof::Result status) {
  require(status == prof::Result::kSuccess, "profiling control failed");
}

void emit(int threads, int count) {
  std::vector<std::thread> workers;
  for (int rank = 0; rank < threads; ++rank) {
    workers.emplace_back([=] {
      for (int i = 0; i < count; ++i) {
        prof::Span scope(prof::Operation::kMoeRoute, nullptr, nullptr, i, rank);
        scope.SetStatus(0);
      }
    });
  }
  for (auto& worker : workers) worker.join();
}

void check_capture(const char* path, std::uint64_t expected, std::uint64_t lost,
                   int events_per_rank) {
  std::ifstream file(path, std::ios::binary);
  std::array<char, 56> header{};
  file.read(header.data(), header.size());
  require(file && std::memcmp(header.data(), "INFPROF1", 8) == 0, "invalid binary header");
  std::array<std::uint64_t, 3> counts{};
  std::memcpy(counts.data(), header.data() + 32, sizeof(counts));
  require(counts[0] == expected + lost && counts[1] == expected && counts[2] == lost,
          "capture counts disagree with producer counts");
  std::array<int, 8> ranks{};
  for (std::uint64_t i = 0; i < expected; ++i) {
    std::array<char, 72> record{};
    file.read(record.data(), record.size());
    require(static_cast<bool>(file), "missing binary record");
    std::int32_t rank;
    std::memcpy(&rank, record.data() + 60, sizeof(rank));
    require(rank >= 0 && rank < static_cast<int>(ranks.size()), "corrupt writer rank");
    ++ranks[rank];
  }
  require(file.peek() == std::char_traits<char>::eof(), "extraneous capture data");
  if (events_per_rank != 0) {
    for (int count : ranks) require(count == events_per_rank, "partial writer block lost data");
  }
}
}  // namespace

int main() {
  const char* path = "collector-test.infprof";
  try {
    check(prof::Start(1, 2048));
    emit(8, 71);
    check(prof::SetEnabled(false));
    emit(8, 19);
    check(prof::SetEnabled(true));
    emit(8, 67);
    require(prof::StopBinary(".") == prof::Result::kOutputError, "output failure was lost");
    require(prof::SetEnabled(true) == prof::Result::kNoSession, "finished capture was rearmed");
    check(prof::StopBinary(path));
    check_capture(path, 8 * (71 + 67), 0, 71 + 67);

    check(prof::Start(2, 128));
    emit(8, 11);
    check(prof::StopBinary(path));
    // Partial blocks cannot reduce the user-visible buffer capacity.
    check_capture(path, 48, 0, 6);
    std::filesystem::remove(path);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
