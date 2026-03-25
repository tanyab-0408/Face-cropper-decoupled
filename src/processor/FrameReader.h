#pragma once

#include <string>
#include <filesystem>
#include <vector>
#include <functional>
#include <atomic>
#include "../utils/json.hpp"

namespace fs = std::filesystem;

struct ReadyVideo {
    uint64_t    deliveryTag   = 0;
    std::string videoId;
    std::string filePath;

    std::string companyCode;
    std::string exhibitionCode;
    std::string boothCode;
    std::string camId;
    int         fps           = 5;
    int         faceSize      = 0;

    std::string date;
    std::string dateCompact;
    std::string startTime;
    std::string hour;

    fs::path    videoDir;
    fs::path    readyPath;
    int         totalFrames   = 0;

    std::vector<fs::path> framePaths;
};

/**
 * FrameReader
 *
 * Polls a root directory for {videoId}.READY sentinel files.
 * The poll() loop NEVER blocks — it uses a non-blocking push so the
 * scan keeps running even when the downstream queue is full.
 */
class FrameReader {
public:
    FrameReader(const std::string& frameDropRoot, int pollIntervalMs = 200);

    /**
     * Blocking poll loop. Calls onReady for each newly discovered .READY file.
     * onReady must return quickly — it should do a non-blocking queue push.
     * Returns when shutdown becomes true.
     */
    void poll(std::function<void(ReadyVideo)> onReady,
              const std::atomic<bool>& shutdown);

    static bool parseReadyFile(const fs::path& readyPath, ReadyVideo& out);

private:
    fs::path root_;
    int      pollMs_;
};