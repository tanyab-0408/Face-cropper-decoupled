#include "FrameReader.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <thread>
#include <chrono>
#include <unordered_map>

using json = nlohmann::json;

FrameReader::FrameReader(const std::string& frameDropRoot, int pollIntervalMs)
    : root_(frameDropRoot), pollMs_(pollIntervalMs)
{}

bool FrameReader::parseReadyFile(const fs::path& readyPath, ReadyVideo& out) {
    try {
        std::ifstream f(readyPath);
        if (!f) {
            std::cerr << "[FrameReader] Cannot open: " << readyPath << std::endl;
            return false;
        }
        json j = json::parse(f);

        out.deliveryTag    = j.value("deliveryTag",    uint64_t(0));
        out.videoId        = j.value("videoId",        std::string{});
        out.filePath       = j.value("filePath",       std::string{});
        out.companyCode    = j.value("companyCode",    std::string{});
        out.exhibitionCode = j.value("exhibitionCode", std::string{});
        out.boothCode      = j.value("boothCode",      std::string{});
        out.camId          = j.value("camId",          std::string{});
        out.fps            = j.value("fps",            5);
        out.faceSize       = j.value("faceSize",       0);
        out.date           = j.value("date",           std::string{});
        out.dateCompact    = j.value("dateCompact",    std::string{});
        out.startTime      = j.value("startTime",      std::string{});
        out.hour           = j.value("hour",           std::string{});
        out.totalFrames    = j.value("totalFrames",    0);

        out.readyPath = readyPath;
        out.videoDir  = readyPath.parent_path();

        if (out.videoId.empty() || out.totalFrames <= 0) {
            std::cerr << "[FrameReader] Malformed .READY: " << readyPath << std::endl;
            return false;
        }

        // Enumerate and sort frame files
        out.framePaths.clear();
        out.framePaths.reserve(static_cast<size_t>(out.totalFrames));
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(out.videoDir, ec)) {
            const auto& p = entry.path();
            if (p.extension() == ".bmp" &&
                p.filename().string().rfind("frame_", 0) == 0) {
                out.framePaths.push_back(p);
            }
        }
        std::sort(out.framePaths.begin(), out.framePaths.end());

        if (static_cast<int>(out.framePaths.size()) != out.totalFrames) {
            std::cerr << "[FrameReader] Frame count mismatch for " << out.videoId
                      << ": expected " << out.totalFrames
                      << " got " << out.framePaths.size() << std::endl;
            // Non-fatal — process what we have
        }

        return true;
    } catch (const std::exception& e) {
        std::cerr << "[FrameReader] parseReadyFile exception: " << e.what() << std::endl;
        return false;
    }
}

void FrameReader::poll(std::function<void(ReadyVideo)> onReady,
                       const std::atomic<bool>& shutdown)
{
    // key = absolute path string of the .READY file
    // value = true once successfully dispatched
    std::unordered_map<std::string, bool> seen;

    while (!shutdown) {
        try {
            for (const auto& entry :
                 fs::recursive_directory_iterator(root_,
                     fs::directory_options::skip_permission_denied))
            {
                if (shutdown) break;

                const fs::path& p = entry.path();
                if (p.extension() != ".READY") continue;

                std::string key = p.string();
                if (seen.count(key)) continue;

                ReadyVideo rv;
                if (!parseReadyFile(p, rv)) {
                    // Mark as seen so we don't spam the log on every scan
                    seen[key] = true;
                    continue;
                }

                // Mark BEFORE calling onReady so we never double-dispatch
                // even if onReady throws.
                seen[key] = true;

                onReady(std::move(rv));
            }
        } catch (const fs::filesystem_error& e) {
            std::cerr << "[FrameReader] scan error: " << e.what() << std::endl;
        }

        // Prune seen entries whose directories no longer exist (already processed).
        // This keeps the map from growing unboundedly over a long run.
        if (seen.size() > 1000) {
            for (auto it = seen.begin(); it != seen.end(); ) {
                fs::path dir = fs::path(it->first).parent_path();
                std::error_code ec;
                if (!fs::exists(dir, ec))
                    it = seen.erase(it);
                else
                    ++it;
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(pollMs_));
    }
}