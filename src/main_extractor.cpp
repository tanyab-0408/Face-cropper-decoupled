#include "utils/Config.h"
#include "utils/Logger.h"
#include "utils/FilePathParser.h"
#include "utils/ThreadSafeQueue.h"
#include "utils/split.h"
#include "rabbitmq/RabbitMQClient.h"
#include "processor/FrameWriter.h"

#include <iostream>
#include <iomanip>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <memory>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>

#ifndef _WIN32
    #include <unistd.h>
    #include <sys/statvfs.h>
#else
    #define popen  _popen
    #define pclose _pclose
#endif

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Globals
// ---------------------------------------------------------------------------
std::atomic<bool> g_shutdown(false);

struct VideoTask {
    VideoMessage message;
    std::string  localPath;   // path ffmpeg reads (may be temp copy or source)
};

std::unique_ptr<ThreadSafeQueue<VideoTask>> g_downloadQueue;
std::unique_ptr<ThreadSafeQueue<VideoTask>> g_ffmpegQueue;

// Two RabbitMQ clients: one consuming from source, one publishing to detector
std::unique_ptr<RabbitMQClient> g_consumer;
std::unique_ptr<RabbitMQClient> g_publisher;

std::unique_ptr<FrameWriter> g_writer;

std::string g_frameDropRoot;
std::string g_tempDownloadPath;
std::string g_downloadMode;
int         g_frameTargetWidth = 1280;
uint64_t    g_minFreeBytes     = 2ULL * 1024 * 1024 * 1024;
std::string g_detectorQueue;   // queue name to publish to after extraction

// ---------------------------------------------------------------------------
// Signal handler
// ---------------------------------------------------------------------------
void signalHandler(int) {
    std::cout << "\n[Extractor] Shutdown signal received." << std::endl;
    g_shutdown = true;
    if (g_consumer)      g_consumer->stop();
    if (g_downloadQueue) g_downloadQueue->shutdown();
    if (g_ffmpegQueue)   g_ffmpegQueue->shutdown();
}

// ---------------------------------------------------------------------------
// Free space check — pause if detector is falling behind
// ---------------------------------------------------------------------------
static uint64_t freeBytes(const std::string& path) {
#ifndef _WIN32
    struct statvfs st{};
    if (statvfs(path.c_str(), &st) == 0)
        return static_cast<uint64_t>(st.f_bavail) * st.f_frsize;
#endif
    return UINT64_MAX;
}

static void waitForFreeSpace() {
    bool warned = false;
    while (!g_shutdown && freeBytes(g_frameDropRoot) < g_minFreeBytes) {
        if (!warned) {
            std::cerr << "[Extractor] Frame drop dir nearly full — pausing for detector..." << std::endl;
            warned = true;
        }
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
}

// ---------------------------------------------------------------------------
// Count the actual .bmp frames written by ffmpeg in videoDir
// ---------------------------------------------------------------------------
static int countFrames(const fs::path& videoDir) {
    int count = 0;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(videoDir, ec)) {
        if (e.path().extension() == ".bmp" &&
            e.path().filename().string().rfind("frame_", 0) == 0)
            ++count;
    }
    return count;
}

// ---------------------------------------------------------------------------
// STAGE 1 (optional): Downloader — copies file from network share to local
// ---------------------------------------------------------------------------
void downloaderWorker(int id) {
    std::cout << "  [Downloader-" << id << "] started\n";
    while (!g_shutdown) {
        auto item = g_downloadQueue->pop();
        if (!item) break;

        VideoTask task = std::move(*item);
        const VideoMessage& msg = task.message;

        fs::path tempDir = fs::path(g_tempDownloadPath)
            / msg.fileInfo->batchNumber
            / msg.fileInfo->serialNumber
            / msg.fileInfo->date
            / msg.videoId
            / msg.fileInfo->hour;

        std::error_code ec;
        fs::create_directories(tempDir, ec);

        fs::path src(msg.filePath);
        if (!fs::exists(src)) {
            std::cerr << "  [Downloader-" << id << "] Not found: " << msg.filePath << "\n";
            g_consumer->ackMessage(msg.deliveryTag);
            continue;
        }

        fs::path dst = tempDir / src.filename();
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            std::cerr << "  [Downloader-" << id << "] Copy failed: " << ec.message() << "\n";
            g_consumer->rejectMessage(msg.deliveryTag, true);
            continue;
        }

        task.localPath = dst.string();
        g_ffmpegQueue->push(std::move(task));
    }
    std::cout << "  [Downloader-" << id << "] stopped\n";
}

// ---------------------------------------------------------------------------
// STAGE 2: FFmpeg worker
//
// Key changes from old design:
//  - NO image2pipe / rawvideo pipe. ffmpeg writes .bmp files directly to disk.
//    This is faster, avoids all pipe buffer issues, and never causes popen errors
//    on large or unusual videos.
//  - NO ffprobe call. If a scale is needed, ffmpeg handles it inline.
//    If the video is unreadable, ffmpeg exits non-zero and we detect zero frames.
//  - ACK immediately after frames are written + metadata published to detector queue.
//  - Publish video metadata to detector RabbitMQ queue instead of .READY sentinel file.
//    Detector subscribes to that queue and picks up work immediately.
// ---------------------------------------------------------------------------
void ffmpegWorker(int id) {
    Logger& logger = Logger::getInstance();
    std::cout << "  [FFmpeg-" << id << "] started\n";

    while (!g_shutdown) {
        auto item = g_ffmpegQueue->pop();
        if (!item) break;

        VideoTask task = std::move(*item);
        const VideoMessage& msg = task.message;

        // waitForFreeSpace();
        // if (g_shutdown) break;

        logger.logState(msg.filePath, FileStatus::PROCESSING, msg.boothCode, 10, "extracting");

        // --- Build the drop directory for this video ---
        fs::path videoDir = g_writer->buildVideoDir(msg);

        // --- Build ffmpeg command ---
        // ffmpeg writes frame_%06d.bmp directly. No pipe, no memory buffer.
        // -vsync 0   : write every frame, no duplicate/drop
        // -q:v 1     : best BMP quality (BMP is lossless anyway, this is a no-op)
        std::ostringstream cmd;
        cmd << "ffmpeg -y -loglevel error -i \"" << task.localPath << "\"";

        // if (g_frameTargetWidth > 0) {
        //     // Scale width to target, keep aspect ratio, force even height.
        //     // If video is already <= target width, ffmpeg keeps original size.
        //     cmd << " -vf \'scale=if(gt(iw," << g_frameTargetWidth
        //         << ")," << g_frameTargetWidth << ",iw):-2'";
        // }

        if (g_frameTargetWidth > 0) {
            // Added \\ before the comma to escape it in the FFmpeg filtergraph
            cmd << " -vf 'scale=min(" << g_frameTargetWidth << "\\,iw):-2'";
        }

        // Set JPEG quality (optional, lower = better quality, 2-31; 2 is high)
        cmd << " -q:v 2";

        // Output pattern: frame_000001.bmp, frame_000002.bmp, ...
        fs::path framePattern = videoDir / "frame_%06d.bmp";
        cmd << " -vsync 0 \"" << framePattern.string() << "\"";

        
        std::cout << "  command:" << cmd.str() << "\n";

        auto t0 = std::chrono::steady_clock::now();
        int ret = std::system(cmd.str().c_str());
        auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();

        // Clean up temp download immediately
        if (g_downloadMode == "network") {
            std::error_code ec;
            fs::remove(task.localPath, ec);
        }

        // Count frames actually written (don't trust ffmpeg return code alone —
        // some containers exit 0 even on partial failure)
        int frameCount = countFrames(videoDir);

        if (ret != 0 || frameCount == 0) {
            std::cerr << "  [FFmpeg-" << id << "] extraction failed"
                      << " rc=" << ret
                      << " frames=" << frameCount
                      << " file=" << msg.filePath << "\n";
            logger.logState(msg.filePath, FileStatus::FAILED, msg.boothCode, 10,
                            "ffmpeg_failed:rc=" + std::to_string(ret));
            std::error_code ec;
            fs::remove_all(videoDir, ec);
            g_consumer->rejectMessage(msg.deliveryTag, true);
            continue;
        }

        // --- Publish metadata to detector queue ---
        // Build the same JSON payload the old .READY file contained.
        // The detector will subscribe to this queue and process immediately.
        std::string readyJson = g_writer->buildReadyJson(msg, frameCount, videoDir);
        bool published = g_publisher->publishMessage(g_detectorQueue, readyJson);

        if (!published) {
            std::cerr << "  [FFmpeg-" << id << "] publish to detector queue failed, rejecting\n";
            logger.logState(msg.filePath, FileStatus::FAILED, msg.boothCode, 50, "publish_failed");
            std::error_code ec;
            fs::remove_all(videoDir, ec);
            g_consumer->rejectMessage(msg.deliveryTag, true);
            continue;
        }

        // ACK source message — extractor is done
        g_consumer->ackMessage(msg.deliveryTag);

        logger.logState(msg.filePath, FileStatus::COMPLETED, msg.boothCode, 100,
                        "frames:" + std::to_string(frameCount));

        std::cout << "  [FFmpeg-" << id << "] done: " << msg.videoId
                  << "  frames=" << frameCount
                  << "  " << elapsedMs << "ms\n";
    }
    std::cout << "  [FFmpeg-" << id << "] stopped\n";
}

// ---------------------------------------------------------------------------
// RabbitMQ source message callback
// ---------------------------------------------------------------------------
bool processMessage(const VideoMessage& msg) {
    if (!fs::exists(msg.filePath)) {
        std::cerr << "[Extractor] File not found, ACKing: " << msg.filePath << "\n";
        g_consumer->ackMessage(msg.deliveryTag);
        return true;
    }

    VideoTask task;
    task.message   = msg;
    task.localPath = msg.filePath;

    if (g_downloadMode == "network")
        g_downloadQueue->push(std::move(task));
    else
        g_ffmpegQueue->push(std::move(task));

    return true;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main() {
    signal(SIGINT,  signalHandler);
    signal(SIGTERM, signalHandler);

    Config& cfg = Config::getInstance();
    cfg.load(".env");

    Logger& logger = Logger::getInstance();
    logger.initialize(cfg.get("LOG_ROOT_PATH", "./logs"));

    // RabbitMQ source (consume)
    std::string host      = cfg.get("RABBITMQ_HOST",             "localhost");
    int         port      = cfg.getInt("RABBITMQ_PORT",           5672);
    std::string vhost     = cfg.get("RABBITMQ_VHOST",            "/");
    std::string username  = cfg.get("RABBITMQ_USERNAME",          "guest");
    std::string password  = cfg.get("RABBITMQ_PASSWORD",          "guest");
    std::string rawQueues = cfg.get("RABBITMQ_QUEUES",            "video_queue");
    int         prefetch  = cfg.getInt("RABBITMQ_PREFETCH_COUNT", 4);

    // RabbitMQ detector queue (publish)
    g_detectorQueue = cfg.get("DETECTOR_QUEUE", "detector_queue");

    // Paths / mode
    g_frameDropRoot    = cfg.get("FRAME_DROP_ROOT",    "./frame_drop");
    g_tempDownloadPath = cfg.get("TEMP_DOWNLOAD_PATH", "/tmp/vp_download");
    g_downloadMode     = cfg.get("DOWNLOAD_MODE",      "local");
    g_frameTargetWidth = cfg.getInt("FRAME_TARGET_WIDTH", 1280);
    g_minFreeBytes     = static_cast<uint64_t>(
                             cfg.getInt("MIN_FREE_SHAREDMEM_MB", 2048)) * 1024ULL * 1024ULL;

    int downloaderThreads = cfg.getInt("DOWNLOADER_THREADS", 2);
    int ffmpegThreads     = cfg.getInt("FFMPEG_THREADS",     4);
    int downloadQCap      = cfg.getInt("DOWNLOAD_QUEUE_CAP", 4);
    int ffmpegQCap        = cfg.getInt("FFMPEG_QUEUE_CAP",   8);

    fs::create_directories(g_frameDropRoot);

    std::cout << "\n=================================================================\n"
              << "  EXTRACTOR\n"
              << "=================================================================\n"
              << "  Source queue      : " << rawQueues         << "\n"
              << "  Detector queue    : " << g_detectorQueue   << "\n"
              << "  Frame drop root   : " << g_frameDropRoot   << "\n"
              << "  Download mode     : " << g_downloadMode    << "\n"
              << "  Target width      : " << g_frameTargetWidth << "\n"
              << "  FFmpeg threads    : " << ffmpegThreads     << "\n"
              << "  Prefetch          : " << prefetch          << "\n"
              << "=================================================================\n\n";

    g_writer = std::make_unique<FrameWriter>(g_frameDropRoot);
    g_downloadQueue = std::make_unique<ThreadSafeQueue<VideoTask>>(downloadQCap);
    g_ffmpegQueue   = std::make_unique<ThreadSafeQueue<VideoTask>>(ffmpegQCap);

    // Connect publisher first (fail fast if RabbitMQ is down)
    g_publisher = std::make_unique<RabbitMQClient>();
    if (!g_publisher->connect(host, port, vhost, username, password)) {
        std::cerr << "  [ERROR] Could not connect publisher to RabbitMQ\n";
        return 1;
    }
    // Declare the detector queue so it exists before we publish to it
    g_publisher->declareQueue(g_detectorQueue);

    // Connect consumer
    g_consumer = std::make_unique<RabbitMQClient>();
    if (!g_consumer->connect(host, port, vhost, username, password)) {
        std::cerr << "  [ERROR] Could not connect consumer to RabbitMQ\n";
        return 1;
    }

    // Worker threads
    std::vector<std::thread> workers;
    if (g_downloadMode == "network") {
        for (int i = 0; i < downloaderThreads; ++i)
            workers.emplace_back(downloaderWorker, i + 1);
    }
    for (int i = 0; i < ffmpegThreads; ++i)
        workers.emplace_back(ffmpegWorker, i + 1);

    g_consumer->setQueue(split(rawQueues, ','));
    g_consumer->setPrefetchCount(prefetch);

    std::cout << "  Waiting for messages...\n\n";
    g_consumer->startConsuming(processMessage);

    g_downloadQueue->shutdown();
    g_ffmpegQueue->shutdown();
    for (auto& t : workers) if (t.joinable()) t.join();

    std::cout << "\n[Extractor] Shutdown complete.\n";
    return 0;
}