#include "utils/Config.h"
#include "utils/Logger.h"
#include "utils/ThreadSafeQueue.h"
#include "processor/FrameReader.h"
#include "processor/VideoProcessorTrtBatch.h"
#include "rabbitmq/RabbitMQClient.h"
#include "utils/split.h"
#include <iostream>
#include <iomanip>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <memory>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>

#ifndef _WIN32
    #include <unistd.h>
#endif

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Globals
// ---------------------------------------------------------------------------
std::atomic<bool> g_shutdown(false);

// Poll thread -> detection workers
std::unique_ptr<ThreadSafeQueue<ReadyVideo>> g_detectionQueue;
std::unique_ptr<RabbitMQClient> g_consumer;

// Detection workers -> save workers
struct SaveTask {
    ReadyVideo            video;
    std::vector<FaceCrop> faces;
    int64_t               processingTimeMs     = 0;
    int                   totalFramesProcessed = 0;
    bool                  success              = true;
};
std::unique_ptr<ThreadSafeQueue<SaveTask>> g_saveQueue;

// std::unique_ptr<VideoProcessor> g_processor;
std::vector<std::unique_ptr<VideoProcessor>> g_processors;

std::string g_outputRootPath;
int         g_detectionBatchSize = 32;
int g_defaultFaceSize=50;

// ---------------------------------------------------------------------------
// Signal handler
// ---------------------------------------------------------------------------
void signalHandler(int) {
    std::cout << "\n[Detector] Shutdown signal received." << std::endl;
    g_shutdown = true;
    if (g_consumer)      g_consumer->stop();
    if (g_detectionQueue) g_detectionQueue->shutdown();
    if (g_saveQueue)      g_saveQueue->shutdown();
}


bool processMessage(const VideoMessage& msg) {
    
    if (msg.frameDir.empty()) {
        std::cerr << "[Detector] Missing required fields in message." << std::endl;
        g_consumer->rejectMessage(msg.deliveryTag, false);
        return false;
    }

    // 3. Check if frame directory exists
    if (!fs::exists(msg.frameDir) || !fs::is_directory(msg.frameDir)) {
        std::cerr << "[Detector] Frame directory does not exist: " << msg.frameDir << std::endl;
        g_consumer->ackMessage(msg.deliveryTag); // ACK to avoid redelivery (or NACK if you want to retry)
        return true;
    }

    // 4. Gather all frame file paths (just strings)
    std::vector<fs::path> framePaths;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(msg.frameDir, ec)) {
        if (ec) {
            std::cerr << "[Detector] Error iterating " << msg.frameDir << ": " << ec.message() << std::endl;
            break;
        }
        const auto& p = entry.path();
        std::string ext = p.extension().string();
        // Adjust extension to match your frame format (bmp, jpg, etc.)
        if (ext == ".bmp" || ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
            // Optionally filter by naming pattern, e.g., "frame_"
            // if (p.filename().string().rfind("frame_", 0) == 0)
            framePaths.push_back(p);
        }
    }

    if (framePaths.empty()) {
        std::cerr << "[Detector] No frames found in " << msg.frameDir << std::endl;
        g_consumer->ackMessage(msg.deliveryTag);
        return true;
    }

    // Ensure frames are in correct order (e.g., lexicographically)
    // std::sort(framePaths.begin(), framePaths.end());
    // std::cout << "  File: " << msg.filePath << std::endl;
    // std::cout << "  videoId: " << msg.videoId << std::endl;
    // std::cout << "  companyCode: " << msg.companyCode << std::endl;
    // std::cout << "  exhibitionCode: " << msg.exhibitionCode << std::endl;
    // std::cout << "  boothCode: " << msg.boothCode << std::endl;
    // std::cout << "  hour: " << msg.hour << std::endl;
    // std::cout << "  dateCompact: " << msg.dateCompact << std::endl;
    // std::cout << "  date: " << msg.date << std::endl;
    // std::cout << "  startTime: " << msg.startTime << std::endl;
    // 5. Build ReadyVideo
    ReadyVideo rv;
    rv.filePath        = msg.filePath;      // original source path for logging
    rv.videoDir        = fs::path(msg.frameDir); // <-- ADD: for cleanupVideoDir
    rv.videoId         = msg.videoId;
    rv.companyCode     = msg.companyCode;   // <-- ADD
    rv.exhibitionCode  = msg.exhibitionCode;// <-- ADD
    rv.boothCode       = msg.boothCode;
    rv.camId           = msg.camId;         // <-- ADD
    rv.faceSize        = (msg.faceSize > 0) ? msg.faceSize : g_defaultFaceSize;
    rv.fps             = msg.fps;
    rv.hour            = msg.hour;  // <-- ADD
    rv.date            = msg.date;
    rv.dateCompact     = msg.dateCompact; // <-- ADD
    rv.startTime       = msg.startTime;
    rv.totalFrames     = static_cast<int>(framePaths.size());
    rv.framePaths      = std::move(framePaths);
    rv.deliveryTag     = msg.deliveryTag;
    // Other fields like companyCode, exhibitionCode, camId, hour, dateCompact can be set if needed

    // 6. Push to detection queue (blocks if full)
    g_detectionQueue->push(std::move(rv));

    // 7. Acknowledge the message
    // g_consumer->ackMessage(msg.deliveryTag);
    return true;
}


// ---------------------------------------------------------------------------
// Compute UTC epoch timestamp for a given frame number
// ---------------------------------------------------------------------------
static double frameTimestamp(const ReadyVideo& v, int frameNumber) {
    if (v.dateCompact.size() < 8) return 0.0;
    std::tm tm{};
    try {
        tm.tm_year = std::stoi(v.dateCompact.substr(0, 4)) - 1900;
        tm.tm_mon  = std::stoi(v.dateCompact.substr(4, 2)) - 1;
        tm.tm_mday = std::stoi(v.dateCompact.substr(6, 2));
    } catch (...) { return 0.0; }

    int hh = 0, mm = 0, ss = 0;
    sscanf(v.startTime.c_str(), "%d:%d:%d", &hh, &mm, &ss);
    tm.tm_hour = hh;
    tm.tm_min  = mm;
    tm.tm_sec  = ss;

#ifdef _WIN32
    std::time_t base = _mkgmtime(&tm);
#else
    std::time_t base = timegm(&tm);
#endif

    int fps = (v.fps > 0) ? v.fps : 5;
    return static_cast<double>(base) + static_cast<double>(frameNumber - 1) / fps;
}

// ---------------------------------------------------------------------------
// imread with retry
// Handles the edge case where the OS hasn't fully flushed a frame file
// to disk by the time the detector opens it, even after .READY appears.
// ---------------------------------------------------------------------------
static cv::Mat readFrameWithRetry(const fs::path& path, int maxAttempts = 5) {
    cv::Mat img;
    for (int attempt = 0; attempt < maxAttempts; ++attempt) {
        img = cv::imread(path.string(), cv::IMREAD_COLOR);
        if (!img.empty()) return img;
        std::this_thread::sleep_for(std::chrono::milliseconds(20 * (attempt + 1)));
    }
    return img;
}

// ---------------------------------------------------------------------------
// Remove only .bmp frames from a video directory, leave other files alone.
// Then try to remove the directory itself (succeeds if empty).
// ---------------------------------------------------------------------------
static void cleanupVideoDir(const fs::path& videoDir) {
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(videoDir, ec)) {
        if (entry.path().extension() == ".bmp")
            fs::remove(entry.path(), ec);
    }
    fs::remove(videoDir, ec);  // only removes if now empty
}

// ---------------------------------------------------------------------------
// STAGE 1: Detection worker
// ---------------------------------------------------------------------------
void detectionWorker(int id) {
    Logger& logger = Logger::getInstance();
    std::cout << "  [Detector-" << id << "] started" << std::endl;
    VideoProcessor* processor = g_processors[id-1].get();

    while (!g_shutdown) {
        auto item = g_detectionQueue->pop();
        if (!item) break;

        ReadyVideo video = std::move(*item);

        logger.logState(video.filePath, FileStatus::INFERENCING,
                        video.boothCode, 50, "inferencing");

        SaveTask task;
        task.video   = video;
        task.success = true;

        const int totalFrames = static_cast<int>(video.framePaths.size());

        for (int batchStart = 0; batchStart < totalFrames && !g_shutdown; ) {
            int batchEnd = std::min(batchStart + g_detectionBatchSize, totalFrames);

            std::vector<cv::Mat>  frames;
            std::vector<int>      frameNumbers;
            std::vector<double>   timestamps;
            frames.reserve(static_cast<size_t>(batchEnd - batchStart));
            frameNumbers.reserve(static_cast<size_t>(batchEnd - batchStart));
            timestamps.reserve(static_cast<size_t>(batchEnd - batchStart));

            bool loadOk = true;
            for (int fi = batchStart; fi < batchEnd; ++fi) {
                cv::Mat img = readFrameWithRetry(video.framePaths[fi]);
                if (img.empty()) {
                    std::cerr << "  [Detector-" << id << "] imread failed after retries: "
                              << video.framePaths[fi] << std::endl;
                    loadOk = false;
                    break;
                }
                int frameNum = fi + 1;
                frames.push_back(std::move(img));
                frameNumbers.push_back(frameNum);
                timestamps.push_back(frameTimestamp(video, frameNum));
            }

            if (!loadOk) {
                task.success = false;
                break;
            }

            int64_t batchMs = 0;
            bool ok = processor->detectFacesBatch(
                frames, frameNumbers, timestamps,
                video.faceSize, task.faces, batchMs);

            if (!ok) {
                std::cerr << "  [Detector-" << id << "] inference failed"
                          << " batch=" << batchStart
                          << " video=" << video.videoId
                          << " frames=" << frames.size() << std::endl;
                task.success = false;
                break;
            }

            task.processingTimeMs     += batchMs;
            task.totalFramesProcessed += static_cast<int>(frames.size());
            batchStart = batchEnd;
        }

        g_saveQueue->push(std::move(task));
    }

    std::cout << "  [Detector-" << id << "] stopped" << std::endl;
}

// ---------------------------------------------------------------------------
// STAGE 2: Save worker
// ---------------------------------------------------------------------------
void saveWorker(int id) {
    Logger& logger = Logger::getInstance();
    std::cout << "  [Save-" << id << "] started" << std::endl;
    VideoProcessor* processor = g_processors[id-1].get();

    while (!g_shutdown) {
        auto item = g_saveQueue->pop();
        if (!item) break;

        SaveTask task = std::move(*item);
        const ReadyVideo& v = task.video;

        if (!task.success) {
            logger.logState(v.filePath, FileStatus::FAILED, v.boothCode, 0, "detection_failed");
            cleanupVideoDir(v.videoDir);
            g_consumer->rejectMessage(v.deliveryTag, true);
            continue;
        }

        // {outputRoot}/{boothCode}/{date}/{hour}/
        fs::path outDir = fs::path(g_outputRootPath)
            / v.boothCode
            / v.date
            / v.hour;

        std::error_code ec;
        fs::create_directories(outDir, ec);
        if (ec) {
            std::cerr << "  [Save-" << id << "] mkdir failed: " << ec.message() << std::endl;
            logger.logState(v.filePath, FileStatus::FAILED, v.boothCode, 90, "mkdir_failed");
            cleanupVideoDir(v.videoDir);
            g_consumer->rejectMessage(v.deliveryTag, true);
            continue;
        }

        bool saveOk = true;
        for (const auto& face : task.faces) {
            std::string fname = processor->generateFilename(
                v.companyCode, v.exhibitionCode, v.boothCode,
                v.videoId, v.camId, v.faceSize,
                face.faceNumber, face.timestamp);

            fs::path outPath = outDir / fname;
            try {
                if (!cv::imwrite(outPath.string(), face.faceImage)) {
                    std::cerr << "  [Save-" << id << "] imwrite failed: " << outPath << std::endl;
                    saveOk = false;
                    break;
                }
            } catch (const std::exception& e) {
                std::cerr << "  [Save-" << id << "] imwrite exception: " << e.what() << std::endl;
                saveOk = false;
                break;
            }
        }

        if (!saveOk) {
            logger.logState(v.filePath, FileStatus::FAILED, v.boothCode, 90, "save_failed");
            cleanupVideoDir(v.videoDir);
            g_consumer->rejectMessage(v.deliveryTag, true);
            continue;
        }

        double avgFps = (task.processingTimeMs > 0 && task.totalFramesProcessed > 0)
            ? (task.totalFramesProcessed * 1000.0 / task.processingTimeMs) : 0.0;

        logger.logState(v.filePath, FileStatus::COMPLETED, v.boothCode, 100,
                        "faces:" + std::to_string(task.faces.size()) +
                        "|frames:" + std::to_string(task.totalFramesProcessed),
                        task.processingTimeMs, avgFps);

        cleanupVideoDir(v.videoDir);

        std::cout << "  [Save-" << id << "] done: " << v.videoId
                  << "  faces=" << task.faces.size()
                  << "  frames=" << task.totalFramesProcessed
                  << "  " << task.processingTimeMs << "ms"
                  << "  fps=" << std::fixed << std::setprecision(1) << avgFps
                  << std::endl;
        g_consumer->ackMessage(v.deliveryTag);
    }

    std::cout << "  [Save-" << id << "] stopped" << std::endl;
    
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

    std::string frameDropRoot  = cfg.get("FRAME_DROP_ROOT",        "./frame_drop");
    g_outputRootPath           = cfg.get("ROOT_OUTPUT_PATH",        "./output");
    std::string modelPath      = cfg.get("MODEL_PATH",              "./models/yolov8n-face.engine");

    float confThreshold        = cfg.getFloat("CONF_THRESHOLD",     0.35f);
    float iouThreshold         = cfg.getFloat("IOU_THRESHOLD",      0.45f);
    g_detectionBatchSize       = cfg.getInt("DETECTION_BATCH_SIZE", 32);

    int detectorThreads        = cfg.getInt("DETECTOR_THREADS",     2);
    int saveThreads            = cfg.getInt("SAVE_THREADS",         6);

    // IMPORTANT: queue caps must be large enough to not block the poll thread.
    // The poll thread uses blocking push() — if detectionQCap is too small
    // and detector workers are all busy, push() stalls and no new .READY files
    // are scanned. Set this to at least 2x detectorThreads.
    int detectionQCap          = cfg.getInt("DETECTION_QUEUE_CAP",  16);
    int saveQCap               = cfg.getInt("SAVE_QUEUE_CAP",       32);

    std::string host      = cfg.get("RABBITMQ_HOST",             "localhost");
    int         port      = cfg.getInt("RABBITMQ_PORT",           5672);
    std::string vhost     = cfg.get("RABBITMQ_VHOST",            "/");
    std::string username  = cfg.get("RABBITMQ_USERNAME",          "guest");
    std::string password  = cfg.get("RABBITMQ_PASSWORD",          "guest");
    std::string detectorqueue = cfg.get("DETECTOR_QUEUE",            "video_queue");
    int         prefetch  = cfg.getInt("RABBITMQ_PREFETCH_COUNT", 4);

    fs::create_directories(g_outputRootPath);
    fs::create_directories(frameDropRoot);

    std::cout << "\n=================================================================\n"
              << "  DETECTOR\n"
              << "=================================================================\n"
              << "  Frame drop root   : " << frameDropRoot        << "\n"
              << "  Output root       : " << g_outputRootPath     << "\n"
              << "  Model             : " << modelPath            << "\n"
              << "  Conf / IOU        : " << confThreshold
                                          << " / " << iouThreshold << "\n"
              << "  Batch size        : " << g_detectionBatchSize << "\n"
              << "  Detector threads  : " << detectorThreads      << "\n"
              << "  Save threads      : " << saveThreads          << "\n"
              << "  Detection Q cap   : " << detectionQCap        << "\n"
              << "  Save Q cap        : " << saveQCap             << "\n"
              << "=================================================================\n\n";

    try {
        // g_processor = std::make_unique<VideoProcessor>(
        //     modelPath, confThreshold, iouThreshold);
        for (int i=0; i<detectorThreads; ++i) {
            g_processors.push_back(std::make_unique<VideoProcessor>(
                modelPath, confThreshold, iouThreshold));
        }
    } catch (const std::exception& e) {
        std::cerr << "[Detector] Failed to load model: " << e.what() << std::endl;
        return 1;
    }

    g_detectionQueue = std::make_unique<ThreadSafeQueue<ReadyVideo>>(detectionQCap);
    g_saveQueue      = std::make_unique<ThreadSafeQueue<SaveTask>>(saveQCap);

    

    // Connect consumer
    g_consumer = std::make_unique<RabbitMQClient>();
    if (!g_consumer->connect(host, port, vhost, username, password)) {
        std::cerr << "  [ERROR] Could not connect consumer to RabbitMQ\n";
        return 1;
    }

    std::vector<std::thread> workers;
    for (int i = 0; i < detectorThreads; ++i)
        workers.emplace_back(detectionWorker, i + 1);
    for (int i = 0; i < saveThreads; ++i)
        workers.emplace_back(saveWorker, i + 1);

    g_consumer->setQueue(split(detectorqueue, ','));
    g_consumer->setPrefetchCount(prefetch);

    std::cout << "  Waiting for messages...\n\n";
    g_consumer->startConsuming(processMessage);

    

    // Poll thread feeds g_detectionQueue.
    // NOTE: onReady calls g_detectionQueue->push() which blocks when the queue
    // is full. This is intentional backpressure — the poll thread waits until
    // a detector picks up work. With detectionQCap=16 and 2 detector threads
    // this gives plenty of runway without the poll thread ever appearing "stuck".
    // FrameReader reader(frameDropRoot, pollIntervalMs);
    // std::thread pollThread([&]() {
    //     reader.poll([](ReadyVideo rv) {
    //         if (!g_shutdown)
    //             g_detectionQueue->push(std::move(rv));
    //     }, g_shutdown);
    //     g_detectionQueue->shutdown();
    // });

    // std::cout << "  Polling for .READY files in: " << frameDropRoot << "\n\n";

    // pollThread.join();

    g_saveQueue->shutdown();
    for (auto& t : workers)
        if (t.joinable()) t.join();

    std::cout << "\n[Detector] Shutdown complete.\n";
    return 0;
}