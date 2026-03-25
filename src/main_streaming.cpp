#include "utils/Config.h"
#include "utils/Logger.h"
#include "utils/FilePathParser.h"
#include "utils/ThreadSafeQueue.h"
#include "rabbitmq/RabbitMQClient.h"
#include "processor/VideoProcessorTrt.h"
#include "processor/PipelineData.h"
#include "utils/split.h"
#include <iostream>
#include <iomanip>
#include <csignal>
#include <filesystem>
#include <memory>
#include <thread>
#include <vector>
#include <atomic>
#include <map>
#include <mutex>

// Global shutdown flag
std::atomic<bool> g_shutdown(false);

// Global queues with BACKPRESSURE
std::unique_ptr<ThreadSafeQueue<DownloadedVideo>> g_downloadQueue;
std::unique_ptr<ThreadSafeQueue<DownloadedVideo>> g_ffmpegQueue;
std::unique_ptr<ThreadSafeQueue<FrameBatch>> g_detectionQueue;
std::unique_ptr<ThreadSafeQueue<DetectedFacesBatch>> g_saveQueue;

// Global video processor
std::unique_ptr<VideoProcessor> g_processor;
std::unique_ptr<RabbitMQClient> g_client;

// Configuration
// std::string g_tempDir;
std::string g_outputPath;
int g_batchSize = 64;

// Per-video face accumulator (thread-safe)
std::mutex g_faceAccumulatorMutex;
std::map<uint64_t, std::vector<FaceCrop>> g_faceAccumulator;  // deliveryTag -> faces
std::map<uint64_t, int64_t> g_processingTimeAccumulator;      // deliveryTag -> total processing time
std::map<uint64_t, int> g_totalFramesAccumulator;             // deliveryTag -> total frames processed

void signalHandler(int signum) {
    std::cout << "\n=================================================================" << std::endl;
    std::cout << "  Shutdown signal received. Gracefully stopping..." << std::endl;
    std::cout << "=================================================================" << std::endl;
    
    g_shutdown = true;
    
    if (g_client) {
        g_client->stop();
    }
    
    if (g_downloadQueue) g_downloadQueue->shutdown();
    if (g_ffmpegQueue) g_ffmpegQueue->shutdown();
    if (g_detectionQueue) g_detectionQueue->shutdown();
    if (g_saveQueue) g_saveQueue->shutdown();
}

// ============================================================================
// STAGE 1: Download Thread
// ============================================================================
// void downloadWorker(int workerId) {
//     Logger& logger = Logger::getInstance();
    
//     std::cout << "  [Download-" << workerId << "] Thread started" << std::endl;
    
//     while (!g_shutdown) {
//         auto item = g_downloadQueue->pop();
//         if (!item.has_value()) break;
        
//         DownloadedVideo data = item.value();
        
//         std::cout << "\n=================================================================" << std::endl;
//         std::cout << "  STAGE 1: DOWNLOAD [Worker-" << workerId << "]" << std::endl;
//         std::cout << "  Booth: " << data.message.boothCode << " | Camera: " << data.message.camId << std::endl;
//         std::cout << "=================================================================" << std::endl;
        
//         // Log: Downloading
//         logger.logState(data.message.filePath, FileStatus::PROCESSING, data.message.boothCode, 10, "downloading");
//         std::string hour = data.message.fileInfo->startTime.substr(0, 2);
//         std::string date = data.message.fileInfo->date;
//         std::filesystem::path tempOutputDir = std::filesystem::path(g_tempDir) / data.message.boothCode / date / hour;
//         // std::string tempPath = g_processor->downloadToTemp(data.sourceFilePath, g_tempDir);
//         std::string tempPath = g_processor->downloadToTemp(data.sourceFilePath, tempOutputDir.string());

//         if (tempPath == "file not found") {
//             std::cerr << "  [CRITICAL] File does not exist: " << data.sourceFilePath << std::endl;
//             logger.logState(data.message.filePath, FileStatus::FAILED, data.message.boothCode, 0, "source file missing");
//             g_client->ackMessage(data.deliveryTag);
//             continue;
//         }
//         else if (tempPath.empty()) {
//             std::cerr << "  [ERROR] Download failed - requeuing" << std::endl;
//             logger.logState(data.message.filePath, FileStatus::FAILED, data.message.boothCode, 0, "download failed");
//             g_client->rejectMessage(data.deliveryTag, true);
//             continue;
//         }
        
//         data.tempFilePath = tempPath;
//         g_ffmpegQueue->push(std::move(data));
//     }
    
//     std::cout << "  [Download-" << workerId << "] Thread stopped" << std::endl;
// }

// ============================================================================
// STAGE 2: FFmpeg Thread (STREAMING with BACKPRESSURE)
// ============================================================================
void ffmpegWorker(int workerId) {
    Logger& logger = Logger::getInstance();
    
    std::cout << "  [FFmpeg-" << workerId << "] Thread started" << std::endl;
    
    while (!g_shutdown) {
        auto item = g_ffmpegQueue->pop();
        if (!item.has_value()) break;
        
        DownloadedVideo data = item.value();
        
        // std::cout << "\n=================================================================" << std::endl;
        // std::cout << "  STAGE 2: FFMPEG STREAMING [Worker-" << workerId << "]" << std::endl;
        // std::cout << "  Batch size: " << g_batchSize << " frames" << std::endl;
        // std::cout << "=================================================================" << std::endl;
        
        // Log: Extracting
        logger.logState(data.message.filePath, FileStatus::PROCESSING, data.message.boothCode, 30, "extracting");
        
        int batchNumber = 0;
        
        // Stream frames in batches
        bool success = g_processor->extractFramesStreaming(
            data.sourceFilePath,
            data.message,
            [&](std::vector<cv::Mat>& frames, std::vector<int>& frameNumbers, bool isLast) {
                if (frames.empty() && !isLast) return;
                
                FrameBatch batch;
                batch.message = data.message;
                batch.deliveryTag = data.deliveryTag;
                batch.sourceFilePath = data.sourceFilePath;
                batch.frames = std::move(frames);
                batch.frameNumbers = std::move(frameNumbers);
                batch.isLastBatch = isLast;
                batch.batchNumber = batchNumber++;
                
                size_t queueSize = g_detectionQueue->size();
                // std::cout << "     -> Batch " << batch.batchNumber 
                //           << (isLast ? " (LAST)" : "") 
                //           << " -> Detection queue (size: " << queueSize << ")" << std::endl;
                
                // BLOCKS if queue is full (backpressure!)
                g_detectionQueue->push(std::move(batch));
            },
            g_batchSize
        );
        
        if (!success) {
            // std::cerr << "  [ERROR] Streaming failed - requeuing" << std::endl;
            logger.logState(data.message.filePath, FileStatus::FAILED, data.message.boothCode, 30, "extraction failed message rejected");
            // g_processor->deleteWithLogging(data.tempFilePath, "temp");
            g_client->rejectMessage(data.deliveryTag, false);
        }
    }
    
    std::cout << "  [FFmpeg-" << workerId << "] Thread stopped" << std::endl;
}

// ============================================================================
// STAGE 3: Detection Thread (Processes Batches)
// ============================================================================
void detectionWorker(int workerId) {
    Logger& logger = Logger::getInstance();
    
    std::cout << "  [Detection-" << workerId << "] Thread started" << std::endl;
    
    while (!g_shutdown) {
        auto item = g_detectionQueue->pop();
        if (!item.has_value()) break;
        
        FrameBatch batch = item.value();
        
        // std::cout << "\n=================================================================" << std::endl;
        // std::cout << "  STAGE 3: DETECTION [Worker-" << workerId << "] - Batch " << batch.batchNumber;
        // if (batch.isLastBatch) std::cout << " (LAST)";
        // std::cout << std::endl;
        // std::cout << "  Frames: " << batch.frames.size() << std::endl;
        // std::cout << "=================================================================" << std::endl;
        
        // Log: Inferencing (only for first batch)
        if (batch.batchNumber == 0) {
            logger.logState(batch.message.filePath, FileStatus::INFERENCING, batch.message.boothCode, 50, "inferencing");
        }
        
        DetectedFacesBatch result;
        result.message = batch.message;
        result.deliveryTag = batch.deliveryTag;
        result.sourceFilePath = batch.sourceFilePath;
        result.isLastBatch = batch.isLastBatch;
        result.batchNumber = batch.batchNumber;

        if (batch.frames.empty()) {
            if (batch.isLastBatch) {
                // This is just a signal that the video ended perfectly on a batch boundary.
                // Do NOT run detection. Just pass the signal to the Save Queue.
                std::cout << "  [INFO] Batch " << batch.batchNumber << " is empty marker (EOS). Skipping inference." << std::endl;
                
                // Push empty result to trigger ACK in next stage
                g_saveQueue->push(std::move(result));
                continue;
            } else {
                // Empty batch that isn't last? This is weird/error.
                std::cerr << "  [WARN] Received empty intermediate batch. Ignoring." << std::endl;
                continue;
            }
        }
        
        int64_t processingTimeMs;
        double avgFps;
        
        bool success = g_processor->detectFacesInFrames(
            batch.frames,
            batch.frameNumbers,
            batch.message,
            result.faces,
            processingTimeMs,
            avgFps
        );
        
        result.batchProcessingTimeMs = processingTimeMs;
        
        // Accumulate stats for final logging
        {
            std::lock_guard<std::mutex> lock(g_faceAccumulatorMutex);
            g_processingTimeAccumulator[batch.deliveryTag] += processingTimeMs;
            g_totalFramesAccumulator[batch.deliveryTag] += batch.frames.size();
        }
        
        // Free memory immediately
        batch.frames.clear();
        batch.frames.shrink_to_fit();
        batch.frameNumbers.clear();
        batch.frameNumbers.shrink_to_fit();
        
        if (!success) {
            std::cerr << "  [ERROR] Detection failed" << std::endl;
            if (batch.isLastBatch) {
                logger.logState(batch.message.filePath, FileStatus::FAILED, batch.message.boothCode, 50, "detection failed");
                // g_processor->deleteWithLogging(batch.tempFilePath, "temp");
                g_client->rejectMessage(batch.deliveryTag, true);
            }
            continue;
        }
        
        g_saveQueue->push(std::move(result));
    }
    
    std::cout << "  [Detection-" << workerId << "] Thread stopped" << std::endl;
}

// ============================================================================
// STAGE 4: Save Thread (Accumulates Batches, Saves on Last)
// ============================================================================
void saveWorker(int workerId) {
    Logger& logger = Logger::getInstance();
    
    std::cout << "  [Save-" << workerId << "] Thread started" << std::endl;
    
    while (!g_shutdown) {
        auto item = g_saveQueue->pop();
        if (!item.has_value()) break;
        
        DetectedFacesBatch batch = item.value();
        
        // Accumulate faces for this video
        {
            std::lock_guard<std::mutex> lock(g_faceAccumulatorMutex);
            auto& videoFaces = g_faceAccumulator[batch.deliveryTag];
            videoFaces.insert(videoFaces.end(), batch.faces.begin(), batch.faces.end());
        }
        
        // std::cout << "  [Save-" << workerId << "] Batch " << batch.batchNumber 
        //           << ": " << batch.faces.size() << " faces";
        if (batch.isLastBatch) std::cout << " (LAST - saving now)";
        std::cout << std::endl;
        
        // If this is the last batch, save all accumulated faces
        if (batch.isLastBatch) {
            // std::cout << "\n=================================================================" << std::endl;
            // std::cout << "  STAGE 4: SAVE & CLEANUP [Worker-" << workerId << "]" << std::endl;
            // std::cout << "=================================================================" << std::endl;
            
            // Log: Saving
            logger.logState(batch.message.filePath, FileStatus::INFERENCING, batch.message.boothCode, 90, "saving");
            
            // Get accumulated faces and stats
            std::vector<FaceCrop> allFaces;
            int64_t totalProcessingTime = 0;
            int totalFrames = 0;
            {
                std::lock_guard<std::mutex> lock(g_faceAccumulatorMutex);
                allFaces = std::move(g_faceAccumulator[batch.deliveryTag]);
                totalProcessingTime = g_processingTimeAccumulator[batch.deliveryTag];
                totalFrames = g_totalFramesAccumulator[batch.deliveryTag];
                
                // Cleanup
                g_faceAccumulator.erase(batch.deliveryTag);
                g_processingTimeAccumulator.erase(batch.deliveryTag);
                g_totalFramesAccumulator.erase(batch.deliveryTag);
            }
            
            // Calculate average FPS
            double avgFps = (totalProcessingTime > 0 && totalFrames > 0) 
                ? (totalFrames * 1000.0 / totalProcessingTime) : 0.0;
            
            if (!allFaces.empty()) {
                if (!g_processor->saveFacesToDisk(allFaces, batch.message, g_outputPath)) {
                    std::cerr << "  [ERROR] Failed to save faces - requeuing" << std::endl;
                    logger.logState(batch.message.filePath, FileStatus::FAILED, batch.message.boothCode, 90, "save failed");
                    // g_processor->deleteWithLogging(batch.tempFilePath, "temp");
                    g_client->rejectMessage(batch.deliveryTag, true);
                    continue;
                }
                
                // std::cout << "  [OK] Saved " << allFaces.size() << " faces" << std::endl;
                
                // Log: Completed (with stats)
                logger.logState(batch.message.filePath, FileStatus::COMPLETED, batch.message.boothCode, 
                               100, "", totalProcessingTime, avgFps);
            } else {
                // std::cout << "  [INFO] No faces detected in video" << std::endl;
                
                // Log: Completed (no faces, but still with stats)
                logger.logState(batch.message.filePath, FileStatus::COMPLETED, batch.message.boothCode, 
                               100, "no faces detected", totalProcessingTime, avgFps);
            }
            
            // Cleanup
            // g_processor->deleteWithLogging(batch.tempFilePath, "temp");
            // if (batch.message.boothCode !="mso001") {
            // g_processor->deleteWithLogging(batch.sourceFilePath, "source");
            // }
            // ACK
            g_client->ackMessage(batch.deliveryTag);
            
            // std::cout << "  [OK] Message processed and ACKed" << std::endl;
            // std::cout << "-----------------------------------------------------------------" << std::endl;
        }
    }
    
    std::cout << "  [Save-" << workerId << "] Thread stopped" << std::endl;
}

// ============================================================================
// RabbitMQ Callback
// ============================================================================
bool processMessage(const VideoMessage& msg) {
    Logger& logger = Logger::getInstance();
    if (!std::filesystem::exists(msg.filePath)) {
        std::cerr << "File not found: "<< msg.filePath << std::endl;
        logger.logState(msg.filePath, FileStatus::FAILED, msg.boothCode, 0, "source file missing");
        g_client->ackMessage(msg.deliveryTag);
        return true;
    }
    DownloadedVideo data;
    data.message = msg;
    data.deliveryTag = msg.deliveryTag;
    data.sourceFilePath = msg.filePath;
    
    // g_downloadQueue->push(std::move(data));
    // data.tempFilePath = msg.filePath;
    g_ffmpegQueue->push(std::move(data));


    return true;
}

// ============================================================================
// Main
// ============================================================================
int main() {
    signal(SIGINT, signalHandler);
    signal(SIGTERM, signalHandler);
    
    std::cout << "\n=================================================================" << std::endl;
    std::cout << "  STREAMING FACE DETECTION PROCESSOR (Memory Optimized)" << std::endl;
    std::cout << "=================================================================" << std::endl;
    
    Config& config = Config::getInstance();
    config.load(".env");
    
    Logger& logger = Logger::getInstance();
    std::string logPath = config.get("LOG_ROOT_PATH", "./logs");
    logger.initialize(logPath);
    
    // Configuration
    std::string host = config.get("RABBITMQ_HOST", "localhost");
    int port = config.getInt("RABBITMQ_PORT", 5672);
    std::string vhost = config.get("RABBITMQ_VHOST", "/");
    std::string username = config.get("RABBITMQ_USERNAME", "guest");
    std::string password = config.get("RABBITMQ_PASSWORD", "guest");
    // std::string queue = config.get("RABBITMQ_QUEUE", "video_processing_queue");
    std::string rawQueues = config.get("RABBITMQ_QUEUES", "default_queue");
    std::vector<std::string> queueList = split(rawQueues, ',');
    int prefetchCount = config.getInt("RABBITMQ_PREFETCH_COUNT", 50);
    
    // g_tempDir = config.get("TEMP_DOWNLOAD_PATH", "C:/Temp/VideoProcessing");
    g_outputPath = config.get("ROOT_OUTPUT_PATH", "./output");
    g_batchSize = config.getInt("BATCH_SIZE", 64);
    int detectionQueueSize = config.getInt("DETECTION_QUEUE_SIZE", 10);
    int saveQueueSize = config.getInt("SAVE_QUEUE_SIZE", 20);
    int extractionQueueSize = config.getInt("EXTRACTION_QUEUE_SIZE", 2);
    int downloadQueueSize = config.getInt("DOWNLOAD_QUEUE_SIZE", 2);
    
    std::string modelPath = config.get("MODEL_PATH", "./models/yolov8n-face.xml");
    float confThreshold = config.getFloat("CONF_THRESHOLD", 0.3f);
    float iouThreshold = config.getFloat("IOU_THRESHOLD", 0.45f);
    
    // Thread allocation
    unsigned int numCores = std::thread::hardware_concurrency();
    if (numCores == 0) numCores = 4;
    
    // int downloadThreads = std::max(5, (int)(numCores * 0.15));
    int ffmpegThreads = std::max(2, (int)(numCores*0.10));//16
    int detectionThreads = std::max(4, (int)(numCores * 0.20));//32
    int saveThreads = std::max(12, (int)(numCores * 0.15));//12S
    
    std::cout << "\n  Configuration:" << std::endl;
    std::cout << "  ├─ RabbitMQ: " << host << ":" << port << std::endl;
    // std::cout << "  ├─ Queue: " << queueList << " (prefetch: " << prefetchCount << ")" << std::endl;
    std::cout << "  ├─ Queues: [ ";
    for (size_t i = 0; i < queueList.size(); ++i) {
        std::cout << queueList[i] << (i == queueList.size() - 1 ? "" : ", ");
    }
    std::cout << " ] (prefetch: " << prefetchCount << ")" << std::endl;
    std::cout << "  ├─ Batch Size: " << g_batchSize << " frames (~" 
              << (g_batchSize * 1280 * 720 * 3 / (1024.0 * 1024.0)) << " MB)" << std::endl;
    std::cout << "  ├─ Detection Queue: " << detectionQueueSize << " batches max (backpressure)" << std::endl;
    std::cout << "  ├─ Save Queue: " << saveQueueSize << " batches max" << std::endl;
    std::cout << "  ├─ CPU Cores: " << numCores << std::endl;
    // std::cout << "  ├─ Download Threads: " << downloadThreads << std::endl;
    std::cout << "  ├─ FFmpeg Threads: " << ffmpegThreads << " (streaming)" << std::endl;
    std::cout << "  ├─ Detection Threads: " << detectionThreads << std::endl;
    std::cout << "  └─ Save Threads: " << saveThreads << std::endl;
    std::cout << std::endl;
    
    // Create temp directory
    // try {
    //     std::filesystem::create_directories(g_tempDir);
    // } catch (const std::exception& e) {
    //     std::cerr << "  [ERROR] Failed to create temp directory: " << e.what() << std::endl;
    //     return 1;
    // }
    
    // Initialize processor
    try {
        g_processor = std::make_unique<VideoProcessor>(modelPath, confThreshold, iouThreshold);
    } catch (const std::exception& e) {
        std::cerr << "  [ERROR] Failed to initialize processor: " << e.what() << std::endl;
        return 1;
    }
    
    // Initialize queues with backpressure
    g_downloadQueue = std::make_unique<ThreadSafeQueue<DownloadedVideo>>(downloadQueueSize);
    g_ffmpegQueue = std::make_unique<ThreadSafeQueue<DownloadedVideo>>(extractionQueueSize);
    g_detectionQueue = std::make_unique<ThreadSafeQueue<FrameBatch>>(detectionQueueSize);  // BACKPRESSURE
    g_saveQueue = std::make_unique<ThreadSafeQueue<DetectedFacesBatch>>(saveQueueSize);
    
    // Start workers
    std::cout << "-----------------------------------------------------------------" << std::endl;
    std::cout << "  Starting Pipeline Threads..." << std::endl;
    std::cout << "-----------------------------------------------------------------" << std::endl;
    
    std::vector<std::thread> workers;
    
    // for (int i = 0; i < downloadThreads; ++i) {
    //     workers.emplace_back(downloadWorker, i + 1);
    // }
    
    for (int i = 0; i < ffmpegThreads; ++i) {
        workers.emplace_back(ffmpegWorker, i + 1);
    }
    
    for (int i = 0; i < detectionThreads; ++i) {
        workers.emplace_back(detectionWorker, i + 1);
    }
    
    for (int i = 0; i < saveThreads; ++i) {
        workers.emplace_back(saveWorker, i + 1);
    }
    
    std::cout << "  * All worker threads started (" << workers.size() << " total)" << std::endl;
    std::cout << std::endl;
    
    // Connect to RabbitMQ
    std::cout << "-----------------------------------------------------------------" << std::endl;
    std::cout << "  Connecting to RabbitMQ..." << std::endl;
    std::cout << "-----------------------------------------------------------------" << std::endl;
    
    g_client = std::make_unique<RabbitMQClient>();
    
    if (!g_client->connect(host, port, vhost, username, password)) {
        std::cerr << "  [ERROR] Could not connect" << std::endl;
        g_shutdown = true;
        g_downloadQueue->shutdown();
        g_ffmpegQueue->shutdown();
        g_detectionQueue->shutdown();
        g_saveQueue->shutdown();
        for (auto& t : workers) t.join();
        return 1;
    }
    
    g_client->setQueue(queueList);
    g_client->setPrefetchCount(prefetchCount);
    
    std::cout << "\n=================================================================" << std::endl;
    std::cout << "  Waiting for messages..." << std::endl;
    std::cout << "=================================================================" << std::endl;
    std::cout << std::endl;
    
    g_client->startConsuming(processMessage);
    
    // Wait for workers
    std::cout << "\n  Waiting for worker threads to finish..." << std::endl;
    for (auto& t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }
    
    std::cout << "\n=================================================================" << std::endl;
    std::cout << "  Shutdown complete. Goodbye!" << std::endl;
    std::cout << "=================================================================" << std::endl;
    
    return 0;
}
