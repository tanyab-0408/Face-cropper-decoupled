#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "../rabbitmq/RabbitMQClient.h"

/**
 * Data structures passed between pipeline stages
 * 
 * Pipeline Flow (STREAMING):
 * RabbitMQ → Download Queue → FFmpeg Queue → Detection Queue (BATCHES) → Save Queue
 */

// Stage 1 → Stage 2: Downloaded video (ready for FFmpeg)
struct DownloadedVideo {
    VideoMessage message;
    uint64_t deliveryTag;
    std::string tempFilePath;
    std::string sourceFilePath;
};

// Stage 2 → Stage 3: Batch of frames (streaming, not whole video)
struct FrameBatch {
    VideoMessage message;
    uint64_t deliveryTag;
    std::string tempFilePath;
    std::string sourceFilePath;
    
    std::vector<cv::Mat> frames;        // Batch of frames (e.g., 64 frames)
    std::vector<int> frameNumbers;      // Frame numbers for each frame
    
    bool isLastBatch;                   // Flag: is this the last batch of the video?
    int batchNumber;                    // Which batch is this (0, 1, 2, ...)
    int totalFramesInVideo;             // Total frames in entire video (for progress)
};

// Stage 3 → Stage 4: Detected faces from a batch
struct DetectedFacesBatch {
    VideoMessage message;
    uint64_t deliveryTag;
    std::string tempFilePath;
    std::string sourceFilePath;
    
    std::vector<FaceCrop> faces;        // Faces detected in this batch
    
    bool isLastBatch;                   // Flag: is this the last batch?
    int batchNumber;
    int64_t batchProcessingTimeMs;      // Time to process this batch
};

// Face crop structure (already defined in VideoProcessor.h)
struct FaceCrop;
