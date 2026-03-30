#pragma once

#include <string>
#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include "../rabbitmq/RabbitMQClient.h"
#include <future>

/**
 * VideoProcessor - Processes videos with face detection
 * 
 * Key Features:
 * - FFmpeg streaming (no full video in RAM)
 * - Memory buffering (atomic safety - no partial files)
 * - Model caching (load once, use many times)
 * - Error handling (GPU failures, FFmpeg errors)
 * 
 * C++ Concepts:
 * - RAII: Model loaded in constructor, cleaned in destructor
 * - std::vector: Dynamic array for buffering
 * - std::unique_ptr: Smart pointer for automatic memory management
 * - try-catch: Exception handling
 */

// Structure to hold a detected face in memory
struct FaceCrop {
    cv::Mat image;          // The cropped face image
    int frameNumber;        // Which frame it came from
    float confidence;       // Detection confidence
    cv::Rect boundingBox;   // Original bounding box
    int faceNumber;         // Cropped Face Number
    double timestamp;
};

// Detection result from YOLO
struct Detection {
    float x1, y1, x2, y2;
    float confidence;
};

// Preprocessing result
struct PreprocessingResult {
    ov::Tensor tensor;
    float dw;
    float dh;
    float scale;
    cv::Size original_size;
};

// // 1. Define the Result of Preprocessing (Must be before AsyncContext)
// struct PreprocessingResult {
//     ov::Tensor tensor;
//     float scaleX;
//     float scaleY;
//     int padX;
//     int padY;
// };

// Stores the data needed to process the frame AFTER inference finishes
struct AsyncContext {
    cv::Mat originalFrame;      // We need the raw image to crop faces later
    int frameNumber;            // To label the saved files correctly
    PreprocessingResult preprocInfo;  // Scaling factors needed for postprocess()
    double timestamp;
};

class VideoProcessor {
public:
    /**
     * Constructor - Loads and compiles the model ONCE
     */
    VideoProcessor(
        const std::string& modelPath,
        float confThreshold = 0.3f,
        float iouThreshold = 0.45f
    );
    
    /**
     * Process a video file
     * Returns true if successful, false if should requeue
     */
    // bool processVideo(const VideoMessage& msg, const std::string& outputRootPath);
    
    /**
     * Download video from network drive to local temp folder
     * Returns temp file path on success, empty string on failure
     */
    std::string downloadToTemp(const std::string& sourcePath, const std::string& tempDir);
    
    /**
     * Process video and return detected faces (for async pipeline)
     * Returns face buffer and processing stats
     */
    // bool processVideoAsync(
    //     const std::string& videoPath,
    //     const VideoMessage& msg,
    //     std::vector<FaceCrop>& faceBuffer,
    //     int64_t& processingTimeMs,
    //     double& avgFps
    // );
    
    /**
     * Extract frames in batches (streaming mode for memory efficiency)
     * Calls callback for each batch of frames
     */
    bool extractFramesStreaming(
        const std::string& videoPath,
        const VideoMessage& msg,
        std::function<void(std::vector<cv::Mat>&, std::vector<int>&, std::vector<double>&, bool)> batchCallback,
        int batchSize = 64
    );
    
    /**
     * Detect faces in pre-extracted frames (Stage 3)
     * Returns detected faces ready for saving
     */
    bool detectFacesInFrames(
        const std::vector<cv::Mat>& frames,
        const std::vector<int>& frameNumbers,
        std::vector<double> timestamps,
        const VideoMessage& msg,
        std::vector<FaceCrop>& faceBuffer,
        int64_t& processingTimeMs,
        double& avgFps,
        int64_t& droppedFaces
    );

    /**
     * Save all buffered faces to disk atomically
     * Only called if entire video processed successfully
     */
    bool saveFacesToDisk(
        const std::vector<FaceCrop>& faceBuffer,
        const VideoMessage& msg,
        const std::string& outputRootPath
    );
    
    /**
     * Delete file with error logging (doesn't throw)
     */
    bool deleteWithLogging(const std::string& filePath, const std::string& label);
    bool moveWithLogging(const std::string& filePath, const std::string& backupPath, const std::string& outputPath);

private:
    // === Model & Configuration ===
    ov::Core core_;
    ov::CompiledModel compiled_model_;
    // ov::InferRequest infer_request_;
    std::vector<ov::InferRequest> infer_requests_;
    int current_request_id_ = 0;
    std::vector<AsyncContext> contexts_;
    
    int video_width_;
    int video_height_;
    float conf_threshold_;
    float iou_threshold_;
    
    const int MODEL_WIDTH = 640;
    const int MODEL_HEIGHT = 640;
    
    // === Processing Pipeline ===
    
    /**
     * Stream frames from video using FFmpeg
     * Returns false if FFmpeg fails
     */
    // bool streamFrames(
    //     const std::string& filePath,
    //     std::vector<FaceCrop>& faceBuffer,
    //     const VideoMessage& msg
    // );

    bool getVideoDimensions(const std::string& filePath, int& width, int& height);
    
    /**
     * Process a single frame
     * Detects faces and adds to buffer
     */
    void processFrame(
        const cv::Mat& frame,
        int frameNumber,
        std::vector<FaceCrop>& faceBuffer
    );
    
    /**
     * Generate output filename
     * Format: {company}_{exhibition}_{booth}_{timestamp}_{videoid}_{camid}_{facesize}_{count}.jpg
     * Timestamp includes frame-specific milliseconds based on FPS
     */
    std::string generateFilename(
        const VideoMessage& msg,
        int faceCount,
        double timestamp
    );
    
    /**
     * Delete the source .dav file after successful processing
     */
    bool deleteSourceFile(const std::string& filePath);
    
    bool saveBatch(const std::vector<FaceCrop>& faces, size_t start, size_t end, const std::filesystem::path& dir, const VideoMessage& msg);
    
    // === YOLO Processing ===
    
    PreprocessingResult preprocess(const cv::Mat& image);
    
    std::vector<Detection> postprocess(
        const ov::Tensor& output_tensor,
        const PreprocessingResult& preproc_result
    );
    
    void nms(std::vector<Detection>& detections, float iou_threshold);

    void processAsyncResults(ov::InferRequest& request, const AsyncContext& context, 
        std::vector<FaceCrop>& faceBuffer, int faceSizeCutoff, int& droppedFaceCount);
};
