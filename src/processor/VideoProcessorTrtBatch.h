#pragma once

#include <string>
#include <vector>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <functional>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// TensorRT logger — suppress INFO, show WARNINGS+
// ---------------------------------------------------------------------------
class TRTLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cout << "[TRT] " << msg << std::endl;
    }
};

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------
struct FaceCrop {
    int       frameNumber;
    float     confidence;
    cv::Rect  box;
    cv::Mat   faceImage;
    int       faceNumber;
    double    timestamp;    // Unix epoch seconds (for filename generation)
};

struct Detection {
    float x1, y1, x2, y2, confidence;
};

struct PreprocessingResult {
    cv::Size  original_size;
};

// ---------------------------------------------------------------------------
// Per-frame preprocess result stored by the thread pool
// ---------------------------------------------------------------------------
struct PreparedFrame {
    int                 original_idx;   // index in the input batch
    PreprocessingResult preproc;
    // data is written directly into the pinned h_inputs_ slot — no copy needed
};

// ---------------------------------------------------------------------------
// VideoProcessor  (detector-side only)
//
// Responsibilities:
//   - Load TRT engine once in constructor
//   - detectFacesInBatch(): run inference on a vector of cv::Mat frames
//   - generateFilename():   produce the output .jpg filename
//
// Threading:
//   - A configurable pool of CPU threads handles preprocessing (letterbox +
//     normalize + HWC→CHW) in parallel while the GPU runs the previous batch.
//     Set preprocessThreads to 1 to restore single-threaded behaviour.
// ---------------------------------------------------------------------------
class VideoProcessor {
public:
    VideoProcessor(
        const std::string& modelPath,
        float confThreshold   = 0.3f,
        float iouThreshold    = 0.45f,
        int   preprocessThreads = 4   // ← new: CPU preprocess parallelism
    );
    ~VideoProcessor();

    /**
     * Run TRT inference on a batch of frames.
     * Thread-safe: each VideoProcessor owns its own GPU buffers.
     */
    void preprocessBatch(const std::vector<cv::Mat>& frames,
                         float* dst,
                         std::vector<PreprocessingResult>& results);
    void postprocessBatch(const float* output,
                          const std::vector<PreprocessingResult>& preproc,
                          const std::vector<cv::Mat>& orig_frames,
                          const std::vector<int>& frame_numbers,
                          const std::vector<double>& timestamps,
                          int batch_size,
                          int faceSizeCutoff,
                          std::vector<FaceCrop>& faceBuffer);
    bool detectFacesBatch(const std::vector<cv::Mat>& frames,
                          const std::vector<int>& frameNumbers,
                          const std::vector<double>& timestamps,
                          int faceSizeCutoff,
                          std::vector<FaceCrop>& faceBuffer,
                          int64_t& processingTimeMs);
    /**
     * Generate the output filename for a detected face.
     */
    std::string generateFilename(
        const std::string& companyCode,
        const std::string& exhibitionCode,
        const std::string& boothCode,
        const std::string& videoId,
        const std::string& camId,
        int                faceSize,
        int                faceNumber,
        double             timestamp
    );

private:
    // TRT objects
    TRTLogger                    trt_logger_;
    nvinfer1::IRuntime*          runtime_     = nullptr;
    nvinfer1::ICudaEngine*       engine_      = nullptr;
    nvinfer1::IExecutionContext* trt_context_ = nullptr;

    int max_batch_size_;                // e.g., 8, 16, 32
    size_t batch_input_bytes_;          // max_batch_size_ * input_bytes_
    size_t batch_output_bytes_;         // max_batch_size_ * output_bytes_
    float* h_batch_input_;              // pinned host buffer for batch input
    float* d_batch_input_;              // device buffer for batch input
    float* h_batch_output_;             // pinned host buffer for batch output
    float* d_batch_output_;             // device buffer for batch output
    cudaStream_t batch_stream_; 

    // Double-buffered CUDA streams + pinned memory
    cudaStream_t streams_[2]   = {};
    float*       d_inputs_[2]  = {};
    float*       d_outputs_[2] = {};
    float*       h_inputs_[2]  = {};
    float*       h_outputs_[2] = {};

    // Model metadata
    std::string input_name_;
    std::string output_name_;
    size_t      input_bytes_   = 0;
    size_t      output_bytes_  = 0;
    int         num_boxes_     = 0;
    int         num_classes_   = 0;
    bool        is_transposed_ = false;

    float conf_threshold_;
    float iou_threshold_;

    static constexpr int MODEL_WIDTH  = 640;
    static constexpr int MODEL_HEIGHT = 640;

    // Per-slot preprocessing context
    PreprocessingResult preproc_ctx_[2];

    // ---------------------------------------------------------------------------
    // Preprocessing thread pool
    // Allows N CPU threads to letterbox+normalize frames concurrently.
    // ---------------------------------------------------------------------------
    int                 n_preprocess_threads_;

    // Internal helpers
    void preprocess(const cv::Mat& image, float* dst, PreprocessingResult& result);

    void postprocess(
        const float*              output_data,
        const PreprocessingResult& preproc,
        const cv::Mat&            original_frame,
        int                       frame_number,
        double                    timestamp,
        int                       faceSizeCutoff,
        std::vector<FaceCrop>&    faceBuffer
    );

    // Preprocess a range of frames into pinned memory using a thread pool.
    // dst_base points to the start of the pinned buffer for this slot.
    // Returns vector of PreprocessingResults in the same order as frame indices.
    std::vector<PreprocessingResult> preprocessBatchParallel(
        const std::vector<cv::Mat>& frames,
        int                         start,
        int                         end,
        float*                      dst_base
    );
};