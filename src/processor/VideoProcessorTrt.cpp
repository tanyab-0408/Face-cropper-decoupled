#include "VideoProcessorTrt.h"
#include "utils/Logger.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <future>

// ---------------------------------------------------------------------------
// Constructor — load engine, allocate double buffers
// ---------------------------------------------------------------------------
VideoProcessor::VideoProcessor(
    const std::string& modelPath,
    float confThreshold,
    float iouThreshold,
    int   preprocessThreads
) : conf_threshold_(confThreshold),
    iou_threshold_(iouThreshold),
    n_preprocess_threads_(std::max(1, preprocessThreads))
{
    std::cout << "[TRT] Loading engine: " << modelPath
              << "  preprocess_threads=" << n_preprocess_threads_ << std::endl;

    std::ifstream file(modelPath, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open engine file: " + modelPath);

    file.seekg(0, std::ios::end);
    size_t sz = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> data(sz);
    file.read(data.data(), sz);
    file.close();

    runtime_     = nvinfer1::createInferRuntime(trt_logger_);
    engine_      = runtime_->deserializeCudaEngine(data.data(), sz);
    trt_context_ = engine_->createExecutionContext();

    if (!runtime_ || !engine_ || !trt_context_)
        throw std::runtime_error("TRT engine/context creation failed");

    int nIO = engine_->getNbIOTensors();
    for (int i = 0; i < nIO; ++i) {
        const char* name = engine_->getIOTensorName(i);
        auto mode        = engine_->getTensorIOMode(name);
        auto dims        = engine_->getTensorShape(name);

        size_t elems = 1;
        for (int d = 0; d < dims.nbDims; ++d)
            elems *= (dims.d[d] > 0 ? dims.d[d] : 1);

        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_name_  = name;
            input_bytes_ = elems * sizeof(float);
        } else {
            output_name_  = name;
            output_bytes_ = elems * sizeof(float);

            int d1 = dims.d[1], d2 = dims.d[2];
            if (d1 > d2) {
                num_boxes_    = d1;
                num_classes_  = d2 - 4;
                is_transposed_= true;
            } else {
                num_classes_  = d1 - 4;
                num_boxes_    = d2;
                is_transposed_= false;
            }
            std::cout << "[TRT] Output: " << name
                      << "  boxes=" << num_boxes_
                      << "  classes=" << num_classes_
                      << "  transposed=" << is_transposed_ << std::endl;
        }
    }

    if (input_bytes_ == 0 || output_bytes_ == 0)
        throw std::runtime_error("Could not determine TRT tensor sizes");

    for (int i = 0; i < 2; ++i) {
        cudaStreamCreate(&streams_[i]);
        cudaMalloc    ((void**)&d_inputs_[i],  input_bytes_);
        cudaMalloc    ((void**)&d_outputs_[i], output_bytes_);
        cudaMallocHost((void**)&h_inputs_[i],  input_bytes_);
        cudaMallocHost((void**)&h_outputs_[i], output_bytes_);
    }
    std::cout << "[TRT] Engine ready. Double buffers allocated." << std::endl;
}

// ---------------------------------------------------------------------------
// Destructor
// ---------------------------------------------------------------------------
VideoProcessor::~VideoProcessor() {
    for (int i = 0; i < 2; ++i) {
        if (streams_[i])   { cudaStreamSynchronize(streams_[i]); cudaStreamDestroy(streams_[i]); }
        if (d_inputs_[i])  cudaFree(d_inputs_[i]);
        if (d_outputs_[i]) cudaFree(d_outputs_[i]);
        if (h_inputs_[i])  cudaFreeHost(h_inputs_[i]);
        if (h_outputs_[i]) cudaFreeHost(h_outputs_[i]);
    }
    if (trt_context_) delete trt_context_;
    if (engine_)      delete engine_;
    if (runtime_)     delete runtime_;
}


void VideoProcessor::preprocess(const cv::Mat& image, float* dst,
                                PreprocessingResult& result)
{
    // Store original size for postprocess coordinate scaling
    result.original_size = image.size();

    // Plain resize to model input size — matches how the engine was built/tested.
    // No letterbox, no padding. Scale factors used in postprocess instead of dw/dh.
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(640, 640), 0, 0, cv::INTER_LINEAR);

    // Normalize to [0,1] and convert HWC BGR -> CHW BGR (no colour swap — matches test script)
    resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

    // Split channels and memcpy into pinned buffer — SIMD-friendly, same as test
    const int area = 640 * 640;
    std::vector<cv::Mat> channels(3);
    cv::split(resized, channels);  // channels[0]=B, [1]=G, [2]=R
    std::memcpy(dst,            channels[0].data, area * sizeof(float));  // plane 0
    std::memcpy(dst + area,     channels[1].data, area * sizeof(float));  // plane 1
    std::memcpy(dst + 2*area,   channels[2].data, area * sizeof(float));  // plane 2
}

// ---------------------------------------------------------------------------
// preprocessBatchParallel
// Divides [start, end) among n_preprocess_threads_ std::async tasks.
// Each task writes directly into the pinned host buffer (no extra copy).
// Returns vector of PreprocessingResult in order.
// ---------------------------------------------------------------------------
std::vector<PreprocessingResult> VideoProcessor::preprocessBatchParallel(
    const std::vector<cv::Mat>& frames,
    int   start,
    int   end,
    float* dst_base)
{
    int count = end - start;
    std::vector<PreprocessingResult> results(count);

    if (count <= 0) return results;

    int nT = std::min(n_preprocess_threads_, count);

    if (nT == 1) {
        // Fast path: no thread overhead for tiny batches
        for (int i = 0; i < count; ++i)
            preprocess(frames[start + i], dst_base + i * (input_bytes_ / sizeof(float)), results[i]);
        return results;
    }

    // Divide work evenly across threads
    std::vector<std::future<void>> futures;
    futures.reserve(nT);

    int stride = input_bytes_ / sizeof(float);   // floats per frame
    int chunk  = (count + nT - 1) / nT;

    for (int t = 0; t < nT; ++t) {
        int lo = t * chunk;
        int hi = std::min(lo + chunk, count);
        if (lo >= hi) break;

        futures.push_back(std::async(std::launch::async, [&, lo, hi, stride]() {
            for (int i = lo; i < hi; ++i)
                preprocess(frames[start + i], dst_base + i * stride, results[i]);
        }));
    }

    for (auto& f : futures) f.get();
    return results;
}

// ---------------------------------------------------------------------------
// Postprocess — decode boxes, NMS, crop
// ---------------------------------------------------------------------------
void VideoProcessor::postprocess(
    const float*              output_data,
    const PreprocessingResult& preproc,
    const cv::Mat&            original_frame,
    int                       frame_number,
    double                    timestamp,
    int                       faceSizeCutoff,
    std::vector<FaceCrop>&    faceBuffer)
{
    std::vector<cv::Rect> boxes;
    std::vector<float>    scores;
    boxes.reserve(64);
    scores.reserve(64);

    for (int i = 0; i < num_boxes_; ++i) {
        float cx, cy, w, h, conf;

        if (is_transposed_) {
            int off = i * (4 + num_classes_);
            cx = output_data[off + 0];
            cy = output_data[off + 1];
            w  = output_data[off + 2];
            h  = output_data[off + 3];
            conf = output_data[off + 4];
        } else {
            cx = output_data[0 * num_boxes_ + i];
            cy = output_data[1 * num_boxes_ + i];
            w  = output_data[2 * num_boxes_ + i];
            h  = output_data[3 * num_boxes_ + i];
            conf = output_data[4 * num_boxes_ + i];
        }

        if (conf < conf_threshold_) continue;

        // float x1 = (cx - w / 2.0f - preproc.dw) / preproc.scale;
        // float y1 = (cy - h / 2.0f - preproc.dh) / preproc.scale;
        // float x2 = (cx + w / 2.0f - preproc.dw) / preproc.scale;
        // float y2 = (cy + h / 2.0f - preproc.dh) / preproc.scale;
        float scaleX = static_cast<float>(original_frame.cols) / 640;
        float scaleY = static_cast<float>(original_frame.rows) / 640;
        float x1 = (cx - w / 2.0f) * scaleX;
        float y1 = (cy - h / 2.0f) * scaleY;
        float x2 = (cx + w / 2.0f) * scaleX;
        float y2 = (cy + h / 2.0f) * scaleY;

        x1 = std::max(0.0f, std::min(x1, (float)original_frame.cols));
        y1 = std::max(0.0f, std::min(y1, (float)original_frame.rows));
        x2 = std::max(0.0f, std::min(x2, (float)original_frame.cols));
        y2 = std::max(0.0f, std::min(y2, (float)original_frame.rows));

        int bx = (int)x1, by = (int)y1;
        int bw = (int)(x2 - x1), bh = (int)(y2 - y1);

        if (bw < faceSizeCutoff || bh < faceSizeCutoff) continue;
        if (bw <= 0 || bh <= 0) continue;

        boxes.emplace_back(bx, by, bw, bh);
        scores.push_back(conf);
    }

    if (boxes.empty()) return;

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, scores, conf_threshold_, iou_threshold_, indices);

    int faceCnt = 0;
    for (int idx : indices) {
        const cv::Rect& r = boxes[idx];
        if (r.x < 0 || r.y < 0 ||
            r.x + r.width  > original_frame.cols ||
            r.y + r.height > original_frame.rows) continue;

        FaceCrop crop;
        crop.frameNumber = frame_number;
        crop.confidence  = scores[idx];
        crop.box         = r;
        crop.faceNumber  = ++faceCnt;
        crop.timestamp   = timestamp;
        crop.faceImage   = original_frame(r).clone();
        faceBuffer.push_back(std::move(crop));
    }
}

// ---------------------------------------------------------------------------
// detectFacesInBatch — double-buffered pipeline + parallel preprocessing
//
// Flow for a batch of N frames:
//   1. Preprocess frame 0..N-1 into h_inputs_[curr] in parallel (CPU threads)
//   2. H2D copy async → GPU inference → D2H copy async (on stream curr)
//   3. While GPU works on slot curr, postprocess results from slot prev
//   4. Swap curr/prev, repeat
//
// This gives CPU preprocessing overlap with GPU inference on both slots.
// ---------------------------------------------------------------------------
bool VideoProcessor::detectFacesInBatch(
    const std::vector<cv::Mat>& frames,
    const std::vector<int>&     frameNumbers,
    const std::vector<double>&  timestamps,
    int                         faceSizeCutoff,
    std::vector<FaceCrop>&      faceBuffer,
    int64_t&                    processingTimeMs)
{
    if (frames.empty()) return true;

    if (frames.size() != frameNumbers.size() || frames.size() != timestamps.size()) {
        std::cerr << "[TRT] detectFacesInBatch: size mismatch" << std::endl;
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();

    int curr = 0, prev = 1;
    bool firstFrame = true;

    // Pre-compute floats-per-frame once
    const int stride = static_cast<int>(input_bytes_ / sizeof(float));

    try {
            for (size_t i = 0; i < frames.size(); ++i) {
                preprocess(frames[i], h_inputs_[0], preproc_ctx_[0]);
                cudaMemcpy(d_inputs_[0], h_inputs_[0], input_bytes_, cudaMemcpyHostToDevice);
                trt_context_->setTensorAddress(input_name_.c_str(), d_inputs_[0]);
                trt_context_->setTensorAddress(output_name_.c_str(), d_outputs_[0]);
                trt_context_->enqueueV3(0);
                cudaMemcpy(h_outputs_[0], d_outputs_[0], output_bytes_, cudaMemcpyDeviceToHost);
                cudaStreamSynchronize(0);
                postprocess(h_outputs_[0], preproc_ctx_[0], frames[i], frameNumbers[i], timestamps[i], faceSizeCutoff, faceBuffer);
            }
        // for (size_t i = 0; i < frames.size(); ++i) {

        //     // --- Preprocess frame i into pinned buffer curr ---
        //     // If we have a thread pool, this runs in parallel across multiple
        //     // frames within the batch, but here we process one frame at a
        //     // time to keep the double-buffer overlap clean.
        //     // For larger single-call batches, use preprocessBatchParallel().
        //     preprocess(frames[i], h_inputs_[curr], preproc_ctx_[curr]);

        //     // H2D + inference + D2H (all async on stream curr)
        //     cudaMemcpyAsync(d_inputs_[curr], h_inputs_[curr], input_bytes_,
        //                     cudaMemcpyHostToDevice, streams_[curr]);

        //     trt_context_->setTensorAddress(input_name_.c_str(),  d_inputs_[curr]);
        //     trt_context_->setTensorAddress(output_name_.c_str(), d_outputs_[curr]);
        //     trt_context_->enqueueV3(streams_[curr]);

        //     cudaMemcpyAsync(h_outputs_[curr], d_outputs_[curr], output_bytes_,
        //                     cudaMemcpyDeviceToHost, streams_[curr]);

        //     // --- While GPU works on curr, postprocess prev result ---
        //     if (!firstFrame) {
        //         cudaStreamSynchronize(streams_[prev]);
        //         postprocess(
        //             h_outputs_[prev],
        //             preproc_ctx_[prev],
        //             frames[i - 1],
        //             frameNumbers[i - 1],
        //             timestamps[i - 1],
        //             faceSizeCutoff,
        //             faceBuffer
        //         );
        //     }

        //     firstFrame = false;
        //     std::swap(curr, prev);
        // }

        // // Drain the last in-flight frame
        // cudaStreamSynchronize(streams_[prev]);
        // postprocess(
        //     h_outputs_[prev],
        //     preproc_ctx_[prev],
        //     frames.back(),
        //     frameNumbers.back(),
        //     timestamps.back(),
        //     faceSizeCutoff,
        //     faceBuffer
        // );

    } catch (const std::exception& e) {
        std::cerr << "[TRT] detectFacesInBatch exception: " << e.what() << std::endl;
        return false;
    }

    processingTimeMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    return true;
}

// ---------------------------------------------------------------------------
// generateFilename
// ---------------------------------------------------------------------------
std::string VideoProcessor::generateFilename(
    const std::string& companyCode,
    const std::string& exhibitionCode,
    const std::string& boothCode,
    const std::string& videoId,
    const std::string& camId,
    int                faceSize,
    int                faceNumber,
    double             timestamp)
{
    static thread_local std::mt19937 rng(std::random_device{}());
    std::uniform_int_distribution<int> dist(0, 999999);

    // FIX: use gmtime_r (thread-safe UTC) instead of localtime
    std::time_t tt = static_cast<std::time_t>(timestamp);
    std::tm     tm{};
#ifdef _WIN32
    gmtime_s(&tm, &tt);
#else
    gmtime_r(&tt, &tm);
#endif

    char timeBuf[16];
    std::strftime(timeBuf, sizeof(timeBuf), "%Y%m%d%H%M%S", &tm);

    std::ostringstream ss;
    ss << companyCode    << "_"
       << exhibitionCode << "_"
       << boothCode      << "_"
       << timeBuf
       << std::setfill('0') << std::setw(6) << dist(rng) << "_"
       << videoId        << "_"
       << camId          << "_"
       << faceSize       << "_"
       << faceNumber     << ".jpg";
    return ss.str();
}

// std::string VideoProcessor::generateFilename(
//     const std::string& companyCode,
//     const std::string& exhibitionCode,
//     const std::string& boothCode,
//     const std::string& videoId,
//     const std::string& camId,
//     int                faceSize,
//     int                faceNumber,
//     double             timestamp)
//  {
//     Logger& logger = Logger::getInstance();
//     try {

//         if (std::isnan(timestamp) || timestamp < 1000000.0) {
//             std::cerr << "[CRITICAL ERROR] Poisoned timestamp received: " << timestamp 
//                     << " at frame. Defaulting to 0." << std::endl;
//             timestamp = 0.0; // Prevent the crash
//         }
        
//         // 1. Setup the generator and a 6-digit distribution
//         static thread_local std::mt19937 generator(std::random_device{}());
//         std::uniform_int_distribution<int> distribution(0, 999999); // Range for 6 digits

//         // 2. Generate the random value
//         int random_val = distribution(generator);

//         std::time_t tt = static_cast<std::time_t>(timestamp);
//         // std::tm* gmt = std::gmtime(&tt); // or localtime
//         std::tm timeInfo;
//         // gmtime_s(&timeInfo, &tt);//utc time
//         localtime_r(&timeInfo, &tt);
        
//         char timeBuf[20];
//         std::strftime(timeBuf, sizeof(timeBuf), "%Y%m%d%H%M%S", &timeInfo);
        
//         // Get milliseconds for extra precision to avoid collisions
//         long long ms = static_cast<long long>((timestamp - static_cast<long long>(timestamp)) * 1000000);
//         if (ms < 0) ms = 0;
        
//         // 6. Build the filename
//         std::stringstream filename;
//         filename << companyCode << "_"
//                  << exhibitionCode << "_"
//                  << boothCode << "_"
//                  << timeBuf // This is YYYYMMDDHHMMSS
//                  << std::setfill('0') << std::setw(6) << random_val << "_"
//                  << videoId << "_"
//                  << camId << "_"
//                  << faceSize << "_"
//                  << faceNumber << ".jpg";

    
//         return filename.str();
        
//     } catch (const std::exception& e) {
//         // std::cerr << "ERROR generating filename: " << e.what() << std::endl;
//         logger.logState(videoId, FileStatus::FAILED, boothCode, 90, 
//                        std::string("ERROR generating filename: ") + e.what());
        
//         // Fallback filename
//         std::stringstream fallback;
//         fallback << companyCode << "_"
//                  << exhibitionCode << "_"
//                  << boothCode << "_"
//                  << "19700101000000000000_"
//                  << videoId << "_"
//                  << camId << "_"
//                  << faceSize << "_"
//                  << faceNumber << ".jpg";
//         return fallback.str();
//     }
// }