#include "VideoProcessorTrtBatch.h"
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

    // -----------------------------------------------------------------
    // Double buffers for existing async pipeline (unchanged)
    // -----------------------------------------------------------------
    for (int i = 0; i < 2; ++i) {
        cudaStreamCreate(&streams_[i]);
        cudaMalloc    ((void**)&d_inputs_[i],  input_bytes_);
        cudaMalloc    ((void**)&d_outputs_[i], output_bytes_);
        cudaMallocHost((void**)&h_inputs_[i],  input_bytes_);
        cudaMallocHost((void**)&h_outputs_[i], output_bytes_);
    }

    // -----------------------------------------------------------------
    // Batch inference buffers
    // -----------------------------------------------------------------
    max_batch_size_ = 64;  // You can make this configurable
    batch_input_bytes_  = max_batch_size_ * input_bytes_;
    batch_output_bytes_ = max_batch_size_ * output_bytes_;

    cudaStreamCreate(&batch_stream_);
    cudaMalloc    ((void**)&d_batch_input_,  batch_input_bytes_);
    cudaMalloc    ((void**)&d_batch_output_, batch_output_bytes_);
    cudaMallocHost((void**)&h_batch_input_,  batch_input_bytes_);
    cudaMallocHost((void**)&h_batch_output_, batch_output_bytes_);

    std::cout << "[TRT] Engine ready. Double buffers allocated, batch buffers (max_batch="
              << max_batch_size_ << ") allocated." << std::endl;
}
// ---------------------------------------------------------------------------
// Destructor
// ---------------------------------------------------------------------------
VideoProcessor::~VideoProcessor() {
    // Destroy double-buffer streams and memory
    for (int i = 0; i < 2; ++i) {
        if (streams_[i])   { cudaStreamSynchronize(streams_[i]); cudaStreamDestroy(streams_[i]); }
        if (d_inputs_[i])  cudaFree(d_inputs_[i]);
        if (d_outputs_[i]) cudaFree(d_outputs_[i]);
        if (h_inputs_[i])  cudaFreeHost(h_inputs_[i]);
        if (h_outputs_[i]) cudaFreeHost(h_outputs_[i]);
    }

    // Destroy batch resources
    if (batch_stream_)   { cudaStreamSynchronize(batch_stream_); cudaStreamDestroy(batch_stream_); }
    if (d_batch_input_)  cudaFree(d_batch_input_);
    if (d_batch_output_) cudaFree(d_batch_output_);
    if (h_batch_input_)  cudaFreeHost(h_batch_input_);
    if (h_batch_output_) cudaFreeHost(h_batch_output_);

    if (trt_context_) delete trt_context_;
    if (engine_)      delete engine_;
    if (runtime_)     delete runtime_;
}

void VideoProcessor::preprocessBatch(const std::vector<cv::Mat>& frames,
                                     float* dst,
                                     std::vector<PreprocessingResult>& results)
{
    const int area = 640 * 640;
    const size_t input_stride = input_bytes_ / sizeof(float);  // per frame

    results.resize(frames.size());

    for (size_t i = 0; i < frames.size(); ++i) {
        // Store original size
        results[i].original_size = frames[i].size();

        // Resize to model input
        cv::Mat resized;
        cv::resize(frames[i], resized, cv::Size(640, 640), 0, 0, cv::INTER_LINEAR);
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
        // Normalize to [0,1]
        resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

        // Split BGR channels
        std::vector<cv::Mat> channels(3);
        cv::split(resized, channels);  // channels[0]=B, [1]=G, [2]=R

        // Copy into dst at offset i * input_stride
        float* frame_dst = dst + i * input_stride;
        std::memcpy(frame_dst,                     channels[0].data, area * sizeof(float));
        std::memcpy(frame_dst + area,              channels[1].data, area * sizeof(float));
        std::memcpy(frame_dst + 2 * area,          channels[2].data, area * sizeof(float));
    }
}

// ---------------------------------------------------------------------------
// Postprocess — decode boxes, NMS, crop
// ---------------------------------------------------------------------------
void VideoProcessor::postprocessBatch(
    const float* output,
    const std::vector<PreprocessingResult>& preproc,
    const std::vector<cv::Mat>& orig_frames,
    const std::vector<int>& frame_numbers,
    const std::vector<double>& timestamps,
    int batch_size,
    int faceSizeCutoff,
    std::vector<FaceCrop>& faceBuffer)
{
    const size_t output_stride = output_bytes_ / sizeof(float);  // per frame

    for (int b = 0; b < batch_size; ++b) {
        const float* frame_output = output + b * output_stride;

        // --- decode boxes for this frame (identical to single‑frame postprocess) ---
        std::vector<cv::Rect> boxes;
        std::vector<float>    scores;
        boxes.reserve(64);
        scores.reserve(64);

        for (int i = 0; i < num_boxes_; ++i) {
            float cx, cy, w, h, conf;
            // if (i == 0) { // Just check the first box of the batch
            //     std::cout << "[DEBUG] Raw Model Output: cx=" << cx << " cy=" << cy 
            //             << " w=" << w << " h=" << h << " conf=" << conf << std::endl;
            // }
            if (is_transposed_) {
                int off = i * (4 + num_classes_);
                cx = frame_output[off + 0];
                cy = frame_output[off + 1];
                w  = frame_output[off + 2];
                h  = frame_output[off + 3];
                conf = frame_output[off + 4];
            } else {
                cx = frame_output[0 * num_boxes_ + i];
                cy = frame_output[1 * num_boxes_ + i];
                w  = frame_output[2 * num_boxes_ + i];
                h  = frame_output[3 * num_boxes_ + i];
                conf = frame_output[4 * num_boxes_ + i];
            }

            if (conf < conf_threshold_) continue;

            float scaleX = static_cast<float>(orig_frames[b].cols) / 640.0f;
            float scaleY = static_cast<float>(orig_frames[b].rows) / 640.0f;
            float x1 = (cx - w / 2.0f) * scaleX;
            float y1 = (cy - h / 2.0f) * scaleY;
            float x2 = (cx + w / 2.0f) * scaleX;
            float y2 = (cy + h / 2.0f) * scaleY;

            x1 = std::max(0.0f, std::min(x1, (float)orig_frames[b].cols));
            y1 = std::max(0.0f, std::min(y1, (float)orig_frames[b].rows));
            x2 = std::max(0.0f, std::min(x2, (float)orig_frames[b].cols));
            y2 = std::max(0.0f, std::min(y2, (float)orig_frames[b].rows));

            int bx = (int)x1, by = (int)y1;
            int bw = (int)(x2 - x1), bh = (int)(y2 - y1);

            // if (bw < faceSizeCutoff || bh < faceSizeCutoff) continue;
            if (bw <= 0 || bh <= 0) continue;

            boxes.emplace_back(bx, by, bw, bh);
            scores.push_back(conf);
        }

        if (boxes.empty()) continue;

        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, scores, conf_threshold_, iou_threshold_, indices);

        int faceCnt = 0;
        for (int idx : indices) {
            const cv::Rect& r = boxes[idx];
            if (r.x < 0 || r.y < 0 ||
                r.x + r.width  > orig_frames[b].cols ||
                r.y + r.height > orig_frames[b].rows) continue;

            FaceCrop crop;
            crop.frameNumber = frame_numbers[b];
            crop.confidence  = scores[idx];
            crop.box         = r;
            crop.faceNumber  = ++faceCnt;
            crop.timestamp   = timestamps[b];
            crop.faceImage   = orig_frames[b](r).clone();
            faceBuffer.push_back(std::move(crop));
        }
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
bool VideoProcessor::detectFacesBatch(
    const std::vector<cv::Mat>& frames,
    const std::vector<int>& frameNumbers,
    const std::vector<double>& timestamps,
    int faceSizeCutoff,
    std::vector<FaceCrop>& faceBuffer,
    int64_t& processingTimeMs)
{
    if (frames.empty() ||
        frames.size() != frameNumbers.size() ||
        frames.size() != timestamps.size()) {
        return false;
    }

    int batch_size = static_cast<int>(frames.size());
    if (batch_size > max_batch_size_) {
        std::cerr << "[TRT] Batch size exceeds max (" << batch_size
                  << " > " << max_batch_size_ << ")" << std::endl;
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();

    // 1. Preprocess all frames into host batch buffer
    std::vector<PreprocessingResult> preproc_results;
    preprocessBatch(frames, h_batch_input_, preproc_results);

    // 2. Copy to device
    cudaMemcpyAsync(d_batch_input_, h_batch_input_,
                    batch_size * input_bytes_,
                    cudaMemcpyHostToDevice, batch_stream_);

    // 3. Set tensor shapes if dynamic batch
    nvinfer1::Dims inputDims = trt_context_->getTensorShape(input_name_.c_str());
    if (inputDims.nbDims == 4 && inputDims.d[0] == -1) {
        inputDims.d[0] = batch_size;
        trt_context_->setInputShape(input_name_.c_str(), inputDims);
    }

    // 4. Set tensor addresses
    trt_context_->setTensorAddress(input_name_.c_str(), d_batch_input_);
    trt_context_->setTensorAddress(output_name_.c_str(), d_batch_output_);

    // 5. Run inference
    trt_context_->enqueueV3(batch_stream_);

    // 6. Copy results back to host
    cudaMemcpyAsync(h_batch_output_, d_batch_output_,
                    batch_size * output_bytes_,
                    cudaMemcpyDeviceToHost, batch_stream_);

    // 7. Synchronize the stream (wait for all operations to finish)
    cudaStreamSynchronize(batch_stream_);

    // 8. Postprocess all results
    postprocessBatch(h_batch_output_, preproc_results, frames,
                     frameNumbers, timestamps, batch_size,
                     faceSizeCutoff, faceBuffer);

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
    // std::cout << ss.str();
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