#include "FrameWriter.h"
#include "../utils/json.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <fcntl.h>
#include <unistd.h>

using json = nlohmann::json;

FrameWriter::FrameWriter(const std::string& frameDropRoot)
    : root_(frameDropRoot)
{}

fs::path FrameWriter::buildVideoDir(const VideoMessage& msg) const {
    // Mirror the source storage tree using parsed path metadata + message metadata:
    //   {root}/{boothCode}/{batchNumber}/{serialNumber}/{date}/{videoId}/{hour}
    //
    // boothCode    -> from RabbitMQ metadata
    // batchNumber  -> parsed from source file path  (e.g. FWD260113)
    // serialNumber -> parsed from source file path  (e.g. DWC9QY57G9QLQQBV)
    // date         -> parsed from source file path  (e.g. 2026-03-19)
    // videoId      -> from RabbitMQ metadata        (e.g. 59610070c7)
    // hour         -> parsed from filename           (e.g. 12)

    fs::path dir = root_
        / msg.boothCode
        / msg.fileInfo->batchNumber
        / msg.fileInfo->serialNumber
        / msg.fileInfo->date
        / msg.fileInfo->hour
        / msg.fileInfo->startTime;

    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        std::cerr << "[FrameWriter] Failed to create dir: " << dir << " - " << ec.message() << std::endl;
    }
    return dir;
}

bool FrameWriter::writeFrame(
    const uint8_t* rawBgr,
    int width,
    int height,
    int frameNumber,
    const fs::path& videoDir
) {
    // Zero-copy wrap — cv::Mat does NOT own this memory
    cv::Mat frame(height, width, CV_8UC3, const_cast<uint8_t*>(rawBgr));

    // frame_000001.bmp, frame_000002.bmp, ...
    std::ostringstream name;
    name << "frame_" << std::setfill('0') << std::setw(6) << frameNumber << ".bmp";
    fs::path outPath = videoDir / name.str();

    // BMP: no compression, no quality params needed
    if (!cv::imwrite(outPath.string(), frame)) {
        std::cerr << "[FrameWriter] imwrite failed: " << outPath << std::endl;
        return false;
    }

#ifndef _WIN32
    int fd = open(outPath.c_str(), O_RDONLY);
    if (fd >= 0) { fsync(fd); close(fd); }
#endif

    return true;
}

std::string FrameWriter::buildReadyJson(const VideoMessage& msg, int totalFrames, const std::filesystem::path& videodir) const {
    json j;
    // Identity
    j["deliveryTag"]    = msg.deliveryTag;
    j["videoId"]        = msg.videoId;
    j["frameDir"]       = videodir.string();   // frame path (for ACK feedback)
    // Metadata needed by detector for inference + filename generation
    j["companyCode"]    = msg.companyCode;
    j["exhibitionCode"] = msg.exhibitionCode;
    j["boothCode"]      = msg.boothCode;
    j["camId"]          = msg.camId;
    j["fps"]            = msg.fps;
    j["faceSize"]       = msg.faceSize;
    // Timing (from parsed file path)
    j["date"]           = msg.fileInfo->date;
    j["dateCompact"]    = msg.fileInfo->dateCompact;
    j["startTime"]      = msg.fileInfo->startTime;
    j["hour"]           = msg.fileInfo->hour;
    j["batchNumber"]    = msg.fileInfo->batchNumber;
    j["serialNumber"]   = msg.fileInfo->serialNumber;
    // Frame count — detector uses this to know when it has processed everything
    j["totalFrames"]    = totalFrames;
    return j.dump(2);
}

// bool FrameWriter::writeReady(
//     const VideoMessage& msg,
//     const fs::path& videoDir,
//     int totalFrames
// ) {
//     fs::path tmpPath   = videoDir / (msg.videoId + ".READY.tmp");
//     fs::path finalPath = videoDir / (msg.videoId + ".READY");

//     try {
//         // Write JSON to .tmp first
//         std::ofstream f(tmpPath);
//         if (!f) {
//             std::cerr << "[FrameWriter] Cannot open for write: " << tmpPath << std::endl;
//             return false;
//         }
//         f << buildReadyJson(msg, totalFrames);
//         f.close();

//         // Atomic rename: detector only sees the file once it's complete
//         std::error_code ec;
//         fs::rename(tmpPath, finalPath, ec);
//         if (ec) {
//             std::cerr << "[FrameWriter] rename failed: " << ec.message() << std::endl;
//             return false;
//         }
//         return true;
//     } catch (const std::exception& e) {
//         std::cerr << "[FrameWriter] writeReady exception: " << e.what() << std::endl;
//         return false;
//     }
// }
