#pragma once

#include <string>
#include <filesystem>
#include "../rabbitmq/RabbitMQClient.h"

namespace fs = std::filesystem;

/**
 * FrameWriter
 *
 * Writes raw BGR frames as .bmp files into a drop directory that mirrors
 * the source storage tree:
 *   {frameDropRoot}/{boothCode}/{batchNumber}/{serialNumber}/{date}/{videoId}/{hour}/
 *       frame_000001.bmp
 *       frame_000002.bmp
 *       ...
 *       {videoId}.READY          <- written last via atomic rename
 *       {videoId}.DONE / .FAILED <- written by detector as feedback
 *
 * The .READY file is a JSON payload carrying all metadata the detector needs.
 * The rename from .READY.tmp -> .READY is the atomic handoff signal.
 */
class FrameWriter {
public:
    explicit FrameWriter(const std::string& frameDropRoot);

    /**
     * Build the video-specific drop directory from message metadata.
     * Called once per video before writing any frames.
     * Creates the directory on disk.
     */
    fs::path buildVideoDir(const VideoMessage& msg) const;

    /**
     * Write a single raw BGR frame as .bmp.
     * rawBgr must point to width*height*3 bytes (the ffmpeg pipe buffer).
     * Does NOT clone — caller owns the buffer.
     */
    bool writeFrame(
        const uint8_t* rawBgr,
        int width,
        int height,
        int frameNumber,
        const fs::path& videoDir
    );

    /**
     * Atomically signal that all frames are written.
     * Writes JSON payload to {videoId}.READY.tmp then renames to {videoId}.READY.
     * totalFrames: exact count of frames written (detector uses this to know when done).
     */
    // bool writeReady(
    //     const VideoMessage& msg,
    //     const fs::path& videoDir,
    //     int totalFrames
    // );

    /**
     * Build the JSON string stored inside the .READY file.
     * Public so tests / callers can inspect it.
     */
    std::string buildReadyJson(const VideoMessage& msg, int totalFrames, const std::filesystem::path& videodir) const;

private:
    fs::path root_;
};
