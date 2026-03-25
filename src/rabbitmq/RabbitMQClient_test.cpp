#define NOMINMAX
#include "RabbitMQClient.h"
#include "../utils/json.hpp"
#include "../utils/FilePathParser.h"
#include <iostream>
#include <iomanip>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <cmath>

#ifdef _WIN32
    #include <winsock2.h>
#else
    #include <sys/time.h>
#endif

using json = nlohmann::json;

RabbitMQClient::RabbitMQClient() 
    : conn_(nullptr), socket_(nullptr), channel_(1), 
      prefetchCount_(1), connected_(false), port_(5672), vhost_("/"), shouldExit_(false) {
}

RabbitMQClient::~RabbitMQClient() {
    stop();
    cleanupResources();
}

void RabbitMQClient::stop() {
    shouldExit_ = true;
}

void RabbitMQClient::cleanupResources() {
    if (conn_) {
        // Attempt to close nicely, but don't worry if it fails as we are likely here due to error
        amqp_channel_close(conn_, channel_, AMQP_REPLY_SUCCESS);
        amqp_connection_close(conn_, AMQP_REPLY_SUCCESS);
        amqp_destroy_connection(conn_);
        conn_ = nullptr;
        socket_ = nullptr;
    }
    connected_ = false;
}

bool RabbitMQClient::connect(const std::string& host, int port,
                             const std::string& vhost,
                             const std::string& username, const std::string& password) {
    // Store credentials for future reconnections
    host_ = host;
    port_ = port;
    vhost_ = vhost;
    username_ = username;
    password_ = password;
    
    return performConnectionRecovery();
}

bool RabbitMQClient::performConnectionRecovery() {
    // Ensure clean slate
    cleanupResources();

    int attempt = 0;
    const int maxBackoff = 30; // Max wait of 30 seconds

    while (!shouldExit_) {
        attempt++;
        std::cout << "🔌 Connection attempt " << attempt << " to " << host_ << ":" << port_ << "..." << std::endl;

        conn_ = amqp_new_connection();
        socket_ = amqp_tcp_socket_new(conn_);

        if (!socket_) {
            std::cerr << "❌ Failed to create socket" << std::endl;
        } else {
            int status = amqp_socket_open(socket_, host_.c_str(), port_);
            if (status == AMQP_STATUS_OK) {
                
                // Login with heartbeat enabled (60s is standard)
                // Important: Heartbeats help detect dead connections faster
                amqp_rpc_reply_t reply = amqp_login(
                    conn_, vhost_.c_str(), 0, 131072, 
                    0, // Heartbeat enabled!
                    AMQP_SASL_METHOD_PLAIN, username_.c_str(), password_.c_str()
                );

                if (reply.reply_type == AMQP_RESPONSE_NORMAL) {
                    amqp_channel_open(conn_, channel_);
                    reply = amqp_get_rpc_reply(conn_);
                    
                    if (reply.reply_type == AMQP_RESPONSE_NORMAL) {
                        std::cout << "✅ Connected to RabbitMQ" << std::endl;
                        connected_ = true;
                        
                        // If we have a queue configured, re-apply QoS settings
                        if (!queueNames_.empty()) {
                            reconfigureChannel();
                        }
                        
                        return true;
                    }
                }
            } else {
                std::cerr << "❌ Socket open failed: " << amqp_error_string2(status) << std::endl;
            }
        }

        // If we get here, connection failed. Wait before retrying.
        cleanupResources(); // Cleanup partially created resources
        
        if (shouldExit_) return false;

        // Exponential backoff logic (1s, 2s, 4s... capped at 30s)
        int sleepSeconds = std::min(maxBackoff, (int)pow(2, std::min(attempt, 5)));
        std::cerr << "⚠️  Connection failed. Retrying in " << sleepSeconds << " seconds..." << std::endl;
        std::this_thread::sleep_for(std::chrono::seconds(sleepSeconds));
    }
    
    return false;
}

bool RabbitMQClient::reconfigureChannel() {
    if (!connected_) return false;
    
    // Re-set QoS
    amqp_basic_qos(conn_, channel_, 0, prefetchCount_, 0);
    amqp_rpc_reply_t reply = amqp_get_rpc_reply(conn_);
    if (reply.reply_type != AMQP_RESPONSE_NORMAL) return false;
    
    // Re-declare Consumer
    // Note: consumer_tag is empty, so server generates one. 
    // We don't store it here but you might want to if you need to cancel specifically.
    for (const auto& qName : queueNames_) {
        amqp_basic_consume(
            conn_, channel_, 
            amqp_cstring_bytes(qName.c_str()), 
            amqp_empty_bytes, 
            0, 0, 0, amqp_empty_table
        );
        
        reply = amqp_get_rpc_reply(conn_);
        if (reply.reply_type == AMQP_RESPONSE_NORMAL) {
            std::cout << "🎯 Consumer/QoS re-configured for queue: " << qName << std::endl;
            return true;
        }
    }
    std::cerr << "❌ Failed to re-register consumer" << std::endl;
    return false;
}

void RabbitMQClient::setQueue(const std::vector<std::string>& queues) {
    queueNames_ = queues;
}

void RabbitMQClient::setPrefetchCount(int count) {
    prefetchCount_ = count;
    // Note: We don't apply it immediately here to keep logic simple.
    // It is applied during connect/reconnect/startConsuming phases.
}

void RabbitMQClient::startConsuming(MessageCallback callback) {
    if (queueNames_.empty()) {
        std::cerr << "Queue name not set" << std::endl;
        return;
    }

    // Ensure we are initially connected
    // if (!connected_) {
    //     if (!performConnectionRecovery()) return;
    // } else {
    //     // If already connected, ensure channel is configured
    //     reconfigureChannel();
    // }

    std::cout << "⏳ Waiting for messages..." << std::endl;

    // OUTER LOOP: Keeps app running across connection failures
    // while (!shouldExit_) {
        
    //     amqp_envelope_t envelope;
    //     struct timeval timeout;
    //     timeout.tv_sec = 1; // 1 second timeout to check shouldExit_ flag
    //     timeout.tv_usec = 0;

    //     amqp_maybe_release_buffers(conn_);

    //     // Consume message with timeout
    //     amqp_rpc_reply_t res = amqp_consume_message(conn_, &envelope, &timeout, 0);

    //     if (res.reply_type == AMQP_RESPONSE_NORMAL) {
            
    //         // --- MESSAGE RECEIVED ---
            
    //         std::string messageBody(static_cast<char*>(envelope.message.body.bytes), envelope.message.body.len);
    //         uint64_t deliveryTag = envelope.delivery_tag;
            
            // Note: If your processing takes > 60s (heartbeat), the connection WILL drop here.
            // For very long processing, you must run processing in a separate thread 
            // and have this thread keep pumping heartbeats, or increase heartbeat timeout in connect().
    std::cout << "\n" << std::string(70, '=') << std::endl;
    std::cout << " NEW MESSAGE RECEIVED" << std::endl;
    std::cout << std::string(70, '=') << std::endl;
    // tmp date time filter //
    const std::string filterDate = "2026-01-16";  
    const std::string filterTime = "09:00:00";
    bool shouldProcess = false;
            // tmp date time filter //
    std::string customJson = R"({
        "FilePath": "D:\\dav testing videos\\2026-02-16\\09.21.00-09.22.04[M][0@0][0][19800].dav",
        "EventTime": "2026-01-01T14:53:49.737012+05:30",
        "companycode": "rhm",
        "exhibitioncode": "rhmindia",
        "boothcode": "rhm005",
        "fps": "5",
        "facesize": "50",
        "camid": "3",
        "videoid": "a6f7ca0d69",
        "fileid": "2f3a0dcbda37168ddb7f",
        "service_counter": 1,
        "service_name": "footfall",
        "total_counter": 1,
        "total_services": "footfall",
        "ftpserver": "ftp216"
    })";
            
    try {
        VideoMessage msg = parseMessage(customJson);
        // msg.filePath[0] = 'Z';
        // msg.deliveryTag = deliveryTag; // Pass delivery tag to callback
        
        std::cout << "\n=================================================================" << std::endl;
        std::cout << "  NEW MESSAGE RECEIVED" << std::endl;
        std::cout << "=================================================================" << std::endl;
        std::cout << "  File: " << msg.filePath << std::endl;
        std::cout << "  Booth: " << msg.boothCode << std::endl;
        std::cout << "  Camera: " << msg.camId << std::endl;
        std::cout << "  Video ID: " << msg.videoId << std::endl;
        std::cout << "=================================================================" << std::endl;
        // if (msg.boothCode == "wgold003") {
        //     ackMessage(envelope.delivery_tag);
        //     std::cout << "\n Message recieved from wgold003 and ACKed" << std::endl;
        // }
        
        // Display parsed file info
        // if (msg.fileInfo && msg.fileInfo->valid) {
        //     std::cout << " Date: " << msg.fileInfo->date << " |  Time: " << msg.fileInfo->startTime 
        //               << " - " << msg.fileInfo->endTime << " (" << msg.fileInfo->durationSeconds << "s)" << std::endl;
        // } else if (msg.fileInfo) {
        //     std::cout << "⚠️  Warning: " << msg.fileInfo->errorMessage << std::endl;
        // }

        // Check file info // tmp date time filter //
        if (msg.fileInfo && msg.fileInfo->valid) {
            
            // std::cout << " Date: " << msg.fileInfo->date << " |  Time: " << msg.fileInfo->startTime 
            //         << " - " << msg.fileInfo->endTime << " (" << msg.fileInfo->durationSeconds << "s)" << std::endl;
            shouldProcess = true;
                    
                    // Apply filter: process only if date/time is >= filter// tmp date time filter //
                    // if (msg.boothCode == "rhm005") {
                    // if (msg.fileInfo->date > filterDate) {
                    //     shouldProcess = true;
                    // } else if (msg.fileInfo->date == filterDate) {
                    //     // Same date, check time
                    //     if (msg.fileInfo->startTime >= filterTime) {
                    //         shouldProcess = true;
                    //     }
                    // }
                    // }
                    
        } else {
            // No file info at all
            std::cout << "⚠️  No file info available" << std::endl;
            shouldProcess = false;  
        }
                // tmp date time filter
                
        if (shouldProcess) {
            bool success = callback(msg);
            
            if (success) {
                // For async pipeline: callback returns true but doesn't ACK
                // The ACK will happen later in the save stage
                // So we do NOTHING here - no ACK, no reject
                std::cout << "\n  [OK] Message enqueued for processing" << std::endl;
            } else {
                // Reject and requeue the message
                // rejectMessage(envelope.delivery_tag, true);
                std::cout << "\n  [ERROR] Message processing failed, requeued" << std::endl;
            } 
        } else {
            // Message filtered out - just ACK it
            // ackMessage(envelope.delivery_tag);
            
            std::cout << "\n  [INFO] Message filtered out (date/time)" << std::endl;
            
        }
                
    } catch (const std::exception& e) {
        std::cerr << "Error in message processing: " << e.what() << std::endl;
        // rejectMessage(deliveryTag, true);
    }

//             amqp_destroy_envelope(&envelope);

//         } else if (res.reply_type == AMQP_RESPONSE_LIBRARY_EXCEPTION) {
            
//             // --- LIBRARY ERROR HANDLING ---
            
//             if (res.library_error == AMQP_STATUS_TIMEOUT) {
//                 // This is normal, just a timeout waiting for message. 
//                 // Loop back to check shouldExit_
//                 continue;
//             } 
//             else if (res.library_error == AMQP_STATUS_UNEXPECTED_STATE || 
//                      res.library_error == AMQP_STATUS_SOCKET_ERROR ||
//                      res.library_error == AMQP_STATUS_CONNECTION_CLOSED) {
                
//                 // CRITICAL ERROR: Connection is broken
//                 std::cerr << "🚨 RabbitMQ Connection Error: " << amqp_error_string2(res.library_error) << std::endl;
                
//                 // Enter recovery mode
//                 connected_ = false;
//                 if (!performConnectionRecovery()) {
//                     std::cerr << "Failed to recover connection. Exiting." << std::endl;
//                     break; 
//                 }
                
//                 // If we are here, we reconnected successfully. Loop continues.
//             } else {
//                  std::cerr << "⚠️ Unknown Library Error: " << amqp_error_string2(res.library_error) << std::endl;
//                  // Ideally we should probably reconnect here too just to be safe
//                  connected_ = false;
//                  performConnectionRecovery();
//             }
//         } else if (res.reply_type == AMQP_RESPONSE_SERVER_EXCEPTION) {
//             std::cerr << "🚨 Server Exception" << std::endl;
//             // Usually means we did something the server didn't like (wrong queue, permissions)
//             // Reconnecting might help if it was transient
//              connected_ = false;
//              performConnectionRecovery();
//         }
//     }
}

void RabbitMQClient::ackMessage(uint64_t deliveryTag) {
    if (!connected_) return;
    amqp_basic_ack(conn_, channel_, deliveryTag, 0);
}

void RabbitMQClient::rejectMessage(uint64_t deliveryTag, bool requeue) {
    if (!connected_) return;
    amqp_basic_reject(conn_, channel_, deliveryTag, requeue ? 1 : 0);
}

bool RabbitMQClient::isConnected() const {
    return connected_;
}

// ... parseMessage implementation remains exactly the same as your original ...
VideoMessage RabbitMQClient::parseMessage(const std::string& jsonStr) {
    VideoMessage msg;
    msg.fileInfo = nullptr;
    try {
        json j = json::parse(jsonStr);
        msg.filePath = j.value("FilePath", "");
        msg.eventTime = j.value("EventTime", "");
        msg.companyCode = j.value("companycode", "");
        msg.exhibitionCode = j.value("exhibitioncode", "");
        msg.boothCode = j.value("boothcode", "");
        try {msg.fps = std::stoi(j.value("fps", "5"));}
        catch (const std::exception& e) {
            msg.fps = 5;
            std::cerr << "JSON parse error: " << e.what() << "using default value fps = 5" << std::endl;}
        try {msg.faceSize = std::stoi(j.value("facesize", "50"));}
        catch (const std::exception& e) {
            msg.faceSize = 50;
            std::cerr << "JSON parse error: " << e.what() << "using default value facesize = 50" << std::endl;
        }
        msg.camId = j.value("camid", "");
        msg.videoId = j.value("videoid", "");
        msg.fileId = j.value("fileid", "");
        msg.serviceCounter = j.value("service_counter", 0);
        msg.serviceName = j.value("service_name", "");
        msg.totalCounter = j.value("total_counter", 0);
        msg.totalServices = j.value("total_services", "");
        msg.ftpServer = j.value("ftpserver", "");
        
        VideoFileInfo* fileInfo = new VideoFileInfo();
        *fileInfo = FilePathParser::parse(msg.filePath);
        msg.fileInfo = fileInfo;
    } catch (const std::exception& e) {
        std::cerr << "JSON parse error: " << e.what() << std::endl;
        throw;
    }
    return msg;
}