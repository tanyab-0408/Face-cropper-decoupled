#pragma once

#include <string>
#include <functional>
#include <amqp.h>
#include <amqp_tcp_socket.h>
#include <atomic>
#include <thread>
#include <chrono>
#include "utils/FilePathParser.h"

// Forward declaration
struct VideoFileInfo;

struct VideoMessage {
    std::string filePath;
    std::string frameDir;
    std::string eventTime;
    std::string companyCode;
    std::string exhibitionCode;
    std::string boothCode;
    int fps;
    int faceSize;
    std::string camId;
    std::string videoId;
    std::string fileId;
    int serviceCounter;
    std::string serviceName;
    int totalCounter;
    std::string totalServices;
    std::string ftpServer;
    std::string date;
    std::string hour;
    std::string dateCompact;
    std::string startTime;
    
    // Parsed file information
    VideoFileInfo* fileInfo;
    size_t fileSize;
    
    // Delivery tag for async ACK/NACK
    uint64_t deliveryTag;
};

using MessageCallback = std::function<bool(const VideoMessage&)>;

class RabbitMQClient {
public:
    RabbitMQClient();
    ~RabbitMQClient();
    
    // Connect initial session
    bool connect(const std::string& host, int port, 
                 const std::string& vhost,
                 const std::string& username, const std::string& password);
    
    void setQueue(const std::vector<std::string>& queues);
    void setPrefetchCount(int count);
    
    // Main blocking loop that handles consumption and reconnection
    void startConsuming(MessageCallback callback);
    
    // Thread-safe stop signal
    void stop(); 
    
    void ackMessage(uint64_t deliveryTag);
    void rejectMessage(uint64_t deliveryTag, bool requeue = true);
    bool isConnected() const;
    static std::string toLinuxPath(const std::string& windowsPath);

    bool publishMessage(const std::string& queueName, const std::string& body);
    bool declareQueue(const std::string& queueName);

private:
    // Internal helpers
    VideoMessage parseMessage(const std::string& jsonStr);
    
    // clean up library resources (safe to call multiple times)
    void cleanupResources();
    
    // The loop that runs when connection is lost until it is restored
    bool performConnectionRecovery();
    
    // Re-apply QoS settings after a reconnect
    bool reconfigureChannel();

    // Core AMQP state
    amqp_connection_state_t conn_;
    amqp_socket_t* socket_;
    amqp_channel_t channel_;
    
    // Configuration storage (needed for reconnection)
    std::string host_;
    int port_;
    std::string vhost_;
    std::string username_;
    std::string password_;
    // std::string queueName_;
    std::vector<std::string> queueNames_;
    int prefetchCount_;
    
    // State flags
    std::atomic<bool> connected_;
    std::atomic<bool> shouldExit_; // Flag to control the main loop
};