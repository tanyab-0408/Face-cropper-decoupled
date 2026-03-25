#include <filesystem>
#include <string>
#include <iostream>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

class InstanceWorkspace {
public:
    InstanceWorkspace(const std::string& baseConfigPath) {
        // Create a unique subfolder: e.g., C:/Temp/VideoProcessing/instance_1234
        instancePath_ = fs::path(baseConfigPath) / ("instance_" + std::to_string(getpid()));
        
        try {
            if (fs::exists(instancePath_)) fs::remove_all(instancePath_);
            fs::create_directories(instancePath_);
            std::cout << "✅ Workspace initialized: " << instancePath_ << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "❌ Workspace Error: " << e.what() << std::endl;
        }
    }

    ~InstanceWorkspace() {
        try {
            if (fs::exists(instancePath_)) {
                fs::remove_all(instancePath_);
                std::cout << "🧹 Workspace cleaned: " << instancePath_ << std::endl;
            }
        } catch (...) { /* Destructors shouldn't throw */ }
    }

    const fs::path& get() const { return instancePath_; }

private:
    fs::path instancePath_;
};