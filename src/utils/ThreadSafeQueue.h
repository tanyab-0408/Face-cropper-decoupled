#pragma once

#include <queue>
#include <mutex>
#include <condition_variable>
#include <optional>

/**
 * Thread-safe queue with backpressure support
 * - Blocks push() when queue is full (prevents memory overflow)
 * - Blocks pop() when queue is empty (waits for data)
 */
template<typename T>
class ThreadSafeQueue {
public:
    ThreadSafeQueue(size_t maxSize = 0) : shutdown_(false), maxSize_(maxSize) {}
    
    // Push item to queue (BLOCKS if queue is full - backpressure!)
    void push(T item) {
        std::unique_lock<std::mutex> lock(mutex_);
        
        // Wait if queue is full (backpressure)
        if (maxSize_ > 0) {
            cv_push_.wait(lock, [this] { 
                return queue_.size() < maxSize_ || shutdown_; 
            });
        }
        
        if (shutdown_) return;
        
        queue_.push(std::move(item));
        cv_pop_.notify_one();  // Wake up a waiting pop()
    }
    
    // Pop item from queue (blocking until item available or shutdown)
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_pop_.wait(lock, [this] { return !queue_.empty() || shutdown_; });
        
        if (shutdown_ && queue_.empty()) {
            return std::nullopt;
        }
        
        T item = std::move(queue_.front());
        queue_.pop();
        
        // Notify push() that space is available
        if (maxSize_ > 0) {
            cv_push_.notify_one();
        }
        
        return item;
    }
    
    // Try to pop without blocking
    std::optional<T> tryPop() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.empty()) {
            return std::nullopt;
        }
        
        T item = std::move(queue_.front());
        queue_.pop();
        
        if (maxSize_ > 0) {
            cv_push_.notify_one();
        }
        
        return item;
    }
    
    // Get current queue size
    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }
    
    // Check if empty
    bool empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.empty();
    }
    
    // Signal shutdown (wakes up all waiting threads)
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            shutdown_ = true;
        }
        cv_pop_.notify_all();
        cv_push_.notify_all();
    }
    
    // Check if shutdown
    bool isShutdown() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return shutdown_;
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable cv_pop_;   // For pop() waiting
    std::condition_variable cv_push_;  // For push() waiting (backpressure)
    std::queue<T> queue_;
    bool shutdown_;
    size_t maxSize_;  // 0 = unlimited, >0 = max items (backpressure)
};
