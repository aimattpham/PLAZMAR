#pragma once
// Loopback-only HTTP + SSE live sync bridge for AETHER DAW 3 dual-view mode.
// Runs purely on background POSIX socket threads — NEVER touches or blocks the CoreAudio RT callback.
// Zero external dependencies (macOS POSIX sockets + std::thread + std::mutex).

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace aether {

class LocalBridgeServer {
public:
    using StateFn = std::function<std::string()>;
    using HealthFn = std::function<std::string(int port)>;
    using CmdFn = std::function<std::string(const std::string& json_body)>;
    using FocusFn = std::function<void()>;

    LocalBridgeServer(std::string ui_dir, int port = 41937)
        : ui_dir_(std::move(ui_dir)), port_(port) {}

    ~LocalBridgeServer() { stop(); }

    void set_callbacks(HealthFn on_health, StateFn on_state, CmdFn on_cmd, FocusFn on_focus) {
        on_health_ = std::move(on_health);
        on_state_ = std::move(on_state);
        on_cmd_ = std::move(on_cmd);
        on_focus_ = std::move(on_focus);
    }

    int port() const noexcept { return port_; }
    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

    bool start() {
        if (running_.load()) return true;
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) return false;

        int yes = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port_));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        if (::listen(listen_fd_, 32) < 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }

        running_.store(true, std::memory_order_release);
        accept_thread_ = std::thread([this]() { accept_loop(); });
        return true;
    }

    void stop() {
        bool expected = true;
        if (!running_.compare_exchange_strong(expected, false)) return;
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        {
            std::lock_guard<std::mutex> lk(sse_mu_);
            for (int fd : sse_clients_) {
                ::shutdown(fd, SHUT_RDWR);
                ::close(fd);
            }
            sse_clients_.clear();
        }
        if (accept_thread_.joinable()) accept_thread_.join();
    }

    // Fan-out an SSE event (called off the CoreAudio RT thread!)
    void broadcast_sse(const std::string& event_name, const std::string& json_payload) {
        if (!running_.load(std::memory_order_acquire)) return;
        std::string frame = "event: " + event_name + "\ndata: " + json_payload + "\n\n";
        std::lock_guard<std::mutex> lk(sse_mu_);
        if (sse_clients_.empty()) return;
        for (auto it = sse_clients_.begin(); it != sse_clients_.end();) {
            const int fd = *it;
            ssize_t sent = ::send(fd, frame.data(), frame.size(), 0);
            if (sent <= 0) {
                ::close(fd);
                it = sse_clients_.erase(it);
            } else {
                ++it;
            }
        }
    }

private:
    static std::string mime_for_ext(const std::string& path) {
        auto ends_with = [&](const char* ext) {
            size_t el = std::strlen(ext);
            return path.size() >= el && path.compare(path.size() - el, el, ext) == 0;
        };
        if (ends_with(".html")) return "text/html; charset=utf-8";
        if (ends_with(".js")) return "application/javascript; charset=utf-8";
        if (ends_with(".css")) return "text/css; charset=utf-8";
        if (ends_with(".json")) return "application/json; charset=utf-8";
        if (ends_with(".svg")) return "image/svg+xml";
        if (ends_with(".png")) return "image/png";
        if (ends_with(".ico")) return "image/x-icon";
        return "application/octet-stream";
    }

    static bool is_safe_rel_path(const std::string& rel) {
        if (rel.empty()) return false;
        if (rel.find("..") != std::string::npos) return false;
        if (rel.find('\\') != std::string::npos) return false;
        if (rel[0] == '/') return false;
        return true;
    }

    static void send_http(int fd, int status, const std::string& reason,
                          const std::string& content_type, const std::string& body,
                          const std::string& extra_headers = "") {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
            << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            << "Cache-Control: no-store\r\n"
            << extra_headers
            << "Connection: close\r\n\r\n";
        std::string hdr = oss.str();
        ::send(fd, hdr.data(), hdr.size(), 0);
        if (!body.empty()) {
            size_t off = 0;
            while (off < body.size()) {
                ssize_t n = ::send(fd, body.data() + off, body.size() - off, 0);
                if (n <= 0) break;
                off += static_cast<size_t>(n);
            }
        }
    }

    void accept_loop() {
        while (running_.load(std::memory_order_acquire)) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd < 0) {
                if (!running_.load()) break;
                continue;
            }
            // Prevent SIGPIPE crashing the audio app on abrupt browser disconnect
            int one = 1;
            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
            std::thread([this, cfd]() { handle_client(cfd); }).detach();
        }
    }

    void handle_client(int fd) {
        // Read HTTP headers + body (bounded 2 MB)
        std::string buf;
        buf.reserve(4096);
        char chunk[4096];
        size_t header_end = std::string::npos;
        while (header_end == std::string::npos && buf.size() < 65536) {
            ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
            if (n <= 0) {
                ::close(fd);
                return;
            }
            buf.append(chunk, static_cast<size_t>(n));
            header_end = buf.find("\r\n\r\n");
        }
        if (header_end == std::string::npos) {
            ::close(fd);
            return;
        }
        std::string header = buf.substr(0, header_end);
        std::string body = buf.substr(header_end + 4);

        size_t content_len = 0;
        {
            std::string lower_hdr = header;
            for (char& ch : lower_hdr) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            size_t cl_pos = lower_hdr.find("content-length:");
            if (cl_pos != std::string::npos) {
                size_t eol = lower_hdr.find("\r\n", cl_pos);
                std::string val = lower_hdr.substr(cl_pos + 15, (eol == std::string::npos ? lower_hdr.size() : eol) - (cl_pos + 15));
                content_len = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
            }
        }
        if (content_len > 2 * 1024 * 1024) {
            send_http(fd, 413, "Payload Too Large", "application/json", "{\"ok\":false,\"error\":\"payload_too_large\"}");
            ::close(fd);
            return;
        }
        while (body.size() < content_len) {
            ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
            if (n <= 0) break;
            body.append(chunk, static_cast<size_t>(n));
        }

        // Parse request line
        size_t sp1 = header.find(' ');
        size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : header.find(' ', sp1 + 1);
        if (sp1 == std::string::npos || sp2 == std::string::npos) {
            ::close(fd);
            return;
        }
        std::string method = header.substr(0, sp1);
        std::string target = header.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qpos = target.find('?');
        std::string path = (qpos == std::string::npos) ? target : target.substr(0, qpos);

        if (method == "OPTIONS") {
            send_http(fd, 204, "No Content", "text/plain", "");
            ::close(fd);
            return;
        }

        if (method == "GET" && path == "/api/health") {
            std::string res = on_health_ ? on_health_(port_) : "{\"ok\":true}";
            send_http(fd, 200, "OK", "application/json", res);
            ::close(fd);
            return;
        }
        if (method == "GET" && path == "/api/state") {
            std::string res = on_state_ ? on_state_() : "{}";
            send_http(fd, 200, "OK", "application/json", res);
            ::close(fd);
            return;
        }
        if (method == "POST" && path == "/api/cmd") {
            std::string res = on_cmd_ ? on_cmd_(body) : "{\"ok\":false,\"error\":\"no_handler\"}";
            send_http(fd, 200, "OK", "application/json", res);
            ::close(fd);
            return;
        }
        if (method == "POST" && path == "/api/window/focus") {
            if (on_focus_) on_focus_();
            send_http(fd, 200, "OK", "application/json", "{\"ok\":true,\"focused\":true}");
            ::close(fd);
            return;
        }
        if (method == "GET" && path == "/api/events") {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: keep-alive\r\n"
                "Access-Control-Allow-Origin: *\r\n\r\n";
            if (::send(fd, hdr.data(), hdr.size(), 0) <= 0) {
                ::close(fd);
                return;
            }
            // Send immediate stateSync snapshot so newly connected views hydrate instantly
            if (on_state_) {
                std::string init_frame = "event: stateSync\ndata: " + on_state_() + "\n\n";
                if (::send(fd, init_frame.data(), init_frame.size(), 0) <= 0) {
                    ::close(fd);
                    return;
                }
            }
            std::lock_guard<std::mutex> lk(sse_mu_);
            sse_clients_.push_back(fd);
            return; // Keep socket open for SSE fan-out!
        }

        if ((method == "GET" || method == "HEAD") && (path == "/" || path == "/ui" || path == "/ui/")) {
            path = "/ui/index.html";
        }
        if ((method == "GET" || method == "HEAD") && path.rfind("/ui/", 0) == 0) {
            std::string rel = path.substr(4);
            if (!is_safe_rel_path(rel)) {
                send_http(fd, 403, "Forbidden", "application/json", "{\"ok\":false,\"error\":\"forbidden_path\"}");
                ::close(fd);
                return;
            }
            std::filesystem::path full = std::filesystem::path(ui_dir_) / rel;
            std::ifstream ifs(full, std::ios::binary);
            if (!ifs.is_open()) {
                send_http(fd, 404, "Not Found", "application/json", "{\"ok\":false,\"error\":\"not_found\"}");
                ::close(fd);
                return;
            }
            std::ostringstream oss;
            oss << ifs.rdbuf();
            send_http(fd, 200, "OK", mime_for_ext(rel), method == "HEAD" ? "" : oss.str());
            ::close(fd);
            return;
        }

        send_http(fd, 404, "Not Found", "application/json", "{\"ok\":false,\"error\":\"route_not_found\"}");
        ::close(fd);
    }

    std::string ui_dir_;
    int port_;
    int listen_fd_{-1};
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
    std::mutex sse_mu_;
    std::vector<int> sse_clients_;
    HealthFn on_health_;
    StateFn on_state_;
    CmdFn on_cmd_;
    FocusFn on_focus_;
};

} // namespace aether
