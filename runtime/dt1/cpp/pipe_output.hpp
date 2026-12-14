// Camera output must remain interruptible when its reader stops consuming.
// A blocking iostream write can otherwise prevent pipeline.stop() on SIGTERM.
#pragma once
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>

namespace dt1 {
inline void nonblocking_output(int fd) {
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0)
        throw std::runtime_error("Could not make camera output interruptible");
}

inline bool write_output(int fd, const void *data, size_t size,
                         const volatile std::sig_atomic_t &running) {
    const auto *cursor = static_cast<const char *>(data);
    while (running && size) {
        ssize_t n = write(fd, cursor, size);
        if (n > 0) { cursor += n; size -= static_cast<size_t>(n); continue; }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && errno == EPIPE) return false;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd output{fd, POLLOUT, 0};
            int result = poll(&output, 1, 100);
            if (result < 0 && errno != EINTR)
                throw std::runtime_error("Camera output poll failed");
            if (result > 0 && (output.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
            continue;
        }
        throw std::runtime_error("Camera output write failed");
    }
    return running && size == 0;
}
} // namespace dt1
