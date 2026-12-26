/* See vy_windows.h. SPDX-License-Identifier: GPL-3.0-or-later */
#include "vy_windows.h"

#include <stdarg.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <windows.h>

#include "linenoise.h"

#undef open
#undef close
#undef pread
#undef pwrite
#undef fcntl
#undef rename
#undef isatty

enum { SOCKET_BIT = 0x40000000 };

static int failed(DWORD code) {
    switch (code) {
    case ERROR_FILE_NOT_FOUND: case ERROR_PATH_NOT_FOUND: case ERROR_INVALID_NAME: errno = ENOENT; break;
    case ERROR_ACCESS_DENIED: case ERROR_SHARING_VIOLATION: errno = EACCES; break;
    case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: case ERROR_COMMITMENT_LIMIT: errno = ENOMEM; break;
    case ERROR_INVALID_PARAMETER: errno = EINVAL; break;
    case ERROR_DISK_FULL: errno = ENOSPC; break;
    case ERROR_ALREADY_EXISTS: case ERROR_FILE_EXISTS: errno = EEXIST; break;
    default: errno = EIO;
    }
    return -1;
}

/* ------------------------------------------------------------------- start */

/* Before main: folders the engine asks the environment for, and a console that takes UTF-8 and colours. */
__attribute__((constructor)) static void begin(void) {
    char folder[MAX_PATH + 1];
    if (!getenv("TMPDIR")) {
        DWORD n = GetTempPathA(sizeof folder, folder);
        if (n && n < sizeof folder) {
            if (folder[n - 1] == '\\') folder[n - 1] = 0;
            _putenv_s("TMPDIR", folder);
        }
    }
    if (!getenv("HOME") && getenv("USERPROFILE")) _putenv_s("HOME", getenv("USERPROFILE"));
    SetConsoleOutputCP(CP_UTF8);
    for (int i = 0; i < 2; i++) {
        HANDLE out = GetStdHandle(i ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
        DWORD mode;
        if (GetConsoleMode(out, &mode)) SetConsoleMode(out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
}

/* ------------------------------------------------------------------- files */

int vy_open(const char *path, int flags, ...) {
    if ((flags & (_O_WRONLY | _O_RDWR)) || (flags & _O_CREAT)) {
        const int fd = _open(path, (flags & ~(O_DIRECT | O_NONBLOCK)) | _O_BINARY | _O_NOINHERIT, _S_IREAD | _S_IWRITE);
        return fd;
    }
    const DWORD how = FILE_FLAG_OVERLAPPED | (flags & O_DIRECT ? FILE_FLAG_NO_BUFFERING : 0);
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, how, NULL);
    if (h == INVALID_HANDLE_VALUE) return failed(GetLastError());
    const int fd = _open_osfhandle((intptr_t)h, _O_RDONLY | _O_BINARY | _O_NOINHERIT);
    if (fd < 0) CloseHandle(h);
    return fd;
}

int vy_close(int fd) {
    if (fd >= SOCKET_BIT) return closesocket((SOCKET)(fd - SOCKET_BIT)) ? (errno = EBADF, -1) : 0;
    return _close(fd);
}

/* Each thread waits on an event of its own, which the system takes back when the thread ends. */
static pthread_key_t event_key;
static pthread_once_t event_once = PTHREAD_ONCE_INIT;
static void event_free(void *event) { CloseHandle(event); }
static void event_make_key(void) { pthread_key_create(&event_key, event_free); }

ssize_t vy_pread(int fd, void *to, size_t bytes, int64_t offset) {
    pthread_once(&event_once, event_make_key);
    HANDLE event = pthread_getspecific(event_key);
    if (!event) {
        event = CreateEventA(NULL, TRUE, FALSE, NULL);
        if (!event) return failed(GetLastError());
        pthread_setspecific(event_key, event);
    }
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return errno = EBADF, -1;
    OVERLAPPED at = {.Offset = (DWORD)offset, .OffsetHigh = (DWORD)((uint64_t)offset >> 32), .hEvent = event};
    const DWORD want = bytes > (1u << 30) ? 1u << 30 : (DWORD)bytes;
    DWORD got = 0;
    if (!ReadFile(h, to, want, NULL, &at) && GetLastError() != ERROR_IO_PENDING) {
        const DWORD code = GetLastError();
        return code == ERROR_HANDLE_EOF ? 0 : failed(code);
    }
    if (!GetOverlappedResult(h, &at, &got, TRUE)) {
        const DWORD code = GetLastError();
        return code == ERROR_HANDLE_EOF ? 0 : failed(code);
    }
    return got;
}

/* Files opened for writing are not overlapped: the system does one write after the other, each at its offset. */
ssize_t vy_pwrite(int fd, const void *from, size_t bytes, int64_t offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return errno = EBADF, -1;
    OVERLAPPED at = {.Offset = (DWORD)offset, .OffsetHigh = (DWORD)((uint64_t)offset >> 32)};
    DWORD done = 0;
    return WriteFile(h, from, bytes > (1u << 30) ? 1u << 30 : (DWORD)bytes, &done, &at) ? (ssize_t)done : failed(GetLastError());
}

int vy_fcntl(int fd, int what, ...) {
    va_list list;
    va_start(list, what);
    const int value = va_arg(list, int);
    va_end(list);
    if (what == F_DUPFD_CLOEXEC) return _dup(fd);
    if (what == F_SETFL && fd >= SOCKET_BIT) {
        u_long on = (value & O_NONBLOCK) != 0;
        return ioctlsocket((SOCKET)(fd - SOCKET_BIT), FIONBIO, &on) ? (errno = EINVAL, -1) : 0;
    }
    return 0;
}

int vy_rename(const char *from, const char *to) {
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING) ? 0 : failed(GetLastError());
}

int vy_isatty(int fd) {
    DWORD mode;
    return GetConsoleMode((HANDLE)_get_osfhandle(fd), &mode) != 0;
}

BOOLEAN NTAPI SystemFunction036(PVOID, ULONG); /* RtlGenRandom in advapi32 */
bool vy_random(void *to, size_t bytes) { return SystemFunction036(to, (ULONG)bytes); }

/* ------------------------------------------------------------------ memory */

static DWORD protection_of(int protection) {
    return protection & PROT_WRITE ? PAGE_READWRITE : protection & PROT_READ ? PAGE_READONLY : PAGE_NOACCESS;
}

void *mmap(void *at, size_t bytes, int protection, int flags, int fd, int64_t offset) {
    if (flags & MAP_ANONYMOUS) {
        void *p = VirtualAlloc(at, bytes, MEM_RESERVE | (protection ? MEM_COMMIT : 0), protection_of(protection));
        return p ? p : (failed(GetLastError()), MAP_FAILED);
    }
    if (protection & PROT_WRITE) return errno = EINVAL, MAP_FAILED; /* the engine only reads mapped files */
    HANDLE map = CreateFileMappingA((HANDLE)_get_osfhandle(fd), NULL, PAGE_READONLY, 0, 0, NULL);
    if (!map) return failed(GetLastError()), MAP_FAILED;
    void *p = MapViewOfFile(map, FILE_MAP_READ, (DWORD)((uint64_t)offset >> 32), (DWORD)offset, bytes);
    if (!p) failed(GetLastError());
    CloseHandle(map); /* the view keeps it */
    return p ? p : MAP_FAILED;
}

int munmap(void *at, size_t bytes) {
    (void)bytes;
    MEMORY_BASIC_INFORMATION is;
    if (!VirtualQuery(at, &is, sizeof is)) return failed(GetLastError());
    if (is.AllocationBase != at) return errno = EINVAL, -1; /* only whole mappings */
    const BOOL ok = is.Type == MEM_MAPPED ? UnmapViewOfFile(at) : VirtualFree(at, 0, MEM_RELEASE);
    return ok ? 0 : failed(GetLastError());
}

int mprotect(void *at, size_t bytes, int protection) {
    MEMORY_BASIC_INFORMATION is;
    DWORD before;
    if (!VirtualQuery(at, &is, sizeof is)) return failed(GetLastError());
    const BOOL ok = is.State == MEM_RESERVE ? VirtualAlloc(at, bytes, MEM_COMMIT, protection_of(protection)) != NULL
                                            : VirtualProtect(at, bytes, protection_of(protection), &before);
    return ok ? 0 : failed(GetLastError());
}

int madvise(void *at, size_t bytes, int advice) {
    if (advice == MADV_WILLNEED) {
        WIN32_MEMORY_RANGE_ENTRY range = {at, bytes};
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
    } else if (advice == MADV_DONTNEED) {
        VirtualUnlock(at, bytes); /* takes pages that are not locked out of the process; the file cache keeps them while there is room */
    }
    return 0;
}

int mlock(const void *at, size_t bytes) { return VirtualLock((void *)at, bytes) ? 0 : failed(GetLastError()); }
int munlock(const void *at, size_t bytes) { return VirtualUnlock((void *)at, bytes) ? 0 : failed(GetLastError()); }

/* ------------------------------------------------------- computer and time */

long vy_sysconf(int what) {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return what == _SC_PAGESIZE ? (long)info.dwPageSize : (long)info.dwNumberOfProcessors;
}

static pthread_key_t timer_key;
static pthread_once_t timer_once = PTHREAD_ONCE_INIT;
static void timer_make_key(void) { pthread_key_create(&timer_key, event_free); }

void vy_sleep_us(uint64_t us) {
    pthread_once(&timer_once, timer_make_key);
    HANDLE timer = pthread_getspecific(timer_key);
    if (!timer) {
        timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (timer) pthread_setspecific(timer_key, timer);
    }
    LARGE_INTEGER due = {.QuadPart = -(LONGLONG)(us * 10)};
    if (timer && SetWaitableTimer(timer, &due, 0, NULL, NULL, FALSE)) WaitForSingleObject(timer, INFINITE);
    else Sleep((DWORD)((us + 999) / 1000));
}

/* ----------------------------------------------------------------- signals */

/* Ctrl+C and Ctrl+Break are SIGINT, closing the window SIGTERM. The handler runs on a thread of the system's. */
static _Atomic(void (*)(int)) handlers[2];

static BOOL WINAPI on_event(DWORD event) {
    const int term = event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT;
    void (*handler)(int) = atomic_load(&handlers[term]);
    if (!handler) return FALSE;
    handler(term ? SIGTERM : SIGINT);
    if (term) Sleep(10000); /* the system ends the program when this returns, and after some seconds anyway */
    return TRUE;
}

int vy_sigaction(int sig, const struct sigaction *to, struct sigaction *before) {
    if (sig != SIGINT && sig != SIGTERM) return errno = EINVAL, -1;
    static atomic_flag on = ATOMIC_FLAG_INIT;
    if (!atomic_flag_test_and_set(&on)) SetConsoleCtrlHandler(on_event, TRUE);
    void (*was)(int) = atomic_load(&handlers[sig == SIGTERM]);
    if (to) atomic_store(&handlers[sig == SIGTERM], to->sa_handler);
    if (before) *before = (struct sigaction){.sa_handler = was};
    return 0;
}

/* ----------------------------------------------------------------- sockets */

#undef socket
#undef accept
#undef bind
#undef connect
#undef listen
#undef shutdown
#undef send
#undef recv
#undef poll
#undef setsockopt
#undef getsockopt
#undef getaddrinfo

static SOCKET handle(int fd) { return fd >= SOCKET_BIT ? (SOCKET)(fd - SOCKET_BIT) : INVALID_SOCKET; }

static int socket_failed(void) {
    switch (WSAGetLastError()) {
    case WSAEWOULDBLOCK: case WSAETIMEDOUT: errno = EAGAIN; break; /* a limit of SO_RCVTIMEO is EAGAIN elsewhere */
    case WSAEINTR: errno = EINTR; break;
    case WSAEINPROGRESS: case WSAEALREADY: errno = EINPROGRESS; break;
    case WSAECONNRESET: case WSAECONNABORTED: case WSAENETRESET: errno = ECONNRESET; break;
    case WSAESHUTDOWN: errno = EPIPE; break;
    case WSAECONNREFUSED: errno = ECONNREFUSED; break;
    case WSAEADDRINUSE: errno = EADDRINUSE; break;
    case WSAEACCES: errno = EACCES; break;
    case WSAEADDRNOTAVAIL: errno = EADDRNOTAVAIL; break;
    case WSAENOTSOCK: case WSAEBADF: errno = EBADF; break;
    case WSAEINVAL: errno = EINVAL; break;
    case WSAENOTCONN: errno = ENOTCONN; break;
    case WSAEHOSTUNREACH: case WSAENETUNREACH: errno = EHOSTUNREACH; break;
    default: errno = EIO;
    }
    return -1;
}

static pthread_once_t winsock = PTHREAD_ONCE_INIT;
static void winsock_start(void) {
    WSADATA data;
    WSAStartup(MAKEWORD(2, 2), &data);
}

static int number(SOCKET s) {
    if (s == INVALID_SOCKET) return socket_failed();
    if (s >= SOCKET_BIT) return closesocket(s), errno = EMFILE, -1; /* handles are small numbers */
    SetHandleInformation((HANDLE)s, HANDLE_FLAG_INHERIT, 0);
    return (int)s + SOCKET_BIT;
}

int vy_socket(int family, int type, int protocol) {
    pthread_once(&winsock, winsock_start);
    return number(socket(family, type, protocol));
}
int vy_accept(int fd, struct sockaddr *from, int *bytes) { return number(accept(handle(fd), from, bytes)); }
int vy_bind(int fd, const struct sockaddr *to, int bytes) { return bind(handle(fd), to, bytes) ? socket_failed() : 0; }
int vy_connect(int fd, const struct sockaddr *to, int bytes) { return connect(handle(fd), to, bytes) ? socket_failed() : 0; }
int vy_listen(int fd, int backlog) { return listen(handle(fd), backlog) ? socket_failed() : 0; }
int vy_shutdown(int fd, int how) { return shutdown(handle(fd), how) ? socket_failed() : 0; }

/* Whether the socket can be read or written now, for MSG_DONTWAIT. */
static bool ready(SOCKET s, short events) {
    WSAPOLLFD p = {.fd = s, .events = events};
    if (WSAPoll(&p, 1, 0) > 0) return true;
    errno = EAGAIN;
    return false;
}

ssize_t vy_send(int fd, const void *from, size_t bytes, int flags) {
    if ((flags & MSG_DONTWAIT) && !ready(handle(fd), POLLOUT)) return -1;
    /* A blocking send of Windows waits until everything has left, so give it little at a time where that matters. */
    const int most = flags & MSG_DONTWAIT ? 1 << 16 : 1 << 30;
    const int n = send(handle(fd), from, bytes > (size_t)most ? most : (int)bytes, flags & ~MSG_DONTWAIT);
    return n == SOCKET_ERROR ? socket_failed() : n;
}

ssize_t vy_recv(int fd, void *to, size_t bytes, int flags) {
    if ((flags & MSG_DONTWAIT) && !ready(handle(fd), POLLIN)) return -1;
    const int n = recv(handle(fd), to, bytes > (1u << 30) ? 1 << 30 : (int)bytes, flags & ~MSG_DONTWAIT);
    return n == SOCKET_ERROR ? socket_failed() : n;
}

int vy_poll(struct pollfd *list, unsigned count, int timeout_ms) {
    WSAPOLLFD own[16];
    if (count > 16) return errno = EINVAL, -1;
    for (unsigned i = 0; i < count; i++) own[i] = (WSAPOLLFD){.fd = handle((int)list[i].fd), .events = list[i].events};
    const int n = WSAPoll(own, count, timeout_ms);
    if (n == SOCKET_ERROR) return socket_failed();
    for (unsigned i = 0; i < count; i++) list[i].revents = own[i].revents;
    return n;
}

int vy_setsockopt(int fd, int level, int name, const void *value, int bytes) {
    DWORD ms;
    if (level == SOL_SOCKET && (name == SO_RCVTIMEO || name == SO_SNDTIMEO) && bytes == (int)sizeof(struct timeval)) {
        const struct timeval *t = value;
        ms = (DWORD)(t->tv_sec * 1000 + t->tv_usec / 1000);
        value = &ms, bytes = sizeof ms;
    }
    /* On Windows this would let two servers have one port; without it a port is free again at once anyway. */
    if (level == SOL_SOCKET && name == SO_REUSEADDR) return 0;
    return setsockopt(handle(fd), level, name, value, bytes) ? socket_failed() : 0;
}
int vy_getsockopt(int fd, int level, int name, void *value, int *bytes) {
    return getsockopt(handle(fd), level, name, value, bytes) ? socket_failed() : 0;
}
int vy_getaddrinfo(const char *host, const char *port, const struct addrinfo *hints, struct addrinfo **out) {
    pthread_once(&winsock, winsock_start);
    return getaddrinfo(host, port, hints, out);
}

/* ------------------------------------------------------ reading a line */
/* The Windows console edits lines and keeps their history itself, so linenoise.c is not needed here. */

void linenoiseSetMultiLine(int on) { (void)on; }
int linenoiseHistorySetMaxLen(int lines) { return (void)lines, 1; }
int linenoiseHistoryLoad(const char *path) { return (void)path, 0; }
int linenoiseHistorySave(const char *path) { return (void)path, 0; }
int linenoiseHistoryAdd(const char *line) { return (void)line, 1; }
void linenoiseFree(void *line) { free(line); }

char *linenoise(const char *prompt) {
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    size_t room = 4096, used = 0;
    if (GetConsoleMode(in, &mode)) {
        wchar_t *wide = malloc(room * sizeof *wide);
        printf("%s", prompt);
        fflush(stdout);
        for (;;) {
            DWORD got = 0;
            if (!wide || !ReadConsoleW(in, wide + used, (DWORD)(room - used), &got, NULL) || !got) { free(wide); return NULL; }
            used += got;
            if (wide[used - 1] == L'\n') break;
            if (used == room) {
                wchar_t *more = realloc(wide, (room *= 2) * sizeof *wide);
                if (!more) { free(wide); return NULL; }
                wide = more;
            }
        }
        while (used && (wide[used - 1] == L'\n' || wide[used - 1] == L'\r')) used--;
        if (used && wide[0] == 26) { free(wide); return NULL; } /* Ctrl+Z ends the input */
        const int n = WideCharToMultiByte(CP_UTF8, 0, wide, (int)used, NULL, 0, NULL, NULL);
        char *line = malloc((size_t)n + 1);
        if (line) {
            WideCharToMultiByte(CP_UTF8, 0, wide, (int)used, line, n, NULL, NULL);
            line[n] = 0;
        }
        free(wide);
        return line;
    }
    char *line = malloc(room);
    while (line && fgets(line + used, (int)(room - used), stdin)) {
        used += strlen(line + used);
        if (used && line[used - 1] == '\n') { line[--used] = 0; return line; }
        char *more = realloc(line, room *= 2);
        if (!more) break;
        line = more;
    }
    if (line && used) return line;
    free(line);
    return NULL;
}
