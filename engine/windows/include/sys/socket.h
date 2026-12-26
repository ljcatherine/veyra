/* Sockets on Windows: ints like files, with errno. See ../../vy_windows.c.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_WINDOWS_SOCKET_H
#define VY_WINDOWS_SOCKET_H

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#undef near
#undef far
#undef small
#undef ERROR
#undef IN
#undef OUT

#include <stddef.h>
#include <sys/types.h>

#define SHUT_RD SD_RECEIVE
#define SHUT_WR SD_SEND
#define SHUT_RDWR SD_BOTH
#define MSG_DONTWAIT 0x40000000 /* asks whether the socket is ready first */

int vy_socket(int family, int type, int protocol);
int vy_accept(int fd, struct sockaddr *from, int *bytes);
int vy_bind(int fd, const struct sockaddr *to, int bytes);
int vy_connect(int fd, const struct sockaddr *to, int bytes);
int vy_listen(int fd, int backlog);
int vy_shutdown(int fd, int how);
ssize_t vy_send(int fd, const void *from, size_t bytes, int flags);
ssize_t vy_recv(int fd, void *to, size_t bytes, int flags);
int vy_poll(struct pollfd *list, unsigned count, int timeout_ms);
/* SO_RCVTIMEO and SO_SNDTIMEO take a struct timeval here as elsewhere. */
int vy_setsockopt(int fd, int level, int name, const void *value, int bytes);
int vy_getsockopt(int fd, int level, int name, void *value, int *bytes);
int vy_getaddrinfo(const char *host, const char *port, const struct addrinfo *hints, struct addrinfo **out);

#define socket(family, type, protocol) vy_socket(family, type, protocol)
#define accept(fd, from, bytes) vy_accept(fd, from, bytes)
#define bind(fd, to, bytes) vy_bind(fd, to, bytes)
#define connect(fd, to, bytes) vy_connect(fd, to, (int)(bytes))
#define listen(fd, backlog) vy_listen(fd, backlog)
#define shutdown(fd, how) vy_shutdown(fd, how)
#define send(fd, from, bytes, flags) vy_send(fd, from, bytes, flags)
#define recv(fd, to, bytes, flags) vy_recv(fd, to, bytes, flags)
#define poll(list, count, timeout_ms) vy_poll(list, count, timeout_ms)
#define setsockopt(fd, level, name, value, bytes) vy_setsockopt(fd, level, name, value, bytes)
#define getsockopt(fd, level, name, value, bytes) vy_getsockopt(fd, level, name, value, bytes)
#undef getaddrinfo
#define getaddrinfo(host, port, hints, out) vy_getaddrinfo(host, port, hints, out)

#endif
