// Host walk: the watcher ring buffer (r7_trace.hpp) does nothing on the host.
#pragma once
#define WATCHER_RING_BUFFER_PUSH(x) ((void)(x))
