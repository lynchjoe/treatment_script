/* macOS stand-in for the Linux header (see ../linuxshim.h): declarations only */
#pragma once
#include <sys/types.h>
#define sendfile linux_sendfile
ssize_t linux_sendfile(int, int, off_t*, size_t);
