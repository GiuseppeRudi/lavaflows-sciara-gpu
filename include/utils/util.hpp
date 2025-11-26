#ifndef __UTIL_HDR
#define __UTIL_HDR

#if defined(_WIN32)
#include <windows.h>
typedef unsigned __int64 uint64_t;
#elif defined(__APPLE__) || defined(__MACOSX)
#include <sys/time.h>
#else
#include <stdint.h>
#include <unistd.h>
#endif

#include <iostream>
#include <fstream>
#include <string>
#include <cstdlib>

namespace util {

// ------------------------------
//  Function declarations
// ------------------------------
std::string loadProgram(std::string input);

// ------------------------------
//  Timer class declaration
// ------------------------------
class Timer
{
private:
#if defined(_WIN32)
    LARGE_INTEGER frequency_;
    DWORD         startTick_;
    LONGLONG      prevElapsedTime_;
    LARGE_INTEGER startTime_;
#elif defined(__APPLE__) || defined(__MACOSX)
    struct timeval startTime_;
#else
    struct timespec startTime_;
#endif

    template <typename T>
    T _max(T a, T b)
    {
        return (a > b ? a : b);
    }

    uint64_t getTime(unsigned long long scale);

public:
    Timer();
    ~Timer();

    void reset();

    uint64_t getTimeMilliseconds(void);
    uint64_t getTimeNanoseconds(void);
    uint64_t getTimeMicroseconds(void);

    float getMillisecondsTickRate(void);
    float getNanosecondsTickRate(void);
    float getMicrosecondsTickRate(void);
};

} // namespace util

#endif // __UTIL_HDR
