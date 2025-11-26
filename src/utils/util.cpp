#include "../../include/utils/util.hpp"

namespace util {

// ==============================
// loadProgram implementation
// ==============================
std::string loadProgram(std::string input)
{
    std::ifstream stream(input.c_str());
    if (!stream.is_open()) {
        std::cout << "Cannot open file: " << input << std::endl;
        exit(1);
    }

    return std::string(
        std::istreambuf_iterator<char>(stream),
        std::istreambuf_iterator<char>());
}

// ==============================
// Timer implementation
// ==============================

Timer::Timer()
{
#if defined(_WIN32)
    QueryPerformanceFrequency(&frequency_);
#endif
    reset();
}

Timer::~Timer() {}

void Timer::reset()
{
#if defined(_WIN32)
    QueryPerformanceCounter(&startTime_);
    startTick_ = GetTickCount();
    prevElapsedTime_ = 0;
#elif defined(__APPLE__) || defined(__MACOSX)
    gettimeofday(&startTime_, 0);
#else
    ::clock_gettime(CLOCK_MONOTONIC, &startTime_);
#endif
}

uint64_t Timer::getTime(unsigned long long scale)
{
    uint64_t ticks;

#if defined(_WIN32)
    LARGE_INTEGER currentTime;
    QueryPerformanceCounter(&currentTime);
    LONGLONG elapsedTime = currentTime.QuadPart - startTime_.QuadPart;

    unsigned long msecTicks =
        (unsigned long)(1000 * elapsedTime / frequency_.QuadPart);

    unsigned long elapsedTicks = GetTickCount() - startTick_;
    signed long msecOff = (signed long)(msecTicks - elapsedTicks);
    if (msecOff < -100 || msecOff > 100) {
        LONGLONG msecAdjustment =
            _max(msecOff * frequency_.QuadPart / 1000,
                 elapsedTime - prevElapsedTime_);
        startTime_.QuadPart += msecAdjustment;
        elapsedTime -= msecAdjustment;
    }

    prevElapsedTime_ = elapsedTime;

    ticks = (uint64_t)(scale * elapsedTime / frequency_.QuadPart);

#elif defined(__APPLE__) || defined(__MACOSX)

    struct timeval tv;
    gettimeofday(&tv, 0);

    if ((tv.tv_usec - startTime_.tv_usec) < 0)
    {
        ticks = (uint64_t)(tv.tv_sec - startTime_.tv_sec - 1) * scale
            + (uint64_t)((1000000ULL + tv.tv_usec - startTime_.tv_usec)
                * scale / 1000000ULL);
    }
    else
    {
        ticks = (uint64_t)(tv.tv_sec - startTime_.tv_sec) * scale
            + (uint64_t)((tv.tv_usec - startTime_.tv_usec)
                * scale / 1000000ULL);
    }

#else

    struct timespec tp;
    clock_gettime(CLOCK_MONOTONIC, &tp);

    if ((tp.tv_nsec - startTime_.tv_nsec) < 0)
    {
        ticks = (uint64_t)(tp.tv_sec - startTime_.tv_sec - 1) * scale
            + (uint64_t)((1000000000ULL + tp.tv_nsec - startTime_.tv_nsec)
                * scale / 1000000000ULL);
    }
    else
    {
        ticks = (uint64_t)(tp.tv_sec - startTime_.tv_sec) * scale
            + (uint64_t)((tp.tv_nsec - startTime_.tv_nsec)
                * scale / 1000000000ULL);
    }

#endif
    return ticks;
}

uint64_t Timer::getTimeMilliseconds(void)
{
    return getTime(1000ULL);
}

uint64_t Timer::getTimeNanoseconds(void)
{
    return getTime(1000000000ULL);
}

uint64_t Timer::getTimeMicroseconds(void)
{
    return getTime(1000000ULL);
}

float Timer::getMillisecondsTickRate(void)
{
    return 1000.f;
}

float Timer::getNanosecondsTickRate(void)
{
    return 1000000000.f;
}

float Timer::getMicrosecondsTickRate(void)
{
    return 1000000.f;
}

} // namespace util
