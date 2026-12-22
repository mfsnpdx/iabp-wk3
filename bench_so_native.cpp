// CPU replay bindings for the unmodified SO sources. No worker or device calls.
#include "abp_legacy.h"
#include "abp_sqi.h"
#include "signal_processing.h"
#include "window_inference.h"
#include "iabp/model/signal/high_freq_reverse_detector.h"
#include "iabp/model/signal/signal_smoothing.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

using namespace iabp::local_algorithm::native;
constexpr int window = 6400;
constexpr int model_size = 1024;

// As in prepareWaveform and smoothHighFreqReverseForAlgorithms.
extern "C" __declspec(dllexport) int prepare_blocks(int32_t* raw) {
    const iabp::model::signal::HighFreqReverseDetector detector;
    int rejected = 0;
    for (int i = 0; i < window; i += 64) {
        std::span<int32_t> block(raw + i, 64);
        if (detector.hasHighFreqReverse(block)) {
            iabp::model::signal::replaceWithMean(block);
            ++rejected;
        }
    }
    return rejected;
}

// Engine::Impl::abpResult receives JSON floating point values even though
// FIR protocol samples were originally signed integers.
extern "C" __declspec(dllexport) int run_pressure(const float* raw, double* sqi,
                                                 float* tensor, int32_t* points,
                                                 char* error, size_t capacity) {
    int stage = 1;
    try {
        const std::vector<double> source(raw, raw + window);
        *sqi = assessAbpQuality(source, false).mean;
        stage = 2;
        if (iabp_abp_prepare_window(raw, window, tensor, model_size))
            throw std::runtime_error("invalid U-TCN input");
        stage = 3;
        const auto marks = legacyAbpLandmarks(source);
        for (const auto* column : {&marks.systolic, &marks.diastolic, &marks.dicrotic}) {
            if (column->size() > window) throw std::runtime_error("too many points");
            points[0] = static_cast<int32_t>(column->size());
            std::copy(column->begin(), column->end(), points + 1);
            points += window + 1;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::snprintf(error, capacity, "%s", ex.what());
        return stage;
    }
}

// Same decoding sequence as native/rknn_bridge.cpp::iabp_rknn_abp_beats.
extern "C" __declspec(dllexport) int decode_beats(const float* logits, int32_t* rows) {
    try {
        std::array<uint8_t, model_size> labels;
        if (iabp_four_class_decode(logits, model_size, labels.data())) return -1;
        const int n = iabp_abp_complete_beats(labels.data(), window / 8, rows, window / 8);
        for (int i = 0; i < 4 * n; ++i) rows[i] *= 8;
        return n;
    } catch (const std::exception&) {
        return -2;
    }
}
