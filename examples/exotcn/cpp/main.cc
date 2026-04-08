// Copyright (c) 2023 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/*-------------------------------------------
                Includes
-------------------------------------------*/
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cmath>
#include <vector>

#include "exotcn.h"
#include "file_utils.h"

/*-------------------------------------------
                  Main Function
-------------------------------------------*/
static bool load_float_file(const char* path, std::vector<float>* out)
{
    char* data = NULL;
    int bytes = read_data_from_file(path, &data);
    if (bytes <= 0 || data == NULL) {
        printf("read file fail: %s\n", path);
        return false;
    }
    if (bytes % (int)sizeof(float) != 0) {
        printf("file size is not multiple of float32: %s, bytes=%d\n", path, bytes);
        free(data);
        return false;
    }
    int count = bytes / (int)sizeof(float);
    out->resize(count);
    memcpy(out->data(), data, bytes);
    free(data);
    return true;
}

static bool save_float_file(const char* path, const float* data, int count)
{
    FILE* fp = fopen(path, "wb");
    if (fp == NULL) {
        printf("open output file fail: %s\n", path);
        return false;
    }
    size_t wrote = fwrite(data, sizeof(float), count, fp);
    fclose(fp);
    return (int)wrote == count;
}

static void print_rmse(const std::vector<float>& pred, const std::vector<float>& label, int channels, int seq_len, int model_history, int delay)
{
    for (int c = 0; c < channels; c++) {
        int start_t = model_history;
        int pred_start = start_t + (delay > 0 ? delay : 0);
        int label_start = start_t;
        int valid_len = seq_len - start_t - (delay > 0 ? delay : 0);
        if (valid_len <= 0) {
            printf("channel[%d] RMSE: insufficient valid length\n", c);
            continue;
        }
        double se = 0.0;
        for (int t = 0; t < valid_len; t++) {
            int p_idx = c * seq_len + pred_start + t;
            int l_idx = c * seq_len + label_start + t;
            double diff = (double)pred[p_idx] - (double)label[l_idx];
            se += diff * diff;
        }
        double rmse = sqrt(se / (double)valid_len);
        printf("channel[%d] RMSE: %.6f\n", c, rmse);
    }
}

int main(int argc, char** argv)
{
    if (argc < 4) {
        printf("Usage:\n");
        printf("  %s <model_path> <input_f32_bin> <output_f32_bin> [label_f32_bin] [model_history] [delay]\n", argv[0]);
        printf("Description:\n");
        printf("  input_f32_bin shape should be [1, C, T] flattened in NCHW order.\n");
        printf("  If label_f32_bin is provided (shape [1, C, T]), RMSE will be printed.\n");
        return -1;
    }

    const char* model_path = argv[1];
    const char* input_path = argv[2];
    const char* output_path = argv[3];
    const char* label_path = (argc >= 5) ? argv[4] : NULL;
    int model_history = (argc >= 6) ? atoi(argv[5]) : 50;
    int delay = (argc >= 7) ? atoi(argv[6]) : 0;

    int ret = 0;
    int status = 0;
    rknn_app_context_t rknn_app_ctx;
    memset(&rknn_app_ctx, 0, sizeof(rknn_app_context_t));
    int expected_input = 0;
    int output_count = 0;
    std::vector<float> output_data;

    ret = init_exotcn_model(model_path, &rknn_app_ctx);
    if (ret != 0) {
        printf("init_exotcn_model fail! ret=%d model_path=%s\n", ret, model_path);
        return -1;
    }
    expected_input = rknn_app_ctx.input_attrs[0].n_elems;
    output_count = rknn_app_ctx.output_attrs[0].n_elems;
    output_data.assign(output_count, 0.f);

    std::vector<float> input_data;
    if (!load_float_file(input_path, &input_data)) {
        status = -1;
        goto out;
    }
    if ((int)input_data.size() != expected_input) {
        printf("input size mismatch, expected %d floats, got %d\n", expected_input, (int)input_data.size());
        status = -1;
        goto out;
    }
    ret = inference_exotcn_model(&rknn_app_ctx, input_data.data(), (int)input_data.size(), output_data.data(), output_count);
    if (ret != 0) {
        printf("inference_exotcn_model fail! ret=%d\n", ret);
        status = -1;
        goto out;
    }

    if (!save_float_file(output_path, output_data.data(), output_count)) {
        printf("save output fail: %s\n", output_path);
        status = -1;
        goto out;
    }
    printf("save output success: %s (%d float32)\n", output_path, output_count);

    if (label_path != NULL) {
        std::vector<float> label_data;
        if (!load_float_file(label_path, &label_data)) {
            status = -1;
            goto out;
        }
        if ((int)label_data.size() != output_count) {
            printf("label size mismatch, expected %d floats, got %d\n", output_count, (int)label_data.size());
            status = -1;
            goto out;
        }
        print_rmse(output_data, label_data, rknn_app_ctx.output_channel, rknn_app_ctx.output_length, model_history, delay);
    }

out:
    ret = release_exotcn_model(&rknn_app_ctx);
    if (ret != 0) {
        printf("release_exotcn_model fail! ret=%d\n", ret);
        status = -1;
    }

    return status;
}
