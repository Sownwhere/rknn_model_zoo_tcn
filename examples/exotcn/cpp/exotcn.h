#ifndef _RKNN_DEMO_EXOTCN_H_
#define _RKNN_DEMO_EXOTCN_H_

#include "rknn_api.h"
#include "common.h"

typedef struct {
    char *dma_buf_virt_addr;
    int dma_buf_fd;
    size_t size;
}rknn_dma_buf;

typedef struct {
    rknn_context rknn_ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr* input_attrs;
    rknn_tensor_attr* output_attrs;
#if defined(RV1106_1103) 
    rknn_tensor_mem* input_mems[1];
    rknn_tensor_mem* output_mems[1];
    rknn_dma_buf img_dma_buf;
#endif
    int input_batch;
    int input_channel;
    int input_length;
    int output_batch;
    int output_channel;
    int output_length;
} rknn_app_context_t;

int init_exotcn_model(const char* model_path, rknn_app_context_t* app_ctx);

int release_exotcn_model(rknn_app_context_t* app_ctx);

int inference_exotcn_model(rknn_app_context_t* app_ctx, const float* input_data, int input_count, float* output_data, int output_count);

#endif //_RKNN_DEMO_EXOTCN_H_