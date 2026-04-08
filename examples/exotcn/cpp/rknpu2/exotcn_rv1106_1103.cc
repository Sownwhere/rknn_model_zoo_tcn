#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common.h"
#include "exotcn.h"
#include "file_utils.h"

static void dump_tensor_attr(rknn_tensor_attr* attr)
{
    printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
           "zp=%d, scale=%f\n",
           attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3], attr->n_elems, attr->size,
           get_format_string(attr->fmt), get_type_string(attr->type), get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

static void infer_nct_dims(const rknn_tensor_attr* attr, int* n, int* c, int* t)
{
    if (attr->n_dims >= 3) {
        if (attr->fmt == RKNN_TENSOR_NHWC) {
            *n = attr->dims[0];
            *t = attr->dims[1];
            *c = attr->dims[2];
        } else {
            *n = attr->dims[0];
            *c = attr->dims[1];
            *t = attr->dims[2];
        }
    } else if (attr->n_dims == 2) {
        *n = 1;
        *c = attr->dims[0];
        *t = attr->dims[1];
    } else {
        *n = 1;
        *c = attr->n_elems;
        *t = 1;
    }
}

int init_exotcn_model(const char* model_path, rknn_app_context_t* app_ctx)
{
    int ret;
    int model_len = 0;
    char* model = NULL;
    rknn_context ctx = 0;

    model_len = read_data_from_file(model_path, &model);
    if (model == NULL || model_len <= 0) {
        printf("load model fail: %s\n", model_path);
        return -1;
    }

    ret = rknn_init(&ctx, model, model_len, 0, NULL);
    free(model);
    if (ret < 0) {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        printf("rknn_query IO num fail! ret=%d\n", ret);
        rknn_destroy(ctx);
        return -1;
    }
    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    printf("input tensors:\n");
    for (int i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query input attr fail! ret=%d\n", ret);
            rknn_destroy(ctx);
            return -1;
        }
        dump_tensor_attr(&(input_attrs[i]));
    }

    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    printf("output tensors:\n");
    for (int i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query output attr fail! ret=%d\n", ret);
            rknn_destroy(ctx);
            return -1;
        }
        dump_tensor_attr(&(output_attrs[i]));
    }

    memset(app_ctx, 0, sizeof(*app_ctx));
    app_ctx->rknn_ctx = ctx;
    app_ctx->io_num = io_num;
    app_ctx->input_attrs = (rknn_tensor_attr*)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr*)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    if (app_ctx->input_attrs == NULL || app_ctx->output_attrs == NULL) {
        printf("malloc attrs fail\n");
        release_exotcn_model(app_ctx);
        return -1;
    }
    memcpy(app_ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    infer_nct_dims(&input_attrs[0], &app_ctx->input_batch, &app_ctx->input_channel, &app_ctx->input_length);
    infer_nct_dims(&output_attrs[0], &app_ctx->output_batch, &app_ctx->output_channel, &app_ctx->output_length);
    printf("input shape (N,C,T)=(%d,%d,%d)\n", app_ctx->input_batch, app_ctx->input_channel, app_ctx->input_length);
    printf("output shape (N,C,T)=(%d,%d,%d)\n", app_ctx->output_batch, app_ctx->output_channel, app_ctx->output_length);
    return 0;
}

int release_exotcn_model(rknn_app_context_t* app_ctx)
{
    if (app_ctx == NULL) {
        return 0;
    }
    if (app_ctx->input_attrs != NULL) {
        free(app_ctx->input_attrs);
        app_ctx->input_attrs = NULL;
    }
    if (app_ctx->output_attrs != NULL) {
        free(app_ctx->output_attrs);
        app_ctx->output_attrs = NULL;
    }
    if (app_ctx->rknn_ctx != 0) {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }
    return 0;
}

int inference_exotcn_model(rknn_app_context_t* app_ctx, const float* input_data, int input_count, float* output_data, int output_count)
{
    if (app_ctx == NULL || input_data == NULL || output_data == NULL) {
        return -1;
    }
    if (app_ctx->io_num.n_input < 1 || app_ctx->io_num.n_output < 1) {
        return -1;
    }

    const int expected_input = app_ctx->input_attrs[0].n_elems;
    const int expected_output = app_ctx->output_attrs[0].n_elems;
    if (input_count < expected_input || output_count < expected_output) {
        printf("buffer size mismatch. expected input=%d output=%d, got input=%d output=%d\n",
               expected_input, expected_output, input_count, output_count);
        return -1;
    }

    rknn_input inputs[1];
    rknn_output outputs[1];
    memset(inputs, 0, sizeof(inputs));
    memset(outputs, 0, sizeof(outputs));

    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_FLOAT32;
    inputs[0].fmt = RKNN_TENSOR_NCHW;
    inputs[0].size = expected_input * (int)sizeof(float);
    inputs[0].buf = (void*)input_data;

    int ret = rknn_inputs_set(app_ctx->rknn_ctx, 1, inputs);
    if (ret < 0) {
        printf("rknn_inputs_set fail! ret=%d\n", ret);
        return -1;
    }

    ret = rknn_run(app_ctx->rknn_ctx, NULL);
    if (ret < 0) {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    outputs[0].index = 0;
    outputs[0].want_float = 1;
    ret = rknn_outputs_get(app_ctx->rknn_ctx, 1, outputs, NULL);
    if (ret < 0) {
        printf("rknn_outputs_get fail! ret=%d\n", ret);
        return -1;
    }

    memcpy(output_data, outputs[0].buf, expected_output * sizeof(float));
    rknn_outputs_release(app_ctx->rknn_ctx, 1, outputs);
    return 0;
}