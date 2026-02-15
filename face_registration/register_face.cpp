#include <gst/gst.h>
#include <glib.h>
#include <iostream>
#include <vector>
#include <string>
#include <numeric>
#include <cmath>
#include <fstream>
#include <cuda_runtime_api.h>

#include "nvdsmeta.h"
#include "nvdsinfer.h"

#include "gstnvdsmeta.h"
#include "gstnvdsinfer.h"


#define MAX_FRAMES_TO_PROCESS 60  // Analyze 60 frames (~2 seconds)
#define MIN_CONFIDENCE 0.6        // Only trust clear faces

// Global storage for embeddings
std::vector<std::vector<float>> collected_embeddings;
bool processing_finished = false;

// L2 Normalization
void normalize_vector(std::vector<float>& vec) {
    float sum = 0.0f;
    for (float val : vec) sum += val * val;
    float norm = std::sqrt(sum);
    if (norm > 1e-6) {
        for (float& val : vec) val /= norm;
    }
}

// Probe to extract embeddings
GstPadProbeReturn extraction_probe(GstPad *pad, GstPadProbeInfo *info, gpointer user_data) {
    GstBuffer *buf = (GstBuffer *)info->data;
    NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta(buf);
    
    if (!batch_meta) return GST_PAD_PROBE_OK;

    for (NvDsMetaList *l_frame = batch_meta->frame_meta_list; l_frame != NULL; l_frame = l_frame->next) {
        NvDsFrameMeta *frame_meta = (NvDsFrameMeta *)(l_frame->data);
        
        for (NvDsMetaList *l_obj = frame_meta->obj_meta_list; l_obj != NULL; l_obj = l_obj->next) {
            NvDsObjectMeta *obj_meta = (NvDsObjectMeta *)(l_obj->data);
            
            // Filter for Face Class (0) from PGIE (1)
            if (obj_meta->unique_component_id == 1 && obj_meta->class_id == 0) {
                
                // Look for Tensor Meta (ArcFace output)
                for (NvDsMetaList *l_user = obj_meta->obj_user_meta_list; l_user != NULL; l_user = l_user->next) {
                    NvDsUserMeta *user_meta = (NvDsUserMeta *)(l_user->data);
                    if (user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META) {
                        NvDsInferTensorMeta *tensor_meta = (NvDsInferTensorMeta *)(user_meta->user_meta_data);
                        
                        // Ensure it's from SGIE (ID 2)
                        if (tensor_meta->unique_id == 2 && tensor_meta->num_output_layers > 0) {
                            
                            // Get Pointer (GPU or CPU)
                            void *src_ptr = tensor_meta->out_buf_ptrs_dev[0] ? 
                                          tensor_meta->out_buf_ptrs_dev[0] : 
                                          tensor_meta->out_buf_ptrs_host[0];

                            if (src_ptr) {
                                NvDsInferLayerInfo *layer = &tensor_meta->output_layers_info[0];
                                unsigned int numElements = layer->inferDims.numElements;
                                std::vector<float> embedding(numElements);
                                
                                // Copy
                                cudaMemcpy(embedding.data(), src_ptr, numElements * sizeof(float), cudaMemcpyDefault);
                                normalize_vector(embedding);
                                
                                // Store
                                collected_embeddings.push_back(embedding);
                                
                                if (collected_embeddings.size() % 10 == 0) {
                                    g_print("Collected %lu/%d samples...\n", collected_embeddings.size(), MAX_FRAMES_TO_PROCESS);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    
    if (collected_embeddings.size() >= MAX_FRAMES_TO_PROCESS) {
        processing_finished = true;
        return GST_PAD_PROBE_DROP; 
    }
    
    return GST_PAD_PROBE_OK;
}

static gboolean bus_call(GstBus *bus, GstMessage *msg, gpointer data) {
    GMainLoop *loop = (GMainLoop *) data;
    switch (GST_MESSAGE_TYPE(msg)) {
        case GST_MESSAGE_EOS:
            g_print("End of stream\n");
            g_main_loop_quit(loop);
            break;
        case GST_MESSAGE_ERROR: {
            gchar *debug;
            GError *error;
            gst_message_parse_error(msg, &error, &debug);
            g_printerr("Error: %s\n", error->message);
            g_error_free(error);
            g_free(debug);
            g_main_loop_quit(loop);
            break;
        }
        default: break;
    }
    return TRUE;
}

int main(int argc, char *argv[]) {
    if (argc != 4) {
        g_printerr("Usage: %s <Video_File_Path> <Person_Name> <Output_DB_Path>\n", argv[0]);
        return -1;
    }

    std::string video_path = argv[1];
    std::string person_name = argv[2];
    std::string db_path = argv[3];

    gst_init(&argc, &argv);
    GMainLoop *loop = g_main_loop_new(NULL, FALSE);

    // --- Build Pipeline ---
    // source -> demux -> decode -> streamux -> pgie -> sgie -> fakesink
    
    GstElement *pipeline = gst_pipeline_new("registration-pipeline");
    GstElement *source = gst_element_factory_make("filesrc", "file-source");
    GstElement *demux = gst_element_factory_make("qtdemux", "demuxer"); // Assuming MP4/MOV
    GstElement *parser = gst_element_factory_make("h264parse", "h264-parser");
    GstElement *decoder = gst_element_factory_make("nvv4l2decoder", "decoder");
    GstElement *streammux = gst_element_factory_make("nvstreammux", "muxer");
    GstElement *pgie = gst_element_factory_make("nvinfer", "primary-gie");
    GstElement *sgie = gst_element_factory_make("nvinfer", "secondary-gie");
    GstElement *sink = gst_element_factory_make("fakesink", "sink");

    if (!pipeline || !source || !pgie || !sgie) {
        g_printerr("Failed to create elements.\n");
        return -1;
    }

    // Configure Elements
    g_object_set(G_OBJECT(source), "location", video_path.c_str(), NULL);
    g_object_set(G_OBJECT(streammux), "batch-size", 1, "width", 1920, "height", 1080, "batched-push-timeout", 40000, NULL);
    g_object_set(G_OBJECT(pgie), "config-file-path", "../configs/pgie_detector_config.txt", NULL);
    g_object_set(G_OBJECT(sgie), "config-file-path", "../configs/sgie_recognizer_config.txt", NULL);
    g_object_set(G_OBJECT(sink), "sync", FALSE, NULL); // Process as fast as possible (don't wait for FPS)

    gst_bin_add_many(GST_BIN(pipeline), source, demux, parser, decoder, streammux, pgie, sgie, sink, NULL);

    // Link Source -> Demux (Dynamic Linking)
    g_signal_connect(demux, "pad-added", G_CALLBACK(+[](GstElement* src, GstPad* pad, GstElement* parser) {
        GstPad *sink_pad = gst_element_get_static_pad(parser, "sink");
        gst_pad_link(pad, sink_pad);
        gst_object_unref(sink_pad);
    }), parser);

    if (!gst_element_link_many(source, demux, NULL) || 
        !gst_element_link_many(parser, decoder, NULL)) {
         g_printerr("Failed to link source/parser\n");
         return -1;
    }

    // Link Decoder -> Streammux
    GstPad *decoder_src = gst_element_get_static_pad(decoder, "src");
    GstPad *mux_sink = gst_element_get_request_pad(streammux, "sink_0");
    gst_pad_link(decoder_src, mux_sink);
    gst_object_unref(decoder_src);
    gst_object_unref(mux_sink);

    // Link Rest
    if (!gst_element_link_many(streammux, pgie, sgie, sink, NULL)) {
        g_printerr("Failed to link inference chain\n");
        return -1;
    }

    // Add Probe to SGIE Src Pad
    GstPad *sgie_pad = gst_element_get_static_pad(sgie, "src");
    gst_pad_add_probe(sgie_pad, GST_PAD_PROBE_TYPE_BUFFER, extraction_probe, NULL, NULL);
    gst_object_unref(sgie_pad);

    // --- Run Pipeline ---
    g_print("Processing video: %s\n", video_path.c_str());
    gst_element_set_state(pipeline, GST_STATE_PLAYING);

    GstBus *bus = gst_element_get_bus(pipeline);
    guint bus_watch_id = gst_bus_add_watch(bus, bus_call, loop);
    gst_object_unref(bus);

    // Run loop manually so we can check processing_finished
    while (!processing_finished) {
        g_main_context_iteration(NULL, FALSE);
        
        // Also check for EOS or Error if loop quits early
        GstState state;
        gst_element_get_state(pipeline, &state, NULL, 0);
        if (state == GST_STATE_NULL) break;
    }

    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(pipeline);

    // --- Post Processing (Averaging) ---
    if (collected_embeddings.empty()) {
        g_printerr("No faces detected in video!\n");
        return -1;
    }

    g_print("Calculating average embedding from %lu samples...\n", collected_embeddings.size());
    
    size_t dim = collected_embeddings[0].size();
    std::vector<float> avg_embedding(dim, 0.0f);

    // Sum
    for (const auto& vec : collected_embeddings) {
        for (size_t i = 0; i < dim; i++) {
            avg_embedding[i] += vec[i];
        }
    }

    // Normalize the Average (Crucial!)
    normalize_vector(avg_embedding);

    std::ofstream db_file(db_path, std::ios::app); 
    if (db_file.is_open()) {
        db_file << person_name << " ";
        for (const auto& val : avg_embedding) {
            db_file << val << " ";
        }
        db_file << "\n"; 
        db_file.close();
        g_print("SUCCESS: Registered '%s' to database!\n", person_name.c_str());
    } else {
        g_printerr("Failed to write to database file.\n");
    }

    return 0;
}