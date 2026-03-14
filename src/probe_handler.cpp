#include "probe_handler.h"
#include "face_recognizer.h"
#include <cuda_runtime_api.h>
#include <cmath> 
#include <string> 
#include <fstream> // Required for file appending

extern "C"
{
#include <gst/gst.h>
#include <glib.h>
#include "nvdsmeta.h"
#include "nvdsinfer.h"
}

static RecognitionTracker *g_tracker = nullptr;

RecognitionTracker *get_recognition_tracker()
{
    if (!g_tracker)
    {
        g_tracker = new RecognitionTracker();
    }
    return g_tracker;
}

static void normalize_embedding(std::vector<float> &embedding)
{
    float sum = 0.0f;
    for (float val : embedding)
        sum += val * val;
    float norm = std::sqrt(sum);
    if (norm > 0)
    {
        for (float &val : embedding)
            val /= norm;
    }
}

// --- HELPER TO FIND NEXT AVAILABLE NAME ---
// You should ideally move this to your FaceDatabase class, 
// but it can live here for quick implementation.
std::string get_next_available_name(FaceDatabase* db) {
    static int next_id = 1; 
    std::string candidate;
    
    // Loop until we find a name that doesn't exist in the DB
    // Assuming db->exists(name) is implemented. 
    // If not, you might need to check db->faces.find(name) != db->faces.end()
    while (true) {
        candidate = "face" + std::to_string(next_id);
        // access your map directly if exists() isn't a helper function
        // e.g., if (db->known_faces.find(candidate) == db->known_faces.end())
        if (!db->exists(candidate)) { 
            return candidate;
        }
        next_id++;
    }
}

GstPadProbeReturn face_recognition_probe(GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
    GstBuffer *buf = (GstBuffer *)info->data;
    NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta(buf);

    if (!batch_meta)
        return GST_PAD_PROBE_OK;

    RecognitionTracker *tracker = get_recognition_tracker();
    FaceDatabase *db = get_face_database();

    for (NvDsMetaList *l_frame = batch_meta->frame_meta_list; l_frame != NULL; l_frame = l_frame->next)
    {
        NvDsFrameMeta *frame_meta = (NvDsFrameMeta *)(l_frame->data);
        guint64 frame_number = frame_meta->frame_num;

        for (NvDsMetaList *l_obj = frame_meta->obj_meta_list; l_obj != NULL; l_obj = l_obj->next)
        {
            NvDsObjectMeta *obj_meta = (NvDsObjectMeta *)(l_obj->data);

            if (obj_meta->unique_component_id != 1)
                continue;

            guint64 track_id = obj_meta->object_id;
            bool should_recognize = false;

            {
                std::lock_guard<std::mutex> lock(tracker->tracker_mutex);
                auto it = tracker->last_recognition_frame.find(track_id);
                if (it == tracker->last_recognition_frame.end() ||
                    (frame_number - it->second >= tracker->recognition_interval))
                {
                    should_recognize = true;
                }
            }

            bool embedding_found = false;

            for (NvDsMetaList *l_user = obj_meta->obj_user_meta_list; l_user != NULL; l_user = l_user->next)
            {
                NvDsUserMeta *user_meta = (NvDsUserMeta *)(l_user->data);

                if (user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META)
                {
                    NvDsInferTensorMeta *tensor_meta = (NvDsInferTensorMeta *)(user_meta->user_meta_data);

                    if (tensor_meta->unique_id == 2 && should_recognize)
                    {
                        if (tensor_meta->num_output_layers > 0)
                        {
                            NvDsInferLayerInfo *layer = &tensor_meta->output_layers_info[0];
                            void *src_ptr = NULL;
                            bool is_device_mem = true;

                            if (tensor_meta->out_buf_ptrs_dev[0] != nullptr) {
                                src_ptr = tensor_meta->out_buf_ptrs_dev[0];
                                is_device_mem = true;
                            } else if (tensor_meta->out_buf_ptrs_host[0] != nullptr) {
                                src_ptr = tensor_meta->out_buf_ptrs_host[0];
                                is_device_mem = false;
                            } else {
                                src_ptr = layer->buffer;
                            }

                            if (src_ptr == nullptr) continue;

                            unsigned int numElements = layer->inferDims.numElements;
                            std::vector<float> embedding(numElements);

                            if (is_device_mem) {
                                cudaMemcpy(embedding.data(), src_ptr, numElements * sizeof(float), cudaMemcpyDeviceToHost);
                            } else {
                                memcpy(embedding.data(), src_ptr, numElements * sizeof(float));
                            }

                            normalize_embedding(embedding);

                            float confidence = 0.0f;
                            std::string name = db->match_face(embedding, &confidence);

                            // ====================================================
                            // NEW LOGIC: AUTO-SAVE UNKNOWN FACES
                            // ====================================================
                            if (name == "Unknown") 
                            {
                                // 1. Generate new ID (e.g., face1, face2)
                                name = get_next_available_name(db);
                                
                                g_print("New Face Detected. Assigning ID: %s\n", name.c_str());

                                // 2. Add to Runtime Database (In-Memory)
                                // You need to implement add_face in your FaceDatabase class
                                // db->add_face(name, embedding); 
                                
                                // OR: If you can't edit FaceDatabase, access the map directly if public:
                                // db->known_faces[name] = embedding;

                                // 3. Append to File (So it persists after restart)
                                std::ofstream outfile;
                                outfile.open("face_database.txt", std::ios_base::app); // Append mode
                                if (outfile.is_open()) {
                                    outfile << name << " ";
                                    for (const auto &val : embedding) {
                                        outfile << val << " ";
                                    }
                                    outfile << "\n";
                                    outfile.close();
                                    
                                    // CRITICAL: Reload the DB logic to ensure the `exists` check 
                                    // works for the next frame, OR manually add it to the DB object 
                                    // right here:
                                    db->add_face(name, embedding); 
                                } else {
                                    g_printerr("Error: Could not write new face to database file.\n");
                                }
                            }
                            // ====================================================


                            {
                                std::lock_guard<std::mutex> lock(tracker->tracker_mutex);
                                tracker->recognized_faces[track_id] = name;
                                tracker->last_recognition_frame[track_id] = frame_number;
                            }

                            g_strlcpy(obj_meta->obj_label, name.c_str(), MAX_LABEL_SIZE);
                            g_strlcpy(obj_meta->text_params.display_text, name.c_str(), MAX_LABEL_SIZE);

                            embedding_found = true;
                        }
                    }
                }
            }

            if (!embedding_found)
            {
                std::lock_guard<std::mutex> lock(tracker->tracker_mutex);
                auto it = tracker->recognized_faces.find(track_id);
                if (it != tracker->recognized_faces.end())
                {
                    g_strlcpy(obj_meta->obj_label, it->second.c_str(), MAX_LABEL_SIZE);
                    g_strlcpy(obj_meta->text_params.display_text, it->second.c_str(), MAX_LABEL_SIZE);
                }
            }
        }
    }
    return GST_PAD_PROBE_OK;
}