#include <gst/gst.h>
#include <glib.h>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include "gstnvdsmeta.h"
#include "pipeline_builder.h"
#include "face_recognizer.h"

static gboolean bus_call(GstBus *bus, GstMessage *msg, gpointer data) {
    GMainLoop *loop = (GMainLoop *)data;
    
    switch (GST_MESSAGE_TYPE(msg)) {
        case GST_MESSAGE_EOS:
            g_print("End of stream\n");
            g_main_loop_quit(loop);
            break;
        case GST_MESSAGE_ERROR: {
            gchar *debug;
            GError *error;
            gst_message_parse_error(msg, &error, &debug);
            g_printerr("ERROR from element %s: %s\n",
                GST_OBJECT_NAME(msg->src), error->message);
            if (debug)
                g_printerr("Error details: %s\n", debug);
            g_free(debug);
            g_error_free(error);
            g_main_loop_quit(loop);
            break;
        }
        case GST_MESSAGE_STATE_CHANGED:
            break;
        case GST_MESSAGE_WARNING: {
            gchar *debug;
            GError *error;
            gst_message_parse_warning(msg, &error, &debug);
            g_printerr("WARNING from element %s: %s\n",
                GST_OBJECT_NAME(msg->src), error->message);
            if (debug)
                g_printerr("Warning details: %s\n", debug);
            g_free(debug);
            g_error_free(error);
            break;
        }
        default:
            break;
    }
    return TRUE;
}

int main(int argc, char *argv[]) {
    GMainLoop *loop = NULL;
    GstBus *bus = NULL;
    guint bus_watch_id;
    GstPipeline *pipeline = NULL;
    
    gst_init(&argc, &argv);
    loop = g_main_loop_new(NULL, FALSE);
    
    g_print("Loading face database...\n");
    FaceDatabase* db = get_face_database();
    if (!db->load_from_file("/home/jetson/Documents/face_recogn_proto/face_database.txt")) {
        g_printerr("Warning: Failed to load face database. Recognition will not work.\n");
    }
    
    g_print("Building DeepStream pipeline...\n");
    pipeline = build_recognition_pipeline();
    
    if (!pipeline) {
        g_printerr("Failed to create pipeline\n");
        return -1;
    }

    bus = gst_pipeline_get_bus(GST_PIPELINE(pipeline));
    bus_watch_id = gst_bus_add_watch(bus, bus_call, loop);
    gst_object_unref(bus);

    g_print("Starting pipeline...\n");
    gst_element_set_state(GST_ELEMENT(pipeline), GST_STATE_PLAYING);
    g_print("Pipeline running. Press Ctrl+C to stop.\n");
    g_main_loop_run(loop);
    
    g_print("Cleaning up...\n");
    gst_element_set_state(GST_ELEMENT(pipeline), GST_STATE_NULL);
    gst_object_unref(GST_OBJECT(pipeline));
    g_source_remove(bus_watch_id);
    g_main_loop_unref(loop);
    
    return 0;
}                                     