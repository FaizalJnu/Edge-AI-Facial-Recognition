#include "pipeline_builder.h"
#include "probe_handler.h"
#include <gst/gst.h>
#include <glib.h>

GstPipeline* build_detection_pipeline() {
    GstElement *pipeline, *source, *streammux, *pgie, *nvvidconv, *nvosd, *sink;
    GstPad *srcpad;
    
    pipeline = gst_pipeline_new("face-detection-pipeline");
    if (!pipeline) {
        g_printerr("Failed to create pipeline\n");
        return NULL;
    }
    
    source = gst_element_factory_make("nvarguscamerasrc", "camera-source");
    streammux = gst_element_factory_make("nvstreammux", "stream-muxer");
    pgie = gst_element_factory_make("nvinfer", "primary-inference");
    nvvidconv = gst_element_factory_make("nvvideoconvert", "nvvideo-converter");
    nvosd = gst_element_factory_make("nvdsosd", "nv-onscreendisplay");
    sink = gst_element_factory_make("nveglglessink", "nvvideo-renderer");
    
    if (!source || !streammux || !pgie || !nvvidconv || !nvosd || !sink) {
        g_printerr("Failed to create one or more elements. Check DeepStream installation.\n");
        if (pipeline) gst_object_unref(pipeline);
        return NULL;
    }
    
    g_object_set(G_OBJECT(source),
        "sensor-id", 0,
        NULL);
    
    g_object_set(G_OBJECT(streammux),
        "width", 1920,
        "height", 1080,
        "batch-size", 1,
        "batched-push-timeout", 40000,
        "live-source", TRUE,
        NULL);
    
    g_object_set(G_OBJECT(pgie),
        "config-file-path", "configs/pgie_detector_config.txt",
        NULL);
    
    g_object_set(G_OBJECT(sink),
        "sync", FALSE,
        "async", FALSE,
        NULL);
    
    gst_bin_add_many(GST_BIN(pipeline),
        source, streammux, pgie, nvvidconv, nvosd, sink, NULL);
    
    GstPad *mux_sinkpad = gst_element_get_request_pad(streammux, "sink_0");
    if (!mux_sinkpad) {
        g_printerr("Failed to get sink pad from streammux\n");
        gst_object_unref(pipeline);
        return NULL;
    }
    
    srcpad = gst_element_get_static_pad(source, "src");
    if (!srcpad) {
        g_printerr("Failed to get src pad from camera source\n");
        gst_object_unref(mux_sinkpad);
        gst_object_unref(pipeline);
        return NULL;
    }
    
    if (gst_pad_link(srcpad, mux_sinkpad) != GST_PAD_LINK_OK) {
        g_printerr("Failed to link camera source to streammux\n");
        gst_object_unref(srcpad);
        gst_object_unref(mux_sinkpad);
        gst_object_unref(pipeline);
        return NULL;
    }
    
    gst_object_unref(srcpad);
    gst_object_unref(mux_sinkpad);
    
    if (!gst_element_link_many(streammux, pgie, nvvidconv, nvosd, sink, NULL)) {
        g_printerr("Failed to link pipeline elements\n");
        gst_object_unref(pipeline);
        return NULL;
    }
    
    g_print("Pipeline created successfully!\n");
    return GST_PIPELINE(pipeline);
}

GstPipeline* build_recognition_pipeline() {
    GstElement *pipeline, *source, *streammux, *pgie, *tracker, *sgie, 
               *nvvidconv, *nvosd, *sink;
    GstPad *srcpad, *osd_sink_pad;
    
    // Creating pipeline
    pipeline = gst_pipeline_new("face-recognition-pipeline");
    if (!pipeline) {
        g_printerr("Failed to create pipeline\n");
        return NULL;
    }
    
    // Creating all elements
    source = gst_element_factory_make("nvarguscamerasrc", "camera-source");
    streammux = gst_element_factory_make("nvstreammux", "stream-muxer");
    pgie = gst_element_factory_make("nvinfer", "primary-inference");
    tracker = gst_element_factory_make("nvtracker", "tracker");
    sgie = gst_element_factory_make("nvinfer", "secondary-inference");
    nvvidconv = gst_element_factory_make("nvvideoconvert", "nvvideo-converter");
    nvosd = gst_element_factory_make("nvdsosd", "nv-onscreendisplay");
    sink = gst_element_factory_make("nveglglessink", "nvvideo-renderer");
    
    // Checking all elements 
    if (!source || !streammux || !pgie || !tracker || !sgie || 
        !nvvidconv || !nvosd || !sink) {
        g_printerr("Failed to create one or more elements:\n");
        g_printerr("  source: %p\n", source);
        g_printerr("  streammux: %p\n", streammux);
        g_printerr("  pgie: %p\n", pgie);
        g_printerr("  tracker: %p\n", tracker);
        g_printerr("  sgie: %p\n", sgie);
        g_printerr("  nvvidconv: %p\n", nvvidconv);
        g_printerr("  nvosd: %p\n", nvosd);
        g_printerr("  sink: %p\n", sink);
        if (pipeline) gst_object_unref(pipeline);
        return NULL;
    }
    

    g_object_set(G_OBJECT(source),
        "sensor-id", 0,
        NULL);
    

    g_object_set(G_OBJECT(streammux),
        "width", 1920,
        "height", 1080,
        "batch-size", 1,
        "batched-push-timeout", 40000,
        "live-source", TRUE,
        NULL);
    

    g_object_set(G_OBJECT(pgie),
        "config-file-path", "configs/pgie_detector_config.txt",
        NULL);
    

    g_object_set(G_OBJECT(tracker),
        "tracker-width", 640,
        "tracker-height", 384,
        "ll-lib-file", "/opt/nvidia/deepstream/deepstream-7.1/lib/libnvds_nvmultiobjecttracker.so",
        "ll-config-file", "configs/tracker_config.txt",
        "gpu-id", 0,
        NULL);
    
    g_object_set(G_OBJECT(sgie),
        "config-file-path", "configs/sgie_recognizer_config.txt",
        NULL);
    
    g_object_set(G_OBJECT(sink),
        "sync", FALSE,
        "async", FALSE,
        NULL);

    gst_bin_add_many(GST_BIN(pipeline),
        source, streammux, pgie, tracker, sgie, nvvidconv, nvosd, sink, NULL);
    
    GstPad *mux_sinkpad = gst_element_get_request_pad(streammux, "sink_0");
    if (!mux_sinkpad) {
        g_printerr("Failed to get sink pad from streammux\n");
        gst_object_unref(pipeline);
        return NULL;
    }
    
    srcpad = gst_element_get_static_pad(source, "src");
    if (!srcpad) {
        g_printerr("Failed to get src pad from camera source\n");
        gst_object_unref(mux_sinkpad);
        gst_object_unref(pipeline);
        return NULL;
    }
    
    if (gst_pad_link(srcpad, mux_sinkpad) != GST_PAD_LINK_OK) {
        g_printerr("Failed to link camera source to streammux\n");
        gst_object_unref(srcpad);
        gst_object_unref(mux_sinkpad);
        gst_object_unref(pipeline);
        return NULL;
    }
    
    gst_object_unref(srcpad);
    gst_object_unref(mux_sinkpad);
    
    // Linking the rest of the pipeline
    if (!gst_element_link_many(streammux, pgie, tracker, sgie, 
                                nvvidconv, nvosd, sink, NULL)) {
        g_printerr("Failed to link pipeline elements\n");
        gst_object_unref(pipeline);
        return NULL;
    }


    // Add custom probe after SGIE (before OSD) to process recognition results
    GstPad *sgie_src_pad = gst_element_get_static_pad(sgie, "src");
    if (!sgie_src_pad) {
        g_printerr("Failed to get SGIE source pad\n");
    } else {
        gst_pad_add_probe(sgie_src_pad, GST_PAD_PROBE_TYPE_BUFFER,
                        face_recognition_probe, NULL, NULL);
        gst_object_unref(sgie_src_pad);
        g_print("Custom probe attached successfully\n");
    }
    
    g_print("\n=== Pipeline Created Successfully ===\n");
    g_print("Elements in order:\n");
    g_print("  1. nvarguscamerasrc (Camera)\n");
    g_print("  2. nvstreammux (Batching)\n");
    g_print("  3. nvinfer PGIE (Face Detector)\n");
    g_print("  4. nvtracker (Object Tracking)\n");
    g_print("  5. nvinfer SGIE (Face Recognizer)\n");
    g_print("  6. Custom Probe (Face Matching Logic)\n");
    g_print("  7. nvvideoconvert (Format conversion)\n");
    g_print("  8. nvdsosd (On-screen display)\n");
    g_print("  9. nveglglessink (Display sink)\n");
    g_print("=====================================\n\n");
    
    return GST_PIPELINE(pipeline);
}