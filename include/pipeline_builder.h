#ifndef PIPELINE_BUILDER_H
#define PIPELINE_BUILDER_H

#include <gst/gst.h>

GstPipeline* build_detection_pipeline();

GstPipeline* build_recognition_pipeline();


#endif 