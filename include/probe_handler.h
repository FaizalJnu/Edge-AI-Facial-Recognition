#ifndef PROBE_HANDLER_H
#define PROBE_HANDLER_H

#include "probe_handler.h"
#include "face_recognizer.h"
#include "gstnvdsmeta.h"
#include "nvdsinfer.h"
#include "gstnvdsinfer.h"

#include <gst/gst.h>
#include <map>
#include <string>
#include <mutex>

GstPadProbeReturn face_recognition_probe(GstPad *pad, GstPadProbeInfo *info, gpointer user_data);

struct RecognitionTracker {
    std::map<guint64, std::string> recognized_faces;  
    std::map<guint64, guint64> last_recognition_frame; 
    std::mutex tracker_mutex;
    guint64 recognition_interval = 30; //current frame interval has been kept to 1s
};

RecognitionTracker* get_recognition_tracker();

#endif